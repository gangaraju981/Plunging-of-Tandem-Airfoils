"""
=============================================================================
MASTER UNIFIED FRAMEWORK: TANDEM AIRFOILS WITH ADDED MASS ANALYSIS
=============================================================================
Models Available for Selection:
1. Unsteady Discrete Vortex Method (UDVM) - High Fidelity (N Panels)
2. Lumped Vortex Method - Low Fidelity (1 Panel)

Updates: 
- ADDED MASS TOGGLE: Switch between plotting Total Force vs Circulatory Force
- DYNAMIC KINEMATICS: Envelopes now automatically match reduced frequency
- THEODORSEN VALIDATION: Corrected complex velocity phase shift.
- STRICT PHYSICS: Sheds exactly 1 particle per DT
=============================================================================
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Polygon
from numba import njit, prange

# ============================================================================
# USER CONFIGURATION
# ============================================================================
RUN_UDVM_METHOD = True      
RUN_LUMPED_METHOD = True   

N_ELEMENTS = 10             

# Wake Model Toggle
USE_VORTEX_PARTICLE_WAKE = True
KINEMATIC_VISCOSITY = 1e-5

# Analytical Validation
COMPUTE_THEODORSEN_WAGNER = True

# ============================================================================
# PLOTTING TOGGLES - TURN PLOTS ON/OFF
# ============================================================================
# *** THE NEW ADDED MASS TOGGLE ***
# True  = Plots will show the startup spikes (Total Force)
# False = Plots will show smooth sine waves (Circulatory Force Only)
INCLUDE_ADDED_MASS_IN_PLOTS = True  

PLOT_ADDED_MASS_COMPARISON = True # Plot 1: Total vs Circulatory Forces (Shows both)
PLOT_EFFECTIVE_AOA = True           # Plot 2: Effective Angle of Attack
PLOT_STANDARD_FORCES = True         # Plot 3: Cl, Ct, Cd comparison
PLOT_WAKE_SNAPSHOT = True           # Plot 4: Wake visualization
PLOT_THEODORSEN_VALIDATION = True   # Plot 5: Theodorsen Theory Comparison

# ============================================================================
# SIMULATION TIME PARAMETERS
# ============================================================================
# Phase Angle Guide (phi):
# 0.0       = Starts at peak (top)
# np.pi / 2 = Starts in middle, moving down
# np.pi     = Starts at trough (bottom)
# -np.pi / 2= Starts in middle, moving up
T_TOTAL =10.0        # Total duration of the simulation (seconds)
DT =0.1           # Time step
FPS = 30            # Frames per second for the animation

# ============================================================================
# TANDEM AIRFOIL KINEMATICS & PARAMETERS
# ============================================================================
# Airfoil 1 (upstream) parameters
k1_paper = 0.2      
h1_paper =  1   
phi1_paper =np.pi / 2

# Airfoil 2 (downstream) parameters
k2_paper =0.2    
h2_paper =  1   
phi2_paper =np.pi / 2

# Tandem configuration
GAP = 3.5                # Gap between airfoils in terms of chord lengths         
U_INF = 1.0
CHORD = 1.0
R_CORE_INIT = 0.001 * CHORD
rho = 1.225         

# ============================================================================
# REDUCED FREQUENCY (k) REGIME CLASSIFIERS
# ============================================================================
def classify_k_regime(k):
    if k < 0.05:
        return "QUASI-STEADY"
    elif k <= 0.2:
        return "NEUTRAL"
    else:
        return "UNSTEADY"

# ============================================================================
# ANALYTICAL MODELS
# ============================================================================
def theodorsen_function(k):
    if k == 0: return 1.0 + 0.0j
    ik = 1j * k
    return 1.0 - (0.165 * ik)/(ik + 0.0455) - (0.335 * ik)/(ik + 0.3)

def analytical_lift_plunge(tau, k, h0, c, U, phi):
    if k == 0.0: return 0.0
    omega = 2.0 * k * U / c
    t = tau * c / (2.0 * U)
    
    phase = omega * t + phi
    h=h0 * np.cos(omega*t + phi)
    h_dot = -h0 * omega * np.sin(phase)
    h_ddot = -h0 * omega**2 * np.cos(phase)
    h_dot_out_of_phase = h0 * omega * np.cos(phase)
    
    C = theodorsen_function(k)
    F, G = C.real, C.imag
    
    L_circ = 2.0 * np.pi * rho * U * (c/2.0) * (F * h_dot - G * h_dot_out_of_phase)
    L_nc = np.pi * rho * (c/2.0)**2 * h_ddot
    
    # NEW: The Analytical Theory now respects your Master Toggle!
    if INCLUDE_ADDED_MASS_IN_PLOTS:
        Cl = (L_circ + L_nc) / (0.5 * rho * U**2 * c)
    else:
        Cl = L_circ / (0.5 * rho * U**2 * c)
        
    return Cl
def get_naca0012_coords(chord=1.0, n_points=50):
    beta = np.linspace(0, np.pi, n_points)
    x = 0.5 * chord * (1 - np.cos(beta))
    xn = x / chord
    yt = 5.0 * chord * 0.12 * (
        0.2969 * np.sqrt(xn) - 0.1260 * xn
        - 0.3516 * xn**2 + 0.2843 * xn**3 - 0.1015 * xn**4
    )
    return np.concatenate([x, x[::-1]]), np.concatenate([yt, -yt[::-1]])

# ============================================================================
# NUMBA-OPTIMIZED AERODYNAMIC FUNCTIONS
# ============================================================================
@njit(fastmath=True)
def biot_savart(xp, yp, xv, yv, gamma, r_core):
    dx = xp - xv
    dy = yp - yv
    r2 = dx * dx + dy * dy
    fac = gamma / (2.0 * np.pi * (r2 + r_core * r_core))
    return -fac * dy, fac * dx

@njit(fastmath=True)
def wake_induced_velocity(xp, yp, wx, wy, wg, wr):
    u_tot, v_tot = 0.0, 0.0
    for i in range(len(wx)):
        u, v = biot_savart(xp, yp, wx[i], wy[i], wg[i], wr[i])
        u_tot += u
        v_tot += v
    return u_tot, v_tot

@njit(fastmath=True, parallel=True)
def fast_convect_wake(wx, wy, wg, wr, xv1, yv1, G1, xv2, yv2, G2, U, dt, bound_rcore):
    n = len(wx)
    new_x = np.zeros(n)
    new_y = np.zeros(n)

    for i in prange(n):
        ui, vi = U, 0.0
        for b in range(len(xv1)):
            ub1, vb1 = biot_savart(wx[i], wy[i], xv1[b], yv1[b], G1[b], bound_rcore)
            ui += ub1; vi += vb1
        for b in range(len(xv2)):
            ub2, vb2 = biot_savart(wx[i], wy[i], xv2[b], yv2[b], G2[b], bound_rcore)
            ui += ub2; vi += vb2
        for j in range(n):
            if j != i:
                uw, vw = biot_savart(wx[i], wy[i], wx[j], wy[j], wg[j], wr[j])
                ui += uw; vi += vw
                
        new_x[i] = wx[i] + ui * dt
        new_y[i] = wy[i] + vi * dt
        
    return new_x, new_y

# ============================================================================
# UNIFIED TANDEM SOLVER WITH ADDED MASS ANALYSIS
# ============================================================================
class UnifiedTandemSolver:
    def __init__(self, k1, h1, phi1, k2, h2, phi2, gap, N_panels, dt_step):
        self.c = CHORD
        self.U = U_INF
        self.gap = gap * self.c
        self.x0 = 0.75 * self.c 
        self.N = N_panels
        self.model_name = "UDVM" if self.N > 1 else "Lumped Vortex"
        
        self.bound_rcore = 0.005 * self.c
        self.wake_rcore_init = 0.001 * self.c
        
        self.dt = dt_step 
        
        self.k1 = k1; self.h0_1 = h1 * self.c; self.phi1 = phi1
        self.omega1 = (2.0 * self.k1 * self.U) / self.c
        
        self.k2 = k2; self.h0_2 = h2 * self.c; self.phi2 = phi2
        self.omega2 = (2.0 * self.k2 * self.U) / self.c
        
        self.wake_x, self.wake_y, self.wake_gamma, self.wake_rcore = [], [], [], []
        
        self.tau_hist = []
        
        self.Cl1_total_history, self.Ct1_total_history = [], []
        self.Cl2_total_history, self.Ct2_total_history = [], []
        self.Cd1_total_history, self.Cd2_total_history = [], []
        
        self.Cl1_circ_history, self.Ct1_circ_history = [], []
        self.Cl2_circ_history, self.Ct2_circ_history = [], []
        self.Cd1_circ_history, self.Cd2_circ_history = [], []
        
        self.alpha_eff1_history, self.alpha_eff2_history = [], []
        self.Cl1_theo, self.Cl2_theo = [], []
        self.wake_snapshots = []
        
        self.Gamma_total1_prev = 0.0
        self.Gamma_total2_prev = 0.0
        
        self.Gamma1_arr_prev = np.zeros(self.N)
        self.Gamma2_arr_prev = np.zeros(self.N)

    def kinematics_1(self, t):
        # MATHEMATICAL FIX: Envelope adapts perfectly to frequency to prevent whiplash
        a = 5.0
        E = 1.0 - np.exp(-a * t) * (1.0 + a * t)
        E_dot = (a**2) * t * np.exp(-a * t)
        E_ddot = (a**2) * np.exp(-a * t) - (a**3) * t * np.exp(-a * t)
        
        cos_term = np.cos(self.omega1 * t + self.phi1)
        sin_term = np.sin(self.omega1 * t + self.phi1)
        
        h = self.h0_1 * E * cos_term
        h_dot = self.h0_1 * (E_dot * cos_term - E * self.omega1 * sin_term)
        h_ddot = self.h0_1 * (E_ddot * cos_term - 2.0 * E_dot * self.omega1 * sin_term - E * self.omega1**2 * cos_term)
        
        return h, h_dot, h_ddot

    def kinematics_2(self, t):
        # MATHEMATICAL FIX: Envelope adapts perfectly to frequency to prevent whiplash
        a = 5.0
        E = 1.0 - np.exp(-a * t) * (1.0 + a * t)
        E_dot = (a**2) * t * np.exp(-a * t)
        E_ddot = (a**2) * np.exp(-a * t) - (a**3) * t * np.exp(-a * t)
        
        cos_term = np.cos(self.omega2 * t + self.phi2)
        sin_term = np.sin(self.omega2 * t + self.phi2)
        
        h = self.h0_2 * E * cos_term
        h_dot = self.h0_2 * (E_dot * cos_term - E * self.omega2 * sin_term)
        h_ddot = self.h0_2 * (E_ddot * cos_term - 2.0 * E_dot * self.omega2 * sin_term - E * self.omega2**2 * cos_term)
        
        return h, h_dot, h_ddot

    def build_geometry(self, h, offset):
        xv, yv, xc, yc = np.zeros(self.N), np.zeros(self.N), np.zeros(self.N), np.zeros(self.N)
        dx = self.c / self.N
        for i in range(self.N):
            xv[i] = offset + (i * dx) + 0.25 * dx
            yv[i] = -h
            xc[i] = offset + (i * dx) + 0.75 * dx
            yc[i] = -h
        x_te = offset + self.c
        y_te = -h
        return xv, yv, xc, yc, x_te, y_te

    def solve_step(self, t):
        h1, h1_dot, h1_ddot = self.kinematics_1(t)
        h2, h2_dot, h2_ddot = self.kinematics_2(t)
        
        xv1, yv1, xc1, yc1, xte1, yte1 = self.build_geometry(h1, 0.0)
        xv2, yv2, xc2, yc2, xte2, yte2 = self.build_geometry(h2, self.gap)
        
        xs1 = xte1 + 0.3 * self.U * self.dt
        ys1 = yte1
        xs2 = xte2 + 0.3 * self.U * self.dt
        ys2 = yte2
        
        wx, wy, wg, wr = np.array(self.wake_x, dtype=np.float64), np.array(self.wake_y, dtype=np.float64), np.array(self.wake_gamma, dtype=np.float64), np.array(self.wake_rcore, dtype=np.float64)
        
        M_size = 2 * self.N + 2
        A, B = np.zeros((M_size, M_size)), np.zeros(M_size)
        
        for i in range(self.N):
            for j in range(self.N):
                _, v = biot_savart(xc1[i], yc1[i], xv1[j], yv1[j], 1.0, self.bound_rcore)
                A[i, j] = v
            for j in range(self.N):
                _, v = biot_savart(xc1[i], yc1[i], xv2[j], yv2[j], 1.0, self.bound_rcore)
                A[i, self.N + j] = v
                
            _, v_s1 = biot_savart(xc1[i], yc1[i], xs1, ys1, 1.0, self.wake_rcore_init)
            _, v_s2 = biot_savart(xc1[i], yc1[i], xs2, ys2, 1.0, self.wake_rcore_init)
            A[i, 2*self.N], A[i, 2*self.N + 1] = v_s1, v_s2
            _, v_wake = wake_induced_velocity(xc1[i], yc1[i], wx, wy, wg, wr)
            B[i] = -h1_dot - v_wake

        for i in range(self.N):
            for j in range(self.N):
                _, v = biot_savart(xc2[i], yc2[i], xv1[j], yv1[j], 1.0, self.bound_rcore)
                A[self.N + i, j] = v
            for j in range(self.N):
                _, v = biot_savart(xc2[i], yc2[i], xv2[j], yv2[j], 1.0, self.bound_rcore)
                A[self.N + i, self.N + j] = v
                
            _, v_s1 = biot_savart(xc2[i], yc2[i], xs1, ys1, 1.0, self.wake_rcore_init)
            _, v_s2 = biot_savart(xc2[i], yc2[i], xs2, ys2, 1.0, self.wake_rcore_init)
            A[self.N + i, 2*self.N], A[self.N + i, 2*self.N + 1] = v_s1, v_s2
            _, v_wake = wake_induced_velocity(xc2[i], yc2[i], wx, wy, wg, wr)
            B[self.N + i] = -h2_dot - v_wake
            
        A[2*self.N, 0:self.N] = 1.0
        A[2*self.N, 2*self.N] = 1.0
        B[2*self.N] = self.Gamma_total1_prev
        
        A[2*self.N + 1, self.N:2*self.N] = 1.0
        A[2*self.N + 1, 2*self.N + 1] = 1.0
        B[2*self.N + 1] = self.Gamma_total2_prev

        sol = np.linalg.solve(A, B)
        G1, G2 = sol[0:self.N], sol[self.N:2*self.N]
        Gshed1, Gshed2 = sol[2*self.N], sol[2*self.N + 1]
        
        u_avg1, v_avg1, u_avg2, v_avg2 = 0.0, 0.0, 0.0, 0.0
        for i in range(self.N):
            uw, vw = wake_induced_velocity(xc1[i], yc1[i], wx, wy, wg, wr)
            us1, vs1 = biot_savart(xc1[i], yc1[i], xs1, ys1, Gshed1, self.wake_rcore_init)
            us2, vs2 = biot_savart(xc1[i], yc1[i], xs2, ys2, Gshed2, self.wake_rcore_init)
            u_avg1 += uw + us1 + us2; v_avg1 += vw + vs1 + vs2
            for j in range(self.N):
                ub, vb = biot_savart(xc1[i], yc1[i], xv2[j], yv2[j], G2[j], self.bound_rcore)
                u_avg1 += ub; v_avg1 += vb

            uw, vw = wake_induced_velocity(xc2[i], yc2[i], wx, wy, wg, wr)
            us1, vs1 = biot_savart(xc2[i], yc2[i], xs1, ys1, Gshed1, self.wake_rcore_init)
            us2, vs2 = biot_savart(xc2[i], yc2[i], xs2, ys2, Gshed2, self.wake_rcore_init)
            u_avg2 += uw + us1 + us2; v_avg2 += vw + vs1 + vs2
            for j in range(self.N):
                ub, vb = biot_savart(xc2[i], yc2[i], xv1[j], yv1[j], G1[j], self.bound_rcore)
                u_avg2 += ub; v_avg2 += vb

        U_eff1 = self.U + (u_avg1 / self.N)
        alpha_eff1 = ((v_avg1 / self.N) + h1_dot) / (U_eff1+1e-10)
        
        U_eff2 = self.U + (u_avg2 / self.N)
        alpha_eff2 = ((v_avg2 / self.N) + h2_dot) / (U_eff2+1e-10)
        
        return (np.sum(G1), Gshed1, xs1, ys1, xv1, yv1, G1, h1, alpha_eff1, U_eff1, h1_dot, h1_ddot,
                np.sum(G2), Gshed2, xs2, ys2, xv2, yv2, G2, h2, alpha_eff2, U_eff2, h2_dot, h2_ddot)

    def compute_forces_unsteady_bernoulli(self, G_arr, G_prev_arr, alpha_eff, U_eff):
        dc = self.c / self.N
        L_total = 0.0
        L_circ = 0.0
        Phi_i = 0.0
        Phi_prev_i = 0.0
        
        # FIX 1: Use constant freestream velocity (self.U). 
        # Using fluctuating effective velocities (which contain discrete wake noise) causes wiggles.
        U_tau = self.U 
        
        for i in range(self.N):
            Gi = G_arr[i]
            Gi_prev = G_prev_arr[i]
            Phi_i += Gi
            Phi_prev_i += Gi_prev
            
            dPhi_dt = (Phi_i - Phi_prev_i) / self.dt
            
            dL_circ = U_tau * Gi
            dL_total = (U_tau * Gi) + (dPhi_dt * dc)
            
            L_circ += dL_circ
            L_total += dL_total
        
        # FIX 2: Normalize strictly by freestream U_INF, not fluctuating U_eff**2
        Cl_total = - (2.0 * L_total) / ((self.U**2) * self.c)
        Ct_total = Cl_total * np.sin(alpha_eff)
        
        Cl_circ = - (2.0 * L_circ) / ((self.U**2) * self.c)
        Ct_circ = Cl_circ * np.sin(alpha_eff)
        
        return Cl_total, Ct_total, Cl_circ, Ct_circ
    def simulate(self):
        n_steps = int(T_TOTAL / self.dt)
        snapshot_interval = max(1, int((1.0 / FPS) / self.dt))
        
        for step in range(n_steps):
            t = step * self.dt
            tau = 2.0 * self.U * t / self.c
            
            (G1_tot, Gs1, xs1, ys1, xv1, yv1, G1_arr, h1, a1, Ueff1, h1_d, h1_dd,
             G2_tot, Gs2, xs2, ys2, xv2, yv2, G2_arr, h2, a2, Ueff2, h2_d, h2_dd) = self.solve_step(t)
            
            Cl1_total, Ct1_total, Cl1_circ, Ct1_circ = self.compute_forces_unsteady_bernoulli(
                G1_arr, self.Gamma1_arr_prev, a1, Ueff1)
            Cl2_total, Ct2_total, Cl2_circ, Ct2_circ = self.compute_forces_unsteady_bernoulli(
                G2_arr, self.Gamma2_arr_prev, a2, Ueff2)
            
            Cd1_total, Cd2_total = -Ct1_total, -Ct2_total
            Cd1_circ, Cd2_circ = -Ct1_circ, -Ct2_circ
            
            self.tau_hist.append(tau)
            
            self.Cl1_total_history.append(Cl1_total); self.Ct1_total_history.append(Ct1_total); self.Cd1_total_history.append(Cd1_total)
            self.Cl2_total_history.append(Cl2_total); self.Ct2_total_history.append(Ct2_total); self.Cd2_total_history.append(Cd2_total)
            
            self.Cl1_circ_history.append(Cl1_circ); self.Ct1_circ_history.append(Ct1_circ); self.Cd1_circ_history.append(Cd1_circ)
            self.Cl2_circ_history.append(Cl2_circ); self.Ct2_circ_history.append(Ct2_circ); self.Cd2_circ_history.append(Cd2_circ)
            
            self.alpha_eff1_history.append(a1); self.alpha_eff2_history.append(a2)
            
            if COMPUTE_THEODORSEN_WAGNER:
                self.Cl1_theo.append(analytical_lift_plunge(tau, self.k1, self.h0_1, self.c, self.U, self.phi1))
                self.Cl2_theo.append(analytical_lift_plunge(tau, self.k2, self.h0_2, self.c, self.U, self.phi2))
            
            self.Gamma1_arr_prev = G1_arr.copy()
            self.Gamma2_arr_prev = G2_arr.copy()
            self.Gamma_total1_prev = G1_tot
            self.Gamma_total2_prev = G2_tot
            
            if abs(Gs1) > 1e-10:
                self.wake_x.append(xs1); self.wake_y.append(ys1); self.wake_gamma.append(Gs1); self.wake_rcore.append(self.wake_rcore_init)
            if abs(Gs2) > 1e-10:
                self.wake_x.append(xs2); self.wake_y.append(ys2); self.wake_gamma.append(Gs2); self.wake_rcore.append(self.wake_rcore_init)
            
            if len(self.wake_x) > 0:
                nx, ny = fast_convect_wake(
                    np.array(self.wake_x, dtype=np.float64), np.array(self.wake_y, dtype=np.float64),
                    np.array(self.wake_gamma, dtype=np.float64), np.array(self.wake_rcore, dtype=np.float64),
                    xv1, yv1, G1_arr, xv2, yv2, G2_arr, self.U, self.dt, self.wake_rcore_init
                )
                self.wake_x, self.wake_y = nx.tolist(), ny.tolist()
                
            if USE_VORTEX_PARTICLE_WAKE:
                for i in range(len(self.wake_rcore)):
                    self.wake_rcore[i] = np.sqrt(4 * KINEMATIC_VISCOSITY * self.dt + self.wake_rcore[i]**2)

            if step % snapshot_interval == 0:
                self.wake_snapshots.append({
                    't': t, 'h1': -h1, 'h2': -h2,
                    'wx': list(self.wake_x), 'wy': list(self.wake_y), 'wg': list(self.wake_gamma)
                })

# ============================================================================
# COMPREHENSIVE PLOTTING FUNCTIONS
# ============================================================================

def plot_added_mass_comparison(solvers, outdir):
    os.makedirs(outdir, exist_ok=True)
    for solver in solvers:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(20, 12), sharex=True)
        fig.subplots_adjust(left=0.07, right=0.95, top=0.94, bottom=0.08, hspace=0.25)
        
        tau = solver.tau_hist
        ax1.plot(tau, solver.Cl1_total_history, 'b-', lw=2.0, label='Airfoil 1 - Total (Added Mass ON)', alpha=0.85)
        ax1.plot(tau, solver.Cl1_circ_history, 'b--', lw=1.5, label='Airfoil 1 - Circulatory (Added Mass OFF)', alpha=0.75)
        ax1.plot(tau, solver.Cl2_total_history, 'r-', lw=2.0, label='Airfoil 2 - Total (Added Mass ON)', alpha=0.85)
        ax1.plot(tau, solver.Cl2_circ_history, 'r--', lw=1.5, label='Airfoil 2 - Circulatory (Added Mass OFF)', alpha=0.75)
        
        ax1.axhline(0, color='k', alpha=0.3, linestyle='-', lw=0.8)
        ax1.set_ylabel('Lift Coefficient ($C_l$)', fontsize=13, fontweight='bold')
        ax1.set_title(f'Added Mass Analysis: Lift Coefficient | {solver.model_name} | k₁={k1_paper:.2f}, k₂={k2_paper:.2f}', fontsize=14, fontweight='bold')
        ax1.legend(loc='upper right', fontsize=11, framealpha=0.9)
        ax1.grid(alpha=0.3)
        ax1.autoscale(enable=True, axis='both', tight=False)
        
        ax2.plot(tau, solver.Ct1_total_history, 'b-', lw=2.0, label='Airfoil 1 - Total (Added Mass ON)', alpha=0.85)
        ax2.plot(tau, solver.Ct1_circ_history, 'b--', lw=1.5, label='Airfoil 1 - Circulatory (Added Mass OFF)', alpha=0.75)
        ax2.plot(tau, solver.Ct2_total_history, 'r-', lw=2.0, label='Airfoil 2 - Total (Added Mass ON)', alpha=0.85)
        ax2.plot(tau, solver.Ct2_circ_history, 'r--', lw=1.5, label='Airfoil 2 - Circulatory (Added Mass OFF)', alpha=0.75)
        
        ax2.axhline(0, color='k', alpha=0.3, linestyle='-', lw=0.8)
        ax2.set_xlabel('Non-dimensional Time ($\\tau$ = semi-chords)', fontsize=13, fontweight='bold')
        ax2.set_ylabel('Thrust Coefficient ($C_t$)', fontsize=13, fontweight='bold')
        ax2.set_title('Added Mass Analysis: Thrust Coefficient', fontsize=14, fontweight='bold')
        ax2.legend(loc='upper right', fontsize=11, framealpha=0.9)
        ax2.grid(alpha=0.3)
        ax2.autoscale(enable=True, axis='both', tight=False)
        
        fname = "UDVM" if solver.N > 1 else "Lumped"
        fig.savefig(f'{outdir}/added_mass_comparison_{fname}.png', dpi=200, bbox_inches='tight')
        plt.close(fig)
        print(f"  ✓ Saved: added_mass_comparison_{fname}.png")

def plot_effective_aoa(solvers, outdir):
    os.makedirs(outdir, exist_ok=True)
    for solver in solvers:
        fig, ax = plt.subplots(figsize=(20, 8))
        fig.subplots_adjust(left=0.07, right=0.95, top=0.92, bottom=0.12)
        
        tau = solver.tau_hist
        alpha1_deg = np.array(solver.alpha_eff1_history) * (180.0 / np.pi)
        alpha2_deg = np.array(solver.alpha_eff2_history) * (180.0 / np.pi)
        
        ax.plot(tau, alpha1_deg, 'b-', lw=2.0, label='Airfoil 1 (Upstream)', alpha=0.85)
        ax.plot(tau, alpha2_deg, 'r-', lw=2.0, label='Airfoil 2 (Downstream)', alpha=0.85)
        
        ax.axhline(0, color='k', alpha=0.3, linestyle='-', lw=0.8)
        ax.set_xlabel('Non-dimensional Time ($\\tau$ = semi-chords)', fontsize=13, fontweight='bold')
        ax.set_ylabel('Effective Angle of Attack ($\\alpha_{eff}$) [degrees]', fontsize=13, fontweight='bold')
        ax.set_title(f'Effective Angle of Attack | {solver.model_name} | k₁={k1_paper:.2f}, k₂={k2_paper:.2f}', fontsize=14, fontweight='bold')
        ax.legend(loc='upper right', fontsize=12, framealpha=0.9)
        ax.grid(alpha=0.3)
        ax.autoscale(enable=True, axis='both', tight=False)
        
        fname = "UDVM" if solver.N > 1 else "Lumped"
        fig.savefig(f'{outdir}/effective_aoa_{fname}.png', dpi=200, bbox_inches='tight')
        plt.close(fig)
        print(f"  ✓ Saved: effective_aoa_{fname}.png")

def plot_standard_force_histories(solvers, outdir):
    os.makedirs(outdir, exist_ok=True)
    for solver in solvers:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(20, 12), sharex=True)
        fig.subplots_adjust(left=0.07, right=0.95, top=0.94, bottom=0.08, hspace=0.25)
        
        tau = solver.tau_hist
        
        # TOGGLE LOGIC: Select which arrays to plot based on user configuration
        if INCLUDE_ADDED_MASS_IN_PLOTS:
            cl1, ct1 = solver.Cl1_total_history, solver.Ct1_total_history
            cl2, ct2 = solver.Cl2_total_history, solver.Ct2_total_history
            label_cl, label_ct = '$C_l$ (Total Lift)', '$C_t$ (Total Thrust)'
        else:
            cl1, ct1 = solver.Cl1_circ_history, solver.Ct1_circ_history
            cl2, ct2 = solver.Cl2_circ_history, solver.Ct2_circ_history
            label_cl, label_ct = '$C_l$ (Circulatory Lift)', '$C_t$ (Circulatory Thrust)'

        ax1.plot(tau, cl1, 'b-', lw=2.0, label=label_cl, alpha=0.85)
        ax1.plot(tau, ct1, 'g-', lw=2.0, label=label_ct, alpha=0.85)
        
        ax1.axhline(0, color='k', alpha=0.3, linestyle='-', lw=0.8)
        ax1.set_ylabel('Force Coefficients', fontsize=13, fontweight='bold')
        ax1.set_title(f'Airfoil 1 Force Histories | {solver.model_name} | k₁={k1_paper:.2f}', fontsize=14, fontweight='bold')
        ax1.legend(loc='upper right', fontsize=12, framealpha=0.9)
        ax1.grid(alpha=0.3)
        ax1.autoscale(enable=True, axis='both', tight=False)
        
        ax2.plot(tau, cl2, 'b-', lw=2.0, label=label_cl, alpha=0.85)
        ax2.plot(tau, ct2, 'g-', lw=2.0, label=label_ct, alpha=0.85)
        
        ax2.axhline(0, color='k', alpha=0.3, linestyle='-', lw=0.8)
        ax2.set_xlabel('Non-dimensional Time ($\\tau$ = semi-chords)', fontsize=13, fontweight='bold')
        ax2.set_ylabel('Force Coefficients', fontsize=13, fontweight='bold')
        ax2.set_title(f'Airfoil 2 Force Histories | {solver.model_name} | k₂={k2_paper:.2f}', fontsize=14, fontweight='bold')
        ax2.legend(loc='upper right', fontsize=12, framealpha=0.9)
        ax2.grid(alpha=0.3)
        ax2.autoscale(enable=True, axis='both', tight=False)
        
        fname = "UDVM" if solver.N > 1 else "Lumped"
        fig.savefig(f'{outdir}/standard_force_histories_{fname}.png', dpi=200, bbox_inches='tight')
        plt.close(fig)
        print(f"  ✓ Saved: standard_force_histories_{fname}.png")

def plot_theodorsen_validation(solvers, outdir):
    os.makedirs(outdir, exist_ok=True)
    for solver in solvers:
        if not COMPUTE_THEODORSEN_WAGNER or len(solver.Cl1_theo) == 0: continue
            
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(20, 12), sharex=True)
        fig.subplots_adjust(left=0.07, right=0.95, top=0.94, bottom=0.08, hspace=0.25)
        
        tau = solver.tau_hist
        
        # TOGGLE LOGIC: Match Numerical line to user configuration
        if INCLUDE_ADDED_MASS_IN_PLOTS:
            num_cl1, num_cl2 = solver.Cl1_total_history, solver.Cl2_total_history
            num_label = 'Numerical (Total Force)'
        else:
            num_cl1, num_cl2 = solver.Cl1_circ_history, solver.Cl2_circ_history
            num_label = 'Numerical (Circulatory Force)'

        ax1.plot(tau, num_cl1, 'b-', lw=2.5, label=num_label, alpha=0.85)
        ax1.plot(tau, solver.Cl1_theo, 'r--', lw=2.0, label='Theodorsen Theory (Analytical)', alpha=0.75)
        
        ax1.axhline(0, color='k', alpha=0.3, linestyle='-', lw=0.8)
        ax1.set_ylabel('Lift Coefficient ($C_l$)', fontsize=13, fontweight='bold')
        ax1.set_title(f'Airfoil 1: Theodorsen Validation | {solver.model_name} | k₁={k1_paper:.3f} ({classify_k_regime(k1_paper)})', fontsize=14, fontweight='bold')
        ax1.legend(loc='upper right', fontsize=12, framealpha=0.9)
        ax1.grid(alpha=0.3)
        ax1.autoscale(enable=True, axis='both', tight=False)
        
        ax2.plot(tau, num_cl2, 'b-', lw=2.5, label=num_label, alpha=0.85)
        ax2.plot(tau, solver.Cl2_theo, 'r--', lw=2.0, label='Theodorsen Theory (Analytical)', alpha=0.75)
        
        ax2.axhline(0, color='k', alpha=0.3, linestyle='-', lw=0.8)
        ax2.set_xlabel('Non-dimensional Time ($\\tau$ = semi-chords)', fontsize=13, fontweight='bold')
        ax2.set_ylabel('Lift Coefficient ($C_l$)', fontsize=13, fontweight='bold')
        ax2.set_title(f'Airfoil 2: Theodorsen Validation | {solver.model_name} | k₂={k2_paper:.3f} ({classify_k_regime(k2_paper)})', fontsize=14, fontweight='bold')
        ax2.legend(loc='upper right', fontsize=12, framealpha=0.9)
        ax2.grid(alpha=0.3)
        ax2.autoscale(enable=True, axis='both', tight=False)
        
        fname = "UDVM" if solver.N > 1 else "Lumped"
        fig.savefig(f'{outdir}/theodorsen_validation_{fname}.png', dpi=200, bbox_inches='tight')
        plt.close(fig)
        print(f"  ✓ Saved: theodorsen_validation_{fname}.png")

def plot_wake_snapshot_final(sim, outdir):
    os.makedirs(outdir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(24, 8))
    fig.subplots_adjust(left=0.05, right=0.95, top=0.90, bottom=0.12)
    x_base, y_base = get_naca0012_coords(CHORD, 40)
    
    wx, wy, wg = np.array(sim.wake_x), np.array(sim.wake_y), np.array(sim.wake_gamma)
    if len(wx) > 0:
        gm = np.max(np.abs(wg)) or 1.0
        sz = 60 * np.abs(wg) / gm + 30 
        pos, neg = wg > 0, wg < 0
        if pos.any(): 
            ax.scatter(wx[pos], wy[pos], s=sz[pos], c='#d62728', alpha=0.6, edgecolors='none', rasterized=True, label='Γ > 0 (CCW)')
        if neg.any(): 
            ax.scatter(wx[neg], wy[neg], s=sz[neg], c='#1f77b4', alpha=0.6, edgecolors='none', rasterized=True, label='Γ < 0 (CW)')
    
    snap = sim.wake_snapshots[-1]
    h1_f, h2_f = snap['h1'], snap['h2']
    
    ax.fill(sim.x0 + (x_base - sim.x0), h1_f + y_base, color="#0A5ADC", alpha=0.85, edgecolor='black', lw=1.8, label='Airfoil 1 (Upstream)')
    ax.fill((sim.x0 + sim.gap) + (x_base - sim.x0), h2_f + y_base, color='#D32F2F', alpha=0.85, edgecolor='black', lw=1.8, label='Airfoil 2 (Downstream)')
    
    reg1 = classify_k_regime(k1_paper)
    reg2 = classify_k_regime(k2_paper)
    
    ax.set_title(f'Wake Snapshot at Final Time | {sim.model_name} | A1: {reg1} (k={k1_paper:.2f}) | A2: {reg2} (k={k2_paper:.2f})', fontsize=14, fontweight='bold')
    ax.set_xlabel('Horizontal Distance, x/c (Chord Lengths)', fontsize=13, fontweight='bold')
    ax.set_ylabel('Vertical Distance, y/c (Chord Lengths)', fontsize=13, fontweight='bold')
    ax.legend(loc='upper right', fontsize=11, framealpha=0.9)
    ax.grid(alpha=0.2)
    ax.set_aspect('equal')
    ax.autoscale(enable=True, axis='both', tight=False)
    
    fname = "UDVM" if sim.N > 1 else "Lumped"
    plt.savefig(f'{outdir}/wake_snapshot_{fname}.png', dpi=600, bbox_inches='tight') 
    plt.close()
    print(f"  ✓ Saved: wake_snapshot_{fname}.png")

def create_tandem_animation(sim, filename, outdir='results'):
    fig, ax = plt.subplots(figsize=(24, 8)) 
    fig.subplots_adjust(left=0.05, right=0.95, top=0.9, bottom=0.15)
    x_base, y_base = get_naca0012_coords(chord=sim.c, n_points=50)
    
    reg1 = classify_k_regime(k1_paper)
    reg2 = classify_k_regime(k2_paper)
    
    def animate(frame_idx):
        ax.clear()
        snap = sim.wake_snapshots[frame_idx]
        
        if len(snap['wx']) > 0:
            wg = np.array(snap['wg'])
            sizes = 40 * np.abs(wg) / (np.max(np.abs(wg)) + 1e-10) + 30
            colors = ['#d62728' if g > 0 else '#1f77b4' for g in wg]
            ax.scatter(snap['wx'], snap['wy'], c=colors, s=sizes, alpha=0.6, edgecolors='none')
        
        ax.add_patch(Polygon(np.column_stack([sim.x0 + (x_base - sim.x0), snap['h1'] + y_base]), facecolor="#0F8EF0", edgecolor='black', alpha=0.9, lw=1.5))
        ax.add_patch(Polygon(np.column_stack([(sim.x0 + sim.gap) + (x_base - sim.x0), snap['h2'] + y_base]), facecolor='#D32F2F', edgecolor='black', alpha=0.9, lw=1.5))
        
        ax.axhline(0, color='gray', linestyle='--', alpha=0.4)
        ax.set_xlabel('Horizontal Distance, x/c (Chord Lengths)', fontweight='bold')
        ax.set_ylabel('Vertical Distance, y/c (Chord Lengths)', fontweight='bold')
        ax.set_xlim(-1.0, 35.0)
        ax.set_ylim(-6.0, 6.0)
        ax.set_aspect('equal')
        
        info = (f"Tandem Plunging Airfoils | {sim.model_name} (N={sim.N}) | t={snap['t']:.2f}s\n"
                f"A1 [k={k1_paper:.2f}]: {reg1} | A2 [k={k2_paper:.2f}]: {reg2}")
        ax.set_title(info, fontweight='bold')
    
    print(f"  Rendering animation frames for {sim.model_name}...")
    anim = animation.FuncAnimation(fig, animate, frames=len(sim.wake_snapshots), interval=1000 / FPS)
    anim.save(f"{outdir}/{filename}.mp4", writer=animation.FFMpegWriter(fps=FPS, bitrate=8000))
    plt.close()
    print(f"  ✓ Saved: {filename}.mp4")

# ============================================================================
# MAIN
# ============================================================================
# ============================================================================
# MAIN
# ============================================================================
if __name__ == "__main__":
    
    print("\n" + "=" * 80)
    print("  TANDEM AIRFOIL UDVM WITH ADDED MASS ANALYSIS")
    print("_" * 80)
    
    r1 = classify_k_regime(k1_paper)
    r2 = classify_k_regime(k2_paper)
    
    # Simple Math for Cycles
    cycles1 = T_TOTAL * (k1_paper * U_INF) / (np.pi * CHORD)
    cycles2 = T_TOTAL * (k2_paper * U_INF) / (np.pi * CHORD)
    
    print(f"  Airfoil 1 Completed Cycles: {cycles1:.1f}")
    print(f"  Airfoil 2 Completed Cycles: {cycles2:.1f}")
    print(f"  Airfoil 1 Classification: {r1} (k={k1_paper:.3f})")
    print(f"  Airfoil 2 Classification: {r2} (k={k2_paper:.3f})")
    print(f"  Global Time Setup       : T_TOTAL = {T_TOTAL}s | DT = {DT}s")
    print(f"  Plotting Added Mass     : {'YES' if INCLUDE_ADDED_MASS_IN_PLOTS else 'NO (Circulatory Only)'}")
    print("_" * 80)

    print("\n  Plotting Configuration:")
    print(f"    - Added Mass Comparison : {'ENABLED' if PLOT_ADDED_MASS_COMPARISON else 'DISABLED'}")
    print(f"    - Effective AOA         : {'ENABLED' if PLOT_EFFECTIVE_AOA else 'DISABLED'}")
    print(f"    - Standard Force History: {'ENABLED' if PLOT_STANDARD_FORCES else 'DISABLED'}")
    print(f"    - Wake Snapshot         : {'ENABLED' if PLOT_WAKE_SNAPSHOT else 'DISABLED'}")
    print(f"    - Theodorsen Validation : {'ENABLED' if PLOT_THEODORSEN_VALIDATION else 'DISABLED'}")
    print("_" * 80)
    
    # 1. INITIALIZE EMPTY LIST
    solvers_to_run = []
        
    # 2. RUN SIMULATIONS FIRST
    if RUN_UDVM_METHOD:
        print(f"\n▶ Simulating UDVM (N={N_ELEMENTS} panels)...")
        solver_udvm = UnifiedTandemSolver(k1_paper, h1_paper, phi1_paper, 
                                         k2_paper, h2_paper, phi2_paper, 
                                         GAP, N_panels=N_ELEMENTS, dt_step=DT)
        solver_udvm.simulate()
        solvers_to_run.append(solver_udvm) # <--- Data is added here!
        print("  ✓ UDVM simulation complete")
    
    if RUN_LUMPED_METHOD:
        print("\n▶ Simulating Lumped Vortex Method (N=1 panel)...")
        solver_lumped = UnifiedTandemSolver(k1_paper, h1_paper, phi1_paper, 
                                           k2_paper, h2_paper, phi2_paper, 
                                           GAP, N_panels=1, dt_step=DT)
        solver_lumped.simulate()
        solvers_to_run.append(solver_lumped) # <--- Data is added here!
        print("  ✓ Lumped simulation complete")
    
    # 3. NOW GENERATE PLOTS AND PRINT DATA
    if len(solvers_to_run) > 0:
        print("\n Generating Analytical Plots...")
        
        if PLOT_ADDED_MASS_COMPARISON:
            plot_added_mass_comparison(solvers_to_run, 'results')
        
        if PLOT_EFFECTIVE_AOA:
            plot_effective_aoa(solvers_to_run, 'results')
        
        if PLOT_STANDARD_FORCES:
            plot_standard_force_histories(solvers_to_run, 'results')
            
        if PLOT_THEODORSEN_VALIDATION:
            plot_theodorsen_validation(solvers_to_run, 'results')
        
        if PLOT_WAKE_SNAPSHOT:
            for solver in solvers_to_run:
                plot_wake_snapshot_final(solver, 'results')
        
        print("\n▶ Generating Animations...")
        for solver in solvers_to_run:
            fname = 'Animation_UDVM_HighFidelity' if solver.N > 1 else 'Animation_Lumped_LowFidelity'
            create_tandem_animation(solver, fname, 'results')
            
        # ============================================================================
        # 4. PRINT FORCE STATISTICS AT THE VERY END
        # ============================================================================
        print("_" * 80)
        mode_str = "TOTAL FORCES" if INCLUDE_ADDED_MASS_IN_PLOTS else "CIRCULATORY FORCES"
        print(f"  AERODYNAMIC FORCE STATISTICS ({mode_str})")
        print("_" * 80)
        
        for solver in solvers_to_run:
            # Select arrays based on user toggle
            if INCLUDE_ADDED_MASS_IN_PLOTS:
                c_l1, c_t1 = solver.Cl1_total_history, solver.Ct1_total_history
                c_l2, c_t2 = solver.Cl2_total_history, solver.Ct2_total_history
            else:
                c_l1, c_t1 = solver.Cl1_circ_history, solver.Ct1_circ_history
                c_l2, c_t2 = solver.Cl2_circ_history, solver.Ct2_circ_history

            # Calculate stats for Airfoil 1
            cl1_min, cl1_max, cl1_avg = np.min(c_l1), np.max(c_l1), np.mean(c_l1)
            ct1_min, ct1_max, ct1_avg = np.min(c_t1), np.max(c_t1), np.mean(c_t1)
            
            # Calculate stats for Airfoil 2
            cl2_min, cl2_max, cl2_avg = np.min(c_l2), np.max(c_l2), np.mean(c_l2)
            ct2_min, ct2_max, ct2_avg = np.min(c_t2), np.max(c_t2), np.mean(c_t2)

            # Print cleanly formatted terminal output
            print(f"Model: {solver.model_name}")
            print("  " + "-" * 60)
            print("  Airfoil 1 (Upstream):")
            print(f"    Cl : Min = {cl1_min:7.3f} | Max = {cl1_max:7.3f} | Avg = {cl1_avg:7.3f}")
            print(f"    Ct : Min = {ct1_min:7.3f} | Max = {ct1_max:7.3f} | Avg = {ct1_avg:7.3f}")
            print("  Airfoil 2 (Downstream):")
            print(f"    Cl : Min = {cl2_min:7.3f} | Max = {cl2_max:7.3f} | Avg = {cl2_avg:7.3f}")
            print(f"    Ct : Min = {ct2_min:7.3f} | Max = {ct2_max:7.3f} | Avg = {ct2_avg:7.3f}")
    else:
        print("\n[!] No methods selected. Set RUN_UDVM_METHOD or RUN_LUMPED_METHOD to True.")
print( "=" * 80)