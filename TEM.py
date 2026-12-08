
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
TEM dispersion-relation solver in Miller geometry.

Authors
-------
P. Donnel and L. De Gianni

The script computes the complex TEM frequency over a k_theta rho_i scan,
including the geometry, trapped-particle integrals, finite-orbit-width /
finite-mode-width terms, and the phase diagnostic.

The physical/numerical parameters are intentionally kept as module-level
constants because several model functions use them directly.
"""

import matplotlib.pyplot as plt
import scipy.integrate as integrate
import scipy.special as special
import scipy.optimize as optimize
import numpy as np
import time
from datetime import datetime
from frequencies import Compute_frequencies
import geometry as g

# Runtime reporting: one concise message per meaningful stage, not per integral.
RUN_START = time.perf_counter()
LOG_NEWTON = False  # True: report individual Newton solves and their elapsed time.

def run_log(stage, message):
    elapsed = time.perf_counter() - RUN_START
    stamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{stamp} | +{elapsed:8.1f}s] [{stage}] {message}", flush=True)

def report_root(i, j, omega, D, residual=None):
    total = len(k_theta_rho_i_vec) * len(A_T_elec_vec)
    done = i * len(A_T_elec_vec) + j + 1
    extra = f" | |F(omega)|={abs(residual):.3e}" if residual is not None else ""
    run_log("ROOT", f"point {done}/{total} | k={k_theta_rho_i_vec[i]:.3f} "
            f"| A_T={A_T_elec_vec[j]:.3f} | D={D:.4f} "
            f"| omega_r={omega.real:.6g} | gamma={omega.imag:.6g}{extra}")

# Numerical tolerances and local radius
# --- Numerical settings and local flux-surface radius ---
tolerance = 0.001
epsilon_Dom = 0.00001
r_loc = 0.89*0.16
# Miller geometry parameters
epsilon_regul = 1. / 1000

# --- Equilibrium: geometry, q, magnetic shear, and radial shaping gradients ---
epsilon_loc = 0.16#0.3        # Inverse aspect ratio r_s / R_\Delta
R0 = 0.89*0.16/epsilon_loc

kappa_loc   = 1.2           # Elongation 
delta_loc   = -0.4#0.4#0.15    # Triangularity
q_loc       = 1.4 #1.4#1.81             # Safety factor
shear_loc   = 0.8 #1.2#1.73 # Mean magnetic shear
der_delta_loc = 0.
der_kappa_loc = 0.

# --- Species, equilibrium gradients, and temperature ratio ---
# Plasma parameters
A_T_ion = 0. 
Te_over_Ti = 3.
A_N = 4. #3.71                        # -R * d ln N/d r computed as 4*epsilon_loc
beta_loc = 0.                 # Beta = p * mu_0 / B_\Delta**2
me = 0.02                        # mass electron in MeV
mi = 2.                    # mass ions in MeV
A_T_elec_vec = np.array([15.]) #np.linspace(15., 14., 2) 

Cy_pos = 0.145
Cy_neg = 0.137
k_theta_rho_i_vec =  np.linspace(0.1, 1., 10) #vector for scan over kyrho_i


# Choose: "external", "fluid", or "constant".
D_MODE = "constant"
D_CONSTANT = 1.0
D_EXTERNAL_FILE = "D_values.npy"  # 1D vector aligned with k_theta_rho_i_vec
D_CONTINUATION_STEP = 0.2
gamma_min = 0.1 #minimum value of gamma accepted for continuation (too small values for gamma can lead to no convergence)



def build_D_vector():
    """One D per k_theta*rho_i, shared across the A_T scan."""
    if D_MODE == "constant":
        values = np.full(len(k_theta_rho_i_vec), D_CONSTANT, dtype=float)
    elif D_MODE == "fluid":
        # The current D_func_fluid signature accepts omega but does not use it.
        values = np.array([
            D_func_fluid(k, shear_loc, q_loc, kappa_loc, delta_loc, 0.)
            for k in k_theta_rho_i_vec
        ], dtype=float)
    elif D_MODE == "external":
        path = __import__("pathlib").Path(D_EXTERNAL_FILE)
        if path.suffix == ".npy":
            values = np.load(path, allow_pickle=False)
        elif path.suffix in (".txt", ".dat", ".csv"):
            values = np.loadtxt(path, delimiter="," if path.suffix == ".csv" else None)
        else:
            raise ValueError("External D must be .npy, .txt, .dat or .csv")
        values = np.asarray(values, dtype=float)
    else:
        raise ValueError(f"Unknown D_MODE: {D_MODE!r}")
    if values.shape != (len(k_theta_rho_i_vec),):
        raise ValueError(
            f"D vector shape {values.shape}; expected ({len(k_theta_rho_i_vec)},)"
        )
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError("D must contain finite, non-negative real values")
    return values
 

# Numerical resolution
N_theta_b = 1000                 # Number of grid points for pitch angle integration
N_v = 500                        # Number of grid points to compute the bounce & drift frequencies
N_theta = 500                    # Number of grid points for kav
N_A_T = 50                       # Number of temperature gradients

# Numerical resolution
N_theta_b = 1000
N_theta = 500

# Bounce-angle mesh
theta_b_max = np.pi * (1. - 1./float(N_theta_b))
theta_b_min = 1./float(N_theta_b)

theta_b_mesh = np.linspace(theta_b_min, theta_b_max, N_theta_b)

d_theta_b = np.mean(np.diff(theta_b_mesh))

# Integration filter
filter_integ_theta_b = np.ones(N_theta_b)
filter_integ_theta_b[0] = 0.5
filter_integ_theta_b[-1] = 0.5
           # Electron temperature gradient

# Basic helper functions



def D_func_fluid(k_theta_rho_i, shear_s, q_s, kappa_s, delta_s, omega):


    """Fluid estimate for D as a function of k and geometry. The omega argument is accepted for compatibility but is unused in the current formula."""
    D = (k_theta_rho_i)**2 * q_s * shear_s * g.ar_func(epsilon_loc, kappa_s, delta_s, 0.)/r_loc
  
    return D


# Precomputation of bounce and drift frequencies


# Pressure gradient
R_dlnp_dr_loc = g.R_dlnp_dr_func(
    A_N, A_T_elec_vec[0], epsilon_loc
)

Omega_bbar_vec, Omega_dbar_vec, K_b_vec, K_d_vec = (
    Compute_frequencies(
        theta_b_mesh,
        epsilon_loc,
        kappa_loc,
        delta_loc,
        q_loc,
        shear_loc,
        beta_loc,
        R_dlnp_dr_loc,
        epsilon_regul
    )
)


# Dispersion relation

def W_function(Energy, K_s, A_s):
    """Finite-width Bessel factor, with an elementwise branch for real x.

    For x = p**2 - q**2, return J0(sqrt(x)) if x >= 0 and
    I0(sqrt(-x)) otherwise. Broadcasting works for scalar/array inputs.
    """
    p = K_s * np.sqrt(Energy) + 0.5 * np.imag(A_s)
    q = 0.5 * np.real(A_s)
    arg = p**2 - q**2
    arg = np.asarray(arg)
    # np.where evaluates both branches: abs ensures valid real square roots.
    result = np.where(arg < 0.,
                      special.i0(np.sqrt(np.abs(arg))),
                      special.j0(np.sqrt(np.abs(arg))))
    return result.item() if result.ndim == 0 else result


def argE_dispersion_relation(Energy, omega, omega_star, Omega_dbar_s, K_s, A_s, eta_s, nu_0):
    
    """Energy-space integrand of the trapped-electron response: Maxwellian weight, resonance denominator, diamagnetic numerator and finite-width factor."""
    result = np.sqrt(Energy) * np.exp(-Energy) * ((A_N + omega_star * (Energy - 1.5)) - omega) / \
        (Omega_dbar_s * Energy - omega - 1j* nu_0 * Energy**-1.5) *\
        np.abs(W_function(Energy, K_s, A_s))**2

    return result


def derivative_arg_E_dispersion_relation(Energy, omega, omega_star, Omega_dbar_s, K_s, A_s, eta_s, nu_0):
    
    """Analytical omega derivative of the energy-space integrand used by Newton iteration."""
    factor1 = (Omega_dbar_s * Energy - omega - 1j* nu_0 * Energy**-1.5)
    factor2 = ((A_N + omega_star * (Energy - 1.5)) - omega)
    
    result = np.sqrt(Energy) * np.exp(-Energy) *\
            (factor2/factor1**2 -1/factor1) *\
            np.abs(W_function(Energy, K_s, A_s))**2
    
    return result


def IntE_dispersion_relation(omega, omega_star, Omega_dbar_s, K_s, A_s, eta_s, nu_0):

    """Integrate the trapped-electron response over nonnegative normalized energy."""
    Int_E = integrate.quad_vec(argE_dispersion_relation, 0, np.inf, args=(omega, omega_star, Omega_dbar_s, K_s, A_s, eta_s, nu_0))

    return Int_E[0]


def derivative_IntE_dispersion_relation(omega, omega_star, Omega_dbar_s, K_s, A_s, eta_s, nu_0):

    """Integrate the omega derivative of the trapped-electron energy response."""
    Int_E = integrate.quad_vec(derivative_arg_E_dispersion_relation, 0, np.inf, args=(omega, omega_star, Omega_dbar_s, K_s, A_s, eta_s, nu_0))
    
    return Int_E[0]


def arg_thetab_dispersion_relation(theta_b, omega, omega_star, epsilon_s, kappa_s, delta_s, q_s, shear_s, beta_s, R_dlnp_dr_s, eta_s, C_s, D_s, nu_0):


    """Complex bounce-angle trapped-electron integrand, including bounce normalization and mode-width damping."""
    R_max = g.R_func(epsilon_s, kappa_s, delta_s, 0.0)
    d_lambda_d_thetab_s = g.derR_func(epsilon_s,  kappa_s, delta_s, theta_b) / R_max

    K_s = C_s * theta_b**2
    A_s = D_s * theta_b**2
    
    Int_E = IntE_dispersion_relation(omega, omega_star, Omega_dbar_vec, K_s, A_s, eta_s, nu_0)

    result = d_lambda_d_thetab_s / Omega_bbar_vec * Int_E *\
        np.abs(np.exp(-0.5 * A_s))**2

    return result


def derivative_arg_thetab_dispersion_relation(theta_b, omega, omega_star, epsilon_s, kappa_s, delta_s, q_s, shear_s, beta_s, R_dlnp_dr_s, eta_s, C_s, D_s, nu_0):


    """Complex omega derivative of the bounce-angle electron response."""
    R_max = g.R_func(epsilon_s, kappa_s, delta_s, 0.0)
    d_lambda_d_thetab_s = g.derR_func(epsilon_s,  kappa_s, delta_s, theta_b) / R_max
    K_s = C_s * theta_b**2
    A_s = D_s * theta_b**2 
    
    Int_E = derivative_IntE_dispersion_relation(omega, omega_star, Omega_dbar_vec, K_s, A_s, eta_s, nu_0)

    result = d_lambda_d_thetab_s / Omega_bbar_vec * Int_E *\
        (np.exp(-0.5 * A_s))**2
    
    return result


def adiabatic_term(Te_over_Ti, D_s, epsilon_s, kappa_s, delta_s):

    """Integrate the squared Gaussian ballooning envelope with the model geometric weight; multiply by 1+Te/Ti."""
    N_theta = 500

    theta_max = np.pi * ( 1. - 1./float(N_theta) )

    theta_min = -np.pi * ( 1. - 1./float(N_theta) )

    theta_mesh = np.linspace(theta_min , theta_max , N_theta)

    d_theta =  np.mean(np.diff(theta_mesh))

# Regularisation singularity in K_d when Omega_d changes sign

    epsilon_regul = 1. / N_theta

###filter integral###

    filter_integ_theta = np.ones(np.size(theta_mesh))

    filter_integ_theta[0] = 0.5

    filter_integ_theta[N_theta  - 1] = 0.5

    bal = balooning_potential(theta_mesh, D_s, epsilon_s, kappa_s, delta_s)

    jac = g.integration_weigth(epsilon_s, kappa_s, delta_s, theta_mesh)
    
    Int= d_theta * np.sum(jac*filter_integ_theta*(bal)**2)/(2.*np.pi)
    #print("--------------------------------------")
    #print((1.0 + Te_over_Ti)*Int)
    #print("-------------------------------------------------")
    return (1.0 + Te_over_Ti)*Int


def dispersion_relation(omega, omega_star, epsilon_s, kappa_s, delta_s, q_s, shear_s, beta_s, R_dlnp_dr_s, eta_s, C_s, nu_0, k_theta_rho_i_s, f_p, D_s, D_W):
    
    """Evaluate the complete complex dispersion residual: ion response + adiabatic response + trapped-electron response. The root is a complex omega."""

# Regularisation singularity in K_d when Omega_d changes sign

    epsilon_regul = 1. / N_theta_b 

###filter integral###

    filter_integ_theta_b = np.ones(np.size(theta_b_mesh))

    filter_integ_theta_b[0] = 0.5

    filter_integ_theta_b[N_theta_b  - 1] = 0.5
    
    Int_thetab = d_theta_b * np.sum(filter_integ_theta_b * 
                                         arg_thetab_dispersion_relation(theta_b_mesh, omega, omega_star, epsilon_s, kappa_s, delta_s, q_s, shear_s, beta_s, R_dlnp_dr_s, eta_s, C_s, D_W, nu_0))
    
    result = - np.sqrt(2.0 / np.pi) * (-Int_thetab)
    
    adiabatic = adiabatic_term(Te_over_Ti, D_s, epsilon_s, kappa_s, delta_s)
    
    ions = -Te_over_Ti*ion_term(D_s, shear_s, epsilon_s, kappa_s, delta_s, k_theta_rho_i_s, f_p) - ion_term(D_s, shear_s, epsilon_s, kappa_s, delta_s, k_theta_rho_i_s, f_p) * A_N/omega + ion_term_temp(D_s, shear_s, epsilon_s, kappa_s, delta_s, k_theta_rho_i_s, f_p) * A_T_ion/omega # + ion_term_temp(D_s, shear_s, epsilon_s, kappa_s, delta_s, k_theta_rho_i_s, f_p) * A_T_ion/omega
    #print("ions + adiab")
    #print(ions + adiabatic)
    #print("elec")
    #print(result_real + 1.j *result_imag)
    return ions + adiabatic + (result)

def dispersion_relation_elec(omega, omega_star, epsilon_s, kappa_s, delta_s, q_s, shear_s, beta_s, R_dlnp_dr_s, eta_s, C_s, nu_0, k_theta_rho_i_s, f_p, D_s, D_W):
    
    """Evaluate only the complex trapped-electron response for the phase diagnostic."""

# Regularisation singularity in K_d when Omega_d changes sign

    epsilon_regul = 1. / N_theta_b 

###filter integral###

    filter_integ_theta_b = np.ones(np.size(theta_b_mesh))

    filter_integ_theta_b[0] = 0.5

    filter_integ_theta_b[N_theta_b  - 1] = 0.5
    
    Int_thetab = d_theta_b * np.sum(filter_integ_theta_b * 
                                         arg_thetab_dispersion_relation(theta_b_mesh, omega, omega_star, epsilon_s, kappa_s, delta_s, q_s, shear_s, beta_s, R_dlnp_dr_s, eta_s, C_s, D_W, nu_0))
    result = - np.sqrt(2.0 / np.pi) * (-Int_thetab)
    

    #print("ions + adiab")
    #print(ions + adiabatic)
    #print("elec")
    #print(result_real + 1.j *result_imag)
    return (result)


def derivative_dispersion_relation(omega, omega_star, epsilon_s, kappa_s, delta_s, q_s, shear_s, beta_s, R_dlnp_dr_s, eta_s, C_s, nu_0, k_theta_rho_i_s, f_p, D_s, D_W):
    
    """Compute the omega derivative of the dispersion residual for Newton root finding."""


    lambda_minus = g.lambda_func(epsilon_s, kappa_s, delta_s, np.pi)
    
# Regularisation singularity in K_d when Omega_d changes sign

    epsilon_regul = 1. / N_theta_b 
#
###filter integral###

    filter_integ_theta_b = np.ones(np.size(theta_b_mesh))

    filter_integ_theta_b[0] = 0.5

    filter_integ_theta_b[N_theta_b  - 1] = 0.5
    
    Int_thetab = d_theta_b * np.sum(filter_integ_theta_b * 
                                         derivative_arg_thetab_dispersion_relation(theta_b_mesh, omega, omega_star, epsilon_s, kappa_s, delta_s, q_s, shear_s, beta_s, R_dlnp_dr_s, eta_s, C_s, D_W, nu_0))

    result = - np.sqrt(2.0 / np.pi) * (-Int_thetab)
    
    return  (A_N * ion_term(D_s, shear_s, epsilon_s, kappa_s, delta_s, k_theta_rho_i_s, f_p)/ (omega**2 + (1.e-9 + 1j*1.e-9)**2)) +(result) + A_T_ion * ion_term_temp(D_s, shear_s, epsilon_s, kappa_s, delta_s, k_theta_rho_i_s, f_p)/(omega**2 + (1.e-9 + 1j*1.e-9)**2)



def GandGderom( omega , epsilon ): #see appendix B.1
    
    """Compute the auxiliary complex plasma-dispersion expression used by the reduced starting model."""
    u =  epsilon * omega**0.5
    # Z_aux is the plasma dispersion function of u
    Z_aux = 1j * np.pi**0.5 * special.wofz(u)

    Gom = 2. + 2. * u * Z_aux

    return Gom 




    #return integrate.quad_vec( f_t_func_arg, 0.+ 1./100, np.pi-1./100, args=(epsilon_s, kappa_s, delta_s))[0]
# Reduced dispersion relation used to build the Newton initial guess
 
def arg_theta_b_dispersion_relation_start(theta_b, Omega, omega_star, K_d_mean_s, f_t_s, epsilon_s, kappa_s, delta_s):

    epsilon_d = np.sign(K_d_vec)
    k_d = K_d_vec/K_d_mean_s

    Aux_Gom = GandGderom(np.outer(Omega, k_d), epsilon_d)

    Aux_Gom_1 = Aux_Gom * k_d
    Aux_Gom_2 = Aux_Gom * k_d**2

    derR = np.abs(derR_func(epsilon_s, kappa_s, delta_s, theta_b))
    R_max = R_func(epsilon_s, kappa_s, delta_s, 0)

    result_a = Aux_Gom_1*K_b_vec/np.sqrt(2)*derR/R_max
    result_b = Aux_Gom_2*K_b_vec/np.sqrt(2)*derR/R_max

    return result_a, result_b

def balooning_potential(theta, D_pot, epsilon_s, kappa_s, delta_s):

    """Gaussian poloidal eigenfunction envelope phi(theta)=exp(-D*theta**2)."""
    return  (np.exp(-D_pot * theta**2)) 

def balooning_potential_square(theta, D_pot, epsilon_s, kappa_s, delta_s):
    """Return the squared Gaussian envelope weighted by the Miller poloidal Jacobian."""
    jac = jacobian_miller(epsilon_s, kappa_s, delta_s, theta)
    return  jac *np.abs(np.exp(-D_pot * theta**2))**2

def k_perp_arg(theta, D_pot, shear_s, epsilon_s, kappa_s, delta_s, k_theta_rho_i_s):
    """Evaluate the currently selected simplified k_perp*rho_i model with magnetic shear."""
    dR = derR_func(epsilon_s,  kappa_s, delta_s, theta)
    dZ =derZ_func(epsilon_s, kappa_s, delta_s, theta)
    a_s = (dR**2 + dZ**2)**0.5

    return k_theta_rho_i_s * np.sqrt(1.+shear_s**2*theta**2)
     
    #return k_theta_rho_i_s * np.sqrt(r_loc**2/a_s**2 +  a_s**2 * shear_s**2 * theta**2/r_loc**2 )


def ion_term_arg(theta, D_pot, shear_s, epsilon_s, kappa_s, delta_s, k_theta_rho_i_s, f_p):
    
    """Ion-response kernel: model weight times gyroaverage Gamma0 times squared ballooning envelope."""
    kperp = k_perp_arg(theta, D_pot, shear_s, epsilon_s, kappa_s, delta_s, k_theta_rho_i_s)
    
    jac = integration_weigth(epsilon_s, kappa_s, delta_s, theta)
    
    return jac*np.exp(-kperp**2)*special.i0(kperp**2)*np.abs(balooning_potential(theta, D_pot, epsilon_s, kappa_s, delta_s))**2





def ion_term(D_pot, shear_s, epsilon_s, kappa_s, delta_s, k_theta_rho_i_s, f_p):

    """Integrate the ion gyroaveraged response over the poloidal angle."""
    return integrate.quad_vec(ion_term_arg, -np.pi, np.pi, args= (D_pot, shear_s, epsilon_s, kappa_s, delta_s, k_theta_rho_i_s, f_p))[0]/(2*np.pi)
 

def ion_term_temp_arg(theta, D_pot, shear_s, epsilon_s, kappa_s, delta_s, k_theta_rho_i_s, f_p):
    
    """Temperature-gradient correction kernel for the ion response."""
    kperp = k_perp_arg(theta, D_pot, shear_s, epsilon_s, kappa_s, delta_s, k_theta_rho_i_s)
    
    jac = integration_weigth(epsilon_s, kappa_s, delta_s, theta)

    return jac * kperp**2 * np.exp(-kperp**2)*(special.i0(kperp**2) - special.i1(kperp**2) )*np.abs(balooning_potential(theta, D_pot, epsilon_s, kappa_s, delta_s))**2#

def ion_term_temp(D_pot, shear_s, epsilon_s, kappa_s, delta_s, k_theta_rho_i_s, f_p):
    
    """Integrate the ion temperature-gradient correction."""
    return integrate.quad_vec(ion_term_temp_arg, -np.pi, np.pi, args= (D_pot, shear_s, epsilon_s, kappa_s, delta_s, k_theta_rho_i_s, f_p))[0]/(2*np.pi)


def dispersion_relation_start(Omega, omega_star, K_d_mean_s, f_t_s, epsilon_s, kappa_s, delta_s, q_s, shear_s, beta_s, R_dlnp_dr_s, C_s, eta_s, k_theta_rho_i_s, f_p, D_pot):


    """Reduced dispersion residual on a complex Omega grid, used only to choose an initial Newton guess."""
    lambda_minus = lambda_func(epsilon_s, kappa_s, delta_s, np.pi)

# Regularisation singularity in K_d when Omega_d changes sign

    epsilon_regul = 1. / N_theta_b 
#
###filter integral###

    filter_integ_theta_b = np.ones(np.size(theta_b_mesh))

    filter_integ_theta_b[0] = 0.5

    filter_integ_theta_b[N_theta_b  - 1] = 0.5
    
    # Avoid inverse temperature gradient: valid also at omega_star = 0.
    result_a, result_b = arg_theta_b_dispersion_relation_start(
    theta_b_mesh, Omega, omega_star, K_d_mean_s, f_t_s,
    epsilon_s, kappa_s, delta_s)

    Int_thetab_start_a = d_theta_b * np.sum(filter_integ_theta_b * result_a, axis=1)

    Int_thetab_start_b = d_theta_b * np.sum(filter_integ_theta_b * result_b, axis=1)
    if np.size(Omega)>1:
         Int_thetab_start_a = np.reshape(Int_thetab_start_a, (N_omega_I, N_omega_R))

        
         Int_thetab_start_b = np.reshape(Int_thetab_start_b, (N_omega_I, N_omega_R))
    
    # Algebraically expand the original residual before dividing by eps_T.
    # omega_star is R/LTe; A_N is R/Ln.
    electron_start = (
        (Omega / K_d_mean_s + 1.5 * omega_star - A_N)
        * Int_thetab_start_a
        - omega_star * Omega * Int_thetab_start_b
    ) * K_d_mean_s

    adiabatic = adiabatic_term(Te_over_Ti, D_pot, epsilon_s, kappa_s, delta_s)

    ions = - Te_over_Ti*ion_term(D_pot, shear_s, epsilon_s, kappa_s, delta_s, k_theta_rho_i_s, f_p) - ion_term(D_pot, shear_s, epsilon_s, kappa_s, delta_s, k_theta_rho_i_s, f_p) * A_N/(Omega/K_d_mean_s) + ion_term_temp(D_pot, shear_s, epsilon_s, kappa_s, delta_s, k_theta_rho_i_s, f_p) * A_T_ion/(Omega/K_d_mean_s)
    #print("adiab+ions")
    #print(( ions + adiabatic))
    return ions + adiabatic - omega_star * f_t_s * K_d_mean_s + electron_start 
   
def integral_Omegad_arg(theta_b, epsilon_s, kappa_s, delta_s, q_s, shear_s, beta_s, R_dlnp_dr_s, D_s):
    """Drift-frequency diagnostic kernel including finite-mode-width suppression."""

    derR = derR_func(epsilon_s,  kappa_s, delta_s, theta_b)
    
    R_max = R_func(epsilon_s,  kappa_s, delta_s, 0)
    
    A_s = D_s * theta_b**2

    return np.abs(np.exp(-0.5 * A_s)*W_function(1., 0., A_s))**2*Omega_dbar_vec*derR/R_max

def integral_Omegad_func(filter, d_theta_b, theta_b, epsilon_s, kappa_s, delta_s, q_s, shear_s, beta_s, R_dlnp_dr_s, D_s):
    """Integrate the drift-frequency diagnostic over bounce angle."""
    return np.abs(d_theta_b * np.sum( filter * 
                                         integral_Omegad_arg(theta_b, epsilon_s, kappa_s, delta_s, q_s, shear_s, beta_s, R_dlnp_dr_s, D_s)))
# function to find the guess for the Newton method

def Find_Omega_guess(omega_star, omega_R, omega_I, K_d_mean_s, f_t_s, epsilon_s, kappa_s, delta_s, q_s, shear_s, beta_s, R_dlnp_dr_s, C_s, eta_s, k_theta_rho_i_s, f_p, D_pot):
   
    """Evaluate reduced residual on a complex frequency grid and choose the grid point maximizing a regularized inverse residual magnitude."""
    omega = np.add.outer( complex(0,1) * omega_I, omega_R)
            #-------------------------------------------------------
            # If initial_guess = None then construct a 2D map of epsilon/(|epsilon^2 + D^2|)
            #-------------------------------------------------------
    
    Dom = dispersion_relation_start(omega, omega_star, K_d_mean_s, f_t_s, epsilon_s, kappa_s, delta_s, q_s, shear_s, beta_s, R_dlnp_dr_s, C_s, eta_s, k_theta_rho_i_s, f_p, D_pot)
    
    D_omega_mod = abs( Dom )
        
    un_sur_D_omega_mod = epsilon_Dom / (D_omega_mod**2 + epsilon_Dom**2 )
    # Avoid blocking an unattended batch run with plt.show().
            #-------------------------------------------------------
            # Finding zero of dispersion relation
            # We start the search from the maximum of the 
            # 2D array un_sur_D_omega_mod
            #------------------------------------------------------- 
    
    index_max_un_sur_D = np.unravel_index(un_sur_D_omega_mod.argmax(), un_sur_D_omega_mod.shape)
   
    omega_guess = omega_R[index_max_un_sur_D[1]] + 1j*omega_I[index_max_un_sur_D[0]]

    return omega_guess


# Newton solver for the full dispersion relation

def Find_root_general(omega_star, omega_guess, epsilon_s, kappa_s, delta_s, q_s, shear_s, beta_s, R_dlnp_dr_s, C_s, eta_s, nu_0, k_theta_rho_i_s, f_p, D_pot, D_W):
    
    """Refine a complex frequency guess with Newton iteration on the full dispersion residual and its omega derivative."""
    t0 = time.perf_counter()
    if LOG_NEWTON:
        run_log("NEWTON", f"start k={k_theta_rho_i_s:.3f}, A_T={omega_star:.3f}, D={D_pot:.4f}, guess={omega_guess}")
    Omega_root = optimize.newton( dispersion_relation, omega_guess, 
                                            fprime=derivative_dispersion_relation,
                                                args = (omega_star, epsilon_s, kappa_s, delta_s, q_s, shear_s, beta_s, R_dlnp_dr_s, eta_s, C_s, nu_0, k_theta_rho_i_s, f_p,  D_pot, D_W) ,  tol=tolerance )
    if LOG_NEWTON:
        run_log("NEWTON", f"done in {time.perf_counter()-t0:.1f}s, omega={Omega_root}")
    return Omega_root


# --- Trapped-electron energy exchange (legacy normalization) ---
# Select scan indices, or use "all" for every computed unstable point.
PD_POINTS = "all"
PD_N_ENERGY = 100
# Bounce-angle grid follows theta_b_mesh of the dispersion solver.
PD_N_VELOCITY = 500
PD_COLOR_LIMIT = None  # e.g. 0.25 for a common NT/PT color scale
PD_SHOW_RESONANCE = False
PD_OUTPUT = 'Pd_diagnostics'


def compute_pd(omega, A_T, k, D, eta, nu_0, output):
    """Legacy Pd, with the current Miller geometry and elementwise W."""
    from pathlib import Path
    from scipy.interpolate import griddata
    from matplotlib.colors import TwoSlopeNorm
    if nu_0 != 0:
        raise ValueError('Legacy Pd diagnostic is collisionless only')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    theta = theta_b_mesh.copy()
    energy = np.linspace(0.1, 10., PD_N_ENERGY)
    geom = (epsilon_loc, kappa_loc, delta_loc)
    pressure = R_dlnp_dr_func(A_N, A_T_elec_vec[0], epsilon_loc)
    lam = lambda_func(*geom, theta)
    dl = derR_func(*geom, theta)/R_func(*geom, 0.)
    C = C_func(k, shear_loc, kappa_loc, delta_loc, epsilon_loc, q_loc)
    K, A = C*theta**2, D*theta**2
    weight = dl/Omega_bbar_vec*np.exp(-A)

    def response(E):
        # Same diamagnetic drive as the solver, including A_T = 0.
        drive = A_N + A_T*(E-1.5)
        drift = E*Omega_dbar_vec
        return weight*np.sqrt(E)*np.exp(-E)*((drift-drive)/(drift-omega))*np.abs(W_function(E,K,A))**2

    S = response(energy[:,None])
    pd_real = 2*omega.imag*S.real
    pd_imag = 2*omega.real*S.imag
    pd = pd_real + pd_imag
    S_int, error = integrate.quad_vec(response, 0., np.inf)
    profile_real = 2*omega.imag*S_int.real
    profile_imag = 2*omega.real*S_int.imag
    profile = profile_real + profile_imag
    total = d_theta_b * np.sum(filter_integ_theta_b * profile)
    vp = np.sqrt(2*energy[:,None]*(1-lam))
    vt = np.sqrt(2*energy[:,None]*lam)
    x = np.linspace(0., vp.max(), PD_N_VELOCITY)
    y = np.linspace(0., vt.max(), PD_N_VELOCITY)
    X,Y = np.meshgrid(x,y)
    # Absolute inverse coordinate Jacobian for the positive-v_parallel branch.
    # Preserve the legacy sign of Pd; only change the differential measure.
    jac_transform = 2*np.sqrt(lam*(1-lam))/np.abs(dl)
    pd_velocity_native = pd * jac_transform[None, :]
    mapped = griddata(np.column_stack((vp.ravel(),vt.ravel())),
                      pd_velocity_native.ravel(), (X,Y), method='linear')
    limit = PD_COLOR_LIMIT if PD_COLOR_LIMIT is not None else max(np.max(np.abs(pd)),1e-15)
    norm = TwoSlopeNorm(vmin=-limit,vcenter=0.,vmax=limit)
    velocity_limit = PD_COLOR_LIMIT if PD_COLOR_LIMIT is not None else max(np.max(np.abs(pd_velocity_native)),1e-15)
    velocity_norm = TwoSlopeNorm(vmin=-velocity_limit,vcenter=0.,vmax=velocity_limit)
    resonance = np.divide(omega.real, Omega_dbar_vec, out=np.full_like(Omega_dbar_vec,np.nan), where=Omega_dbar_vec!=0)
    np.savez_compressed(output/'Pd.npz', energy=energy, theta_b=theta, Pd=pd, Pd_real=pd_real, Pd_imag=pd_imag, vpar=x, vperp=y, Pd_velocity=mapped, Pd_velocity_native=pd_velocity_native, vpar_native=vp, vperp_native=vt, velocity_jacobian=jac_transform, Pd_theta=profile, Pd_theta_real=profile_real, Pd_theta_imag=profile_imag, Pd_total=total, omega=omega, k=k, A_T=A_T, eta=eta, C=C, D=D, delta=delta_loc, Omega_dbar=Omega_dbar_vec, Omega_bbar=Omega_bbar_vec, resonance=resonance, quadrature_error=error)
    title = f"{'NT' if delta_loc<0 else 'PT'} | k={k:.3g}, R/LTe={A_T:.3g}, D={D:.3g}"
    fig,ax = plt.subplots(figsize=(7,6))
    im=ax.pcolormesh(x,y,mapped,cmap='coolwarm',norm=velocity_norm,shading='auto')
    ax.set(xlabel=r'$v_{\parallel0}$',ylabel=r'$v_{\perp0}$',title=title,aspect='equal')
    fig.colorbar(im,ax=ax,label=r'$P_d=-\mathbf{J}_d\cdot\mathbf{E}$ (normalized)')
    fig.tight_layout(); fig.savefig(output/'Pd_velocity.png',dpi=220); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,5))
    im=ax.pcolormesh(theta,energy,pd,cmap='coolwarm',norm=norm,shading='auto')
    if PD_SHOW_RESONANCE:
        ax.plot(theta,np.where(resonance>0,resonance,np.nan),'k-')
        for sign in (-1,1):
            bound=np.divide(omega.real+sign*omega.imag,Omega_dbar_vec,out=np.full_like(Omega_dbar_vec,np.nan),where=Omega_dbar_vec!=0)
            ax.plot(theta,np.where(bound>0,bound,np.nan),'k--')
    ax.set(xlabel=r'$\theta_b$',ylabel=r'$E/T_e$',title=title,ylim=(energy[0],energy[-1]))
    fig.colorbar(im,ax=ax,label=r'$P_d$ (normalized)')
    fig.tight_layout(); fig.savefig(output/'Pd_energy_theta.png',dpi=220); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,5))
    ax.plot(theta,profile,color='blue' if delta_loc<0 else 'red',label='Total')
    ax.plot(theta,profile_real,'k--',label=r'$2\gamma\,\mathrm{Re}(S_e)$')
    ax.plot(theta,profile_imag,'k:',label=r'$2\omega_r\,\mathrm{Im}(S_e)$')
    ax.axhline(0,color='gray',lw=.8); ax.legend()
    ax.set(xlabel=r'$\theta_b$',ylabel=r'$\int P_d\,dE$',title=title)
    fig.tight_layout(); fig.savefig(output/'Pd_theta.png',dpi=220); plt.close(fig)
    run_log('PD',f'{title} | integrated Pd={total:.6g} | {output}')
    return total


### creating the omega grid ###

# --- Main scan setup: frequency grid and bounce-angle quadrature ---
# Main computation


omega_R_min = 0.

omega_R_max = 5.

omega_I_min = 0.1

omega_I_max = 5.

N_omega_R = 100

N_omega_I = 100

omega_R_loc = np.linspace( omega_R_min , omega_R_max , N_omega_R )

omega_I_loc = np.linspace( omega_I_min , omega_I_max , N_omega_I )




    ### temperature gradients vector ###

nu_0_star = 0.

# Define all the solution vectors:

gamma = np.zeros( (len(k_theta_rho_i_vec ), len(A_T_elec_vec)))
omega_r = np.zeros(( len(k_theta_rho_i_vec ), len(A_T_elec_vec)))
kperp_mean_vec = np.zeros(( len(k_theta_rho_i_vec ), len(A_T_elec_vec)))
nu_eff_vec = np.zeros( (len(k_theta_rho_i_vec ), len(A_T_elec_vec)))
phase_vec = np.zeros(( len(k_theta_rho_i_vec ), len(A_T_elec_vec)))
solution_vec = np.zeros(( len(k_theta_rho_i_vec ), len(A_T_elec_vec)), dtype=complex)
title_gamma  = 'gamma_miller_camenen07_POS_AT_scan_delta03' 
title_omegar = 'omega_miller_camenen07_POS_AT_scan_delta03'
title_phase  = 'phase_miller_camenen07_POS_AT_scan_delta03'

# --- First grid point: establish a root before following the parameter scan ---

run_log("START", f"geometry: eps={epsilon_loc}, kappa={kappa_loc}, delta={delta_loc}, q={q_loc}, shear={shear_loc}")
run_log("START", f"scan: {len(k_theta_rho_i_vec)} k values x {len(A_T_elec_vec)} A_T values; N_theta_b={N_theta_b}")

rho_star = 1./np.sqrt(2 * epsilon_loc) * np.sqrt(me/mi) * k_theta_rho_i_vec[0]/q_loc # normalized electron Larmor radius * n_toroidal

eta_loc = eta_func(A_N, A_T_elec_vec[0] , epsilon_loc)

R_dlnp_dr_loc = R_dlnp_dr_func(A_N, A_T_elec_vec[0], epsilon_loc)

run_log("PREP", "computing drift-frequency kernel K_d...")

C_loc = C_func(k_theta_rho_i_vec[0], shear_loc, kappa_loc, delta_loc, epsilon_loc, q_loc)

nu_0_loc = nu_0_func(rho_star, nu_0_star, q_loc)

nu_eff_vec[0] =  nu_0_loc

f_t = f_t_func(filter_integ_theta_b, d_theta_b, theta_b_mesh, epsilon_loc, kappa_loc, delta_loc)/np.sqrt(2)

f_p = 1. #faction of passing ions. Here = 1 becuase both passing and trapped ions are taken into account using the same ion contribution term
    
K_d_mean = K_d_mean_func(filter_integ_theta_b, d_theta_b, theta_b_mesh, epsilon_loc, kappa_loc, delta_loc, q_loc, shear_loc, beta_loc, R_dlnp_dr_loc)/ ( 2**0.5 * f_t )

run_log("PREP", f"trapped fraction={f_t:.6g}, K_d_mean={K_d_mean:.6g}")

D_values = build_D_vector()
run_log("PREP", f"D mode={D_MODE}; values={np.array2string(D_values, precision=4)}")

D_pot = 0.0

run_log("GUESS", "evaluating reduced dispersion relation on the complex frequency grid...")
omega_first_guess = Find_Omega_guess(A_T_elec_vec[0], omega_R_loc, omega_I_loc, K_d_mean, f_t, epsilon_loc, kappa_loc, delta_loc, q_loc, shear_loc, beta_loc, R_dlnp_dr_loc, C_loc, eta_loc, k_theta_rho_i_vec[0], f_p, D_pot)

omega_guess = omega_first_guess / K_d_mean
run_log("GUESS", f"initial guess omega={omega_guess}")

run_log("NEWTON", "solving first point at D=0...")
solution = Find_root_general(A_T_elec_vec[0], omega_guess, epsilon_loc, kappa_loc, delta_loc, q_loc, shear_loc, beta_loc, R_dlnp_dr_loc, C_loc, eta_loc, nu_0_loc, k_theta_rho_i_vec[0], f_p, 0., 0.)

# Continue from D=0 to the requested D for the first mode.
D_target = float(D_values[0])
# D continuation: move gradually from the D=0 root to the prescribed width.
if D_target > 0:
    continuation_steps = np.linspace(0., D_target, max(2, int(np.ceil(D_target / D_CONTINUATION_STEP)) + 1))[1:]
    run_log("D-CONT", f"continuation to D={D_target:.4f} in {len(continuation_steps)} steps")
    for step_idx, D_step in enumerate(continuation_steps, start=1):
        
        run_log("D-CONT", f"step {step_idx}/{len(continuation_steps)}: D={D_step:.4f}")
        solution = Find_root_general(A_T_elec_vec[0], solution, epsilon_loc, kappa_loc, delta_loc, q_loc, shear_loc, beta_loc, R_dlnp_dr_loc, C_loc, eta_loc, nu_0_loc, k_theta_rho_i_vec[0], f_p, float(D_step), float(D_step))

D_loc = D_target

phase = np.real(1.j*k_theta_rho_i_vec[0]*dispersion_relation_elec(solution, A_T_elec_vec[0], epsilon_loc, kappa_loc, delta_loc, q_loc, shear_loc, beta_loc, R_dlnp_dr_loc, eta_loc, C_loc, nu_0_loc, k_theta_rho_i_vec[0], 1., D_loc, D_loc))
norm = np.abs(1.j*k_theta_rho_i_vec[0]*dispersion_relation_elec(solution, A_T_elec_vec[0], epsilon_loc, kappa_loc, delta_loc, q_loc, shear_loc, beta_loc, R_dlnp_dr_loc, eta_loc, C_loc, nu_0_loc, k_theta_rho_i_vec[0], 1., D_loc, D_loc))
gamma[0, 0] = np.imag(solution)
omega_r[0, 0] = np.real(solution)  
phase_vec[0, 0] = phase/norm
solution_vec[0, 0] = solution
report_root(0, 0, solution, D_loc)

# Sweep k and electron temperature gradient.
for ind_k, k_theta_rho_i in enumerate(k_theta_rho_i_vec):

    run_log("K-SCAN", f"starting k {ind_k+1}/{len(k_theta_rho_i_vec)}: k={k_theta_rho_i:.3f}, D={D_values[ind_k]:.4f}")

    # Parameters depending only on k.
    D_loc = float(D_values[ind_k])

    C_loc = C_func(k_theta_rho_i, shear_loc, kappa_loc, delta_loc, epsilon_loc, q_loc)

    rho_star = 1./np.sqrt(2.*epsilon_loc) * np.sqrt(me/mi) * k_theta_rho_i/q_loc

    nu_0_loc = nu_0_func(rho_star, nu_0_star, q_loc)

    nu_eff_vec[ind_k] = nu_0_loc

    # First root for each new k.
    # The root [0, 0] has already been computed.
    if ind_k > 0:

        eta_loc = eta_func(A_N, A_T_elec_vec[0], epsilon_loc)

        solution = Find_root_general(A_T_elec_vec[0], solution_vec[ind_k-1, 0], epsilon_loc, kappa_loc, delta_loc, q_loc, shear_loc, beta_loc, R_dlnp_dr_loc, C_loc, eta_loc, nu_0_loc, k_theta_rho_i, f_p, D_loc, D_loc)

        solution_vec[ind_k, 0] = solution
        report_root(ind_k, 0, solution, D_loc)

        response_elec = 1.j*k_theta_rho_i*dispersion_relation_elec(solution, A_T_elec_vec[0], epsilon_loc, kappa_loc, delta_loc, q_loc, shear_loc, beta_loc, R_dlnp_dr_loc, eta_loc, C_loc, nu_0_loc, k_theta_rho_i, 1., D_loc, D_loc)

        phase = np.real(response_elec)
        norm = np.abs(response_elec)

        gamma[ind_k, 0] = np.imag(solution)
        omega_r[ind_k, 0] = np.real(solution)
        phase_vec[ind_k, 0] = phase/norm

    # Sweep electron temperature gradient.
    for ind_A_T, A_T_elec in enumerate(A_T_elec_vec[1:], start=1):

        if np.imag(solution_vec[ind_k, ind_A_T-1]) > gamma_min:

            print(f'Finding the solution for k_theta_rho_i = {k_theta_rho_i} and A_T = {A_T_elec}')

            eta_loc = eta_func(A_N, A_T_elec, epsilon_loc)

            solution = Find_root_general(A_T_elec, solution_vec[ind_k, ind_A_T-1], epsilon_loc, kappa_loc, delta_loc, q_loc, shear_loc, beta_loc, R_dlnp_dr_loc, C_loc, eta_loc, nu_0_loc, k_theta_rho_i, f_p, D_loc, D_loc)

            solution_vec[ind_k, ind_A_T] = solution
            report_root(ind_k, ind_A_T, solution, D_loc)

            response_elec = 1.j*k_theta_rho_i*dispersion_relation_elec(solution, A_T_elec, epsilon_loc, kappa_loc, delta_loc, q_loc, shear_loc, beta_loc, R_dlnp_dr_loc, eta_loc, C_loc, nu_0_loc, k_theta_rho_i, 1., D_loc, D_loc)

            phase = np.real(response_elec)
            norm = np.abs(response_elec)

            gamma[ind_k, ind_A_T] = np.imag(solution)
            omega_r[ind_k, ind_A_T] = np.real(solution)
            phase_vec[ind_k, ind_A_T] = phase/norm

        else:
            run_log("SKIP", f"k={k_theta_rho_i:.3f}, A_T index {ind_A_T}: previous gamma <= {gamma_min}; remaining points may be skipped")

    # Save results for the current k.
    run_log("SAVE", f"finished k={k_theta_rho_i:.3f}; saving row results")

    np.save(f"gamma_POS_03_camenen07_k_{k_theta_rho_i}.npy", gamma[ind_k, :])
    np.save(f"omegar_POS_03_camenen07_k_{k_theta_rho_i}.npy", omega_r[ind_k, :])
    np.save(f"phase_POS_03_camenen07_k_{k_theta_rho_i}.npy", phase_vec[ind_k, :])
# Save complete 2D arrays: axis 0 is k_theta*rho_i; axis 1 is A_T_elec.
np.save(title_gamma, gamma)
np.save(title_omegar, omega_r)
np.save(title_phase, phase_vec)



run_log("DONE", f"finished scan; total elapsed {(time.perf_counter()-RUN_START)/60:.2f} min")

# Postprocess selected roots using the same parameters as the solver.
from pathlib import Path
points = list(np.ndindex(solution_vec.shape)) if PD_POINTS == "all" else PD_POINTS
for i,j in points:
    if not (0 <= i < len(k_theta_rho_i_vec) and 0 <= j < len(A_T_elec_vec)):
        raise IndexError(f"Invalid PD scan index {(i,j)}")
    root = solution_vec[i,j]
    if not np.isfinite(root) or root.imag <= 0:
        run_log("PD",f"skip {(i,j)}: no unstable root")
        continue
    k = k_theta_rho_i_vec[i]
    rho_star_pd = np.sqrt(me/mi)*k/(q_loc*np.sqrt(2*epsilon_loc))
    compute_pd(root, A_T_elec_vec[j], k, D_values[i], eta_func(A_N, A_T_elec_vec[j], epsilon_loc),
               nu_0_func(rho_star_pd, nu_0_star, q_loc),
               Path(PD_OUTPUT)/f"delta_{delta_loc:+.3f}_k{i:02d}_AT{j:02d}")