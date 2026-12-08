# -*- coding: utf-8 -*-
"""
Created on Mon Dec  7 13:08:18 2026

@author: TD275415
"""
import scipy.integrate as integrate
import numpy as np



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

kappa_loc   = 1.2        # Elongation 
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
k_theta_rho_i_vec =  np.array([1.]) #np.linspace(0.1, 1., 10) #vector for scan over kyrho_i


# Choose: "external", "fluid", or "constant".
D_MODE = "constant"
D_CONSTANT = 1.0
D_EXTERNAL_FILE = "D_values.npy"  # 1D vector aligned with k_theta_rho_i_vec
D_CONTINUATION_STEP = 0.5
gamma_min = 0.1 #minimum value of gamma accepted for continuation (too small values for gamma can lead to no convergence)


 

# Numerical resolution
N_theta_b = 1000                 # Number of grid points for pitch angle integration
N_v = 500                        # Number of grid points to compute the bounce & drift frequencies
N_theta = 500                    # Number of grid points for kav
N_A_T = 50                       # Number of temperature gradients
           # Electron temperature gradient






    
def L_func( epsilon_s, kappa_s, delta_s, cos_theta, cos_theta_b):
    
    """Compute the geometric factor L appearing in bounce/drift integrals; its current implementation depends on theta through R."""
    theta = np.arccos(cos_theta)

    R_s = R_func( epsilon_s, kappa_s, delta_s, theta )

    R_max = R_func( epsilon_s, kappa_s, delta_s, 0.0 )

    return  R_s**1.5 / (np.pi * R_max)


def arg_L0_func(theta_s, epsilon_s, kappa_s, delta_s, theta_b):
    
    """Construct the bounce-time kernel, including the square-root turning-point denominator."""
    cos_theta  = np.cos(theta_s)

    cos_theta_b = np.cos(theta_b)
    
    L_loc = L_func( epsilon_s, kappa_s, delta_s, cos_theta, cos_theta_b)
 
    return L_loc/np.sqrt(2*(R_func( epsilon_s, kappa_s, delta_s,theta_s ) - R_func( epsilon_s, kappa_s, delta_s,theta_b )))


def Omega_bbar_func(epsilon_s, kappa_s, delta_s, theta_b):

    """Compute inverse bounce-integral normalization on a dense theta mesh; the upper limit stops short of the bounce point."""
    theta_max = np.abs(theta_b) * ( 1. - 1./float(10000) )

    theta_min = 0.

    theta_mesh = np.linspace(theta_min , theta_max , 10000 )

    d_theta = np.mean(np.diff(theta_mesh))

    filter_integ = np.ones(np.size(theta_mesh))

    filter_integ[0] = 0.5
    
    filter_integ[10000 - 1] = 0.5
    
    result = d_theta * np.sum(filter_integ * arg_L0_func(theta_mesh, epsilon_s, kappa_s, delta_s, theta_b ))
    
    return 1./result  


def arg_L1_func_a(theta_s, epsilon_s, kappa_s, delta_s, shear_s, alpham_s, theta_b):    

    """Build the first drift-frequency numerator kernel, including shear and optional pressure-gradient/alpha contribution."""
    cos_theta  = np.cos(theta_s)
    cos_theta_b = np.cos(theta_b)
    L_loc = L_func( epsilon_s, kappa_s, delta_s, cos_theta, cos_theta_b)

    

    lambda_s = lambda_func(epsilon_s, kappa_s, delta_s, theta_b)

    

    b_s = b_func(epsilon_s, kappa_s, delta_s, theta_s)
    a_s = ar_func(epsilon_s, kappa_s, delta_s, theta_s)
    derR_s = derR_func(epsilon_s,  kappa_s, delta_s, theta_s)
    derZ_s = derZ_func(epsilon_s, kappa_s, delta_s, theta_s)

    if alpham_s == 0.:
        result = L_loc *(2.0 - lambda_s*b_s) * \
                 (derZ_s*r_loc**2/(a_s**2*r_loc) - shear_s*theta_s * (1./r_loc)* derR_s) \
                 / np.sqrt(2*r_loc*(np.cos(theta_s+np.arcsin(delta_s)*np.sin(theta_s)) - np.cos(theta_b+np.arcsin(delta_s)*np.sin(theta_b))))
    else:
        Dtilde_s = np.zeros((N_theta_b, N_v))
        for i, j in range(N_theta_b,N_v):
    
            Dtilde_s[i][j] = Dtilde_func(theta_s[i][j], epsilon_s, kappa_s, delta_s)
    
        result = L_loc * (2.0 - lambda_s*b_s) * \
                 (derZ_s/a_s**2 - (shear_s*theta_s - alpham_s*Dtilde_s) * derR_s) \
                 / np.sqrt(2*r_loc*(np.cos(theta_s+np.arcsin(delta_s)*np.sin(theta_s)) - np.cos(theta_b+np.arcsin(delta_s)*np.sin(theta_b))))
        
    return result


def arg_L1_func_b(theta_s, epsilon_s, kappa_s, delta_s, theta_b):

    """Build the second drift-frequency kernel multiplying the alpha correction."""
    cos_theta  = np.cos(theta_s)
    cos_theta_b = np.cos(theta_b)
    L_loc = L_func( epsilon_s, kappa_s, delta_s, cos_theta, cos_theta_b)

    b_s = b_func(epsilon_s, kappa_s, delta_s, theta_s)
    result = L_loc * b_s / np.sqrt(2*r_loc*(np.cos(theta_s+np.arcsin(delta_s)*np.sin(theta_s)) - np.cos(theta_b+np.arcsin(delta_s)*np.sin(theta_b))))
    
    return result


def L1_func( epsilon_s, kappa_s, delta_s, q_s, shear_s, alpham_s, theta_b):

    """Integrate the two drift kernels and combine them to obtain the L1 numerator."""
    theta_max = np.abs(theta_b) * ( 1. - 1./float(5000) )

    theta_min = 0.

    theta_mesh = np.linspace(theta_min , theta_max , 5000 )

    d_theta = np.mean(np.diff(theta_mesh))

    filter_integ = np.ones(np.size(theta_mesh))

    filter_integ[0] = 0.5

    filter_integ[5000 - 1] = 0.5
    
    Int_a = d_theta * np.sum(filter_integ * arg_L1_func_a(theta_mesh, epsilon_s, kappa_s, delta_s, shear_s, alpham_s, theta_b))
    Int_b = d_theta * np.sum(filter_integ * arg_L1_func_b(theta_mesh, epsilon_s, kappa_s, delta_s, theta_b))
    lambda_s = lambda_func(epsilon_s, kappa_s, delta_s, theta_b)
    
    return (Int_a - alpham_s * lambda_s * Int_b / (2.0 * q_s**2))# *2.0**0.5


def Omega_dbar_func( epsilon_s, kappa_s, delta_s, q_s, shear_s, beta_s, R_dlnp_dr_s, theta_b):


    """Return the bounce-averaged magnetic drift frequency as L1/L0."""
    theta_max = np.abs(theta_b) * ( 1. - 1./float(5000) )

    theta_min = 0.

    theta_mesh = np.linspace(theta_min , theta_max , 5000 )

    d_theta = np.mean(np.diff(theta_mesh))

    filter_integ = np.ones(np.size(theta_mesh))

    filter_integ[0] = 0.5

    filter_integ[5000 - 1] = 0.5
    
    L0_s = d_theta * np.sum(filter_integ * arg_L0_func(theta_mesh, epsilon_s, kappa_s, delta_s, theta_b ))


    alpham_s = alpham_func( beta_s, q_s, R_dlnp_dr_s )
    
    L1_s = L1_func( epsilon_s, kappa_s, delta_s, q_s, shear_s, alpham_s, theta_b)
    
    
    return L1_s/L0_s




def Compute_frequencies(theta_b_mesh, epsilon_s, kappa_s,
                        delta_s, q_s, shear_s, beta_s,
                        R_dlnp_dr_s, epsilon_regul):

    Omega_bbar_vec = np.array([
        Omega_bbar_func(epsilon_s, kappa_s, delta_s, theta_b)
        for theta_b in theta_b_mesh
    ])

    Omega_dbar_vec = np.array([
        Omega_dbar_func(epsilon_s, kappa_s, delta_s,
                        q_s, shear_s, beta_s,
                        R_dlnp_dr_s, theta_b)
        for theta_b in theta_b_mesh
    ])

    K_b_vec = 1. / Omega_bbar_vec

    K_d_vec = Omega_dbar_vec / (
        Omega_dbar_vec**2 + epsilon_regul**2
    )

    return Omega_bbar_vec, Omega_dbar_vec, K_b_vec, K_d_vec


"""# Plot
plt.figure(figsize=(8, 5))
plt.plot(theta_b_mesh, Omega_bbar_vec, label=r'$\overline{\Omega}_b$')
plt.plot(theta_b_mesh, Omega_dbar_vec, label=r'$\overline{\Omega}_d$')
plt.axhline(0, color='black', linestyle='--')
plt.xlabel(r'$\theta_b$ (rad)')
plt.ylabel('Normalized frequencies')
plt.title(rf'$\kappa={kappa_loc},\ \delta={delta_loc}$')
plt.xlim(0, np.pi)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
"""