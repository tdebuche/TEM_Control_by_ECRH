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