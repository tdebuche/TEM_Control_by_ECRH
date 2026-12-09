import numpy as np

# Physical constants
charge = 1.602e-19       # elementary charge [C]
me = 9.109e-31         # electron mass [kg]
mi = 3.3435838e-27  # Deuterium ion mass [kg]
light_speed = 299792458  # speed of light [m/s]
epsilon0 = 8.854e-12     # vaccum permittivity [F/m]



# WEST-like equilibrium
R0 = 2.5
a0 = 0.5
B0 = 3.7

# Density and temperature
Ne0 = 4.e19
Te0 = 2.e3 * 1.602176634e-19  # J

#alpha_N = 0.5
#alpha_T_vec = np.linspace(0.5, 2., 30)
alpha_T_vec = np.array([1.8777777778])
alpha_N = 0.5007407407

# Safety factor
q0 = 1.1
qa = 4.5

# Plasma parameters
Te_over_Ti = 3.
A_T_ion = 0.

#Plasma behaviour
beta_s = 0.
nu_0_star = 0.






k_theta_rho_i_vec =  np.array([1.]) #np.linspace(0.1, 1., 10) #vector for scan over kyrho_i

def init_parameters(args):
    import geometry as g
    global Ne_s, Te_s
    global A_N, A_T_elec_vec
    
    if args.eq == "circular":
        A_N = g.A_N_func(args, args.r)
        A_T_elec_vec = g.A_T_elec_func(args, args.r, alpha_T_vec)
        
    elif args.eq == "Miller":
        A_T_elec_vec = np.array([15.]) #np.linspace(15., 14., 2) 
        A_N = 4. #3.71                        # -R * d ln N/d r computed as 4*epsilon_loc
        
    else:
        raise ValueError(f"Unknown equilibrium: {args.eq}")



# Numerical tolerances and local radius
# --- Numerical settings and local flux-surface radius ---
tolerance = 0.001
epsilon_Dom = 0.00001
r_loc = 0.89*0.16
# Miller geometry parameters
epsilon_regul = 1. / 1000


# Choose: "external", "fluid", or "constant".
D_MODE = "constant"
D_CONSTANT = 1.0
D_EXTERNAL_FILE = "D_values.npy"  # 1D vector aligned with k_theta_rho_i_vec
D_CONTINUATION_STEP = 0.5
gamma_min = 0.1 #minimum value of gamma accepted for continuation (too small values for gamma can lead to no convergence)


# Beam inputs
harmonic = 2                 # harmonic of the cyclotron frequency
theta_in = np.pi/2 +0.1   # Toroidal angle of injection
omega_b = 7.8e10 *2* np.pi  # beam pulsation [Hz]
W0 = 0.02                 # beam width [m]
Power_in = 1                  # power input of the beam [W]


# Numerical imput data
vmax = 4   # maximal velocity (normalized to the local thermal velocity)
# number of grid points in velocity space (Nv for vperp, 2*Nv for vpar)
Nv = 300
Nr = 400   # number of grid points for the major radius direction


 

# Numerical resolution
N_theta_b = 1000                 # Number of grid points for pitch angle integration
N_bounce = 10000                 # Number of grid points to compute the bounce frequency
N_drift = 5000                    # Number of grid points to compute drift frequency
N_theta = 500                    # Number of grid points for kav
N_A_T = 50                       # Number of temperature gradients
           # Electron temperature gradient
           
           
# Pd diagnostic parameters

PD_POINTS = 'all'
PD_N_ENERGY = 100
PD_N_VELOCITY = 500
PD_COLOR_LIMIT = None
PD_OUTPUT = 'Pd_diagnostics'

from pathlib import Path

CACHE_DIR = Path(__file__).resolve().parent / "cache"

PD_OUTPUT = CACHE_DIR / "Pd_diagnostics"