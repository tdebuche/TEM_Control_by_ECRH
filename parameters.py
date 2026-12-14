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
alpha_T_vec = np.linspace(0.5, 2., 9)
alpha_T_vec = np.array([1.5])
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
# Miller geometry parameters
epsilon_regul = 1. / 1000


# Choose: "external", "fluid", or "constant".
D_MODE = "constant"
D_CONSTANT = 0.0
D_EXTERNAL_FILE = "D_values.npy"  # 1D vector aligned with k_theta_rho_i_vec
D_CONTINUATION_STEP = 0.5
gamma_min = 0.1 #minimum value of gamma accepted for continuation (too small values for gamma can lead to no convergence)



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
           # Electron temperature gradient
           
           
# Pd diagnostic parameters

PD_POINTS = 'all'
PD_N_ENERGY = 100
PD_N_VELOCITY = Nv
PD_COLOR_LIMIT = None
PD_OUTPUT = 'Pd_diagnostics'
PD_K_VEC = np.arange(1, 10)/10.
def pd_k_selected(k):
    return np.any(np.isclose(k, PD_K_VEC, rtol=0., atol=1.e-10))

k_theta_rho_i_vec = np.unique(np.round(np.concatenate((np.linspace(0.1, 1., 50), PD_K_VEC)), 12))



from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent / "Résultats"

def geometry_dir(args):
    names = {"circular": "Géométriecirculaire", "Miller": "GéométrieMiller"}
    return RESULTS_DIR / "TEM" / names.get(args.eq, f"Géométrie{args.eq}")

def tem_cache_dir(args):
    return geometry_dir(args) / "cache" / f"TEM_r={args.r:.12g}"

def tem_plot_dir(args):
    return geometry_dir(args) / f"TEM_r={args.r:.12g}"

def pd_dir(args):
    return tem_cache_dir(args) / "Pd"

def ecrh_name(args):
    return f"theta_in=pi_2{args.theta_in-np.pi/2.:+.6g}_omega_b={args.omega_b:.12g}"

def ecrh_dir(args):
    return RESULTS_DIR / "ECRH" / ecrh_name(args)

def tem_ecrh_dir(args):
    return RESULTS_DIR / "TEMandECRH" / f"rloc={args.r:.12g}_{ecrh_name(args)}"

def distribution_dir(args):
    return ecrh_dir(args) / "Distribution" / f"Pin={args.Power_new:.12g}_Tfinal={args.temps_final:.12g}"
def distribution_name(args):
    return f"F_rloc={args.r:.12g}"