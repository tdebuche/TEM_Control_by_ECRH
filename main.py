import argparse
import numpy as np

import parameters as p
import geometry as g
import TEM
import plots
import ECRH
import distribution

parser = argparse.ArgumentParser()




############# COMPUTATIONS #############
# TEM solver
parser.add_argument("--TEM", default="yes",
                    help="Run the TEM dispersion solver")
# ERCH calculation
parser.add_argument("--ECRH", type=str, default="yes")

#distribution
parser.add_argument("--F", type=str, default="yes")


parser.add_argument("--r", default=0.28, type=float,
                    help="Local minor radius [m]")
###################### Parameters ###############

# TEM wave number scan
PD_K_VEC = np.arange(1, 10)/10.
k_theta_rho_i_vec = np.unique(np.round(np.concatenate((np.linspace(0.1, 1., 10), PD_K_VEC)), 12))
parser.add_argument("--k_theta_rho_i_vec", type=float, nargs="+", default=k_theta_rho_i_vec)

#distribution
parser.add_argument("--temps_final", type=float, default=1000.e-5)
parser.add_argument("--Power_new", type=float, default=100.e3)
parser.add_argument("--Nt_F", type=int, default=100)

# Wave parameters
parser.add_argument("--harmonic", type=int, default=2)
parser.add_argument("--theta_in", type=float, default=np.pi/2. - 0.1)
parser.add_argument("--omega_b", type=float, default=2.*np.pi*18.6e10)
parser.add_argument("--W0", type=float, default=0.02)
parser.add_argument("--Power_in", type=float, default=1.)


################ Plots #####################
# Plots
parser.add_argument("--Plot_frequencies", default="no")
parser.add_argument("--Plot_Pd", default="no")
parser.add_argument("--Plot_ECRH", type=str, default="yes")
parser.add_argument("--Plot_Pd_ECRH", type=str, default="yes")
parser.add_argument("--Plot_F", type=str, choices=["yes", "no"], default="yes")
parser.add_argument("--Plot_profils", type=str, choices=["yes", "no"], default="yes")



#########################################################

# Magnetic equilibrium
parser.add_argument("--eq", default="circular",
                    help="Equilibrium: circular, Miller or Culham")

# Ballooning potential
parser.add_argument("--D_MODE", default="constant",
                    help="D mode: constant, fluid or external")

parser.add_argument("--D_CONSTANT", default=1., type=float,
                    help="Constant D value")

parser.add_argument("--D_EXTERNAL_FILE", default="D_values.npy",
                    help="External D vector")
#ECRH parallelization
parser.add_argument("--parallel", action="store_true", default=False)


# Output
parser.add_argument("--output_prefix", default="TEM",help="Output file prefix")


# Electron temperature profile
parser.add_argument("--alpha_T", type=float, default=1.8777777778)

##########################################
args = parser.parse_args()


# Initialization of the magnetic geometry
g.init_geometry(args)


# Initialization of the local plasma parameters
p.init_parameters(args)


# Electron temperature gradient vector
args.A_T_elec_vec = p.A_T_elec_vec



if args.Plot_frequencies == "yes":
    plots.plot_frequencies(args)

if args.Plot_Pd == "yes":
    plots.plot_all_pd(args)
    
    
if __name__ == "__main__":
    args = parser.parse_args()

    # Initialization
    p.init_parameters(args)
    g.init_geometry(args)
    args.A_T_elec_vec = p.A_T_elec_vec

    # ERCH calculation
    if args.ECRH == "yes":
        print('ECRH CALCULATION')
        ECRH.init_ECRH(args)
        ECRH.run(args)

    # TEM calculation
    if args.TEM == "yes":
        TEM.run(args)
        
    # Distribution calculation
    if args.F == "yes":
        distribution.run(args)

    # Plots
    if args.Plot_frequencies == "yes":
        plots.plot_frequencies(args)

    if args.Plot_Pd == "yes":
        plots.plot_all_pd(args)
        
    if args.Plot_profils == "yes":
        plots.plot_profils(args)

    if args.Plot_ECRH == "yes":
        plots.plot_ECRH(args)
        
    if args.Plot_Pd_ECRH == "yes":
        plots.plot_Pd_ECRH(args, )
        
    if args.Plot_F == "yes":
        plots.plot_F(args)