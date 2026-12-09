import argparse
import numpy as np

import parameters as p
import geometry as g
import TEM
import plots


parser = argparse.ArgumentParser()


# Magnetic equilibrium
parser.add_argument("--eq", default="Miller",
                    help="Equilibrium: circular, Miller or Culham")

parser.add_argument("--r", default=0.3, type=float,
                    help="Local minor radius [m]")


# TEM solver
parser.add_argument("--TEM", default="yes",
                    help="Run the TEM dispersion solver")


# Wave number scan
parser.add_argument("--k_theta_rho_i_vec",
                    default=np.linspace(0.1, 1., 10),
                    type=float, nargs="+",
                    help="Normalized poloidal wave numbers")


# Ballooning potential
parser.add_argument("--D_MODE", default="constant",
                    help="D mode: constant, fluid or external")

parser.add_argument("--D_CONSTANT", default=1., type=float,
                    help="Constant D value")

parser.add_argument("--D_EXTERNAL_FILE", default="D_values.npy",
                    help="External D vector")


# Output
parser.add_argument("--output_prefix", default="TEM",
                    help="Output file prefix")

# Plots
parser.add_argument("--Plot_frequencies", default="yes")
parser.add_argument("--Plot_Pd", default="yes")

args = parser.parse_args()


# Initialization of the magnetic geometry
g.init_geometry(args)


# Initialization of the local plasma parameters
p.init_parameters(args)


# Electron temperature gradient vector
args.A_T_elec_vec = p.A_T_elec_vec


# Run TEM dispersion solver
if args.TEM == "yes":
    results = TEM.run(args)
    

if args.Plot_frequencies == "yes":
    plots.plot_frequencies(args)

if args.Plot_Pd == "yes":
    plots.plot_all_pd(args)