# -*- coding: utf-8 -*-
"""
Created on Tue Dec  8 10:22:10 2026

@author: TD275415
"""
import numpy as np
import parameters as p
import geometry as g
import scipy.integrate as integrate

############################################################## integration tools ##############################################


##### TRAPPED FRACTION #####
def f_t_func_arg(args, K_b ,theta_b):

    """Kernel for the trapped-particle fraction estimate."""

    derR = g.derR_func(args, theta_b)

    R_max = g.R_func(args, 0.)

    return derR / R_max

def f_t_func(integration_weight, args, d_theta_b, theta_b):
    
    """Integrate the trapped-particle fraction kernel."""
    return np.abs(d_theta_b * np.sum( integration_weight * 
                                         f_t_func_arg(args, theta_b)))


#################USED FOR INITIAL SOLUTION ##########
def K_d_mean_arg(args,theta_b, K_d, K_b, R_dlnp_dr_s):

    der = g.derR_func(args, theta_b)

    R_max = g.R_func(args, 0.)

    return K_d * K_b * der / R_max


def K_d_mean_func(args, integration_weight, d_theta_b, K_d, K_b, theta_b, R_dlnp_dr_s):
    
    """Integrate the drift-frequency scale over bounce angle."""
    integral = np.abs(d_theta_b * np.sum( integration_weight * 
                                         K_d_mean_arg(args, theta_b, K_d, K_b, R_dlnp_dr_s) ))

    return integral
 



############## GEOMETRY AND ELECTRONS ORBITS ##################

def integration_weight(args, theta):

    R = g.R_func(args, theta)
    R_max = g.R_func(args, 0.)

    return (R / R_max)**2


def lambda_func(args, theta_b):

    """Return the pitch-angle variable R(theta_b)/R(0)."""

    return g.R_func(args, theta_b) / g.R_func(args, 0.)


def b_func(args, theta):

    """Return B(theta)/B(0), assuming B proportional to 1/R."""

    return g.R_func(args, 0.) / g.R_func(args, theta)


def C_func(args, k_theta_rho_i):

    """Compute the finite-orbit-width coefficient C."""

    return (
        0.5 * k_theta_rho_i
        * p.shear_s * p.q_s
        * np.sqrt(p.me / p.mi)
        * np.sqrt(
            1. / p.epsilon_s
            * (
                1.
                - (p.kappa_s - 1.) / (p.kappa_s + 1.)
                + p.delta_s
            )
        )
    )


################## BALLOONING MODE ##########
def balooning_potential(theta, D_pot):

    """Return the Gaussian ballooning potential."""

    return np.exp(-D_pot * theta**2)


def k_perp_arg(theta, k_theta_rho_i):

    """Return the simplified normalized perpendicular wave number."""

    return k_theta_rho_i * np.sqrt(
        1. + p.shear_s**2 * theta**2
    )


def balooning_potential_square(args, theta, D_pot):

    """Return the weighted squared ballooning potential."""

    return (
        integration_weight(args, theta)
        * np.abs(balooning_potential(theta, D_pot))**2
    )


#################### FOR DIAGNOSTICS, NOT USED ####################

def integral_kperp_arg(theta, args, D_pot, k_theta_rho_i):

    """Integrand for the weighted squared perpendicular wave number."""

    kperp = k_perp_arg(theta, k_theta_rho_i)

    return (
        kperp**2
        * balooning_potential_square(args, theta, D_pot)
    )


def integral_kperp_func(args, D_pot, k_theta_rho_i):

    """Integrate the weighted squared perpendicular wave number."""

    return integrate.quad(
        integral_kperp_arg,
        -np.pi, np.pi,
        args=(args, D_pot, k_theta_rho_i)
    )


def kperp_mean_func(args, D_pot, k_theta_rho_i):

    """Return the weighted mean of k_perp squared."""

    integral = integral_kperp_func(
        args, D_pot, k_theta_rho_i
    )[0]

    bal_integral = integrate.quad(
        lambda theta: balooning_potential_square(
            args, theta, D_pot
        ),
        -np.pi, np.pi
    )[0]

    return integral / bal_integral


###################################################### INUTILE POUR BETA = 0 #######################################
def k_func(args, theta):

    """Compute the geometry-dependent curvature-like integrand used to form its poloidal average and Dtilde: NB this is only used for beta diff 0 cases.
    As it is written here it is not coherent with Miller parametrization, but zith Culham's one. Please modify accordingly."""
    k_s = (args.r - args.r*(p.kappa_s - 1.)/(p.kappa_s + 1.)) * np.cos(theta) + \
              (args.r*p.delta_s/4.) * np.cos(2. * theta)

    k_s = args.r**2*k_s / g.ar_func(p.epsilon_s, p.kappa_s, p.delta_s, theta)**2

    return k_s

def kav_func(args):

    """Numerically average k_func over one poloidal turn using trapezoidal endpoint weights."""
    theta_mesh, d_theta = np.linspace(-np.pi * (1. + 1./p.N_theta), np.pi * (1. - 1./p.N_theta), p.N_theta, retstep=True)

    
    return integrate.trapezoid(
        k_func(args,theta_mesh),
        x=theta_mesh
        ) / (2.0 * np.pi)



def Dtilde_func(args, theta_loc):

    kav = kav_func(args)

    return integrate.quad(
        lambda theta: k_func(args, theta),
        0., theta_loc
    )[0] - kav * theta_loc
