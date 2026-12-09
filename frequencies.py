# -*- coding: utf-8 -*-
"""
Created on Mon Dec  7 13:08:18 2026

@author: TD275415
"""
import scipy.integrate as integrate
import numpy as np





# -*- coding: utf-8 -*-

import numpy as np
import scipy.integrate as integrate
import parameters as p
import geometry as g
import integration_tools as it


############################################################### Geometric factor##############################################################


def L_func(args, theta):
    """Return the geometric factor L."""
    R_s = g.R_func(args, theta)
    R_max = g.R_func(args, 0.)
    return R_s**1.5 / (np.pi * R_max)


############################################################### Bounce frequency##############################################################


def arg_L0_func(args, theta_s, theta_b):
    """Construct the bounce-time integrand."""
    L_loc = L_func(args, theta_s)
    R_s = g.R_func(args, theta_s)
    R_b = g.R_func(args, theta_b)
    return L_loc / np.sqrt(2. * (R_s - R_b))


def Omega_bbar_func(args, theta_b):
    """Compute the normalized bounce frequency."""
    N = N = p.N_bounce
    theta_mesh = np.linspace(0.,np.abs(theta_b) * (1. - 1./N),N)
    result = integrate.trapezoid(arg_L0_func(args, theta_mesh, theta_b),x=theta_mesh)
    return 1. / result


############################################################### Drift frequency##############################################################


def arg_L1_func_a(args, theta_s, alpham_s, theta_b):
    """Compute the first drift-frequency integrand."""
    L_loc = L_func(args, theta_s)
    lambda_s = it.lambda_func(args, theta_b)
    b_s = it.b_func(args, theta_s)
    a_s = g.ar_func(args, theta_s)
    derR_s = g.derR_func(args, theta_s)
    derZ_s = g.derZ_func(args, theta_s)
    R_s = g.R_func(args, theta_s)
    R_b = g.R_func(args, theta_b)
    denominator = np.sqrt(2. * (R_s - R_b))

    if alpham_s == 0.:
        geometric_term = (args.r * derZ_s / a_s**2- g.shear_s * theta_s * derR_s / args.r)

    else:
        # Legacy finite-beta expression:
        # physical normalization still needs verification.
        theta_array = np.asarray(theta_s)
        Dtilde_s = np.array([it.Dtilde_func(args, theta)for theta in theta_array.flat]).reshape(theta_array.shape)
        geometric_term = (derZ_s / a_s**2- (g.shear_s * theta_s - alpham_s * Dtilde_s)* derR_s)

    return (L_loc* (2. - lambda_s * b_s)* geometric_term/ denominator)


def arg_L1_func_b(args, theta_s, theta_b):
    """Compute the second drift-frequency integrand."""
    L_loc = L_func(args, theta_s)
    b_s = it.b_func(args, theta_s)
    R_s = g.R_func(args, theta_s)
    R_b = g.R_func(args, theta_b)
    return L_loc * b_s / np.sqrt(2. * (R_s - R_b))


def L1_func(args, alpham_s, theta_b):
    """Integrate the drift-frequency numerator."""
    N = N = p.N_drift
    theta_mesh = np.linspace(0.,np.abs(theta_b) * (1. - 1./N),N)
    Int_a = integrate.trapezoid(arg_L1_func_a(args, theta_mesh, alpham_s, theta_b),x=theta_mesh)

    if alpham_s == 0.:
        return Int_a

    Int_b = integrate.trapezoid(arg_L1_func_b(args, theta_mesh, theta_b),x=theta_mesh)
    lambda_s = it.lambda_func(args, theta_b)

    return Int_a - (alpham_s * lambda_s * Int_b/ (2. * g.q_s**2))


def Omega_dbar_func(args, R_dlnp_dr_s, theta_b):

    """Compute the bounce-averaged drift frequency L1/L0."""
    N = N = p.N_drift
    theta_mesh = np.linspace(0.,np.abs(theta_b) * (1. - 1./N),N)
    L0_s = integrate.trapezoid(arg_L0_func(args, theta_mesh, theta_b),x=theta_mesh)
    alpham_s = g.alpham_func(p.beta_s, g.q_s, R_dlnp_dr_s)
    L1_s = L1_func(args, alpham_s, theta_b)
    return L1_s / L0_s


############################################################### Frequency precomputation##############################################################


def Compute_frequencies(args, theta_b_mesh, R_dlnp_dr_s, epsilon_regul):
    """Compute bounce and drift frequencies on the bounce mesh."""
    Omega_bbar_vec = np.array([Omega_bbar_func(args, theta_b)for theta_b in theta_b_mesh])
    Omega_dbar_vec = np.array([Omega_dbar_func(args, R_dlnp_dr_s, theta_b)for theta_b in theta_b_mesh])
    K_b_vec = 1. / Omega_bbar_vec
    K_d_vec = Omega_dbar_vec / (Omega_dbar_vec**2 + epsilon_regul**2)
    return Omega_bbar_vec, Omega_dbar_vec, K_b_vec, K_d_vec


