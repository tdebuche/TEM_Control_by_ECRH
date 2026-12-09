# -*- coding: utf-8 -*-
"""
Created on Tue Dec  8 08:50:01 2026

@author: TD275415
"""

import numpy as np
import parameters as p


def init_geometry(args):

    global kappa_s, delta_s
    global epsilon_s, q_s, shear_s
    global der_delta_loc, der_kappa_loc

    if args.eq == "circular":
        kappa_s = 1.
        delta_s = 0.
        q_s = q_func(args,args.r)
        shear_s = shear_func(args,args.r)

    elif args.eq == "Miller":
        kappa_s = 1.2
        delta_s = 0.4 #0.4#0.15    # Triangularity
        q_s = 1.4  #1.4#1.81             # Safety factor
        shear_s = 0.8 #1.2#1.73 # Mean magnetic shear

    else:
        raise ValueError(f"Unknown equilibrium: {args.eq}")

    epsilon_s = args.r / p.R0
    der_delta_loc = 0.
    der_kappa_loc = 0.

###################################################################################################################################
################################################## EQUILIBRIUM ##############################################################
###################################################################################################################################



def R_func(args, theta):
    if args.eq == 'Miller':
        R = p.R0  + args.r* np.cos(theta+np.arcsin(delta_s)*np.sin(theta))    
    if args.eq == 'circular':
        R = p.R0  + args.r* np.cos(theta)
    return R

def Z_func(args, theta):
    if args.eq == 'Miller':
        Z = kappa_s*args.r*np.sin(theta)   
    if args.eq == 'circular':
        Z = args.r* np.sin(theta)
    return Z

def derR_func(args, theta):
    if args.eq == 'Miller':
        derR = - args.r * np.sin(theta+np.arcsin(delta_s)*np.sin(theta))*(1+np.arcsin(delta_s)*np.cos(theta))   
    if args.eq == 'circular':
        derR = - args.r* np.sin(theta)
    return derR

def derZ_func(args, theta):
    if args.eq == 'Miller':
        derZ = kappa_s*args.r*np.cos(theta)   
    if args.eq == 'circular':
        derZ = args.r* np.cos(theta)
    return derZ


def derR_func_r(args, theta):
    if args.eq == 'Miller':
        derR = (
        np.cos(theta + np.arcsin(delta_s) * np.sin(theta))
        - args.r
        * np.sin(theta + np.arcsin(delta_s) * np.sin(theta))
        * der_delta_loc * np.sin(theta)
        / np.sqrt(1.0 - delta_s**2)
        )      
    if args.eq == 'circular':
        derR = np.cos(theta)
    return derR

def derZ_func_r(args, theta):
    if args.eq == 'Miller':
        derZ = der_kappa_loc*args.r*np.sin(theta)+ kappa_s*np.sin(theta)   
    if args.eq == 'circular':
        derZ = np.sin(theta)
    return derZ

def jacobian(args, theta):
    """Absolute determinant of the 2D coordinate map (r,theta)->(R,Z). It measures poloidal area; the 3D volume element additionally contains R."""
    J = np.abs(derR_func(epsilon_s, kappa_s, delta_s, theta) * 
               derZ_func_r(epsilon_s, kappa_s, delta_s, theta) - 
               derR_func_r(epsilon_s, kappa_s, delta_s, theta) * 
               derZ_func(epsilon_s, kappa_s, delta_s, theta))
    return J

def ar_func(args, theta):
    """Return the norm of the poloidal tangent (dR/dtheta,dZ/dtheta); this is a line-element factor, not the coordinate Jacobian."""
    derR_s_theta =  derR_func(args,theta)
    derZ_s_theta =  derZ_func(args, theta)
    ar_s = ( derR_s_theta**2 + derZ_s_theta**2 )**0.5
    return ar_s


############################################################# PROFILES ###############################

def Ne_func(args, r):
    return p.Ne0 * (1. - 0.9 * (r / p.a0)**2)**p.alpha_N


def Te_func(args, r, alpha_T):
    return p.Te0 * (1. - 0.9 * (r / p.a0)**2)**alpha_T


def A_N_func(args, r):
    return (
        1.8 * p.alpha_N * p.R0 * r
        / (p.a0**2 - 0.9 * r**2)
    )


def A_T_elec_func(args, r, alpha_T):
    return (
        1.8 * alpha_T * p.R0 * r
        / (p.a0**2 - 0.9 * r**2)
    )


# Safety factor and magnetic shear

def q_func(args, r):
    return p.q0 + (p.qa - p.q0) * (r / p.a0)**2


def der_q_func(args, r):
    return 2. * (p.qa - p.q0) * r / p.a0**2


def shear_func(args, r):
    return r * der_q_func(args, r) / q_func(args, r)

############################################################## Plasma quantities##############################################

def R_dlnp_dr_func(A_N, A_T, epsilon_s):
    
    return - A_N - A_T


def alpham_func( beta, q_s, R_dlnp_dr ):
    
    return - 2 * beta * q_s**2 * R_dlnp_dr

def eta_func(A_N, A_T, epsilon_s):
    
    return A_T/A_N

def nu_0_func(rho_star, nu_0_star, q_s):
    
    return nu_0_star/(rho_star * q_s**2)

