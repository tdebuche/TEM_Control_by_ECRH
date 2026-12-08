# -*- coding: utf-8 -*-
"""
Created on Tue Dec  8 08:50:01 2026

@author: TD275415
"""

import numpy as np
import parameters as p

###################################################################################################################################
################################################## EQUILIBRIUM ##############################################################
###################################################################################################################################



def R_func(args, theta):
    if args.eq == 'Miller':
        R = p.R0  + args.r* np.cos(theta+np.arcsin(p.delta_s)*np.sin(theta))    
    if args.eq == 'circular':
        R = p.R0  + args.r* np.cos(theta)
    return R

def Z_func(args, theta):
    if args.eq == 'Miller':
        Z = p.kappa_s*args.r*np.sin(theta)   
    if args.eq == 'circular':
        Z = args.r* np.sin(theta)
    return Z

def derR_func(args, theta):
    if args.eq == 'Miller':
        derR = - args.r * np.sin(theta+np.arcsin(p.delta_s)*np.sin(theta))*(1+np.arcsin(p.delta_s)*np.cos(theta))   
    if args.eq == 'circular':
        derR = - args.r* np.sin(theta)
    return derR

def derZ_func(args, theta):
    if args.eq == 'Miller':
        derZ = p.kappa_s*args.r*np.cos(theta)   
    if args.eq == 'circular':
        derZ = args.r* np.cos(theta)
    return derZ


def derR_func_r(args, theta):
    if args.eq == 'Miller':
        derR = (
        np.cos(theta + np.arcsin(p.delta_s) * np.sin(theta))
        - args.r
        * np.sin(theta + np.arcsin(p.delta_s) * np.sin(theta))
        * p.der_delta_loc * np.sin(theta)
        / np.sqrt(1.0 - p.delta_s**2)
        )      
    if args.eq == 'circular':
        derR = np.cos(theta)
    return derR

def derZ_func_r(args, theta):
    if args.eq == 'Miller':
        derZ = p.der_kappa_loc*args.r*np.sin(theta)+p.kappa_s*np.sin(theta)   
    if args.eq == 'circular':
        derZ = np.sin(theta)
    return derZ

def jacobian(epsilon_s, kappa_s, delta_s, theta):

    """Absolute determinant of the 2D coordinate map (r,theta)->(R,Z). It measures poloidal area; the 3D volume element additionally contains R."""
    J = np.abs(derR_func(epsilon_s, kappa_s, delta_s, theta) * derZ_func_r(epsilon_s, kappa_s, delta_s, theta) - derR_func_r(epsilon_s, kappa_s, delta_s, theta) * derZ_func(epsilon_s, kappa_s, delta_s, theta))

    return J

def ar_func(epsilon_s, kappa_s, delta_s, theta):
    
    """Return the norm of the poloidal tangent (dR/dtheta,dZ/dtheta); this is a line-element factor, not the coordinate Jacobian."""
    derR_s_theta =  derR_func(epsilon_s , kappa_s , delta_s , theta)

    derZ_s_theta =  derZ_func(epsilon_s , kappa_s , delta_s , theta)

    ar_s = ( derR_s_theta**2 + derZ_s_theta**2 )**0.5
             
    return ar_s

def q(args,r):
    
 epsilon_s, kappa_s, delta_s, q_s, shear_s, beta_s, R_dlnp_dr_s


############################################################## Plasma quantities##############################################

def R_dlnp_dr_func(A_N, A_T, epsilon_s):
    
    return - A_N - A_T


def alpham_func( beta, q_s, R_dlnp_dr ):
    
    return - 2 * beta * q_s**2 * R_dlnp_dr

def eta_func(A_N, A_T, epsilon_s):
    
    return A_T/A_N

def nu_0_func(rho_star, nu_0_star, q_s):
    
    return nu_0_star/(rho_star * q_s**2)

