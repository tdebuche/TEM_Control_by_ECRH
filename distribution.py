# -*- coding: utf-8 -*-

import numpy as np
from scipy.linalg import solve_banded
import parameters as p
import geometry as g


def Compute_F_initial(vpar, vperp, Ne_loc, Te_loc, mass):

    vT = np.sqrt(Te_loc/mass)
    energy = np.add.outer(vpar**2, vperp**2)
    return Ne_loc/((2.*np.pi)**1.5*vT**3)*np.exp(-energy/2.)


def Compute_Dperpperp(Dn_loc, vpar, vperp, Omega_ce_loc, vT_on_c_loc, omega_b, harmonic, Power_new, Power_reference):

    energy = np.add.outer(vpar**2, vperp**2)
    inv_gamma2 = 1. - energy*vT_on_c_loc**2

    if np.any(inv_gamma2 <= 0.):
        raise ValueError("Velocity grid exceeds light speed")
    if not np.isfinite(Power_reference) or Power_reference <= 0. or not np.isfinite(Power_new) or Power_new < 0.:
        raise ValueError("Invalid ECRH reference or injected power")

    factor = (harmonic*Omega_ce_loc/omega_b)**2*inv_gamma2
    Dperpperp = Dn_loc*Omega_ce_loc*(Power_new/Power_reference)*factor

    if not np.all(np.isfinite(Dperpperp)) or np.any(Dperpperp < 0.):
        raise ValueError("Invalid perpendicular diffusion coefficient")

    return Dperpperp


def velocity_cells(vperp):

    if len(vperp) < 2 or vperp[0] < 0. or np.any(np.diff(vperp) <= 0.):
        raise ValueError("Invalid perpendicular velocity grid")
    v_faces = np.zeros(len(vperp)+1)
    v_faces[1:-1] = 0.5*(vperp[:-1]+vperp[1:])
    v_faces[-1] = vperp[-1]+0.5*(vperp[-1]-vperp[-2])
    volume = 0.5*np.diff(v_faces**2)
    return v_faces, volume


def Compute_F_final(F_initial, Dperpperp, vpar, vperp, t_final, Nt):

    if not np.isfinite(t_final) or t_final < 0. or Nt < 1:
        raise ValueError("Invalid time integration parameters")
    if F_initial.shape != (len(vpar), len(vperp)) or Dperpperp.shape != F_initial.shape:
        raise ValueError("Incompatible velocity grids and diffusion arrays")

    dt = t_final/Nt
    F = F_initial.copy()
    v_faces, volume = velocity_cells(vperp)
    dv = np.diff(vperp)

    # Finite-volume fluxes; zero flux at both perpendicular boundaries.
    D_faces = 0.5*(Dperpperp[:, :-1]+Dperpperp[:, 1:])
    flux_coef = v_faces[1:-1]*D_faces/dv
    A, C = np.zeros_like(F), np.zeros_like(F)
    A[:, 1:] = flux_coef/volume[1:]
    C[:, :-1] = flux_coef/volume[:-1]
    B = 1.+dt*(A+C)

    for ipar in range(len(vpar)):
        matrix = np.zeros((3, len(vperp)))
        matrix[0, 1:] = -dt*C[ipar, :-1]
        matrix[1, :] = B[ipar, :]
        matrix[2, :-1] = -dt*A[ipar, 1:]
        for it in range(Nt):
            F[ipar, :] = solve_banded((1, 1), matrix, F[ipar, :])

    return F


def run(args):

    # Read the ECRH calculation associated with the current beam.
    source = p.ecrh_dir(args)
    output = p.distribution_dir(args)
    t_final, Power_new, Nt = args.temps_final, args.Power_new, args.Nt_F

    with np.load(source / 'parameters.npz', allow_pickle=False) as data:
        charge, mass = data['charge'].item(), data['mass'].item()
        light_speed = data['light_speed'].item()
        B0, R0 = data['B0'].item(), data['R0'].item()
        omega_b, harmonic = data['omega_b'].item(), data['harmonic'].item()
        Power_reference = data['Power_in'].item()
        Vpar, Vperp = data['Vpar'], data['Vperp']
        vec_R, vec_Ne, vec_Te = data['vec_R'], data['vec_Ne'], data['vec_Te']
        dVpar = data['dVpar'].item()

    # Select the ECRH cell closest to the outer midplane of the TEM surface.
    R_TEM = float(g.R_func(args, 0.))
    if not np.isfinite(R_TEM) or not np.min(vec_R) <= R_TEM <= np.max(vec_R):
        raise ValueError(f"TEM major radius {R_TEM} is outside the ECRH grid")
    iR = np.argmin(np.abs(vec_R-R_TEM))
    R_loc, Ne_loc, Te_loc = vec_R[iR], vec_Ne[iR], vec_Te[iR]

    if not np.isfinite(Ne_loc) or not np.isfinite(Te_loc) or Ne_loc <= 0. or Te_loc <= 0.:
        raise ValueError("Invalid local density or temperature")

    Omega_ce_loc = charge*B0*R0/(mass*R_loc)
    vT_loc = np.sqrt(Te_loc/mass)
    vT_on_c_loc = vT_loc/light_speed

    # Dn is already normalized by Omega_ce*vT**2; no transpose is needed here.
    Dn = np.load(source / 'Dn.npy', allow_pickle=False)
    if Dn.shape != (len(vec_R), len(Vpar), len(Vperp)):
        raise ValueError("Dn.npy does not match the saved ECRH grids")
    Dn_loc = Dn[iR].copy()
    del Dn

    # Initial Maxwellian and time evolution.
    F_initial = Compute_F_initial(Vpar, Vperp, Ne_loc, Te_loc, mass)
    Dperpperp = Compute_Dperpperp(Dn_loc, Vpar, Vperp, Omega_ce_loc, vT_on_c_loc, omega_b, harmonic, Power_new, Power_reference)
    F_final = Compute_F_final(F_initial, Dperpperp, Vpar, Vperp, t_final, Nt)
    Delta_F = F_final-F_initial

    # Density conservation on the discrete velocity grid.
    _, volume = velocity_cells(Vperp)
    N_initial = 2.*np.pi*vT_loc**3*dVpar*np.sum(F_initial*volume[None, :])
    N_final = 2.*np.pi*vT_loc**3*dVpar*np.sum(F_final*volume[None, :])
    relative_density_variation = (N_final-N_initial)/N_initial

    # Save all data required by plots.py.
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / f"{p.distribution_name(args)}.npz", Vpar=Vpar, Vperp=Vperp, F_initial=F_initial, F_final=F_final, Delta_F=Delta_F, Dperpperp=Dperpperp, r=args.r, R_TEM=R_TEM, R_loc=R_loc, iR=iR, Ne_loc=Ne_loc, Te_loc=Te_loc, vT_loc=vT_loc, temps_final=t_final, Power_new=Power_new, Power_reference=Power_reference, Nt=Nt, N_initial=N_initial, N_final=N_final, relative_density_variation=relative_density_variation)

    print(f"Distribution: r = {args.r:.4f} m | R = {R_loc:.4f} m | Te = {Te_loc/charge:.2f} eV")
    print(f"Power = {Power_new:.3g} W | Final time = {t_final:.3g} s")
    print(f"Relative density variation = {relative_density_variation:.3e}")
    #print(f"Distribution saved in {output / 'F.npz'}")
