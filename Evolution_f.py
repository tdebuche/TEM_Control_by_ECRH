# -*- coding: utf-8 -*-

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import solve_banded


# ============================================================
# Load parameters and diffusion coefficient
# ============================================================

with np.load('parameters.npz') as parameters:

    # Physical constants
    charge = parameters['charge'].item()
    mass = parameters['mass'].item()
    light_speed = parameters['light_speed'].item()
    epsilon0 = parameters['epsilon0'].item()

    # Plasma inputs
    Ne0 = parameters['Ne0'].item()
    Te0 = parameters['Te0'].item()
    B0 = parameters['B0'].item()
    R0 = parameters['R0'].item()
    a0 = parameters['a0'].item()

    # Beam inputs
    harmonic = parameters['harmonic'].item()
    theta_in = parameters['theta_in'].item()
    omega_b = parameters['omega_b'].item()
    W0 = parameters['W0'].item()
    Power_in = parameters['Power_in'].item()

    # Numerical inputs
    vmax = parameters['vmax'].item()
    Nv = parameters['Nv'].item()
    Nr = parameters['Nr'].item()

    dVpar = parameters['dVpar'].item()
    dVperp = parameters['dVperp'].item()
    dR = parameters['dR'].item()

    # Grids and profiles
    Vpar = parameters['Vpar']
    Vperp = parameters['Vperp']
    vec_R = parameters['vec_R']
    vec_Ne = parameters['vec_Ne']
    vec_Te = parameters['vec_Te']
    vec_theta = parameters['vec_theta']

# Load diffusion coefficient
Dn = np.load('Dn.npy', mmap_mode='r')
vec_Power = np.load('vec_Power.npy')


# ============================================================
# Numerical inputs for time evolution
# ============================================================

t_final = 0.00001         # Final time [s]
Power_new = 100e3       # Injected power [W]
Nt = 100               # Number of time steps


# ============================================================
# Local plasma parameters
# ============================================================

vec_B = B0 * R0 / vec_R

vec_Omega_ce = charge * vec_B / mass

vec_vT = np.sqrt(vec_Te / mass)

vec_vT_on_c = vec_vT / light_speed


# ============================================================
# Initial distribution function
# ============================================================

def Compute_F_initial(vpar, vperp, Ne_loc, Te_loc):

    vT = np.sqrt(Te_loc / mass)

    energy = np.add.outer(vpar**2, vperp**2)

    F_initial = Ne_loc / ((2*np.pi)**1.5 * vT**3) \
        * np.exp(-energy/2)

    return F_initial


# ============================================================
# Perpendicular diffusion coefficient
# ============================================================

def Compute_Dperpperp(Dn_loc, vpar, vperp,
                      Omega_ce_loc, vT_on_c_loc,
                      omega_b, harmonic,
                      Power_new, Power_reference):

    energy = np.add.outer(vpar**2, vperp**2)

    # Inverse relativistic Lorentz factor squared
    inv_gamma2 = 1 - energy * vT_on_c_loc**2

    if np.any(inv_gamma2 <= 0):
        raise ValueError("Velocity grid exceeds light speed")

    # Resonance factor
    factor = (harmonic * Omega_ce_loc / omega_b)**2 \
        * inv_gamma2

    # Diffusion coefficient in normalized velocity space [1/s]
    Dperpperp = Dn_loc * Omega_ce_loc \
        * Power_new / Power_reference * factor

    if not np.all(np.isfinite(Dperpperp)):
        raise ValueError("Dperpperp contains NaN or Inf")

    if np.any(Dperpperp < 0):
        raise ValueError("Negative diffusion coefficient")

    return Dperpperp


# ============================================================
# Time evolution of the distribution function
# ============================================================

def Compute_F_final(F_initial, Dperpperp,
                    vpar, vperp, t_final, Nt):

    dt = t_final / Nt

    Nvpar = len(vpar)
    Nvperp = len(vperp)

    # Copy to preserve the initial distribution
    F = np.copy(F_initial)

    # --------------------------------------------------------
    # Finite-volume grid
    # --------------------------------------------------------

    v_faces = np.zeros(Nvperp + 1)

    v_faces[1:-1] = 0.5 * (vperp[:-1] + vperp[1:])

    v_faces[0] = 0.

    v_faces[-1] = vperp[-1] \
        + 0.5 * (vperp[-1] - vperp[-2])

    dv = np.diff(vperp)

    volume = 0.5 * np.diff(v_faces**2)

    # --------------------------------------------------------
    # Diffusion coefficient at cell interfaces
    # --------------------------------------------------------

    D_faces = 0.5 * (
        Dperpperp[:, :-1] + Dperpperp[:, 1:]
    )

    flux_coef = v_faces[1:-1] * D_faces / dv

    # --------------------------------------------------------
    # Implicit diffusion operator
    # --------------------------------------------------------

    A = np.zeros((Nvpar, Nvperp))
    C = np.zeros((Nvpar, Nvperp))

    A[:, 1:] = flux_coef / volume[1:]

    C[:, :-1] = flux_coef / volume[:-1]

    B = 1 + dt * (A + C)

    # --------------------------------------------------------
    # Time integration at fixed parallel velocity
    # --------------------------------------------------------

    for ipar in range(Nvpar):

        matrix = np.zeros((3, Nvperp))

        matrix[0, 1:] = -dt * C[ipar, :-1]
        matrix[1, :] = B[ipar, :]
        matrix[2, :-1] = -dt * A[ipar, 1:]

        for it in range(Nt):

            F[ipar, :] = solve_banded(
                (1, 1),
                matrix,
                F[ipar, :]
            )

    return F


# ============================================================
# Plot distribution function
# ============================================================

def Plot_F(F, vpar, vperp, title, Fmax):

    plt.figure(figsize=(7, 5))

    plt.pcolormesh(
        vpar,
        vperp,
        F.T,
        shading='auto',
        cmap='jet',
        vmin=0,
        vmax=Fmax
    )

    plt.colorbar(label=r'$F$')

    plt.xlabel(r'$v_\parallel/v_T$')
    plt.ylabel(r'$v_\perp/v_T$')

    plt.title(title)

    plt.tight_layout()


# ============================================================
# Main program
# ============================================================

# Find the radial position corresponding to maximum Dn
# Loop over radius to avoid loading the entire array in RAM
# Deposited power at each radial position
Power_deposited = np.zeros(Nr)

Power_deposited[:-1] = vec_Power[1:] - vec_Power[:-1]

# Find maximum power deposition
iR_max = np.nanargmax(Power_deposited)

iR = iR_max +3

print("Maximum power deposition at R =", vec_R[iR], "m")

# Local parameters

R_loc = vec_R[iR]
Ne_loc = vec_Ne[iR]
Te_loc = vec_Te[iR]

Omega_ce_loc = vec_Omega_ce[iR]
vT_on_c_loc = vec_vT_on_c[iR]

print("iR =", iR)
print("R =", R_loc, "m")
print("Te =", Te_loc / charge, "eV")
print("Injected power =", Power_new, "W")
print("Final time =", t_final, "s")


# Initial Maxwellian

F_initial = Compute_F_initial(
    Vpar,
    Vperp,
    Ne_loc,
    Te_loc
)


# Perpendicular diffusion coefficient

Dperpperp = Compute_Dperpperp(
    Dn[iR, :, :],
    Vpar,
    Vperp,
    Omega_ce_loc,
    vT_on_c_loc,
    omega_b,
    harmonic,
    Power_new,
    Power_in
)


# Final distribution function

F_final = Compute_F_final(
    F_initial,
    Dperpperp,
    Vpar,
    Vperp,
    t_final,
    Nt
)


# ============================================================
# Save results
# ============================================================

np.save('F_initial.npy', F_initial)
np.save('F_final.npy', F_final)
np.save('Dperpperp.npy', Dperpperp)


# ============================================================
# Plot initial and final distribution functions
# ============================================================

Fmax = np.max(F_initial)

Plot_F(
    F_initial,
    Vpar,
    Vperp,
    'Initial Maxwellian',
    Fmax
)

Plot_F(
    F_final,
    Vpar,
    Vperp,
    f'Final distribution at t = {t_final*1e3:.2f} ms',
    Fmax
)
v_faces = np.zeros(len(Vperp) + 1)

v_faces[1:-1] = 0.5 * (Vperp[:-1] + Vperp[1:])
v_faces[0] = 0.
v_faces[-1] = Vperp[-1] + dVperp/2

volume = 0.5 * np.diff(v_faces**2)

vT_loc = vec_vT[iR]

N_initial = 2*np.pi * vT_loc**3 * dVpar \
    * np.sum(F_initial * volume)

N_final = 2*np.pi * vT_loc**3 * dVpar \
    * np.sum(F_final * volume)

print("Initial density =", N_initial)
print("Final density =", N_final)

print("Relative density variation =",
      (N_final - N_initial) / N_initial)

# ============================================================
# Plot difference between initial and final distributions
# ============================================================

Delta_F = (F_final-F_initial)/ ((2*np.pi)**1.5 * vT_on_c_loc**3)

Delta_F_max = np.max(np.abs(Delta_F))

plt.figure(figsize=(7, 5))

plt.pcolormesh(
    Vpar,
    Vperp,
    Delta_F.T,
    shading='auto',
    cmap='RdBu_r',
    vmin=-Delta_F_max,
    vmax=Delta_F_max
)

plt.colorbar(label=r'$F_{\rm initial}-F_{\rm final}$')

plt.xlabel(r'$v_\parallel/v_T$')
plt.ylabel(r'$v_\perp/v_T$')

plt.title(f'Distribution variation at t = {t_final*1e3:.2f} ms')

plt.tight_layout()
plt.show()

plt.show()
del Dn