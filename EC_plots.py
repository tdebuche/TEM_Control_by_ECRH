# -*- coding: utf-8 -*-
"""
@author: Peter Donnel
"""

# Import useful libraries
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from pathlib import Path

# Load arrays for their exploitation
vec_R = np.load('vec_R.npy')
vec_theta = np.load('vec_theta.npy')
vec_Ne = np.load('vec_Ne.npy')
vec_Te = np.load('vec_Te.npy')
Vpar = np.load('Vpar.npy')
Vperp = np.load('Vperp.npy')
vec_Power = np.load('vec_Power.npy')
vec_Albajar = np.load('vec_Albajar.npy')
vec_tau = np.load('vec_tau.npy')
Dn = np.load('Dn.npy')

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

# Plot the density, temperature and Power profiles
fig0 = plt.figure(0, figsize=(10, 10))
ax01 = fig0.add_subplot(511)
ax01.plot(vec_R, vec_Ne)
ax01.set_ylabel("$N_e$ [$m^{-3}$]", fontsize=20)

ax02 = fig0.add_subplot(512)
ax02.plot(vec_R, vec_Te / (1.602 * 10**(-19)))
ax02.set_ylabel("$T_e$ [eV]", fontsize=20)

ax03 = fig0.add_subplot(513)
ax03.plot(vec_R, (vec_Power[-1] - vec_Power)/vec_Power[-1], '-b')
ax03.plot(vec_R, (vec_Albajar[-1] - vec_Albajar)/vec_Albajar[-1], '--r')
ax03.set_xlabel("$R - R_0$", fontsize=20)
ax03.set_ylabel("$P_{abs}/P_{in}$", fontsize=20)
ax03.legend(["simulation", "theory"])

ax04 = fig0.add_subplot(514)
dP_on_dR = np.diff(vec_Power)
print(np.count_nonzero(dP_on_dR))
ax04.plot(vec_R[1:], dP_on_dR, '-b')
ax04.set_xlabel("$R - R_0$", fontsize=20)
ax04.set_ylabel(r"$dP/dR$ [W/m]", fontsize=20)

ax05 = fig0.add_subplot(515)
ax05.plot(vec_R, vec_theta)
ax05.set_ylabel("$theta0$ [rad]", fontsize=20)

fig0.show()

# Compute the position of maximum absorption
dP_on_dR = np.diff(vec_Power)
iR_max = np.argmax(dP_on_dR)
print(iR_max)
iR = iR_max 
data = np.transpose(Dn[iR, :, :])
Omega_ce_loc = charge * B0 * R0 / (mass * vec_R[iR])
D_norm = Omega_ce_loc * vec_Te[iR] / mass

# Colormap: white -> blue -> red
cmap = mcolors.LinearSegmentedColormap.from_list("custom", ["white", "lightblue", "blue", "darkblue", "red"])

fig1 = plt.figure(1, figsize=(10, 10))
fig1.clf()
ax1 = fig1.add_subplot(111)

# Velocity grid
VPAR, VPERP = np.meshgrid(Vpar, Vperp)

# Only display non-zero and finite values
mask = (data > 0) & np.isfinite(data)
x = VPAR[mask]
y = VPERP[mask]
values = data[mask]

# Sort from smallest to largest values
order = np.argsort(values)

# Heatmap with larger points
pcm = ax1.scatter(x[order], y[order], c=values[order], cmap=cmap, vmin=0, vmax=np.nanmax(data), s=10, marker="s", linewidths=0)

ax1.set_xlabel(r"$v_{\parallel}$", fontsize=20)
ax1.set_ylabel(r"$v_{\perp}$", fontsize=20)
ax1.set_title(r"$D_{n}/(v_{Te}^2 \Omega_{ce})$", fontsize=20)
ax1.set_aspect('equal', 'box')

ax1.set_xlim(Vpar.min(), Vpar.max())
ax1.set_ylim(Vperp.min(), Vperp.max())

plt.colorbar(pcm, ax=ax1)
plt.title(
    rf'$D_n/(\Omega_{{ce}}v_T^2),\quad'
    rf'\Omega_{{ce}}v_T^2 = {D_norm:.3e}\ \mathrm{{m^2/s^3}}$'
    '\n'
    rf'$W_0 = {W0:.3f}\ \mathrm{{m}},\quad'
    rf'\theta_{{in}} = \pi/2 {theta_in-np.pi/2:+.3f}$'
    '\n'
    rf'$i_R-i_{{R,\max}} = {iR-iR_max:+d}$'
)
plt.tight_layout()
plt.show()

# Save figure
output = Path("Résultats")
output.mkdir(parents=True, exist_ok=True)
fig1.savefig(output / f"Dn_W0_{W0:.3f}_ThetaIn_{theta_in:.3f}_iRdiff_{iR-iR_max:+d}.png", dpi=300, bbox_inches='tight')

"""
# Find the maximum of Dn
ipar_max, iperp_max = np.unravel_index(np.nanargmax(Dn[iR_max, :, :]), Dn[iR_max, :, :].shape)

vpar_max = Vpar[ipar_max]

plt.figure()
plt.plot(Vperp, Dn[iR_max, :, :][ipar_max, :])
plt.xlabel(r'$v_\perp/v_{th}$')
plt.ylabel(r'$D_n$')
plt.title(r'$v_\parallel/v_{th} = $' + f'{vpar_max:.4f}')
plt.grid()
plt.tight_layout()
plt.show()

Dn_sum = np.sum(Dn[iR_max, :, :], axis=1)

plt.figure()
plt.plot(Vpar, Dn_sum)
plt.xlabel(r'$v_\parallel/v_{th}$')
plt.ylabel(r'$\sum_{v_\perp} D_n$')
plt.grid()
plt.tight_layout()
plt.show()

print('P_{abs,tot}^{mod} / P_{abs,tot}^{ana}', (vec_Power[-1] - vec_Power[1])/(vec_Albajar[-1]-vec_Albajar[1]))
"""

"""
saving = input("Do you want to save the figures? [y/n] (default = n)")
if saving == ("y"):
    fig0.savefig("Radial_profiles.png")
"""