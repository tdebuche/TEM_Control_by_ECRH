# -*- coding: utf-8 -*-
"""
Created on Mon Dec  7 15:40:19 2026

@author: TD275415
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from scipy.interpolate import griddata
import geometry as g
import parameters as p


def plot_frequencies(args):

    k_vec = np.asarray(args.k_theta_rho_i_vec)

    omega_r = np.load(p.CACHE_DIR / f'omegar_{args.output_prefix}.npy')
    gamma = np.load(p.CACHE_DIR / f'gamma_{args.output_prefix}.npy')

    plt.figure(figsize=(7, 5))

    plt.plot(k_vec, omega_r[:, 0], "o-", label=r"$\omega_r$")
    plt.plot(k_vec, gamma[:, 0], "s-", label=r"$\gamma$")

    plt.xlabel(r"$k_y\rho_i$", fontsize=14)
    plt.ylabel(r"$\omega_r,\ \gamma$", fontsize=14)

    plt.axhline(0, color="black", linewidth=0.8)
    plt.legend(fontsize=12)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(f"frequencies_{args.output_prefix}.png", dpi=300)
    plt.show()
    
    
def plot_all_pd(args):
    for filename in Path(p.PD_OUTPUT).rglob('Pd.npz'):

        with np.load(filename) as data:
            k = data['k'].item()
            A_T = data['A_T'].item()
            delta = data['delta'].item()

        if np.any(np.isclose(k, args.k_theta_rho_i_vec)) and np.any(np.isclose(A_T, args.A_T_elec_vec)) and np.isclose(delta, g.delta_s):
            plot_pd(filename)
            
def plot_pd(filename):

    """Plot Pd in velocity space from saved data."""

    filename = Path(filename)

    with np.load(filename, allow_pickle=False) as data:

        energy = data['energy']
        lam = data['lambda_b']
        dl = data['dlambda_dtheta']
        pd = data['Pd']
        eq = data['eq'].item()
        k = data['k'].item()
        A_T = data['A_T'].item()
        D = data['D'].item()
        delta = data['delta'].item()

    # Native velocity grid

    vp = np.sqrt(2. * energy[:, None] * (1. - lam))
    vt = np.sqrt(2. * energy[:, None] * lam)

    # Inverse coordinate Jacobian

    jac = 2. * np.sqrt(lam * (1. - lam)) / np.abs(dl)

    pd_velocity = pd * jac[None, :]

    # Regular velocity grid

    x = np.linspace(0., vp.max(), p.PD_N_VELOCITY)
    y = np.linspace(0., vt.max(), p.PD_N_VELOCITY)

    X, Y = np.meshgrid(x, y)

    mapped = griddata(
        np.column_stack((vp.ravel(), vt.ravel())),
        pd_velocity.ravel(),
        (X, Y),
        method='linear'
    )

    # Color normalization

    limit = (
        p.PD_COLOR_LIMIT
        if p.PD_COLOR_LIMIT is not None
        else max(np.max(np.abs(pd_velocity)), 1.e-15)
    )

    norm = TwoSlopeNorm(
        vmin=-limit,
        vcenter=0.,
        vmax=limit
    )

    # Plot
    
    title = f"{eq} | delta={delta:.2f} | k={k:.3g} | R/LTe={A_T:.3g} | D={D:.3g}"

    fig, ax = plt.subplots(figsize=(7, 6))

    im = ax.pcolormesh(
        x, y, mapped,
        cmap='coolwarm',
        norm=norm,
        shading='auto'
    )

    ax.set(
        xlabel=r'$v_{\parallel0}$',
        ylabel=r'$v_{\perp0}$',
        title=title,
        aspect='equal'
    )

    fig.colorbar(
        im, ax=ax,
        label=r'$P_d=-\mathbf{J}_d\cdot\mathbf{E}$ (normalized)'
    )

    fig.tight_layout()
    fig.savefig(filename.parent / 'Pd_velocity.png', dpi=220)
    plt.show()
    plt.close(fig)


if __name__ == '__main__':

    for filename in Path(p.PD_OUTPUT).rglob('Pd.npz'):

        plot_pd(filename)