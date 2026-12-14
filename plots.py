# -*- coding: utf-8 -*-
"""
Created on Mon Dec  7 15:40:19 2026

@author: TD275415
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import matplotlib.colors as mcolors
import geometry as g
import parameters as p


def plot_frequencies(args):

    cache = p.tem_cache_dir(args)
    output = p.tem_plot_dir(args)
    output.mkdir(parents=True, exist_ok=True)

    k_vec = np.asarray(args.k_theta_rho_i_vec)
    A_T_vec = np.asarray(args.A_T_elec_vec)

    with np.load(cache / f'scan_{args.output_prefix}.npz') as data:
        if not np.array_equal(k_vec, data['k_vec']) or not np.array_equal(A_T_vec, data['A_T_vec']):
            raise ValueError("Current scan parameters do not match saved TEM results.")

    omega_r = np.load(cache / f'omegar_{args.output_prefix}.npy')
    gamma = np.load(cache / f'gamma_{args.output_prefix}.npy')
    
    print("k_vec =", k_vec)
    print("A_T_vec =", A_T_vec)
    print("omega_r shape =", omega_r.shape)
    print("gamma shape =", gamma.shape)
    print("omega_r at k=1 =", omega_r[np.isclose(k_vec, 1.), :])
    print("gamma at k=1 =", gamma[np.isclose(k_vec, 1.), :])
    # Figure layout
    nplots = len(A_T_vec)
    ncols = min(3, nplots)
    nrows = int(np.ceil(nplots/ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5*ncols, 4*nrows), squeeze=False, sharex=True, sharey=True, constrained_layout=True)
    axes = axes.ravel()

    # Plot frequencies for each temperature gradient
    for j, A_T in enumerate(A_T_vec):
        ax = axes[j]
        ax.plot(k_vec, omega_r[:, j], "o-", label=r"$\omega_r$")
        ax.plot(k_vec, gamma[:, j], "s-", label=r"$\gamma$")
        ax.set(xlabel=r"$k_y\rho_i$", ylabel=r"$\omega_r,\ \gamma$", title=fr"$R/L_{{T_e}}={A_T:.3g}$")
        ax.axhline(0, color="black", linewidth=0.8)
        ax.legend(fontsize=12)
        ax.grid(alpha=0.3)

    # Hide unused subplots
    for ax in axes[nplots:]:
        ax.set_visible(False)

    # Figure title and save
    R_TEM = g.R_func(args, 0.)
    fig.suptitle(radial_title(R_TEM) + fr" | {args.eq} | $\delta={g.delta_s:.2f}$ | $R/L_n={p.A_N:.3g}$", fontsize=16)
    fig.savefig(output / f"frequencies_{args.output_prefix}.png", dpi=300)
    plt.show()
    plt.close(fig)
    
def plot_all_pd(args, diffusion=None, ecrh_ratios=None):

    cache = p.tem_cache_dir(args)
    gamma = np.load(cache / f'gamma_{args.output_prefix}.npy')

    with np.load(cache / f'scan_{args.output_prefix}.npz') as data:
        k_vec = data['k_vec']
        AT_vec = data['A_T_vec']

    if not np.array_equal(k_vec, args.k_theta_rho_i_vec) or not np.array_equal(AT_vec, args.A_T_elec_vec):
        raise ValueError("Current scan parameters do not match saved TEM results.")

    groups = {}

    for filename in p.pd_dir(args).rglob('Pd.npz'):

        with np.load(filename, allow_pickle=False) as data:
            k = data['k'].item()
            A_T = data['A_T'].item()
            delta = data['delta'].item()
            eq = data['eq'].item()

        # Geometry and Pd wavenumber selection
        if eq != args.eq or not np.isclose(delta, g.delta_s) or not np.any(np.isclose(k, args.k_theta_rho_i_vec)) or not np.any(np.isclose(A_T, args.A_T_elec_vec)) or not p.pd_k_selected(k):
            continue

        # Find corresponding scan indices
        i = np.where(np.isclose(k_vec, k))[0]
        j = np.where(np.isclose(AT_vec, A_T))[0]

        if i.size == 0 or j.size == 0:
            continue

        # Only plot computed and unstable modes
        gamma_loc = gamma[i[0], j[0]]

        if not np.isfinite(gamma_loc) or gamma_loc <= 0.:
            continue

        key = (eq, delta, A_T)
        groups.setdefault(key, {})

        if k not in groups[key] or filename.stat().st_mtime > groups[key][k].stat().st_mtime:
            groups[key][k] = filename

    if not groups:
        print(f"No Pd data found in {p.pd_dir(args)}")
        return

    if diffusion is not None and ecrh_ratios is None:
        ecrh_ratios = report_ECRH(args)

    for key, files in sorted(groups.items()):
        filenames = [files[k] for k in sorted(files)]
        plot_pd(args, filenames, diffusion=diffusion, ecrh_ratios=ecrh_ratios)

def plot_Pd_ECRH(args):
    output = p.ecrh_dir(args)

    if not all((output / name).is_file() for name in ['parameters.npz', 'vec_Power.npy', 'Dn.npy']):
        print("No ECRH data found. Plotting Pd without ECRH.")
        plot_all_pd(args, ecrh_ratios=(np.nan, np.nan))
        return

    # Load ECRH parameters
    with np.load(output / 'parameters.npz') as data:
        Vpar, Vperp = data['Vpar'], data['Vperp']
        R = data['vec_R']
        dR = data['dR'].item()

    # TEM radial position and maximum ECRH power deposition
    R_TEM = g.R_func(args, 0.)
    if R_TEM < R.min() or R_TEM > R.max():
        print("TEM radius outside the ECRH grid. Plotting Pd without ECRH.")
        plot_all_pd(args, ecrh_ratios=(np.nan, np.nan))
        return

    iR = np.argmin(np.abs(R - R_TEM))
    Power = np.load(output / 'vec_Power.npy')
    dP = np.diff(Power)/dR

    if not np.any(np.isfinite(dP) & (dP > 0.)):
        ecrh_ratios = report_ECRH(args, R=R, Vpar=Vpar, dP_on_dR=dP)
        print("Plotting Pd without ECRH.")
        plot_all_pd(args, ecrh_ratios=ecrh_ratios)
        return

    iR_max = np.nanargmax(np.where(np.isfinite(dP), dP, np.nan))

    # Load diffusion coefficients
    Dn = np.load(output / 'Dn.npy')
    Dn_loc = Dn[iR].T.copy()
    Dn_ref = Dn[iR_max].T.copy()
    del Dn

    # Mean of the 100 highest values, excluding vpar close to zero
    Dn_r = diffusion_reference(Dn_loc, Vpar)

    # Radial and diffusion comparison
    ecrh_ratios = report_ECRH(args, R=R, Vpar=Vpar, dP_on_dR=dP, Dn_loc=Dn_loc, Dn_ref=Dn_ref)

    # Normalisation and Pd plots
    if Dn_r <= 0.:
        print("No ECRH diffusion at the TEM radius. Plotting Pd without ECRH.")
        plot_all_pd(args, ecrh_ratios=ecrh_ratios)
        return

    Dn_loc /= Dn_r
    plot_all_pd(args, diffusion=(Vpar, Vperp, Dn_loc), ecrh_ratios=ecrh_ratios)
        
        
        
    
def overlay_ECRH(ax, diffusion):

    Vpar, Vperp, Dn = diffusion
    levels = [0.1, 0.5, 0.9]

    colors = ['yellow', 'orange', 'red']
    xlim, ylim = ax.get_xlim(), ax.get_ylim()

    # Positive parallel velocities
    mask = Vpar >= 0.
    ax.contour(Vpar[mask], Vperp, Dn[:, mask], levels=levels, colors=colors, linewidths=1., linestyles='solid')

    # Negative parallel velocities reflected on the positive axis
    mask = Vpar < 0.
    ax.contour(-Vpar[mask][::-1], Vperp, Dn[:, mask][:, ::-1], levels=levels, colors='black', linewidths=1., linestyles='dashed')

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    
    
def plot_pd(args, filenames, diffusion=None, ecrh_ratios=None):

    """Plot Pd in velocity space for all ky at fixed A_T."""

    plots = []

    # Load data and interpolate in velocity space
    for filename in filenames:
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

        # Native velocity grid and inverse coordinate Jacobian
        vp = np.sqrt(2. * energy[:, None] * (1. - lam))
        vt = np.sqrt(2. * energy[:, None] * lam)
        jac = 2. * np.sqrt(lam * (1. - lam)) / np.abs(dl)
        pd_velocity = pd * jac[None, :]

        plots.append((k, D, vp, vt, pd_velocity, np.max(np.abs(pd_velocity))))

    # Common color normalization
    limit = p.PD_COLOR_LIMIT if p.PD_COLOR_LIMIT is not None else max(max(item[5] for item in plots), 1.e-15)
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0., vmax=limit)

    # Figure layout
    nplots = len(plots)
    ncols = min(3, nplots)
    nrows = int(np.ceil(nplots/ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5*ncols, 4.5*nrows), squeeze=False, sharex=True, sharey=True, constrained_layout=True)
    axes = axes.ravel()

    # Plot all ky for the same A_T
    for ax, (k, D, vp, vt, pd_velocity, _) in zip(axes, plots):
        im = ax.pcolormesh(vp, vt, pd_velocity, cmap='coolwarm', norm=norm, shading='auto')
        if diffusion is not None:
            overlay_ECRH(ax, diffusion)
        ax.set(xlabel=r'$v_{\parallel0}$', ylabel=r'$v_{\perp0}$', title=fr'$k_\theta\rho_i={k:.3g}$ | $D={D:.3g}$', aspect='equal')

    # Hide unused subplots
    for ax in axes[nplots:]:
        ax.set_visible(False)

    # Common title and colorbar
    R_TEM = g.R_func(args, 0.)

    title = radial_title(R_TEM) + fr" | {eq} | $\delta={delta:.2f}$ | $R/L_{{T_e}}={A_T:.3g}$"

    if diffusion is not None or ecrh_ratios is not None:
        R_abs = get_R_abs(args)
        if ecrh_ratios is None:
            ecrh_ratios = report_ECRH(args)
        title = radial_title(R_TEM, R_abs) + fr" | $R/L_{{T_e}}={A_T:.3g}$" + "\n" + angle_title(args)
        title += "\n" + ECRH_ratio_title(*ecrh_ratios)

    fig.suptitle(title, fontsize=15)
    fig.colorbar(im, ax=list(axes[:nplots]), label=r'$P_d=-\mathbf{J}_d\cdot\mathbf{E}$ (normalized)', shrink=0.85)
    # Save figure
    output = p.tem_ecrh_dir(args) if diffusion is not None else p.tem_plot_dir(args)

    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / f'Pd_AT_{A_T:.12g}.png', dpi=300)
    plt.show()
    plt.close(fig)
    

def plot_ECRH(args):

    output = p.ecrh_dir(args)

    # Load simulation data
    with np.load(output / 'parameters.npz') as data:
        R, Te = data['vec_R'], data['vec_Te']
        Vpar, Vperp = data['Vpar'], data['Vperp']
        charge, mass = data['charge'].item(), data['mass'].item()
        B0, R0, dR = data['B0'].item(), data['R0'].item(), data['dR'].item()
        W0, theta_in = data['W0'].item(), data['theta_in'].item()
        harmonic, omega_b = data['harmonic'].item(), data['omega_b'].item()

    Power = np.load(output / 'vec_Power.npy')
    Albajar = np.load(output / 'vec_Albajar.npy')
    dP_on_dR = np.diff(Power)/dR

    # TEM radial position
    R_TEM = g.R_func(args, 0.)
    iR = np.argmin(np.abs(R-R_TEM))
    R_loc = R[iR]

    # Maximum power absorption
    R_abs = np.nan

    if np.any(np.isfinite(dP_on_dR) & (dP_on_dR > 0.)):
        iR_max = np.nanargmax(np.where(np.isfinite(dP_on_dR), dP_on_dR, np.nan))
        R_abs = R[iR_max]

    # Load diffusion once for the diagnostics and the velocity-space plot
    Dn_loc, Dn_ref = None, None
    if R.min() <= R_TEM <= R.max() and (output / 'Dn.npy').is_file():
        Dn = np.load(output / 'Dn.npy')
        Dn_loc = Dn[iR].T.copy()
        if np.isfinite(R_abs):
            Dn_ref = Dn[iR_max].T.copy()
        del Dn

    ratio_P, ratio_D = report_ECRH(args, R=R, Vpar=Vpar, dP_on_dR=dP_on_dR, Dn_loc=Dn_loc, Dn_ref=Dn_ref)

    # Common figure title
    title = radial_title(R_loc, R_abs) + "\n" + angle_title(args) + fr" | $n={harmonic}$ | $f_b={omega_b/(2.*np.pi*1.e9):.2f}$ GHz"
    title += "\n" + ECRH_ratio_title(ratio_P, ratio_D)

    # Absorption profiles
    fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True, constrained_layout=True)

    ax[0].plot(R, 1.-Power/Power[-1], '-b', label="Simulation")
    ax[0].plot(R, 1.-Albajar/Albajar[-1], '--r', label="Theory")
    ax[0].set_ylabel(r"$P_{abs}/P_{in}$")
    ax[0].set_title("Cumulative power absorption")
    ax[0].legend()

    ax[1].plot(R[:-1], dP_on_dR)
    ax[1].set_ylabel(r"$dP/dR$ [W/m]")
    ax[1].set_xlabel(r"$R$ [m]")
    ax[1].set_title("Local power absorption")

    # Local radius and maximum absorption position
    for axis in ax:
        axis.axvline(R_loc, color='black', linestyle='--', label=r"$R_{loc}$")

        if np.isfinite(R_abs):
            axis.axvline(R_abs, color='red', linestyle=':', label=r"$R_{abs,max}$")

        axis.grid(alpha=0.3)
        axis.legend()

    fig.suptitle(title, fontsize=15)
    fig.savefig(output / "ECRH_radial_profiles.png", dpi=300)
    plt.show()
    plt.close(fig)

    # Diffusion coefficient at the local TEM radius
    if R_TEM < R.min() or R_TEM > R.max():
        print("TEM radius outside the ECRH radial grid.")
        return

    D_norm = charge*B0*R0*Te[iR]/(mass**2*R_loc)

    if Dn_loc is None:
        return

    data = Dn_loc

    # Resonant diffusion coefficient
    cmap = mcolors.LinearSegmentedColormap.from_list("custom", ["white", "lightblue", "blue", "darkblue", "red"])
    data = np.ma.masked_where((data < 0.) | ~np.isfinite(data), data)

    vmax = max(float(data.max()), 1.e-30) if data.count() else 1.e-30

    fig, ax = plt.subplots(figsize=(8, 8), constrained_layout=True)
    im = ax.pcolormesh(Vpar, Vperp, data, cmap=cmap, shading='auto', vmin=0., vmax=vmax)
    # Reference diffusion: mean of the 100 highest values
    Dn_ref = diffusion_reference(data.data, Vpar)

    # Diffusion contours
    if Dn_ref > 0.:
        levels = np.array([0.1, 0.5, 0.9])*Dn_ref
        colors = ['blue', 'orange', 'red']
        ax.contour(Vpar, Vperp, data, levels=levels, colors=colors, linewidths=1.)
        #ax.clabel(contours, fmt=lambda x: f'{100.*x/Dn_ref:.0f}%', fontsize=10)
    ax.set(xlabel=r"$v_\parallel/v_{Te}$", ylabel=r"$v_\perp/v_{Te}$", aspect='equal')

    ax.set_title(radial_title(R_loc, R_abs) + "\n" + angle_title(args) + fr" | $f_b={omega_b/(2.*np.pi*1.e9):.2f}$ GHz"
                 "\n" + rf"$\Omega_{{ce}}v_{{Te}}^2={D_norm:.3e}$ $\mathrm{{m^2/s^3}}$ | $W_0={W0:.3f}$ m"
                 "\n" + ECRH_ratio_title(ratio_P, ratio_D))

    fig.colorbar(im, ax=ax, label=r"$D_n/(\Omega_{ce}v_{Te}^2)$")
    fig.savefig(output / f"Dn_R={R_loc:.4f}.png", dpi=300)
    plt.show()
    plt.close(fig)
    
    

    
def plot_F(args):

    output = p.distribution_dir(args)

    with np.load(output / f"{p.distribution_name(args)}.npz", allow_pickle=False) as data:
        Vpar, Vperp = data['Vpar'], data['Vperp']
        F_initial, F_final, Delta_F = data['F_initial'], data['F_final'], data['Delta_F']
        R_loc, t_final = data['R_loc'].item(), data['temps_final'].item()
        Power_new = data['Power_new'].item()

    # Positive parallel velocities
    mask = Vpar >= 0.
    Vpar = Vpar[mask]
    F_initial = F_initial[mask, :]
    F_final = F_final[mask, :]
    Delta_F = Delta_F[mask, :]

    # Trapped-passing boundary
    R_max = g.R_func(args, 0.)
    R_min = g.R_func(args, np.pi)
    lambda_min = R_min/R_max
    slope = np.sqrt(lambda_min/(1.-lambda_min))

    vp_boundary = np.linspace(0., min(Vpar[-1], Vperp[-1]/slope), 200)
    vt_boundary = slope*vp_boundary

    # Color normalization
    Fmax = max(np.max(F_initial), np.max(F_final))
    Delta_F_max = max(np.max(np.abs(Delta_F)), Fmax*1.e-15)
    norm = TwoSlopeNorm(vmin=-Delta_F_max, vcenter=0., vmax=Delta_F_max)

    # Figure layout
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True, sharex=True, sharey=True)

    # Initial and final distributions
    for ax, F, title in zip(axes[:2], [F_initial, F_final], ['Initial Maxwellian', 'Final distribution']):
        im = ax.pcolormesh(Vpar, Vperp, F.T, shading='auto', cmap='jet', vmin=0., vmax=Fmax)
        ax.set_title(title)

    fig.colorbar(im, ax=list(axes[:2]), label=r'$F$', shrink=0.85)

    # Distribution variation
    im_delta = axes[2].pcolormesh(Vpar, Vperp, Delta_F.T, shading='auto', cmap='coolwarm', norm=norm)
    axes[2].set_title('Distribution variation')
    fig.colorbar(im_delta, ax=axes[2], label=r'$F_{\rm final}-F_{\rm initial}$', shrink=0.85)

    # Trapped-passing boundary and velocity axes
    for ax in axes:
        ax.plot(vp_boundary, vt_boundary, '--k', linewidth=1.5)
        ax.set(xlabel=r'$v_{\parallel0}$', ylabel=r'$v_{\perp0}$', aspect='equal')
        ax.set_xlim(0., Vpar[-1])
        ax.set_ylim(0., Vperp[-1])

    R_abs = get_R_abs(args)
    ratio_P, ratio_D = report_ECRH(args, R_loc=R_loc)

    fig.suptitle(radial_title(R_loc, R_abs) + " | " + angle_title(args)
                 + "\n" + fr"Time = ${t_final*1.e6:.3g}$ $\mu$s | Power = ${Power_new/1.e3:.3g}$ kW"
                 + "\n" + ECRH_ratio_title(ratio_P, ratio_D), fontsize=15)

    fig.savefig(output / f"{p.distribution_name(args)}.png", dpi=300)
    plt.show()
    plt.close(fig)
    
def plot_profils(args):

    output = p.geometry_dir(args) / "Profils"
    output.mkdir(parents=True, exist_ok=True)

    # Radial grid
    r = np.linspace(0., p.a0, p.Nr)

    # Density and temperature profiles
    Ne = g.Ne_func(args, r)
    Te = g.Te_func(args, r, args.alpha_T)/p.charge

    # Figure layout
    fig, ax = plt.subplots(2, 1, figsize=(9, 8), sharex=True, constrained_layout=True)

    # Density profile
    ax[0].plot(r, Ne, color='blue', linewidth=2.)
    ax[0].set_ylabel(r"$N_e$ [$m^{-3}$]")
    ax[0].set_title(rf"$N_e(r)={p.Ne0:.3g}\left(1-0.9\,r^2/a_0^2\right)^{{{p.alpha_N:.4g}}}$")

    # Temperature profile
    ax[1].plot(r, Te, color='red', linewidth=2.)
    ax[1].set_ylabel(r"$T_e$ [eV]")
    ax[1].set_xlabel(r"$r$ [m]")
    ax[1].set_title(rf"$T_e(r)={p.Te0/p.charge:.4g}\left(1-0.9\,r^2/a_0^2\right)^{{{args.alpha_T:.4g}}}$")

    # Local TEM radius
    for axis in ax:
        axis.axvline(args.r, color='black', linestyle='--', label=fr"$r_{{loc}}={args.r:.3f}$ m")
        axis.set_xlim(0., p.a0)
        axis.grid(alpha=0.3)
        axis.legend()

    fig.suptitle(fr"Density and temperature profiles | $R_0={p.R0:.3g}$ m | $a_0={p.a0:.3g}$ m", fontsize=15)

    fig.savefig(output / f"Profils_alphaT={args.alpha_T:.12g}.png", dpi=300)
    plt.show()
    plt.close(fig)
    
def get_R_abs(args):

    source = p.ecrh_dir(args)

    if not (source / 'parameters.npz').is_file() or not (source / 'vec_Power.npy').is_file():
        return np.nan

    with np.load(source / 'parameters.npz') as data:
        R = data['vec_R']

    Power = np.load(source / 'vec_Power.npy')
    dP = np.diff(Power)

    if not np.any(np.isfinite(dP) & (dP > 0.)):
        return np.nan

    iR = np.nanargmax(np.where(np.isfinite(dP), dP, np.nan))

    return R[iR]


def radial_title(R, R_abs=np.nan):

    title = fr"$R={R:.4f}$ m"

    if np.isfinite(R_abs):
        title += fr" | $R-R_{{abs,max}}={R-R_abs:+.4f}$ m"

    return title


def angle_title(args):

    return fr"$\theta_{{in}}=\pi/2{args.theta_in-np.pi/2.:+.3g}$"

def diffusion_reference(Dn, Vpar):

    mask = np.isfinite(Dn) & (Dn > 0.) & (np.abs(Vpar[None, :]) >= 0.05)
    return np.mean(np.sort(Dn[mask])[-100:]) if np.any(mask) else 0.


def report_ECRH(args, R=None, Vpar=None, dP_on_dR=None, Dn_loc=None, Dn_ref=None, R_loc=None):

    output = p.ecrh_dir(args)

    # Load ECRH parameters only when they are not already available
    if R is None or Vpar is None or dP_on_dR is None:
        if not all((output / name).is_file() for name in ['parameters.npz', 'vec_Power.npy']):
            print("No ECRH data found.")
            return np.nan, np.nan

        with np.load(output / 'parameters.npz') as data:
            R = data['vec_R']
            Vpar = data['Vpar']
            dR = data['dR'].item()

        Power = np.load(output / 'vec_Power.npy')
        dP_on_dR = np.diff(Power)/dR

    # Local radial position
    R_TEM = g.R_func(args, 0.) if R_loc is None else R_loc

    if R_TEM < R.min() or R_TEM > R.max():
        print("TEM radius outside the ECRH grid.")
        return np.nan, np.nan

    iR = np.argmin(np.abs(R-R_TEM))

    # Local and maximum absorbed power
    if not np.any(np.isfinite(dP_on_dR) & (dP_on_dR > 0.)):
        print(f"ECRH major radius = {R[iR]:.4f} m")
        print("No ECRH absorption found.")
        print("P_abs(r)/P_abs,max = N/A")
        print("Dn(r)/Dn_max = N/A")
        return np.nan, np.nan

    iR_max = np.nanargmax(np.where(np.isfinite(dP_on_dR), dP_on_dR, np.nan))

    # The last radial grid point has no deposition interval
    P_r = dP_on_dR[iR] if iR < len(dP_on_dR) else 0.
    P_max = dP_on_dR[iR_max]
    ratio_P = 100.*P_r/P_max if np.isfinite(P_r) else np.nan

    # Local and reference diffusion coefficients
    ratio_D = np.nan

    if Dn_loc is None or Dn_ref is None:
        if (output / 'Dn.npy').is_file():
            Dn = np.load(output / 'Dn.npy')
            Dn_loc = Dn[iR].T.copy()
            Dn_ref = Dn[iR_max].T.copy()
            del Dn
        else:
            print("No ECRH diffusion data found.")

    if Dn_loc is not None and Dn_ref is not None:
        Dn_r = diffusion_reference(Dn_loc, Vpar)
        Dn_max = diffusion_reference(Dn_ref, Vpar)
        ratio_D = 100.*Dn_r/Dn_max if Dn_max > 0. else np.nan

    # Display local ECRH diagnostics
    print(f"ECRH major radius = {R[iR]:.4f} m")
    print(f"Maximum absorption radius = {R[iR_max]:.4f} m")
    print(f"R-R_abs,max = {R[iR]-R[iR_max]:+.4f} m")
    print(f"P_abs(r)/P_abs,max = {ratio_P:.2f} %" if np.isfinite(ratio_P) else "P_abs(r)/P_abs,max = N/A")
    print(f"Dn(r)/Dn_max = {ratio_D:.2f} %" if np.isfinite(ratio_D) else "Dn(r)/Dn_max = N/A")

    return ratio_P, ratio_D


def ECRH_ratio_title(ratio_P, ratio_D):

    title_P = fr"$P_{{abs}}/P_{{abs,max}}={ratio_P:.1f}\,\%$" if np.isfinite(ratio_P) else r"$P_{abs}/P_{abs,max}$ = N/A"
    title_D = fr"$D_n/D_{{n,max}}={ratio_D:.1f}\,\%$" if np.isfinite(ratio_D) else r"$D_n/D_{n,max}$ = N/A"

    return title_P + " | " + title_D
