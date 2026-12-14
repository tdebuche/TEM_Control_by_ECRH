# -*- coding: utf-8 -*-
"""TEM dispersion-relation solver (P. Donnel and L. De Gianni).
Refactored to use the geometry, parameters and integration_tools modules.
Call run(args) with the Namespace produced by your parser.
"""
import time
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass
import numpy as np
import scipy.integrate as integrate
import scipy.special as special
import scipy.optimize as optimize
import parameters as p
import geometry as g
import integration_tools as it
from frequencies import Compute_frequencies


def run(args):
    cache = p.tem_cache_dir(args)
    cache.mkdir(parents=True, exist_ok=True)

    global RUN_START
    RUN_START = time.perf_counter()
    k_vec = np.asarray(args.k_theta_rho_i_vec)
    AT_vec = np.asarray(args.A_T_elec_vec)
    
    # Bounce-angle mesh
    theta_b = np.linspace(1./p.N_theta_b,np.pi * (1. - 1./p.N_theta_b),p.N_theta_b)

    # Frequencies
    R_dlnp_dr = g.R_dlnp_dr_func(p.A_N, AT_vec[0], g.epsilon_s)
    freq = FrequencyData(theta_b,*Compute_frequencies(args, theta_b, R_dlnp_dr, p.epsilon_regul))

    # Trapped fraction and mean drift kernel
    f_t = it.f_t_func(args, freq.K_b, theta_b) / np.sqrt(2.)
    K_d_mean = it.K_d_mean_func(args, freq.K_d, freq.K_b, theta_b) / (np.sqrt(2.) * f_t)

    # Ballooning width
    D_values = build_D_vector(args)

    # Solution arrays
    shape = (len(k_vec), len(AT_vec))
    solution_vec = np.full(shape, np.nan + 1j*np.nan, dtype=complex)
    phase_vec = np.full(shape, np.nan)
    active = np.ones(len(AT_vec), dtype=bool)

    # Initial guess
    omega_R = np.linspace(0., 5., 100)
    omega_I = np.linspace(0.1, 5., 100)
    guess = Find_Omega_guess(args, freq, AT_vec[0],omega_R, omega_I,K_d_mean, f_t, k_vec[0], 0.) / K_d_mean



    for i, k in enumerate(k_vec):

        D = D_values[i]
        C = it.C_func(args, k)

        for j, AT in enumerate(AT_vec):

            # Stop continuation in k for this temperature gradient
            if not active[j]:
                continue

            # First point: continuation from D = 0
            if i == 0 and j == 0:
                root = Find_root_general(args, freq, AT, guess, C, 0., k, 0., 0.)
                report_root(args, i, j, root, 0.)

                if D > 0.:
                    steps = np.linspace(0., D, int(np.ceil(D/p.D_CONTINUATION_STEP)) + 1)[1:]

                    for D_step in steps:
                        root = Find_root_general(args, freq, AT, root, C, 0., k, D_step, D_step)
                        report_root(args, i, j, root, D_step)

            # Continuation in k
            elif j == 0:
                root = Find_root_general(args, freq, AT, solution_vec[i-1, 0], C, 0., k, D, D)

            # Continuation in temperature gradient
            else:
                if np.isfinite(solution_vec[i, j-1]) and solution_vec[i, j-1].imag >= p.gamma_min:
                    initial_guess = solution_vec[i, j-1]
                elif i > 0 and np.isfinite(solution_vec[i-1, j]):
                    initial_guess = solution_vec[i-1, j]
                else:
                    initial_guess = guess

                root = Find_root_general(args, freq, AT, initial_guess, C, 0., k, D, D)

            # Store solution
            solution_vec[i, j] = root

            if np.isfinite(root):
                response = 1j*k*dispersion_relation_elec(root, args, freq, AT, C, 0., k, D, D)
                phase_vec[i, j] = response.real/abs(response) if abs(response) else np.nan
                report_root(args, i, j, root, D)

            # Stop continuation for this temperature gradient
            if not np.isfinite(root) or root.imag < p.gamma_min:
                active[j] = False
                print(f"Stopping k scan: AT = {AT:.4f}, k = {k:.4f}, gamma = {root.imag:.4f}")

        # Save results for each k
        np.save(cache / f'gamma_{args.output_prefix}_k_{k}.npy', solution_vec[i, :].imag)
        np.save(cache / f'omegar_{args.output_prefix}_k_{k}.npy', solution_vec[i, :].real)
        np.save(cache / f'phase_{args.output_prefix}_k_{k}.npy', phase_vec[i, :])

        # Stop when all temperature gradients are inactive
        if not np.any(active):
            break

    # Complete results
    gamma = solution_vec.imag
    omega_r = solution_vec.real

    np.save(cache / f'gamma_{args.output_prefix}.npy', gamma)
    np.save(cache / f'omegar_{args.output_prefix}.npy', omega_r)
    np.save(cache / f'phase_{args.output_prefix}.npy', phase_vec)
    np.savez(cache / f'scan_{args.output_prefix}.npz', k_vec=k_vec, A_T_vec=AT_vec)

    # Pd diagnostics
    for i, k in enumerate(k_vec):

        if not p.pd_k_selected(k):
            continue

        for j, AT in enumerate(AT_vec):

            root = solution_vec[i, j]

            if not np.isfinite(root) or root.imag <= 0.:
                continue

            output = p.pd_dir(args) / f"ky={k:.12g}" / f"AT={AT:.12g}"
            compute_pd(args, freq, root, AT, k, D_values[i], 0, output)



################################ TIME CONTROL #################################
RUN_START = time.perf_counter()
LOG_NEWTON = False

def run_log(stage, message):
    elapsed = time.perf_counter() - RUN_START
    stamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{stamp} | +{elapsed:8.1f}s] [{stage}] {message}", flush=True)


def report_root(args, i, j, omega, D, residual=None):
    total = len(args.k_theta_rho_i_vec) * len(args.A_T_elec_vec)
    done = i * len(args.A_T_elec_vec) + j + 1
    extra = f" | |F(omega)|={abs(residual):.3e}" if residual is not None else ""
    run_log("ROOT", f"point {done}/{total} | k={args.k_theta_rho_i_vec[i]:.3f} "
            f"| A_T={args.A_T_elec_vec[j]:.3f} | D={D:.4f} "
            f"| omega_r={omega.real:.6g} | gamma={omega.imag:.6g}{extra}")

###################### BALLOONING PRAMETER #############################
def D_func_fluid(args, k_theta_rho_i):
    return k_theta_rho_i**2 * g.q_s * g.shear_s * g.ar_func(args, 0.) / args.r


def build_D_vector(args):
    k_vec = np.asarray(args.k_theta_rho_i_vec, dtype=float)
    mode = args.D_MODE
    if mode == 'constant':
        values = np.full(k_vec.size, args.D_CONSTANT, dtype=float)
    elif mode == 'fluid':
        values = np.array([D_func_fluid(args, k) for k in k_vec])
    elif mode == 'external':
        path = Path(args.D_EXTERNAL_FILE)
        if path.suffix == '.npy':
            values = np.load(path, allow_pickle=False)
        elif path.suffix in ('.txt', '.dat', '.csv'):
            values = np.loadtxt(path, delimiter=',' if path.suffix == '.csv' else None)
        else:
            raise ValueError('External D must be .npy, .txt, .dat or .csv')
        values = np.atleast_1d(np.asarray(values, dtype=float))
    else:
        raise ValueError(f'Unknown D_MODE: {mode!r}')
    if values.shape != k_vec.shape or not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError('D must contain one finite non-negative value per k')
    return values


@dataclass
class FrequencyData:
    theta_b: np.ndarray
    Omega_b: np.ndarray
    Omega_d: np.ndarray
    K_b: np.ndarray
    K_d: np.ndarray


############################################### DISPERSION RELATION ####################################

def W_function(Energy, K_s, A_s):
    x = (K_s*np.sqrt(Energy) + .5*np.imag(A_s))**2 - (.5*np.real(A_s))**2
    x = np.asarray(x)
    result = np.where(x < 0., special.i0(np.sqrt(np.abs(x))), special.j0(np.sqrt(np.abs(x))))
    return result.item() if result.ndim == 0 else result


def argE_dispersion_relation(Energy, omega, omega_star, Omega_dbar_s, K_s, A_s, nu_0, A_N):
    numerator = A_N + omega_star*(Energy - 1.5) - omega
    denominator = Omega_dbar_s*Energy - omega - 1j*nu_0*Energy**-1.5
    return np.sqrt(Energy)*np.exp(-Energy)*numerator/denominator * np.abs(W_function(Energy, K_s, A_s))**2


def derivative_arg_E_dispersion_relation(Energy, omega, omega_star, Omega_dbar_s, K_s, A_s, nu_0, A_N):
    denominator = Omega_dbar_s*Energy - omega - 1j*nu_0*Energy**-1.5
    numerator = A_N + omega_star*(Energy - 1.5) - omega
    return np.sqrt(Energy)*np.exp(-Energy)*(numerator/denominator**2 - 1./denominator) * np.abs(W_function(Energy, K_s, A_s))**2


def IntE_dispersion_relation(omega, omega_star, Omega_dbar_s, K_s, A_s, nu_0, A_N):
    return integrate.quad_vec(argE_dispersion_relation, 0., np.inf,
                              args=(omega, omega_star, Omega_dbar_s, K_s, A_s, nu_0, A_N))[0]


def derivative_IntE_dispersion_relation(omega, omega_star, Omega_dbar_s, K_s, A_s, nu_0, A_N):
    return integrate.quad_vec(derivative_arg_E_dispersion_relation, 0., np.inf,
                              args=(omega, omega_star, Omega_dbar_s, K_s, A_s, nu_0, A_N))[0]


def arg_thetab_dispersion_relation(args, freq, omega, omega_star, C_s, D_W, nu_0, derivative=False):
    theta_b = freq.theta_b
    dl = g.derR_func(args, theta_b)/g.R_func(args, 0.)
    K_s = C_s*theta_b**2
    A_s = D_W*theta_b**2
    integrator = derivative_IntE_dispersion_relation if derivative else IntE_dispersion_relation
    Int_E = integrator(omega, omega_star, freq.Omega_d, K_s, A_s, nu_0, p.A_N)
    return dl/freq.Omega_b * Int_E * np.abs(np.exp(-.5*A_s))**2


def adiabatic_term(args, D_s):
    N = 500  # original adiabatic mesh
    theta = np.linspace(-np.pi*(1.-1./N), np.pi*(1.-1./N), N)
    bal = it.balooning_potential(theta, D_s)
    jac = it.integration_weight(args, theta)
    return (1.+p.Te_over_Ti)*integrate.trapezoid(jac*bal**2, x=theta)/(2.*np.pi)


def ion_term_arg(theta, args, D_pot, k_theta_rho_i_s):
    b = it.k_perp_arg(theta, k_theta_rho_i_s)**2
    # i0e(b) = exp(-b)*i0(b) for b >= 0
    return it.integration_weight(args, theta)*special.i0e(b)*np.abs(it.balooning_potential(theta, D_pot))**2


def ion_term(args, D_pot, k_theta_rho_i_s):
    return integrate.quad_vec(ion_term_arg, -np.pi, np.pi, args=(args, D_pot, k_theta_rho_i_s))[0]/(2.*np.pi)


def ion_term_temp_arg(theta, args, D_pot, k_theta_rho_i_s):
    b = it.k_perp_arg(theta, k_theta_rho_i_s)**2
    return it.integration_weight(args, theta)*b*(special.i0e(b)-special.i1e(b))*np.abs(it.balooning_potential(theta, D_pot))**2


def ion_term_temp(args, D_pot, k_theta_rho_i_s):
    return integrate.quad_vec(ion_term_temp_arg, -np.pi, np.pi, args=(args, D_pot, k_theta_rho_i_s))[0]/(2.*np.pi)


def dispersion_relation_elec(omega, args, freq, omega_star, C_s, nu_0, k_theta_rho_i_s, D_s, D_W):
    y = arg_thetab_dispersion_relation(args, freq, omega, omega_star, C_s, D_W, nu_0)
    return np.sqrt(2./np.pi)*integrate.trapezoid(y, x=freq.theta_b)


def dispersion_relation(omega, args, freq, omega_star, C_s, nu_0, k_theta_rho_i_s, D_s, D_W):
    ion = ion_term(args, D_s, k_theta_rho_i_s)
    ion_temp = ion_term_temp(args, D_s, k_theta_rho_i_s) if p.A_T_ion != 0. else 0.
    ions = -p.Te_over_Ti*ion - p.A_N*ion/omega + p.A_T_ion*ion_temp/omega
    return ions + adiabatic_term(args, D_s) + dispersion_relation_elec(omega, args, freq, omega_star, C_s, nu_0, k_theta_rho_i_s, D_s, D_W)


def derivative_dispersion_relation(omega, args, freq, omega_star, C_s, nu_0, k_theta_rho_i_s, D_s, D_W):
    y = arg_thetab_dispersion_relation(args, freq, omega, omega_star, C_s, D_W, nu_0, derivative=True)
    elec = np.sqrt(2./np.pi)*integrate.trapezoid(y, x=freq.theta_b)
    ion = ion_term(args, D_s, k_theta_rho_i_s)
    ion_temp = ion_term_temp(args, D_s, k_theta_rho_i_s) if p.A_T_ion != 0. else 0.
    # Exact derivative of -A_N*ion/omega + A_T_ion*ion_temp/omega.
    return (p.A_N*ion - p.A_T_ion*ion_temp)/omega**2 + elec


########################################## INITIALIZATION ##########################################"
def GandGderom(omega, epsilon):
    u = epsilon*omega**.5
    return 2. + 2.*u*1j*np.pi**.5*special.wofz(u)


def arg_theta_b_dispersion_relation_start(args, freq, Omega, K_d_mean_s):
    epsilon_d = np.sign(freq.K_d)
    k_d = freq.K_d/K_d_mean_s
    Aux = GandGderom(np.outer(Omega, k_d), epsilon_d)
    dl = np.abs(g.derR_func(args, freq.theta_b))/g.R_func(args, 0.)
    weight = freq.K_b/np.sqrt(2.)*dl
    return Aux*k_d*weight, Aux*k_d**2*weight


def dispersion_relation_start(Omega, args, freq, omega_star, K_d_mean_s, f_t_s, k_theta_rho_i_s, D_pot):
    a, b = arg_theta_b_dispersion_relation_start(args, freq, Omega, K_d_mean_s)
    Int_a = integrate.trapezoid(a, x=freq.theta_b, axis=-1).reshape(np.shape(Omega))
    Int_b = integrate.trapezoid(b, x=freq.theta_b, axis=-1).reshape(np.shape(Omega))
    electron_start = ((Omega/K_d_mean_s + 1.5*omega_star - p.A_N)*Int_a - omega_star*Omega*Int_b)*K_d_mean_s
    ion = ion_term(args, D_pot, k_theta_rho_i_s)
    ion_temp = ion_term_temp(args, D_pot, k_theta_rho_i_s) if p.A_T_ion != 0. else 0.
    ions = -p.Te_over_Ti*ion - p.A_N*ion/(Omega/K_d_mean_s) + p.A_T_ion*ion_temp/(Omega/K_d_mean_s)
    return ions + adiabatic_term(args, D_pot) - omega_star*f_t_s*K_d_mean_s + electron_start

############################### FIND ROOTS ####################################

def Find_Omega_guess(args, freq, omega_star, omega_R, omega_I, K_d_mean_s, f_t_s, k_theta_rho_i_s, D_pot):
    omega = np.add.outer(1j*omega_I, omega_R)
    Dom = dispersion_relation_start(omega, args, freq, omega_star, K_d_mean_s, f_t_s, k_theta_rho_i_s, D_pot)
    epsilon_Dom = p.epsilon_Dom
    score = epsilon_Dom/(np.abs(Dom)**2 + epsilon_Dom**2)
    index = np.unravel_index(np.nanargmax(score), score.shape)
    return omega[index]


def Find_root_general(args, freq, omega_star, omega_guess, C_s, nu_0, k_theta_rho_i_s, D_pot, D_W):
    params = (args, freq, omega_star, C_s, nu_0, k_theta_rho_i_s, D_pot, D_W)
    t0 = time.perf_counter()
    root = optimize.newton(dispersion_relation, omega_guess, fprime=derivative_dispersion_relation,
                           args=params, tol=p.tolerance)
    if LOG_NEWTON:
        run_log('NEWTON', f'done in {time.perf_counter()-t0:.1f}s, omega={root}')
    return root

#################################### COMPUTE j.E ###########################

def compute_pd(args, freq, omega, A_T, k, D, nu_0, output):

    """Compute and save Pd for velocity-space diagnostics."""
    if nu_0 != 0.:
        raise ValueError('Pd diagnostic is collisionless only')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    theta = freq.theta_b
    energy = np.linspace(0.1, 10., p.PD_N_ENERGY)
    lam = it.lambda_func(args, theta)
    dl = g.derR_func(args, theta) / g.R_func(args, 0.)
    C = it.C_func(args, k)
    K = C * theta**2
    A = D * theta**2
    weight = dl / freq.Omega_b * np.exp(-A)
    E = energy[:, None]
    drive = p.A_N + A_T * (E - 1.5)
    drift = E * freq.Omega_d
    S = (weight * np.sqrt(E) * np.exp(-E)* (drift - drive) / (drift - omega)
        * np.abs(W_function(E, K, A))**2)
    pd = 2. * (omega.imag * S.real+ omega.real * S.imag)
    np.savez_compressed(output/'Pd.npz', energy=energy, lambda_b=lam, dlambda_dtheta=dl, Pd=pd, omega=omega, k=k, A_T=A_T, D=D, delta=g.delta_s, eq=args.eq)
    run_log("PD", f"Saved Pd | {output}")


