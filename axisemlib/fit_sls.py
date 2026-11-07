#!/usr/bin/env python3
"""
Fit generalized-SLS (standard linear solid) coefficients tau_p, omega_p to a
constant-Q target, following van Driel & Nissen-Meyer (2014).

Workflow
--------
1. OPTIMIZATION on the *linearized* ('tau-method') relation, their eq. (21) --
   the numerator of eq. (7) only:

       Q^-1_lin(w) = sum_p tau_p * x_p / (1 + x_p^2),      x_p = w / w_p

   Both tau_p and omega_p are inverted for by simulated annealing
   (scipy.optimize.dual_annealing), minimizing the frequency-weighted log-l2
   misfit of their eq. (18).

   Because tau_p enters linearly, tau_p is strictly proportional to 1/Q: with
   the substitution tau_p = u_p / Q the misfit is *independent of Q*.  The
   optimization therefore has to be run only ONCE for a given band and N; the
   coefficients for any Q follow by rescaling.

2. CORRECTION of the coefficients for the denominator that the linearization
   dropped, via the recursion of their eq. (24):

       delta_0     = 1 + tau_0 / 2
       delta_{n+1} = delta_n + (delta_n - 1/2) * tau_n + tau_{n+1} / 2
       tau'_p      = delta_p * tau_p

   (the printed eq. (24) reads '+ tau_{n+1}'; the factor 1/2 is required for
   consistency -- see --correction exact for the un-linearized version,

       delta_0     = 1 / (1 - tau_0 / 2)
       delta_{n+1} = delta_n * (1 + tau_n/2) / (1 - tau_{n+1}/2)      )

   This step is O(N) per grid point, so the 2N coefficients are stored once
   for the whole model rather than per grid point.

3. EVALUATION with the exact eq. (7) (numerator AND denominator) applied to
   the corrected tau'_p.  This is the Q the wave-propagation code actually
   sees, and it is what is plotted.

Misfit note: eq. (18) is printed as [ln(Q_target) / ln(Q_ls)]^2, which taken
literally is degenerate (driven to zero by tau_p -> 0).  The text calls it the
log-l2 norm, so ln(Q_target / Q_ls) is used here; --literal-misfit reproduces
the printed form.

Modulus or compliance (--fit)
-----------------------------
--fit modulus (default) fits the complex modulus M(omega) as above, the form
docs/theory/CPML.pdf sec. 6 uses and the form the elastic solver implements
(attenuation_table.cpp, compute_q_sls_model).

--fit compliance instead fits J = M^-1, the viscoacoustic formulation of that
document's sec. 7.  There (7.4) divides the wave equation by M so that the
material property appears only as a zeroth-order coefficient -- no derivative of
J is ever taken, so J in L^inf suffices and discontinuous media need no
smoothing.  Its SLS model, eq. (7.5)-(7.6), is

    J(w) = J_R [ 1 - sum_p a_p * iw/(w_p + iw) ],   w_p = 1/tau_eps^p,
                                                    a_p = (1 - tau_sig^p/tau_eps^p)/N

i.e. the same Debye series with the opposite sign, because J must FALL over the
band where M rises.  With Q^-1 = -Im J / Re J, eq. (7.8),

    Q^-1(w) = [ sum_p a_p y/(1+y^2) ] / [ 1 - sum_p a_p y^2/(1+y^2) ],  y = w/w_p

-- the SAME numerator as the modulus form, and a denominator whose sign flips.
Three consequences:

  * step 1 is an identical optimization problem, so tau_p * Q stays Q-independent
    and both modes return the same u_p for the same seed;
  * the correction of step 2 flips sign with it (see correct_tau);
  * (7.7) adds J_U = J_R (1 - sum_p a_p) > 0, i.e. sum_p a_p < 1.  The paper notes
    this holds automatically for tau_eps > tau_sig, and it does here too: the
    'exact' correction telescopes to sum_p tau'_p = 1 - delta_N (1 - tau_N/2) < 1.
    Only --correction none/recursion can violate it, so the check is kept.

The two modes parametrize DIFFERENT functional forms.  Coefficients from
--fit compliance are meant for a solver written against (7.5)/(7.13); do not
paste them where modulus coefficients are expected.

Usage
-----
    axisemlib fit-attenuation --fmin 0.01 --fmax 10 --nf 100 --Q 20 --N 5 --seed 1
    fit-attenuation --fmin 0.01 --fmax 10 --Q 20 --N 5 --seed 1 --fit compliance
    python fit_sls.py --fmin 0.01 --fmax 10 --nf 100 --Q 20 --N 5 --seed 1
    python fit_sls.py --fmin 0.01 --fmax 10 --fref 1 --N 5 --Q 100 \
        --sls-out external_sls_coefs.dat
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
import numpy as np
from scipy.optimize import dual_annealing


# ----------------------------------------------------------------------------
# forward models
# ----------------------------------------------------------------------------
def q_linear(omega, tau, omega_p):
    """Linearized ('tau-method') Q, eq. (21): numerator of eq. (7) only."""
    x = omega[:, None] / np.asarray(omega_p)[None, :]
    qinv = (x / (1.0 + x * x)) @ tau
    with np.errstate(divide="ignore"):
        return np.where(qinv > 0.0, 1.0 / np.where(qinv > 0.0, qinv, 1.0), np.inf)


# The modulus and compliance forms differ by exactly one sign, in the denominator
# of Q^-1 and in the real part of the response.  Everything downstream threads
# this through rather than branching.
_SIGN = {"modulus": +1.0, "compliance": -1.0}


def q_sls(omega, tau, omega_p, kind="modulus"):
    """Exact Q of a generalized SLS: eq. (7) for the modulus, (7.8) for J.

    Returns inf where the coefficients are unphysical -- a non-positive
    numerator, or (compliance only) a denominator driven negative by
    sum tau_p >= 1 -- so the misfit rejects them instead of fitting a
    negative-Q medium.
    """
    s = _SIGN[kind]
    x = omega[:, None] / np.asarray(omega_p)[None, :]
    x2 = x * x
    num = (x / (1.0 + x2)) @ tau
    den = 1.0 + s * ((x2 / (1.0 + x2)) @ tau)
    bad = (num <= 0.0) | (den <= 0.0)
    if np.any(bad):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(bad, np.inf, den / np.where(bad, 1.0, num))
    return den / num


def modulus_sls(omega, tau, omega_p, m_relaxed=1.0):
    """Complex modulus M(omega), normalized to the relaxed modulus M_R."""
    x = omega[:, None] / np.asarray(omega_p)[None, :]
    x2 = x * x
    return m_relaxed * (1.0 + (x2 / (1.0 + x2)) @ tau
                        + 1j * ((x / (1.0 + x2)) @ tau))


def compliance_sls(omega, tau, omega_p, j_relaxed=1.0):
    """Complex compliance J(omega) of eq. (7.5), normalized to J_R = J(0).

    J/J_R = 1 - sum_p a_p iy/(1+iy) = 1 - sum a_p y^2/(1+y^2) - i sum a_p y/(1+y^2),
    so Re J falls from J_R to J_U = J_R (1 - sum a_p), eq. (7.7), and Im J < 0.
    """
    x = omega[:, None] / np.asarray(omega_p)[None, :]
    x2 = x * x
    return j_relaxed * (1.0 - (x2 / (1.0 + x2)) @ tau
                        - 1j * ((x / (1.0 + x2)) @ tau))


def response_sls(omega, tau, omega_p, kind="modulus"):
    """M(omega)/M_R or J(omega)/J_R, whichever `kind` selects."""
    return (modulus_sls(omega, tau, omega_p) if kind == "modulus"
            else compliance_sls(omega, tau, omega_p))


# ----------------------------------------------------------------------------
# correction of the linearized coefficients (eq. 24)
# ----------------------------------------------------------------------------
def correct_tau(tau, scheme="recursion", kind="modulus"):
    """Correct linearized coefficients for the denominator of Q^-1.

    `tau` must be ordered by increasing relaxation frequency.

    Matching the exact Q^-1 to the linearized one at each w = w_n, and using that
    widely separated mechanisms contribute tau_p to the denominator sum for p < n,
    tau_n/2 for p = n and ~0 for p > n, gives

        delta_n (1 - s tau_n/2) = 1 + s sum_{p<n} delta_p tau_p,    s = +-1

    with s = +1 for the modulus and s = -1 for the compliance, eq. (7.8).  The
    modulus branch is therefore unchanged from van Driel & Nissen-Meyer; the
    compliance branch is its sign-flipped twin, and is the better conditioned of
    the two -- its 1/(1 + tau_0/2) cannot blow up, whereas the modulus
    1/(1 - tau_0/2) diverges as tau_0 -> 2.

    scheme : 'recursion' -- eq. (24) of van Driel & Nissen-Meyer (2014)
             'exact'     -- same matching condition without linearizing the
                            self-term; marginally more accurate, same cost
             'none'      -- return tau unchanged (pure tau-method)
    """
    tau = np.asarray(tau, dtype=float)
    if scheme == "none":
        return tau.copy(), np.ones_like(tau)

    s = _SIGN[kind]
    n_mech = tau.size
    delta = np.empty(n_mech)

    if scheme == "recursion":
        delta[0] = 1.0 + s * 0.5 * tau[0]
        for n in range(n_mech - 1):
            delta[n + 1] = delta[n] + s * ((delta[n] - 0.5) * tau[n]
                                           + 0.5 * tau[n + 1])
    elif scheme == "exact":
        delta[0] = 1.0 / (1.0 - s * 0.5 * tau[0])
        for n in range(n_mech - 1):
            delta[n + 1] = (delta[n] * (1.0 + s * 0.5 * tau[n])
                            / (1.0 - s * 0.5 * tau[n + 1]))
    else:
        raise ValueError(f"unknown correction scheme '{scheme}'")

    return delta * tau, delta


# ----------------------------------------------------------------------------
# misfit
# ----------------------------------------------------------------------------
def _weights(omega, kind):
    if kind == "linear":
        w = omega.copy()          # w(omega) = omega, van Driel & Nissen-Meyer
    elif kind == "uniform":
        w = np.ones_like(omega)   # w(omega) = 1, most other authors
    else:
        raise ValueError(f"unknown weighting '{kind}'")
    return w / w.sum()


def log_misfit(q_model, q_target, w, literal=False):
    """Weighted log-l2 misfit, eq. (18)."""
    if np.any(~np.isfinite(q_model)) or np.any(q_model <= 0.0):
        return 1e6
    r = (np.log(q_target) / np.log(q_model) if literal
         else np.log(q_target / q_model))
    return float(np.sum(w * r * r))


# ----------------------------------------------------------------------------
# inversion
# ----------------------------------------------------------------------------
def fit_sls(q_target, fmin, fmax, nfsamp, n_mech=3, weighting="linear",
            correction="recursion", tau_max_scaled=10.0, pad_decades=0.3,
            min_sep=None, maxiter=2000, seed=None, literal=False, verbose=True,
            kind="modulus"):
    """Fit tau_p, omega_p for a constant Q over [fmin, fmax].

    kind : 'modulus'    -- fit M(omega), eq. (7); the form the elastic solver uses
           'compliance' -- fit J = M^-1, eq. (7.5)/(7.8) of docs/theory/CPML.pdf,
                           the viscoacoustic formulation.  In this mode `tau` is
                           the a_p of (7.6).

    Returns a dict with the linearized coefficients `tau_lin`, the corrected
    ones `tau`, the correction factors `delta`, `omega_p`, `f_p`, `kind`,
    `tau_sum` = sum_p tau_p, and the log-l2 errors of the linearized fit and of
    the final (corrected, exact) Q.
    """
    if kind not in _SIGN:
        raise ValueError(f"unknown kind '{kind}'")
    fsamp = np.logspace(np.log10(fmin), np.log10(fmax), nfsamp)
    omega = 2.0 * np.pi * fsamp
    w = _weights(omega, weighting)

    lo = np.log10(fmin) - pad_decades
    hi = np.log10(fmax) + pad_decades
    span = hi - lo
    if min_sep is None:                       # adaptive default: half of the
        min_sep = 0.5 * span / max(n_mech - 1, 1)   # even log-spacing
    free = span - (n_mech - 1) * min_sep
    if free <= 0.0:
        raise ValueError("min_sep too large for this band and number of "
                         "mechanisms; reduce --min-sep or --N")

    # Frequencies are parametrized by z in [0, 1]^N: sorting them and adding
    # p * min_sep enforces both the ordering (removing the N! permutation
    # degeneracy) and a minimum separation, without which annealing happily
    # stacks several mechanisms on one frequency -- and the correction (24)
    # assumes widely spaced omega_p in the first place.
    bounds = [(0.0, 1.0)] * n_mech + [(0.0, tau_max_scaled)] * n_mech

    def unpack(x):
        z = np.sort(np.asarray(x[:n_mech]))
        f_p = 10.0 ** (lo + z * free + np.arange(n_mech) * min_sep)
        tau = np.asarray(x[n_mech:]) / q_target
        return tau, 2.0 * np.pi * f_p

    def objective(x):
        tau, omega_pp = unpack(x)
        # step 1: misfit of the LINEARIZED model only
        return log_misfit(q_linear(omega, tau, omega_pp), q_target, w, literal)

    res = dual_annealing(objective, bounds, maxiter=maxiter, seed=seed)
    tau_lin, omega_p = unpack(res.x)

    # step 2: correct the coefficients
    tau, delta = correct_tau(tau_lin, scheme=correction, kind=kind)

    # step 3: evaluate with the exact relation
    eps_lin = np.sqrt(log_misfit(q_sls(omega, tau_lin, omega_p, kind), q_target, w))
    eps = np.sqrt(log_misfit(q_sls(omega, tau, omega_p, kind), q_target, w))

    tau_sum = float(np.sum(tau))

    if verbose:
        sym = "a_p" if kind == "compliance" else "tau_p"
        print(f"quantity fitted             : "
              + ("compliance J = M^-1, Q^-1 = -Im J / Re J  (7.5)-(7.8)"
                 if kind == "compliance" else
                 "modulus M, Q^-1 = Im M / Re M  (eq. 7)"))
        print(f"target Q                    : {q_target:g}")
        print(f"band                        : {fmin:g} - {fmax:g} Hz "
              f"({np.log10(fmax / fmin):.2f} decades, {nfsamp} samples)")
        print(f"mechanisms                  : {n_mech}")
        print(f"correction                  : {correction}")
        print(f"min. separation of omega_p  : {min_sep:.3f} decades")
        # log_misfit returns the 1e6 sentinel when the model Q is non-finite or
        # non-positive; report that as what it is rather than as a percentage
        def _err(e):
            return ("unphysical (Q non-positive somewhere in the band)"
                    if e >= 999.0 else f"{100 * e:.3f} %")
        print(f"log-l2 err, uncorrected     : {_err(eps_lin)}")
        print(f"log-l2 err, corrected       : {_err(eps)}")
        if kind == "compliance":
            # (7.7): J_U = J_R (1 - sum a_p) = 1/kappa_U must stay positive
            print(f"sum {sym} (must be < 1)      : {tau_sum:.6f}")
            print(f"J_U / J_R = 1 - sum {sym}    : {1.0 - tau_sum:.6f}")
        print(f"\n{'p':>3} {'f_p [Hz]':>14} {'omega_p [rad/s]':>16} "
              f"{sym:>14} {sym + ' * Q':>11} {'delta_p':>9}")
        for p in range(n_mech):
            print(f"{p:>3} {omega_p[p] / (2 * np.pi):14.6e} {omega_p[p]:16.6e} "
                  f"{tau[p]:14.6e} {tau[p] * q_target:11.6f} {delta[p]:9.4f}")
        print(f"\n({sym} * Q of the LINEARIZED fit is independent of Q -- store "
              "these\n and rescale + re-correct for every value of Q in the model:)")
        print(" u_p = tau_lin_p * Q =",
              np.array2string(tau_lin * q_target, precision=6))

    if kind == "compliance" and tau_sum >= 1.0:
        raise ValueError(
            f"sum a_p = {tau_sum:.4f} >= 1 violates (7.7): the unrelaxed "
            f"compliance J_U = J_R(1 - sum a_p) would be non-positive and J(w) "
            f"crosses zero in the band. The 'exact' correction cannot produce "
            f"this; with --correction {correction} it means Q = {q_target:g} is "
            f"below what {n_mech} mechanisms can represent. Increase --N or --Q.")

    # ------------------------------------------------------------------
    # ready-to-paste config.yaml block
    #
    # What goes in tau_sls is the LINEARIZED coefficient scaled to Q = 1,
    # u_p = tau_lin_p * Q -- NOT the corrected tau_p reported above.
    # create_databases stores the list as tau_ref_sls and the database then
    # calls get_sls_model(), which itself does tau_p^(0) = tau'_p / Q followed
    # by the delta recursion of eq. (6.43). Pasting the corrected values would
    # apply that correction twice.
    # ------------------------------------------------------------------
    # Both conventions are emitted POSITIVE: tau'_p for the modulus, a_p of
    # (7.6) for the compliance.  The sign that maps one series onto the other
    # (tau_p -> -a_p) is applied inside set_sls_model, selected by its
    # is_modulus flag, rather than being baked into the stored numbers -- so a
    # config list is always the physical coefficient, and which convention it
    # obeys is decided by the material it sits under.
    key = "fluid" if kind == "compliance" else "solid"
    fmt = lambda v: "[" + ", ".join(f"{x:.10g}" for x in v) + "]"

    print("\n# ---- paste under materials.attenuation in DATA/config.yaml ----")
    print(f"# Q = 1 reference model: the database rescales by 1/Q per grid "
          f"point and\n# applies the (6.43) correction itself, so these are the "
          f"UNCORRECTED tau'_p.")
    if kind == "compliance":
        print("# COMPLIANCE coefficients a_p of CPML.pdf (7.6). They belong "
              "under 'fluid'\n# only; set_sls_model(is_modulus=false) applies "
              "the sec. 7 signs.")
    print("    user_att: true")
    print(f"    freq_range: [{fmin:.10g}, {fmax:.10g}]")
    print(f"    {key}:")
    print(f"      w_sls:   {fmt(omega_p)}")
    print(f"      tau_sls: {fmt(tau_lin * q_target)}")
    return dict(tau=tau, tau_lin=tau_lin, delta=delta, omega_p=omega_p,
                f_p=omega_p / (2.0 * np.pi), eps=eps, eps_lin=eps_lin,
                q_target=q_target, kind=kind, tau_sum=tau_sum, result=res)


# ----------------------------------------------------------------------------
# plot
# ----------------------------------------------------------------------------
def plot_q(fit, fmin, fmax, fname="sls_fit.png", show=False):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    q_target = fit["q_target"]
    kind = fit.get("kind", "modulus")
    f = np.logspace(np.log10(0.1 * fmin), np.log10(10.0 * fmax), 2000)
    omega = 2.0 * np.pi * f

    # Exact Q, without and with the correction; plot attenuation Q^-1.
    q_unc = q_sls(omega, fit["tau_lin"], fit["omega_p"], kind)
    q_cor = q_sls(omega, fit["tau"], fit["omega_p"], kind)
    qinv_target = 1.0 / q_target
    qinv_unc = 1.0 / q_unc
    qinv_cor = 1.0 / q_cor

    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(7.5, 6.2), sharex=True,
                                   gridspec_kw=dict(hspace=0.08))

    for ax in (ax0, ax1):
        ax.axvspan(fmin, fmax, color="0.86", zorder=0, label="optimization band")
        for fp in fit["f_p"]:
            ax.axvline(fp, ls="--", lw=1.0, color="0.4", zorder=1)
        ax.set_xscale("log")
        ax.set_xlim(f[0], f[-1])
        ax.grid(alpha=0.3, which="both")

    ax0.axhline(qinv_target, color="k", lw=1.2,
                label=f"target $Q^{{-1}}$ = {qinv_target:g}")
    ax0.plot(f, qinv_unc, color="tab:blue", lw=1.6,
             label=f"linearized, $\\epsilon$ = {100 * fit['eps_lin']:.2f} %")
    ax0.plot(f, qinv_cor, color="crimson", lw=1.8,
             label=f"corrected, $\\epsilon$ = {100 * fit['eps']:.2f} %")
    ax0.set_ylim(0.7 * qinv_target, 1.45 * qinv_target)
    ax0.set_ylabel("attenuation $Q^{-1}$")
    ax0.legend(loc="upper left", fontsize=9, framealpha=0.9,
               title=f"$N$ = {len(fit['tau'])}, {kind} fit", title_fontsize=9)

    band = (f >= fmin) & (f <= fmax)
    ax1.axhline(0.0, color="k", lw=1.2)
    ax1.plot(f, 100.0 * (qinv_unc / qinv_target - 1.0),
             color="tab:blue", lw=1.6)
    ax1.plot(f, 100.0 * (qinv_cor / qinv_target - 1.0),
             color="crimson", lw=1.8)
    rel = 100.0 * (qinv_unc[band] / qinv_target - 1.0)
    rel = rel[np.isfinite(rel)]
    m = max(np.percentile(np.abs(rel), 98) if rel.size else 1e-3, 1e-3)
    ax1.set_ylim(-2.0 * m, 2.0 * m)
    ax1.set_ylabel("relative error of $Q^{-1}$ / %")
    ax1.set_xlabel("frequency / Hz")

    fig.savefig(fname, dpi=150, bbox_inches="tight")
    print(f"\nfigure written to {fname}")
    if show:
        plt.show()
    return fig


def write_axisem_sls(fit, fmin, fmax, f_reference, filename):
    """Write Q-independent modulus coefficients for AxiSEM/AxiBasicDB."""
    if fit.get("kind", "modulus") != "modulus":
        raise ValueError("AxiSEM external SLS files require a modulus fit")
    basic = fit["tau_lin"] * fit["q_target"]
    path = Path(filename)
    with path.open("w") as stream:
        stream.write("# Q-independent generalized-SLS coefficients for AxiSEM\n")
        stream.write(f"F_MIN {fmin:.17g}\n")
        stream.write(f"F_MAX {fmax:.17g}\n")
        stream.write(f"NR_LIN_SOLIDS {len(basic)}\n")
        stream.write(f"F_REFERENCE {f_reference:.17g}\n")
        stream.write("# frequency_hz basic_coefficient\n")
        for frequency, coefficient in zip(fit["f_p"], basic):
            stream.write(f"{frequency:.17g} {coefficient:.17g}\n")
    print(f"AxiSEM SLS coefficients written to {path}")


# ----------------------------------------------------------------------------
def add_arguments(p: argparse.ArgumentParser) -> None:
    """Add generalized-SLS fitting options to an argument parser."""
    p.add_argument("--fmin", type=float, required=True, help="lower band limit [Hz]")
    p.add_argument("--fmax", type=float, required=True, help="upper band limit [Hz]")
    p.add_argument("--nf", type=int, default=100,
                   help="number of log-spaced frequency samples in the misfit")
    p.add_argument("--Q", type=float, default=50.0, help="target (constant) Q")
    p.add_argument("--N", type=int, default=5, help="number of SLS mechanisms")
    p.add_argument("--fit", choices=["modulus", "compliance"], default="modulus",
                   help="quantity the SLS series represents: the complex modulus "
                        "M (default, eq. 7 -- what the elastic solver implements), "
                        "or the compliance J = M^-1 of the viscoacoustic "
                        "formulation, CPML.pdf (7.5)/(7.8)")
    p.add_argument("--correction", choices=["recursion", "exact", "none"],
                   default="exact", help="correction applied to the "
                   "linearized coefficients")
    p.add_argument("--weighting", choices=["linear", "uniform"], default="linear",
                   help="frequency weighting w(omega) in the misfit")
    p.add_argument("--maxiter", type=int, default=2000, help="dual_annealing maxiter")
    p.add_argument("--seed", type=int, default=None, help="RNG seed")
    p.add_argument("--tau-max-scaled", type=float, default=10.0,
                   help="upper bound on tau_p * Q")
    p.add_argument("--pad-decades", type=float, default=0.3,
                   help="how far outside the band omega_p may move")
    p.add_argument("--min-sep", type=float, default=None,
                   help="minimum separation of the omega_p in decades "
                        "(default: half the even log-spacing)")
    p.add_argument("--literal-misfit", action="store_true",
                   help="use eq. (18) exactly as printed (degenerate; for testing)")
    p.add_argument("--out", default="sls_fit.png", help="output figure")
    p.add_argument("--sls-out", default=None,
                   help="write Q-independent modulus coefficients for AxiSEM")
    p.add_argument("--fref", type=float, default=1.0,
                   help="velocity-model reference frequency written to --sls-out [Hz]")
    p.add_argument(
        "--show", action="store_true",
        help="display the diagnostic fit plot interactively (also written to --out)",
    )


def run_from_args(a: argparse.Namespace, p: argparse.ArgumentParser) -> int:
    """Validate parsed CLI arguments, fit the model, and write requested outputs."""

    if a.fmax <= a.fmin:
        p.error("--fmax must be larger than --fmin")
    if a.fref <= 0.0:
        p.error("--fref must be positive")
    if a.sls_out and a.fit != "modulus":
        p.error("--sls-out is only valid with --fit modulus")

    fit = fit_sls(a.Q, a.fmin, a.fmax, a.nf, n_mech=a.N, weighting=a.weighting,
                  correction=a.correction, tau_max_scaled=a.tau_max_scaled,
                  pad_decades=a.pad_decades, min_sep=a.min_sep,
                  maxiter=a.maxiter, seed=a.seed,
                  literal=a.literal_misfit, kind=a.fit)
    plot_q(fit, a.fmin, a.fmax, fname=a.out, show=a.show)
    if a.sls_out:
        write_axisem_sls(fit, a.fmin, a.fmax, a.fref, a.sls_out)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the standalone ``fit-attenuation`` command."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(p)
    return run_from_args(p.parse_args(argv), p)


if __name__ == "__main__":
    raise SystemExit(main())
