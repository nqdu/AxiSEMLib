"""Standard-linear-solid constitutive reconstruction for AxiSEM databases.

The solver stores one Q-independent set of SLS frequencies and amplitudes.
At each solid point the amplitudes are divided by Q and corrected with the
closed-form recursion from ``visco_derivations.pdf``.  AxiSEM itself keeps its
historical first-order correction; post-processing deliberately uses the more
accurate recursion requested for :class:`axisemlib.database.AxiBasicDB`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SLSModel:
    """Q-independent generalized-SLS definition stored in a database."""

    f_min: float
    f_max: float
    f_reference: float
    frequencies: np.ndarray
    basic_coefficients: np.ndarray

    def __post_init__(self) -> None:
        frequencies = np.asarray(self.frequencies, dtype=float)
        coefficients = np.asarray(self.basic_coefficients, dtype=float)
        if frequencies.ndim != 1 or coefficients.ndim != 1:
            raise ValueError("SLS frequencies and coefficients must be one-dimensional")
        if len(frequencies) == 0 or len(frequencies) != len(coefficients):
            raise ValueError("SLS frequencies and coefficients must have equal nonzero length")
        if not np.all(np.isfinite(frequencies)) or np.any(frequencies <= 0.0):
            raise ValueError("SLS frequencies must be finite and positive")
        if not np.all(np.diff(frequencies) > 0.0):
            raise ValueError("SLS frequencies must be strictly increasing")
        if not np.all(np.isfinite(coefficients)) or np.any(coefficients <= 0.0):
            raise ValueError("SLS basic coefficients must be finite and positive")
        if not (0.0 < self.f_min < self.f_max) or self.f_reference <= 0.0:
            raise ValueError("Invalid SLS frequency metadata")
        object.__setattr__(self, "frequencies", frequencies)
        object.__setattr__(self, "basic_coefficients", coefficients)

    @property
    def n_sls(self) -> int:
        return len(self.frequencies)

    @property
    def angular_frequencies(self) -> np.ndarray:
        return 2.0 * np.pi * self.frequencies


def exact_corrected_coefficients(basic_coefficients: np.ndarray,
                                 quality_factor: np.ndarray | float) -> np.ndarray:
    """Return accurately corrected SLS amplitudes for one or more Q values.

    This is the ``exact`` modulus branch in :func:`fit_sls.correct_tau`:

    ``delta[0] = 1 / (1 - tau[0]/2)`` and
    ``delta[p] = delta[p-1] (1 + tau[p-1]/2)/(1 - tau[p]/2)``.
    """
    basic = np.asarray(basic_coefficients, dtype=float)
    q = np.asarray(quality_factor, dtype=float)
    if np.any(~np.isfinite(q)) or np.any(q <= 0.0):
        raise ValueError("Quality factors must be finite and positive")

    tau0 = q[..., None] ** -1 * basic
    denominator = 1.0 - 0.5 * tau0
    if np.any(denominator <= 0.0):
        raise ValueError("Q is too small for the SLS correction")

    delta = np.empty_like(tau0)
    delta[..., 0] = 1.0 / denominator[..., 0]
    for mechanism in range(1, basic.size):
        delta[..., mechanism] = (
            delta[..., mechanism - 1]
            * (1.0 + 0.5 * tau0[..., mechanism - 1])
            / denominator[..., mechanism]
        )
    return tau0 * delta


def _modulus_parameters(modulus_reference: np.ndarray,
                        quality_factor: np.ndarray,
                        model: SLSModel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return unrelaxed modulus, loss scale, and normalized SLS weights."""
    modulus_reference = np.asarray(modulus_reference, dtype=float)
    quality_factor = np.broadcast_to(np.asarray(quality_factor, dtype=float),
                                     modulus_reference.shape)
    tau = exact_corrected_coefficients(model.basic_coefficients, quality_factor)
    tau_sum = tau.sum(axis=-1)
    weights = tau / tau_sum[..., None]

    omega = model.angular_frequencies
    omega_center = 2.0 * np.pi * np.sqrt(model.f_min * model.f_max)
    omega_reference = 2.0 * np.pi * model.f_reference
    modulus_center = modulus_reference * (
        1.0 + 2.0 / (np.pi * quality_factor)
        * np.log(omega_center / omega_reference)
    )
    low_frequency_fraction = (
        tau * (omega * omega / (omega_center * omega_center + omega * omega))
    ).sum(axis=-1) / tau_sum
    loss_scale = modulus_center / (1.0 / tau_sum + 1.0 - low_frequency_fraction)
    modulus_unrelaxed = modulus_center + loss_scale * low_frequency_fraction
    return modulus_unrelaxed, loss_scale, weights


def _memory_correction(signal: np.ndarray, loss_scale: np.ndarray,
                       weights: np.ndarray, omega: np.ndarray,
                       time_step: float) -> np.ndarray:
    """Integrate AxiSEM's stress-like memory variables over sampled signals."""
    signal = np.asarray(signal, dtype=float)
    spatial_shape = signal.shape[:-1]
    nt = signal.shape[-1]
    n_sls = len(omega)
    flat_signal = signal.reshape((-1, nt))
    flat_scale = np.broadcast_to(loss_scale, spatial_shape).reshape(-1)
    flat_weights = np.broadcast_to(weights, spatial_shape + (n_sls,)).reshape((-1, n_sls))

    eta = omega * time_step
    decay = np.exp(-eta)
    old_factor = (1.0 - decay) / eta - decay
    new_factor = (decay - 1.0) / eta + 1.0
    source_scale = flat_scale[:, None] * flat_weights

    memory = np.zeros((flat_signal.shape[0], n_sls), dtype=float)
    correction = np.zeros_like(flat_signal)
    for it in range(1, nt):
        memory = (decay * memory
                  + source_scale * (old_factor * flat_signal[:, it - 1, None]
                                    + new_factor * flat_signal[:, it, None]))
        correction[:, it] = memory.sum(axis=1)
    return correction.reshape(signal.shape)


def _elastic_stress(strain: np.ndarray, xlambda: np.ndarray, xmu: np.ndarray,
                    xxi: np.ndarray, xphi: np.ndarray, xeta: np.ndarray,
                    theta: np.ndarray) -> np.ndarray:
    """Apply AxiSEM's transversely isotropic instantaneous stiffness tensor."""
    from .utils import c_ijkl_ani

    c11 = c_ijkl_ani(xlambda, xmu, xxi, xphi, xeta, theta, 0., 1, 1, 1, 1)[..., None]
    c12 = c_ijkl_ani(xlambda, xmu, xxi, xphi, xeta, theta, 0., 1, 1, 2, 2)[..., None]
    c13 = c_ijkl_ani(xlambda, xmu, xxi, xphi, xeta, theta, 0., 1, 1, 3, 3)[..., None]
    c15 = c_ijkl_ani(xlambda, xmu, xxi, xphi, xeta, theta, 0., 1, 1, 3, 1)[..., None]
    c22 = c_ijkl_ani(xlambda, xmu, xxi, xphi, xeta, theta, 0., 2, 2, 2, 2)[..., None]
    c23 = c_ijkl_ani(xlambda, xmu, xxi, xphi, xeta, theta, 0., 2, 2, 3, 3)[..., None]
    c25 = c_ijkl_ani(xlambda, xmu, xxi, xphi, xeta, theta, 0., 2, 2, 3, 1)[..., None]
    c33 = c_ijkl_ani(xlambda, xmu, xxi, xphi, xeta, theta, 0., 3, 3, 3, 3)[..., None]
    c35 = c_ijkl_ani(xlambda, xmu, xxi, xphi, xeta, theta, 0., 3, 3, 3, 1)[..., None]
    c44 = c_ijkl_ani(xlambda, xmu, xxi, xphi, xeta, theta, 0., 2, 3, 2, 3)[..., None]
    c46 = c_ijkl_ani(xlambda, xmu, xxi, xphi, xeta, theta, 0., 2, 3, 1, 2)[..., None]
    c55 = c_ijkl_ani(xlambda, xmu, xxi, xphi, xeta, theta, 0., 3, 1, 3, 1)[..., None]
    c66 = c_ijkl_ani(xlambda, xmu, xxi, xphi, xeta, theta, 0., 1, 2, 1, 2)[..., None]

    engineering = strain.copy()
    engineering[3:6] *= 2.0
    stress = np.zeros_like(engineering)
    stress[0] = c11*engineering[0] + c12*engineering[1] + c15*engineering[4] + c13*engineering[2]
    stress[1] = c12*engineering[0] + c22*engineering[1] + c25*engineering[4] + c23*engineering[2]
    stress[2] = c13*engineering[0] + c23*engineering[1] + c35*engineering[4] + c33*engineering[2]
    stress[3] = c46*engineering[5] + c44*engineering[3]
    stress[4] = c15*engineering[0] + c25*engineering[1] + c55*engineering[4] + c35*engineering[2]
    stress[5] = c66*engineering[5] + c46*engineering[3]
    return stress


def elastic_stress(strain: np.ndarray, xlambda: np.ndarray, xmu: np.ndarray,
                   xxi: np.ndarray, xphi: np.ndarray, xeta: np.ndarray,
                   theta: np.ndarray) -> np.ndarray:
    """Public elastic constitutive helper used for legacy databases."""
    return _elastic_stress(strain, xlambda, xmu, xxi, xphi, xeta, theta)


def viscoelastic_stress(strain: np.ndarray, xlambda: np.ndarray, xmu: np.ndarray,
                        xxi: np.ndarray, xphi: np.ndarray, xeta: np.ndarray,
                        theta: np.ndarray, q_kappa: np.ndarray, q_mu: np.ndarray,
                        model: SLSModel, time_step: float) -> np.ndarray:
    """Reconstruct solid stress using bulk and shear SLS memory variables."""
    if time_step <= 0.0:
        raise ValueError("The wavefield sampling interval must be positive")
    kappa_reference = xlambda + (2.0 / 3.0) * xmu
    mu_unrelaxed, mu_loss, mu_weights = _modulus_parameters(xmu, q_mu, model)
    kappa_unrelaxed, kappa_loss, kappa_weights = _modulus_parameters(
        kappa_reference, q_kappa, model)
    lambda_unrelaxed = kappa_unrelaxed - (2.0 / 3.0) * mu_unrelaxed

    stress = _elastic_stress(strain, lambda_unrelaxed, mu_unrelaxed,
                             xxi, xphi, xeta, theta)
    trace = strain[0] + strain[1] + strain[2]
    bulk_memory = _memory_correction(trace, kappa_loss, kappa_weights,
                                     model.angular_frequencies, time_step)
    for component in range(3):
        deviator = 2.0 * (strain[component] - trace / 3.0)
        stress[component] -= bulk_memory + _memory_correction(
            deviator, mu_loss, mu_weights, model.angular_frequencies, time_step)
    for component in range(3, 6):
        stress[component] -= _memory_correction(
            2.0 * strain[component], mu_loss, mu_weights,
            model.angular_frequencies, time_step)
    return stress
