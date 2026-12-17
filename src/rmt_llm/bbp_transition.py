"""
BBP Phase Transition — Signal eigenvalue emergence from the random bulk.

For a rank-1 spiked covariance matrix Sigma = sigma^2 * I + theta * v v^T
(the largest eigenvalue of a spiked covariance matrix), the transition
follows the Baik-Ben Arous-Peche (BBP) result. With q = N/T the aspect ratio
and phi = theta / sigma^2 the spike strength relative to the noise:

  - Subcritical (phi <= sqrt(q)): lambda_max -> lambda_+ = sigma^2 (1 + sqrt(q))^2
  - Supercritical (phi > sqrt(q)):  lambda_max -> sigma^2 (1 + phi)(1 + q/phi)

Written in terms of the population spike amplitude theta the supercritical
branch is (sigma^2 + theta) * (1 + q * sigma^2 / theta), and the threshold is
theta_c = sigma^2 * sqrt(q) — for the unit-variance case (sigma^2 = 1) that is
the familiar theta_c = sqrt(q).

The supercritical branch is **continuous at the threshold**: at
theta = theta_c it returns exactly the bulk edge lambda_+. The earlier
simplified branch sigma^2 * (1 + theta^2 / q) is discontinuous there — it
jumps from lambda_+ straight to 2 * sigma^2 — and does not reproduce the
classical edge. It is kept as :func:`bbp_lambda_max_legacy` for comparison
and for reproducing figures rendered before the correction.

This transition is the key marker for cognitive mode detection in LLM
activations.

References:
  - Baik, Ben Arous & Peche (2005), "Phase transition of the largest
    eigenvalue for nonnull complex sample covariance matrices", Ann. Probab.
"""

from __future__ import annotations

import numpy as np


def bbp_critical_theta(q: float, sigma2: float = 1.0) -> float:
    """Compute the critical signal strength theta_c = sigma^2 * sqrt(q).

    Parameters
    ----------
    q : float
        Aspect ratio N/T in (0, 1].
    sigma2 : float, optional
        Background variance. The unit-variance case gives the familiar
        theta_c = sqrt(q).

    Returns
    -------
    theta_c : float
        Critical signal strength.
    """
    if q <= 0 or q > 1:
        raise ValueError(f"q must be in (0, 1], got {q}")
    if sigma2 <= 0:
        raise ValueError(f"sigma2 must be positive, got {sigma2}")
    return sigma2 * np.sqrt(q)


def bbp_lambda_max(theta: float, q: float, sigma2: float = 1.0) -> float:
    """Compute the asymptotic largest eigenvalue under a rank-1 spike.

    Parameters
    ----------
    theta : float
        Population spike amplitude of Sigma = sigma^2 * I + theta * v v^T.
    q : float
        Aspect ratio N/T in (0, 1].
    sigma2 : float, optional
        Background variance.

    Returns
    -------
    lambda_max : float
        Asymptotic largest eigenvalue. Continuous at the threshold.
    """
    if q <= 0 or q > 1:
        raise ValueError(f"q must be in (0, 1], got {q}")
    if sigma2 <= 0:
        raise ValueError(f"sigma2 must be positive, got {sigma2}")
    if theta < 0:
        raise ValueError(f"theta must be non-negative, got {theta}")

    theta_c = bbp_critical_theta(q, sigma2)
    lam_plus = sigma2 * (1.0 + np.sqrt(q)) ** 2

    if theta <= theta_c:
        return lam_plus
    # sigma^2 (1 + phi)(1 + q/phi) with phi = theta / sigma^2
    return (sigma2 + theta) * (1.0 + q * sigma2 / theta)


def bbp_lambda_max_legacy(theta: float, q: float, sigma2: float = 1.0) -> float:
    """The pre-correction supercritical branch: sigma^2 * (1 + theta^2 / q).

    Kept for comparison only. It is **discontinuous** at the threshold
    (it jumps from lambda_+ to 2 * sigma^2) and does not reproduce the
    classical BBP edge, so it must not be used to score a detector.

    Parameters
    ----------
    theta : float
        Signal strength (spike magnitude).
    q : float
        Aspect ratio N/T in (0, 1].
    sigma2 : float, optional
        Background variance.

    Returns
    -------
    lambda_max : float
        Asymptotic largest eigenvalue under the legacy formula.
    """
    if q <= 0 or q > 1:
        raise ValueError(f"q must be in (0, 1], got {q}")
    theta_c = bbp_critical_theta(q, sigma2)
    lam_plus = sigma2 * (1.0 + np.sqrt(q)) ** 2
    if theta <= theta_c:
        return lam_plus
    return sigma2 * (1.0 + theta**2 / q)


def bbp_signal_separation(theta: float, q: float, sigma2: float = 1.0) -> float:
    """Compute the gap between lambda_max and the bulk edge lambda_+.

    A positive gap indicates supercritical regime (signal detected).

    Parameters
    ----------
    theta : float
        Signal strength.
    q : float
        Aspect ratio N/T in (0, 1].
    sigma2 : float, optional
        Background variance.

    Returns
    -------
    gap : float
        lambda_max - lambda_+. Positive = signal detected.
    """
    lam_max = bbp_lambda_max(theta, q, sigma2)
    lam_plus = sigma2 * (1.0 + np.sqrt(q)) ** 2
    return lam_max - lam_plus


def bbp_is_supercritical(theta: float, q: float, sigma2: float = 1.0) -> bool:
    """Check whether the BBP transition has occurred.

    Parameters
    ----------
    theta : float
        Signal strength.
    q : float
        Aspect ratio N/T in (0, 1].
    sigma2 : float, optional
        Background variance.

    Returns
    -------
    is_supercritical : bool
        True if theta > sigma^2 * sqrt(q).
    """
    return theta > bbp_critical_theta(q, sigma2)


def bbp_fluctuation_scaling(n: int, q: float) -> float:  # noqa: ARG001 (q kept for API compat)
    """Compute the fluctuation scale of lambda_max near the transition.

    In the critical regime (theta ~ theta_c), the fluctuations are of order
    N^{-1/3} (Tracy-Widom scaling). In the sub/supercritical regime, they
    are of order N^{-1/2} (Gaussian scaling).

    Parameters
    ----------
    n : int
        Matrix dimension.
    q : float
        Aspect ratio.

    Returns
    -------
    scale : float
        Fluctuation scale.
    """
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    # Tracy-Widom regime (critical)
    return n ** (-1.0 / 3.0)


def bbp_sample(
    n: int, t: int, theta: float, sigma2: float = 1.0, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Sample eigenvalues from a rank-1 spiked covariance matrix.

    Generates X = sigma * G + sqrt(theta) * v e_1^T, so that the population
    covariance is exactly Sigma = sigma^2 * I + theta * v v^T — the same
    parametrisation that :func:`bbp_lambda_max` predicts. The eigenvalues
    of M = X X^T / T are returned.

    Parameters
    ----------
    n : int
        Matrix dimension.
    t : int
        Sample size.
    theta : float
        Population spike amplitude.
    sigma2 : float, optional
        Background variance.
    rng : Generator, optional
        Random number generator.

    Returns
    -------
    eigenvalues : ndarray of shape (N,)
        Sorted eigenvalues.
    """
    if rng is None:
        rng = np.random.default_rng()
    sigma = np.sqrt(sigma2)
    X = rng.normal(0, sigma, size=(n, t))
    # Add the rank-1 spike along the first row: the outer product of the
    # row with itself contributes exactly theta to the population covariance.
    X[0, :] += np.sqrt(theta)
    M = X @ X.T / t
    eigenvalues = np.linalg.eigvalsh(M)
    return np.sort(eigenvalues)
