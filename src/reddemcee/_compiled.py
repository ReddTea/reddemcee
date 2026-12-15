"""Optional fused kernels. Importing reddemcee does not import Numba."""

from functools import lru_cache
import numpy as np


def _stretch_proposals(coords, active, complement, uniform, partners, a):
    ntemps, nactive = active.shape
    ndim = coords.shape[2]
    q = np.empty((ntemps, nactive, ndim))
    factors = np.empty((ntemps, nactive))
    for t in range(ntemps):
        for j in range(nactive):
            zz = ((a - 1.) * uniform[t, j] + 1)**2 / a
            factors[t, j] = (ndim - 1.) * np.log(zz)
            walker = active[t, j]
            partner = complement[t, partners[t, j]]
            for d in range(ndim):
                chosen = coords[t, partner, d]
                q[t, j, d] = chosen - (chosen - coords[t, walker, d]) * zz
    return q, factors


def _accept_proposals(coords, log_prob, log_like, accepted, active,
                      q, factors, new_prob, new_like, log_uniform):
    ntemps, nactive = active.shape
    for t in range(ntemps):
        for j in range(nactive):
            walker = active[t, j]
            accept = factors[t, j] + new_prob[t, j] - log_prob[t, walker] > log_uniform[t, j]
            accepted[t, walker] = accept
            if accept:
                for d in range(coords.shape[2]):
                    coords[t, walker, d] = q[t, j, d]
                log_prob[t, walker] = new_prob[t, j]
                log_like[t, walker] = new_like[t, j]


def _temperature_swaps(coords, log_prob, log_like, betas, log_uniform,
                       ascending, compute_smd, scales):
    ntemps, nwalkers, ndim = coords.shape
    counts = np.zeros(ntemps - 1)
    distances = np.zeros((ntemps - 1, nwalkers if compute_smd else 0))
    for pair in range(ntemps - 1):
        hot = pair + 1 if ascending else ntemps - 1 - pair
        cold = hot - 1
        dbeta = betas[cold] - betas[hot]
        count = 0
        for walker in range(nwalkers):
            hot_ll = log_like[hot, walker]
            cold_ll = log_like[cold, walker]
            if dbeta * (hot_ll - cold_ll) > log_uniform[pair, walker]:
                distance = 0.
                for d in range(ndim):
                    a, b = coords[hot, walker, d], coords[cold, walker, d]
                    if compute_smd:
                        diff = (a - b) / scales[d]
                        distance += diff * diff
                    coords[hot, walker, d], coords[cold, walker, d] = b, a
                if compute_smd:
                    distances[cold, count] = np.sqrt(distance)
                hot_lp, cold_lp = log_prob[hot, walker], log_prob[cold, walker]
                log_prob[hot, walker] = cold_lp - dbeta * cold_ll
                log_prob[cold, walker] = hot_lp + dbeta * hot_ll
                log_like[hot, walker], log_like[cold, walker] = cold_ll, hot_ll
                count += 1
        counts[cold] = count
    return counts, distances


def _reweight(log_prob, log_like, dbetas):
    """Update the packed posterior without a temporary array per temperature."""
    for t in range(1, len(dbetas)):
        # In particular, beta=0 permits -inf likelihoods. Never multiply
        # those by a zero increment when the hot endpoint is unchanged.
        if dbetas[t] != 0.:
            for walker in range(log_prob.shape[1]):
                log_prob[t, walker] += log_like[t, walker] * dbetas[t]


@lru_cache(maxsize=1)
def get_batch_kernels():
    try:
        from numba import njit
    except ImportError as error:
        raise ImportError("jit=True requires numba; install reddemcee[fast]") from error
    # No fastmath: preserve IEEE handling of NaN, infinities and beta zero.
    return (njit(cache=True)(_stretch_proposals),
            njit(cache=True)(_accept_proposals),
            njit(cache=True, error_model='numpy')(_temperature_swaps),
            njit(cache=True)(_reweight))
