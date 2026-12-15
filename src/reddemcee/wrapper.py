# @auto-fold regex /^\s*if/ /^\s*else/ /^\s*def/
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# my coding convention
# **EVAL : evaluate the performance of this method
# **RED  : redo this
# **DEB  : debugging needed in this part
# **DEL  : DELETE AT SOME POINT

import numpy as np


class PTWrapper_debug(object):
    """
    Make logl and logp pickable
    """

    def __init__(self, logl, logp, loglargs, loglkwargs, logpargs, logpkwargs):
        self.logl = logl
        self.logp = logp

        self.loglargs = loglargs or []
        self.loglkwargs = loglkwargs or {}
        self.logpargs = logpargs or []
        self.logpkwargs = logpkwargs or {}

    def __call__(self, x, beta):
        try:
            lp = self.logp(x, *self.logpargs, **self.logpkwargs)
            ll = self.logl(x, *self.loglargs, **self.loglkwargs)

            log_prob = lp + ll*beta

            return log_prob, ll
        
        except Exception as e:
            import traceback

            print("Exception while calling your likelihood function:")
            print("  params:", x)
            print("  exception:")
            traceback.print_exc()
            raise


class PTWrapper(object):
    """
    Make logl and logp pickable
    """
    _parallel = None

    def __getstate__(self):
        state = vars(self).copy()
        state.pop('_parallel', None)
        return state

    def _batch_logl(self, coords):
        if self._parallel is not None:
            return self._parallel(coords)
        return self.logl(coords, *self.loglargs, **self.loglkwargs)

    def __init__(self, logl, logp, loglargs, loglkwargs, logpargs, logpkwargs):
        self.logl = logl
        self.logp = logp

        self.loglargs = loglargs or []
        self.loglkwargs = loglkwargs or {}
        self.logpargs = logpargs or []
        self.logpkwargs = logpkwargs or {}

    def __call__(self, x_beta):
        x, beta = x_beta
        
        lp = self.logp(x, *self.logpargs, **self.logpkwargs)
        if lp == float('-inf'):
            return lp, lp

        ll = self.logl(x, *self.loglargs, **self.loglkwargs)
        return lp + (0. if beta == 0 and ll == -np.inf else ll * beta), ll

    def vectorised(self, coords, beta):
        """Evaluate walker batches and skip likelihoods outside the prior.

        Callbacks receive ``(npoints, ndim)`` coordinates and return one value
        per point, or a scalar constant.
        """
        coords = np.asarray(coords)
        if isinstance(beta, np.ndarray) and beta.ndim:
            return self._vectorised_betas(coords, beta)
        lp = self._vector_values(
            self.logp(coords, *self.logpargs, **self.logpkwargs), len(coords),
            allow_scalar=True)
        if isinstance(lp, float):
            # Constant priors need neither a full prior array nor a valid mask.
            if lp == -np.inf:
                return np.full(len(coords), lp), np.full(len(coords), lp)
            ll = self._vector_values(
                self._batch_logl(coords), len(coords))
            return lp + (np.where(np.isneginf(ll), 0., ll) if beta == 0 else ll) * beta, ll
        valid = lp != -np.inf
        if valid.all():
            ll = self._vector_values(
                self._batch_logl(coords), len(coords))
            return lp + (np.where(np.isneginf(ll), 0., ll) if beta == 0 else ll) * beta, ll

        log_prob = lp.copy()
        log_like = np.full(len(coords), -np.inf)
        if valid.any():
            ll = self._vector_values(
                self._batch_logl(coords[valid]),
                np.count_nonzero(valid))
            log_like[valid] = ll
            log_prob[valid] += (np.where(np.isneginf(ll), 0., ll) if beta == 0 else ll) * beta
        return log_prob, log_like

    def _vectorised_betas(self, coords, betas):
        """Evaluate a flattened batch containing several temperatures."""
        betas = np.asarray(betas)
        if betas.shape != (len(coords),):
            raise ValueError("Supply one beta per point in a temperature batch")
        lp = self._vector_values(
            self.logp(coords, *self.logpargs, **self.logpkwargs), len(coords),
            allow_scalar=True)
        if isinstance(lp, float):
            if lp == -np.inf:
                return np.full(len(coords), lp), np.full(len(coords), lp)
            valid = None
        else:
            valid = lp != -np.inf
        if valid is None or valid.all():
            ll = self._vector_values(
                self._batch_logl(coords), len(coords))
            return lp + betas * np.where((betas == 0) & (ll == -np.inf), 0., ll), ll

        # Reuse integer indices rather than scanning the same boolean mask
        # for each gather and scatter across the whole temperature ladder.
        indices = valid.nonzero()[0]
        log_like = np.full(len(coords), -np.inf)
        if len(indices):
            ll = self._vector_values(
                self._batch_logl(coords.take(indices, axis=0)),
                len(indices))
            beta = betas[indices]
            # Only beta=0, ll=-inf is removable. NaN and +inf still propagate
            # to compute_log_prob's validation, including at beta zero.
            tempered = np.where((beta == 0) & (ll == -np.inf), 0., ll)
            lp[indices] += beta * tempered
            log_like[indices] = ll
        return lp, log_like

    def _split_values(self, coords, supported, native):
        """Keep callback inputs 2D; return the prior and compact likelihoods."""
        if not np.isfinite(coords).all():
            if np.isinf(coords).any():
                raise ValueError("At least one parameter value was infinite")
            raise ValueError("At least one parameter value was NaN")
        prior = self._vector_values(
            self.logp(coords, *self.logpargs, **self.logpkwargs), len(coords))
        count = native.gather_valid(coords, prior, supported)
        if not count:
            return prior, np.empty(0)
        points = coords if count == len(coords) else supported[:count]
        like = self._vector_values(
            self._batch_logl(points), count)
        return prior, like

    def _vector_values(self, values, npoints, allow_scalar=False):
        # A callback may return coordinate views or reuse one scratch array.
        # State probabilities must own their storage before another call.
        values = np.array(values, dtype=float, copy=True)
        if values.ndim == 0:
            if allow_scalar:
                return values.item()
            return np.full(npoints, values.item())
        if values.shape != (npoints,):
            raise ValueError("Vectorised probability function must return one value per walker")
        return values
