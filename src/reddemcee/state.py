# @auto-fold regex /^\s*if/ /^\s*else/ /^\s*def/
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# my coding convention
# **EVAL : evaluate the performance of this method
# **RED  : redo this
# **DEB  : debugging needed in this part
# **DEL  : DELETE AT SOME POINT

from copy import deepcopy
import numpy as np


def _copy_value(value):
    # Avoid generic deepcopy dispatch for plain numeric arrays while retaining
    # recursive copies for object arrays and subclass metadata.
    if type(value) is np.ndarray and not value.dtype.hasobject:
        return value.copy(order="K")
    return deepcopy(value)


def _coordinates(coords, copy):
    if not isinstance(coords, np.ndarray) or coords.ndim < 2:
        coords = np.atleast_2d(coords)
    # Accepted floating-point proposals are assigned in place, so integer
    # buffers must be promoted before any accepted proposal is written.
    if coords.dtype.kind in "biu":
        if copy and type(coords) is not np.ndarray:
            coords = _copy_value(coords)
        return coords.astype(float)
    return _copy_value(coords) if copy else coords


class PTState(object):
    """Parallel Tempering State that manages a list of StatePlus instances."""

    def __init__(self, coords, copy=False):
        if len(coords) == 0:
            raise ValueError("PTState requires at least one temperature")
        if hasattr(coords[0], "coords"):
            self.ntemps = len(coords)
            self.nwalkers, self.ndim = coords[0].coords.shape
            #self.random_state = coords.random_state
        else:
            coords = np.asanyarray(coords)
            if coords.ndim != 3:
                raise ValueError("coords must have shape (ntemps, nwalkers, ndim)")
            self.ntemps, self.nwalkers, self.ndim = coords.shape
        
        self.random_state = None
        self._packed = None
        self.states = [State(coords[t], copy=copy) for t in range(self.ntemps)]

    def __getstate__(self):
        # Pickling a NumPy view separately from its base loses the alias.
        # Persist the children only and rebuild the live cache on demand.
        state = self.__dict__.copy()
        state['_packed'] = None
        state.pop('_packed_views', None)
        return state

    def _pack(self):
        """Share contiguous current-ensemble buffers with batched kernels.

        Only the live ensemble is packed, never historical chain storage. Each
        child keeps a non-overlapping view, so swaps and adaptation see the
        same values without repeated packing/unpacking between kernels.
        """
        if self._packed is None:
            names = ('coords', 'log_prob', 'log_like')
            buffers = tuple(np.array([getattr(part, name) for part in self])
                            for name in names)
            if (buffers[0].shape != self.shape or
                    buffers[1].shape != self.shape[:2] or buffers[2].shape != self.shape[:2]):
                raise ValueError("Incompatible batched ensemble dimensions")
            self._packed = buffers
            for t, part in enumerate(self):
                for name, values in zip(names, self._packed):
                    setattr(part, name, values[t])
            self._packed_views = [(part.coords, part.log_prob, part.log_like) for part in self]
        return self._packed

    def _check_packed_views(self):
        # A generator caller may replace arrays between sweeps. In-place edits
        # already reach the packed buffers; only replacements require a copy.
        if self._packed is not None:
            for part, (coords, prob, like) in zip(self, self._packed_views):
                if part.coords is not coords or part.log_prob is not prob or part.log_like is not like:
                    self._packed = None
                    self._packed_views = None
                    break


    def __getitem__(self, n):
        return self.states[n]
    
    def __setitem__(self, n, target):
        self.states[n] = target

    def __len__(self):
        return self.ntemps

    def __iter__(self):
        return iter(self.states)


    @property
    def shape(self):
        return self.ntemps, self.nwalkers, self.ndim

    @property
    def betas(self):
        return np.array([state.beta for state in self])

    @betas.setter
    def betas(self, new_betas):
        for t in range(self.ntemps):
            self[t].beta = new_betas[t]
            


class State(object):
    """The state of the ensemble during an MCMC run

    For backwards compatibility, this will unpack into ``coords, log_prob,
    (blobs), random_state`` when iterated over (where ``blobs`` will only be
    included if it exists and is not ``None``).

    Args:
        coords (ndarray[nwalkers, ndim]): The current positions of the walkers
            in the parameter space.
        log_prob (ndarray[nwalkers, ndim], Optional): Log posterior
            probabilities for the  walkers at positions given by ``coords``.
        blobs (Optional): The metadata “blobs” associated with the current
            position. The value is only returned if lnpostfn returns blobs too.
        random_state (Optional): The current state of the random number
            generator.
    """

    __slots__ = "coords", "log_prob", "log_like", "beta", "blobs"

    def __init__(
        self, coords, log_prob=None, log_like=None, blobs=None, beta=1, copy=False
    ):
        dc = _copy_value if copy else lambda x: x

        if hasattr(coords, "coords"):
            self.coords = _coordinates(coords.coords, copy)
            self.log_prob = dc(coords.log_prob)
            self.log_like = dc(coords.log_like)
            self.beta = dc(coords.beta)
            self.blobs = dc(coords.blobs)
            return

        self.coords = _coordinates(coords, copy)
        self.log_prob = dc(log_prob)
        self.log_like = dc(log_like)
        self.blobs = dc(blobs)
        self.beta = dc(beta)

    def __len__(self):
        return 4 if self.blobs is None else 5

    def __repr__(self):
        return "State({0}, log_prob={1}, log_like={2}, beta={3}, blobs={4})".format(
            self.coords, self.log_prob, self.log_like, self.beta, self.blobs
        )

    def __iter__(self):
        if self.blobs is None:
            return iter((self.coords, self.log_prob, self.log_like, self.beta))
        return iter(
            (self.coords, self.log_prob, self.log_like, self.beta, self.blobs)
        )

    def __getitem__(self, index):
        if index < 0:
            return self[len(self) + index]
        if index == 0:
            return self.coords
        elif index == 1:
            return self.log_prob
        elif index == 2:
            return self.log_like
        elif index == 3:
            return self.beta
        elif index == 4 and self.blobs is not None:
            return self.blobs
        raise IndexError("Invalid index '{0}'".format(index))
