# @auto-fold regex /^\s*if/ /^\s*else/ /^\s*def/
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# my coding convention
# **EVAL : evaluate the performance of this method
# **RED  : redo this
# **DEB  : debugging needed in this part
# **DEL  : DELETE AT SOME POINT

import numpy as np
from emcee.moves import DEMove as _DEMove

from .state import State

try:
    from . import _ckernels as _ck
except ImportError:
    _ck = None


def _bitgen(random):
    # Only RandomState uses the draw order implemented by the C kernels.
    if _ck is not None and type(random) is np.random.RandomState:
        return getattr(random, '_bit_generator', None)


def _native_arrays(*arrays):
    return all(type(a) is np.ndarray and a.dtype == np.float64 and a.flags.carray
               for a in arrays)


class PTMove(object):
    random = None  # Older pickles and unseeded samplers use NumPy's global stream.

    def __init__(self):
        self.smd_hist = False
        self.tsw_hist = False
        self.D_ = np.array([1])
        self.inverted = False
        self.freeze = False
        
    def adapt(self, state, dSs, copy=True, kernel=None):
        if not np.isfinite(dSs).all():
            raise ValueError("Temperature adaptation produced non-finite adjustments")
        # Rebuilding inverse gaps can shift a frozen ladder by one ULP.
        if not np.any(dSs):
            return state
        ntemps, nwalkers, ndim = state.shape
        previous_betas = state.betas
        # PTState.betas is already a fresh numeric array.
        betas = previous_betas.copy()

        inverse = 1 / betas[:-1]
        deltaTs = inverse[1:] - inverse[:-1]
        deltaTs *= np.exp(dSs)
        betas[1:-1] = 1 / (deltaTs.cumsum() + 1 / betas[0])
        dbetas = betas - previous_betas

        state.betas = betas
        if kernel is not None:
            _, log_prob, log_like = state._pack()
            kernel(log_prob, log_like, dbetas)
            return state
        for t in range(ntemps-1, 0, -1):
            if dbetas[t] != 0:
                state[t].log_prob += state[t].log_like * dbetas[t]

        return state


    def update(self, state, s1, s2):
        pass


    def swap(self, state, compute_smd=True, kernel=None):
        if kernel is not None:
            return self._swap_compiled(state, compute_smd, kernel)
        betas = state.betas
        ntemps, nwalkers, ndim = state.shape
        rng = self.random if self.random is not None else np.random
        bitgen = _bitgen(getattr(rng.uniform, '__self__', None))
        if bitgen is not None and ntemps > 1 and betas.dtype == np.float64 and all(
                part.blobs is None for part in state):
            scales = None
            if self.smd_hist and compute_smd:
                scales = np.ascontiguousarray(np.broadcast_to(self.D_, (ndim,)), dtype=float)
            with bitgen.lock:
                result = _ck.temperature_swaps(
                    [s.coords for s in state], [s.log_prob for s in state],
                    [s.log_like for s in state], betas, not self.inverted, scales, bitgen.capsule)
            if result is not None:
                self.inverted = not self.inverted
                return state, result[0], result[1]
        n_swap_accept = np.zeros(ntemps-1)
        smd = np.zeros(ntemps-1) if self.smd_hist and compute_smd else None
        distances = np.zeros(nwalkers) if smd is not None else None
        dbetas = -np.diff(betas)

        for t in self.beta_range(ntemps):
            state_hot = state[t]
            state_cold = state[t-1]

            ll1 = state_hot.log_like  # hot
            ll2 = state_cold.log_like  # cold

            dbeta = dbetas[t-1]  # replace

            raccept = np.log(rng.uniform(size=nwalkers))
            paccept = dbeta * (ll1 - ll2)

            asel = (paccept > raccept).nonzero()[0]
            naccepted = len(asel)
            n_swap_accept[t-1] = naccepted
            if not naccepted:
                continue

            AA = state_hot.coords.take(asel, axis=0)
            BB = state_cold.coords.take(asel, axis=0)
            if smd is not None:
                a_min_b = (AA-BB)/self.D_
                distances[:naccepted] = np.sqrt(np.square(a_min_b).sum(axis=1))
                distances[naccepted:] = 0.
                # Preserve the previous padded reduction order exactly.
                smd[t-1] = distances.mean()

            state_hot.coords[asel], state_cold.coords[asel] = BB, AA
            # Reuse the selected likelihoods for both probability and state updates.
            hot_ll, cold_ll = ll1[asel], ll2[asel]
            state_hot.log_prob[asel], state_cold.log_prob[asel] = state_cold.log_prob[asel] - dbeta*cold_ll, state_hot.log_prob[asel] + dbeta*hot_ll
            state_hot.log_like[asel], state_cold.log_like[asel] = cold_ll, hot_ll
            if state_hot.blobs is not None:
                state_hot.blobs[asel], state_cold.blobs[asel] = (
                    state_cold.blobs[asel], state_hot.blobs[asel]
                )

        return state, n_swap_accept/nwalkers, smd

    def _swap_compiled(self, state, compute_smd, kernel):
        ntemps, nwalkers, ndim = state.shape
        if any(part.blobs is not None for part in state):
            raise ValueError("Compiled swaps do not support blobs")
        coords, log_prob, log_like = state._pack()
        self.inverted = not self.inverted
        # Generate draws in traversal order, just as the NumPy swap loop does.
        rng = self.random if self.random is not None else np.random
        log_uniform = rng.uniform(size=(ntemps-1, nwalkers))
        np.log(log_uniform, out=log_uniform)
        compute_smd = bool(self.smd_hist and compute_smd)
        scales = self.D_
        if not isinstance(scales, np.ndarray) or scales.shape != (ndim,):
            scales = np.broadcast_to(scales, (ndim,))
        counts, distances = kernel(coords, log_prob, log_like, state.betas,
                                   log_uniform, self.inverted, compute_smd, scales)
        smd = distances.mean(axis=1) if compute_smd else None
        return state, counts/nwalkers, smd


    def beta_range(self, ntemps):
        self.inverted = not self.inverted
        return range(1, ntemps) if self.inverted else range(ntemps-1, 0, -1)



class Move(object):
    def tune(self, state, accepted):
        pass

    def update(self, old_state, new_state, accepted, subset=None):
        """Update a given subset of the ensemble with an accepted proposal

        Args:
            coords: The original ensemble coordinates.
            log_probs: The original log probabilities of the walkers.
            blobs: The original blobs.
            new_coords: The proposed coordinates.
            new_log_probs: The proposed log probabilities.
            new_blobs: The proposed blobs.
            accepted: A vector of booleans indicating which walkers were
                accepted.
            subset (Optional): A boolean mask indicating which walkers were
                included in the subset. This can be used, for example, when
                updating only the primary ensemble in a :class:`RedBlueMove`.

        """
        if subset is None:
            m1 = m2 = accepted.nonzero()[0]
        else:
            m2 = accepted[subset].nonzero()[0]
            m1 = subset.nonzero()[0][m2]
        # Update the old_state with the accepted proposals
        old_state.coords[m1] = new_state.coords.take(m2, axis=0)
        old_state.log_prob[m1] = new_state.log_prob[m2]
        old_state.log_like[m1] = new_state.log_like[m2]


        if new_state.blobs is not None:
            if old_state.blobs is None:
                raise ValueError(
                    "If you start sampling with a given log_prob, "
                    "you also need to provide the current list of "
                    "blobs at that position."
                )
            old_state.blobs[m1] = new_state.blobs[m2]

        return old_state


class RedBlueMove(Move):
    min_complement = 1

    def __init__(
        self, nsplits=2, randomize_split=True, live_dangerously=False
    ):
        self.nsplits = int(nsplits)
        if self.nsplits != nsplits or self.nsplits < 2:
            raise ValueError("nsplits must be an integer greater than one")
        self.live_dangerously = live_dangerously
        self.randomize_split = randomize_split

    def setup(self, coords):
        pass

    def get_proposal(self, sample, complement, random):
        raise NotImplementedError(
            "The proposal must be implemented by " "subclasses"
        )

    def propose_tempered(self, model, state, kernels=None, workspace=None):
        _TemperedMoves.validate([self])
        batch = _TemperedMoves([self], [1.], state.shape)
        return batch.propose(model, state, kernels, workspace)

    def propose(self, model, state):
        """Generate a proposal for a move and compute the acceptance based on the proposed position.

        Args:
            model (Model): The model containing the log probability function and random number generator.
            state (State): The current state of the walkers, including their coordinates and log probabilities.

        Returns:
            tuple: A tuple containing:
                - state (State): The updated state of the walkers after the proposal.
                - accepted (np.ndarray): A boolean array indicating which proposals were accepted.
        """
        # Check that the dimensions are compatible.
        nwalkers, ndim = state.coords.shape
        if nwalkers < self.nsplits:
            raise RuntimeError("A red-blue move requires at least nsplits walkers")
        smallest_complement = nwalkers - (nwalkers + self.nsplits - 1) // self.nsplits
        if smallest_complement < self.min_complement:
            raise RuntimeError(
                "This move requires at least {} complementary walkers".format(
                    self.min_complement
                )
            )
        if nwalkers < 2 * ndim and not self.live_dangerously:
            raise RuntimeError(
                "It is unadvisable to use a red-blue move "
                "with fewer walkers than twice the number of "
                "dimensions."
            )

        # Run any move-specific setup.
        self.setup(state.coords)

        # Split the ensemble in half and iterate over these two halves.
        accepted = np.zeros(nwalkers, dtype=bool)
        inds = np.arange(nwalkers) % self.nsplits
        if self.randomize_split:
            model.random.shuffle(inds)

        # Custom update hooks retain the full proposed State and masks.
        direct_update = getattr(self.update, '__func__', None) is Move.update
        bitgen = _bitgen(model.random)
        native = (bitgen is not None and direct_update
                  and (type(self) is StretchMove or
                       (type(self) in _DE_MOVES and hasattr(_ck, self._native_kernel)))
                  and 'get_proposal' not in self.__dict__ and state.blobs is None
                  and _native_arrays(state.coords, state.log_prob, state.log_like))

        # With two splits the complement becomes the next sample. Reuse
        # the indices, but gather coordinates *after* the first update.
        if self.nsplits == 2:
            halves = ((inds == 0).nonzero()[0], inds.nonzero()[0])
        for split in range(self.nsplits):
            if self.nsplits == 2:
                subset_indices, complement = halves[split], halves[1-split]
            else:
                selected = inds == split
                subset_indices = selected.nonzero()[0]
                complement = (~selected).nonzero()[0]

            if native and type(self) in _DE_MOVES:
                proposals = np.empty((1, len(subset_indices), ndim))
                weights = np.empty(proposals.shape[:2])
                self._fill_de(state.coords[None], subset_indices[None], complement[None],
                              np.zeros(1, dtype=np.intp), model.random, getattr(_ck, self._native_kernel),
                              proposals, weights)
                q, factors = proposals[0], weights[0]
            elif native:
                with bitgen.lock:
                    proposals, weights = _ck.stretch(
                        state.coords[None], subset_indices[None], complement[None],
                        self.a, bitgen.capsule)
                q, factors = proposals[0], weights[0]
            else:
                s = state.coords.take(subset_indices, axis=0)
                c = state.coords.take(complement, axis=0)
                q, factors = self.get_proposal(s, c, model.random)

            # Compute the lnprobs of the proposed position.
            new_log_probs, new_log_likes, new_blobs = model.compute_log_prob_fn(q, state.beta)
            if native and new_blobs is None and _native_arrays(new_log_probs, new_log_likes):
                with bitgen.lock:
                    _ck.accept_split(state.coords[None], state.log_prob[None], state.log_like[None],
                                     accepted[None], subset_indices[None], proposals, weights,
                                     new_log_probs[None], new_log_likes[None], bitgen.capsule)
                continue
            lnpdiff = factors + new_log_probs - state.log_prob[subset_indices]
            u = np.log(model.random.rand(len(lnpdiff)))
            accept = lnpdiff > u
            accepted[subset_indices] = accept

            if direct_update and isinstance(q, np.ndarray):
                # The split indices and compact acceptance mask are already
                # available; avoid constructing a State and selecting them again.
                m2 = accept.nonzero()[0]
                m1 = subset_indices[m2]
                state.coords[m1] = q.take(m2, axis=0)
                state.log_prob[m1] = new_log_probs[m2]
                state.log_like[m1] = new_log_likes[m2]
                if new_blobs is not None:
                    if state.blobs is None:
                        raise ValueError(
                            "If you start sampling with a given log_prob, "
                            "you also need to provide the current list of "
                            "blobs at that position."
                        )
                    state.blobs[m1] = new_blobs[m2]
            else:
                new_state = State(q, log_prob=new_log_probs, log_like=new_log_likes, beta=state.beta, blobs=new_blobs)
                self.update(state, new_state, accepted, inds == split)

        return state, accepted


class StretchMove(RedBlueMove):

    def __init__(self, a=2.0, **kwargs):
        self.a = a
        super(StretchMove, self).__init__(**kwargs)

    def get_proposal(self, s, c, random):
        #c = np.concatenate(c, axis=0)
        Ns, Nc = len(s), len(c)
        ndim = s.shape[1]
        zz = ((self.a - 1.0) * random.rand(Ns) + 1) ** 2 / self.a
        factors = (ndim - 1.0) * np.log(zz)
        rint = random.randint(Nc, size=(Ns,))
        chosen = c.take(rint, axis=0)
        q = (chosen - s) * zz[:, None]
        np.subtract(chosen, q, out=q)
        return q, factors

    def propose_pool(self, model, state, steps):
        """Pool scalar callbacks across temperatures without changing RNG order."""
        nt, nw, ndim = state.shape
        if nw < 2 or (nw < 2*ndim and not self.live_dangerously):
            raise RuntimeError("A pooled stretch move requires at least twice ndim walkers")
        # Draw in the ordinary temperature -> step -> split order, but
        # evaluate step -> split -> temperature. No likelihood is speculated.
        rng = model.random
        order = np.empty((steps, nt, nw), dtype=np.intp)
        scales = np.empty((steps, nt, nw))
        partners = np.empty_like(order)
        log_u = np.empty_like(scales)
        labels = np.arange(nw) % 2
        mid = (nw + 1)//2
        halves = (slice(0, mid), slice(mid, nw))
        for t in range(nt):
            for i in range(steps):
                rng.random_sample()  # single-move selection
                split = labels.copy()
                if self.randomize_split:
                    rng.shuffle(split)
                order[i, t, :mid] = (split == 0).nonzero()[0]
                order[i, t, mid:] = split.nonzero()[0]
                for active, other in (halves, halves[::-1]):
                    size = active.stop - active.start
                    scales[i, t, active] = ((self.a - 1.)*rng.rand(size) + 1)**2 / self.a
                    partners[i, t, active] = order[i, t, other][rng.randint(nw-size, size=size)]
                    log_u[i, t, active] = np.log(rng.rand(size))

        coords, prob, like = state._pack()
        rows = np.arange(nt)[:, None]
        betas = state.betas
        for i in range(steps):
            accepted = np.empty((nt, nw), dtype=bool)
            for half in halves:
                active = order[i, :, half]
                zz = scales[i, :, half]
                chosen = coords[rows, partners[i, :, half]]
                q = chosen - (chosen - coords[rows, active]) * zz[..., None]
                lp, ll, blobs = model.compute_log_prob_fn(
                    q.reshape(-1, ndim), betas.repeat(active.shape[1]))
                if blobs is not None:
                    raise ValueError("Unexpected blobs from pooled stretch proposal")
                lp, ll = lp.reshape(active.shape), ll.reshape(active.shape)
                accept = (ndim - 1.)*np.log(zz) + lp - prob[rows, active] > log_u[i, :, half]
                accepted[rows, active] = accept
                t, j = accept.nonzero()
                walkers = active[t, j]
                coords[t, walkers] = q[t, j]
                prob[t, walkers] = lp[t, j]
                like[t, walkers] = ll[t, j]
            yield accepted


class DifferentialEvolutionMove(RedBlueMove):
    """Differential evolution with two distinct, same-temperature partners."""

    min_complement = 2
    _native_kernel = 'differential_evolution'
    _jit_index = 4

    def __init__(self, sigma=1.0e-5, gamma0=None, **kwargs):
        super().__init__(**kwargs)
        self._move = _DEMove(sigma=sigma, gamma0=gamma0)

    def setup(self, coords):
        self._move.setup(coords)

    def get_proposal(self, sample, complement, random):
        return self._move.get_proposal(sample, [complement], random)

    def _fill_de(self, coords, active, complement, rows, random, kernel, q, factors):
        nc = complement.shape[1]
        shape = (len(rows), active.shape[1])
        # Keep the RandomState Gaussian cache and emcee's pair draw order.
        pairs = random.randint(nc * (nc - 1), size=shape, dtype=np.intp)
        normal = random.randn(*shape)
        g0, sigma = self._move.g0, self._move.sigma
        if kernel is not None:
            kernel(coords, active, complement, rows, pairs, normal, g0, sigma, q, factors)
            return

        half = nc * (nc - 1) // 2
        k = pairs % half
        hi = (.5 + np.sqrt(2.*k + .25)).astype(np.intp)
        hi -= hi * (hi - 1) // 2 > k
        lo = k - hi * (hi - 1) // 2
        t = rows[:, None]
        a = complement[t, np.where(pairs < half, hi, lo)]
        b = complement[t, np.where(pairs < half, lo, hi)]
        gamma = g0 * (1. + sigma * normal)
        q[rows] = coords[t, active[rows]] + gamma[..., None] * (coords[t, b] - coords[t, a])
        factors[rows] = 0.


class DESnookerMove(RedBlueMove):
    """Projected DE update of ter Braak & Vrugt (2008), section 2.3.

    Draw an anchor and two other distinct partners from the complementary
    walkers. Two splits allow batching alongside Stretch and ordinary DE.
    """

    min_complement = 3
    _native_kernel = 'de_snooker'
    _jit_index = 5

    def __init__(self, gammas=1.7, **kwargs):
        super().__init__(**kwargs)
        self.gammas = float(gammas)
        if not np.isfinite(self.gammas) or self.gammas <= 0.:
            raise ValueError("gammas must be finite and positive")

    @staticmethod
    def _partners(random, nc, shape):
        if nc < 3:
            raise RuntimeError("This move requires at least 3 complementary walkers")
        # Draw without replacement within each triplet, without a cubic table.
        z = random.randint(nc, size=shape, dtype=np.intp)
        a = random.randint(nc - 1, size=shape, dtype=np.intp)
        b = random.randint(nc - 2, size=shape, dtype=np.intp)
        a += a >= z
        b += b >= np.minimum(z, a)
        b += b >= np.maximum(z, a)
        return z, a, b

    def _project(self, x, z, a, b):
        # Write x-z = scale*u. The proposal is x+step*u, so the ratio of
        # distances to z is |scale+step|/scale, even when crossing z.
        with np.errstate(over='ignore', invalid='ignore', divide='ignore', under='ignore'):
            delta = np.subtract(x, z, dtype=float)
            scale = np.max(np.abs(delta), axis=-1)
            u = delta / scale[..., None]
            # Match the dimension order of both compiled kernels.
            norm2 = np.cumsum(u*u, axis=-1)[..., -1]
            dot = np.cumsum(u * np.subtract(a, b, dtype=float), axis=-1)[..., -1]
            step = self.gammas * (dot / norm2)
            radius = np.abs(scale + step)
            q = x + step[..., None]*u
            factors = (x.shape[-1] - 1.) * (np.log(radius) - np.log(scale))
        # A coincident anchor has no direction. Reject without sending
        # non-finite coordinates to the user's probability functions.
        valid = np.isfinite(factors) & np.isfinite(q).all(axis=-1)
        q[~valid] = x[~valid]
        factors[~valid] = -np.inf
        return q, factors

    def get_proposal(self, sample, complement, random):
        z, a, b = self._partners(random, len(complement), len(sample))
        return self._project(sample, complement[z], complement[a], complement[b])

    def _fill_de(self, coords, active, complement, rows, random, kernel, q, factors):
        shape = (len(rows), active.shape[1])
        z, a, b = self._partners(random, complement.shape[1], shape)
        if kernel is not None:
            kernel(coords, active, complement, rows, z, a, b, self.gammas, q, factors)
            return
        t = rows[:, None]
        q[rows], factors[rows] = self._project(
            coords[t, active[rows]], coords[t, complement[t, z]],
            coords[t, complement[t, a]], coords[t, complement[t, b]])


_DE_MOVES = (DifferentialEvolutionMove, DESnookerMove)
_BATCH_MOVES = (StretchMove,) + _DE_MOVES


class _TemperedMoves:
    """Choose one move per ensemble and share both red-blue evaluations."""

    @staticmethod
    def validate(moves):
        if any(type(move) not in _BATCH_MOVES or
               move.nsplits != 2 for move in moves):
            raise ValueError("Batched temperatures require built-in two-split Stretch, DE or DE-snooker moves")

    def __init__(self, moves, weights, shape):
        nt, nw, ndim = shape
        self.moves, self.weights = moves, weights
        self.single = [(moves[0], np.arange(nt, dtype=np.intp))] if len(moves) == 1 else None
        self.stretch = moves[0] if self.single and type(moves[0]) is StretchMove else None
        self.shuffle = all(move.randomize_split for move in moves)
        for move in moves:
            if nw // 2 < move.min_complement:
                raise RuntimeError("This move requires at least {} complementary walkers".format(
                    move.min_complement))
            if nw < 2*ndim and not move.live_dangerously:
                raise RuntimeError("A batched move requires at least twice ndim walkers")

    def _select(self, random, ntemps):
        if self.single is not None:
            return self.single
        selected = random.choice(len(self.moves), size=ntemps, p=self.weights)
        groups = []
        for i, move in enumerate(self.moves):
            rows = np.flatnonzero(selected == i)
            if len(rows):
                groups.append((move, rows))
        return groups

    def _proposals(self, groups, coords, active, complement, random, bitgen, kernels, q, factors):
        for move, rows in groups:
            if type(move) in _DE_MOVES:
                kernel = kernels[move._jit_index] if kernels is not None else (
                    getattr(_ck, move._native_kernel, None) if bitgen is not None else None)
                move._fill_de(coords, active, complement, rows, random, kernel, q, factors)
            elif bitgen is not None:
                with bitgen.lock:
                    _ck.stretch(coords, active, complement, move.a, bitgen.capsule, q, factors, rows)
            else:
                shape = (len(rows), active.shape[1])
                uniform = random.rand(*shape)
                partners = random.randint(complement.shape[1], size=shape)
                if kernels is not None:
                    kernels[0](coords, active, complement, rows, uniform, partners, move.a, q, factors)
                else:
                    zz = ((move.a - 1.) * uniform + 1)**2 / move.a
                    factors[rows] = (coords.shape[2] - 1.) * np.log(zz)
                    t = rows[:, None]
                    sample = coords[t, active[rows]]
                    chosen = coords[t, complement[t, partners]]
                    q[rows] = chosen - (chosen - sample) * zz[..., None]

    def propose(self, model, state, kernels=None, workspace=None):
        """Update independent temperature ensembles in two pooled batches.

        Partners are always chosen within the same temperature. The first
        half is committed before proposing the second, as in RedBlueMove.
        """
        ntemps, nwalkers, ndim = state.shape
        if any(part.blobs is not None for part in state):
            raise ValueError("Batched temperatures do not support blobs")
        coords, log_prob, log_like = state._pack()
        betas = state.betas
        bitgen = _bitgen(model.random) if kernels is None else None
        native = bitgen is not None and _native_arrays(coords, log_prob, log_like)
        # A checkout can still have an older Stretch-only extension installed.
        if native and self.stretch is None and not hasattr(_ck, 'differential_evolution'):
            native = False
        selected = self._select(model.random, ntemps)
        for move, rows in selected:
            if type(move) is DifferentialEvolutionMove:
                move.setup(coords[rows[0]])
        reuse = native and workspace is not None and betas.dtype == np.float64
        if reuse and not workspace:
            workspace['indices'] = np.empty((ntemps, nwalkers), dtype=np.intp)
            workspace['accepted'] = np.empty((ntemps, nwalkers), dtype=bool)
            # The two halves have the same size unless the ensemble is odd.
            for n in {nwalkers//2, (nwalkers+1)//2}:
                workspace[n] = (np.empty((ntemps, n, ndim)), np.empty((ntemps, n)),
                                np.empty((ntemps*n, ndim)), np.empty((ntemps, n)))
        if native and self.shuffle:
            with bitgen.lock:
                if reuse:
                    indices = _ck.split_indices(ntemps, nwalkers, bitgen.capsule, workspace['indices'])
                else:
                    indices = _ck.split_indices(ntemps, nwalkers, bitgen.capsule)
        else:
            indices = np.empty((ntemps, nwalkers), dtype=np.intp)
            indices[:] = np.arange(nwalkers)
            if self.shuffle:
                # Match the native split kernel's temperature order, not the
                # grouping by move used later for proposal generation.
                for row in indices:
                    model.random.shuffle(row)
            else:
                for move, rows in selected:
                    if move.randomize_split:
                        for t in rows:
                            model.random.shuffle(indices[t])
        midpoint = (nwalkers + 1) // 2
        groups = (indices[:, :midpoint], indices[:, midpoint:])
        if kernels is None and not reuse:
            temperatures = np.arange(ntemps)[:, None]
        accepted = workspace['accepted'] if reuse else np.empty((ntemps, nwalkers), dtype=bool)
        if not reuse:
            flat_betas = betas.repeat(midpoint)

        for split in range(2):
            active, complement = groups[split], groups[1-split]
            if reuse:
                q, factors, supported, like = workspace[active.shape[1]]
            else:
                q = np.empty((*active.shape, ndim))
                factors = np.empty(active.shape)
            if native and self.stretch is not None:
                with bitgen.lock:
                    _ck.stretch(coords, active, complement, self.stretch.a, bitgen.capsule, q, factors)
            else:
                self._proposals(selected, coords, active, complement, model.random,
                                bitgen if native else None, kernels, q, factors)
            if reuse:
                prior, compact = model.log_prob_fn._split_values(q.reshape(-1, ndim), supported, _ck)
                with bitgen.lock:
                    _ck.accept_split(coords, log_prob, log_like, accepted, active,
                                     q, factors, prior.reshape(active.shape), like,
                                     bitgen.capsule, betas, compact)
                continue
            if active.shape[1] != midpoint:
                flat_betas = betas.repeat(active.shape[1])
            new_prob, new_like, _ = model.compute_log_prob_fn(q.reshape(-1, ndim), flat_betas)
            new_prob = new_prob.reshape(active.shape)
            new_like = new_like.reshape(active.shape)
            if native and _native_arrays(new_prob, new_like):
                with bitgen.lock:
                    _ck.accept_split(coords, log_prob, log_like, accepted, active,
                                     q, factors, new_prob, new_like, bitgen.capsule)
                continue
            log_uniform = model.random.rand(*active.shape)
            np.log(log_uniform, out=log_uniform)
            if kernels is None:
                accept = factors + new_prob - log_prob[temperatures, active] > log_uniform
                accepted[temperatures, active] = accept
                rows, columns = accept.nonzero()
                walkers = active[rows, columns]
                coords[rows, walkers] = q[rows, columns]
                log_prob[rows, walkers] = new_prob[rows, columns]
                log_like[rows, walkers] = new_like[rows, columns]
            else:
                kernels[1](coords, log_prob, log_like, accepted, active,
                           q, factors, new_prob, new_like, log_uniform)

        return state, accepted
