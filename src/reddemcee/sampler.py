# @auto-fold regex /^\s*if/ /^\s*else/ /^\s*def/
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# my coding convention
# **EVAL : evaluate the performance of this method
# **RED  : redo this
# **DEB  : debugging needed in this part
# **DEL  : DELETE AT SOME POINT


from itertools import repeat
from contextlib import ExitStack, contextmanager
from collections import namedtuple, deque
from collections.abc import Iterable

from typing import Dict, List, Optional, Union

from .state import PTState
from .moves import StretchMove, PTMove, _TemperedMoves, _BATCH_MOVES
from . import moves as _moves_module
from .backend import PTBackend
from .wrapper import PTWrapper
from .utils import set_temp_ladder, trapezoid

from tqdm import tqdm
import numpy as np
from emcee import autocorr


class LadderAdaptation(object):
    def _adapt_rates(self, state, move, native):
        """Use native rate updates only for the unmodified, packed float64 path."""
        if (native is None or self.ntemps < 3 or type(self) is not PTSampler
                or type(move) is not PTMove or 'adapt' in vars(move)
                or 'calc_dss' in vars(self) or 'calc_decay' in vars(self)):
            return False
        if self.adjustment_fn == self.calc_adjust_SAR:
            rates = self.ts_accepted
        elif self.adjustment_fn == self.calc_adjust_SMD:
            rates = self.smd
        else:
            return False
        betas = state.betas
        _, prob, like = state._pack()
        if not _moves_module._native_arrays(rates, betas, prob, like):
            return False
        factors = native.rate_adjustment(rates, self.calc_decay() / self.config_adaptation_rate)
        if factors is not None:
            np.exp(factors, out=factors)
            native.reweight(betas, factors, prob, like)
            state.betas = betas
        return True

    def calc_decay(self):
        return self.config_adaptation_halflife / (self._adaptation_iteration + self.config_adaptation_halflife)

    def _get_recent_log_like(self):
        if self._log_like_window is not None:
            logls = np.asarray(self._log_like_window)
            logls = logls.reshape(self.ntemps, -1)[:, -1000:]
        else:
            nrecent = (1000 + self.nwalkers - 1) // self.nwalkers
            discard = max(0, self.backend[0].iteration - nrecent)
            logls = self.get_log_like(flat=True, discard=discard)[:, -1000:]
        if not np.all(np.isfinite(logls)):
            raise ValueError("Likelihood-based ladder adaptation requires finite log likelihoods; use SAR or NONE when the likelihood has zero-support regions")
        return logls

    def _start_likelihood_window(self, rows):
        """Seed the batched adaptation window once, including on resume."""
        if rows > 0:
            iteration = self.backend[0].iteration
            if iteration:
                return self.get_log_like(discard=max(0, iteration-rows)).reshape(self.ntemps, -1)
        return np.empty((self.ntemps, 0), dtype=self.backend.dtype)

    def _append_likelihoods(self, recent, state):
        # Copy before swaps, rounding to the same precision as the backend.
        current = state._pack()[2]
        if self.nwalkers >= 1000:
            return current[:, -1000:].astype(recent.dtype, copy=True)
        return np.concatenate((recent[:, self.nwalkers-1000:],
                               current.astype(recent.dtype, copy=False)), axis=1)

    def calc_dss(self):
        kappa = self.calc_decay() / self.config_adaptation_rate
        adjust = self.adjustment_fn()
        if not np.isfinite(adjust).all():
            raise ValueError("Temperature ladder adaptation returned a non-finite adjustment")
        adjust[np.abs(adjust) < 1e-8] = 0   # Failsafe for very small values
        return kappa * adjust
    
    def select_adjustment(self, option='SAR'):
        """Select an adjustment method.
        It tries to equalize the following:

        0: Temperature Swap Rate

        1: Swap Mean Distance

        2: Specific Heat

        3: dE/sig . Approximation propossed by...
        

        Args:
            option (int): Selects the method.
        """
        self.adjustment_fn = getattr(self, f'calc_adjust_{option}')

    def calc_adjust_NONE(self):
        # No adjustment
        return np.zeros(max(0, self.ntemps-2))

    def calc_adjust_SAR(self):
        # Uniform Swap Acceptance Rate
        return self.ts_accepted[:-1] - self.ts_accepted[1:]
    
    def calc_adjust_SMD(self):
        # Swap Mean Distance
        return self.smd[:-1] - self.smd[1:]
    
    def calc_adjust_SGG(self):
        # SGG
        logls = self._get_recent_log_like()
        db = -np.diff(self.betas)
        varL = np.var(logls, axis=1)
        a = np.exp(-varL[:-1] * db**2)
        return -np.diff(a)

    def calc_adjust_GAO(self):
        # dE_m/sig_m; rathore et al 2005
        # GAO
        logls = self._get_recent_log_like()
        Esig = np.std(logls, axis=1)
        Emean = np.mean(logls, axis=1)
        sig1 = Esig[:-1]
        sig2 = Esig[1:]
        sigmean = (sig1+sig2)/2
        diffE = np.diff(Emean)
        a = diffE/sigmean        
        return -np.diff(a)

    def calc_adjust_ETL(self):
        '''EQUALISED THERMODYNAMIC LENGTH'''
        betas = np.asarray(self.betas)
        logls = self._get_recent_log_like()
        Esig = np.std(logls, axis=1)

        dL = -np.diff(betas) * (Esig[1:] + Esig[:-1]) / 2

        norm = -trapezoid(Esig, betas)/(len(betas)-1)
        dLn = dL/norm

        return np.diff(dLn)

    def calc_adjust_5(self):
        E = np.mean(self._get_recent_log_like(), axis=1)
        dE = np.diff(E)
        db = np.diff(self.betas)
        logA = -dE * db

        return -np.diff(logA)

    def calc_adjust_6(self):
        # beta density
        betas = np.asarray(self.betas)[:-1]
        #t = 1/betas[:-1]
        #gamma = t[1:]/t[:-1]
        #nu = 1/np.log(gamma)
        #tmean = (t[:-1] - t[1:]) / (np.log(t[:-1]) - np.log(t[1:]))
        
        nu = -1/np.diff(np.log(betas))
        betamean = (betas[:-1] - betas[1:]) / (np.log(betas[:-1]) - np.log(betas[1:]))

        # CvL
        logls = self._get_recent_log_like()
        #Esig = np.std(logls, axis=1)[:-1]
        Esig = np.std(logls, axis=1)[:-1]

        Esigmean = (Esig[:-1] - Esig[1:]) / (np.log(Esig[:-1]) - np.log(Esig[1:]))
        #cvmean = Esigmean / tmean
        cvmean = Esigmean * betamean


        #nu_norm = -np.trapz(tmean, nu)
        #cv_norm = -np.trapz(tmean, sqrt_cvmean)
        nu_norm = np.sum(nu)
        cv_norm = np.sum(cvmean)
        #print(f'{betas=}')
        
        nu_normed = nu / nu_norm
        cv_normed = cvmean / cv_norm

        #print(f'{nu_normed=}')
        #print(f'{cv_normed=}')
        #print(f'coso = {(nu_normed-cv_normed)}')
        return (nu_normed-cv_normed)

    def calc_adjust_7(self):
        # beta density
        logls = self._get_recent_log_like()
        betas = np.asarray(self.betas)
        betamean = (betas[:-1] + betas[1:]) / 2
        nub = -1/np.diff(np.log(betas))


        Esig = np.std(logls, axis=1)
        #Esigmean = (Esig[:-1] - Esig[1:]) / (np.log(Esig[:-1]) - np.log(Esig[1:]))
        Esigmean = (Esig[:-1] + Esig[1:]) / 2
        #cvmean = Esigmean / tmean
        cvmean = Esigmean * betamean


        nub_norm = np.sum(nub)
        cv_norm = np.sum(cvmean)

        a = (nub/nub_norm)-(cvmean/cv_norm)
        return -np.diff(a)

    def calc_adjust_8(self):
        return -np.diff(np.log(self.ts_accepted))

    def calc_adjust_9(self):
        # beta density
        betas = np.asarray(self.betas)
        logls = self._get_recent_log_like()
        Esig = np.std(logls, axis=1)

        dL = -np.diff(betas) * (Esig[1:] + Esig[:-1]) / 2

        norm = -trapezoid(Esig, betas)/(len(betas)-1)
        dLn = dL - norm
        print(f'{dL=}')
        print(f'{dLn=}')

        return np.diff(dLn)


class PTSampler(LadderAdaptation):
    @contextmanager
    def _memory_checkpoints(self):
        """Do not leave a chain ahead of its RNG if a private run is interrupted."""
        backend = self.backend

        def checkpoint():
            return (backend.iteration, backend.ts_accepted.copy(), backend.seeded,
                    [(b.iteration, b.accepted.copy()) for b in backend],
                    self._random.get_state(), self._adaptation_iteration,
                    self.betas, self._swap_move.inverted)

        saved = checkpoint()

        def commit():
            nonlocal saved
            saved = checkpoint()
            return saved[4]

        try:
            yield commit
        except BaseException:
            (backend.iteration, backend.ts_accepted[:], backend.seeded, children,
             rng, self._adaptation_iteration, self.betas, self._swap_move.inverted) = saved
            for b, (iteration, accepted) in zip(backend, children):
                b.iteration = iteration
                b.accepted[:] = accepted
            self._random.set_state(rng)
            backend.random_state = rng
            if backend.iteration:
                self._previous_state = backend.get_last_sample()
            raise

    def __setstate__(self, state):
        self.__dict__.update(state)
        # Samplers saved before these optional modes retain their old path.
        self.batch_temperatures = state.get('batch_temperatures', False)
        self.jit = state.get('jit', False)
        self.vectorise_workers = state.get('vectorise_workers', 1)

    def __init__(
        self,
        nwalkers,
        ndim,
        log_like,
        log_prior,
        betas=None,
        ntemps=None,
        pool=None,
        moves=None,
        loglargs=None,
        loglkwargs=None,
        logpargs=None,
        logpkwargs=None,
        backend=None,
        vectorise=False,
        blobs_dtype=None,
        smd_history=False,
        tsw_history=True,
        adapt_tau=1000,
        adapt_nu=1,
        adapt_mode='SAR',
        parameter_names: Optional[Union[Dict[str, int], List[str]]] = None,
        batch_temperatures=False,
        jit=False,
        seed=None,
        vectorise_workers=1,
    ):
        """Initialize the adaptive parallel tempering MCMC ensemble sampler.

        Args:
            nwalkers (int): The number of walkers in each ensemble.
            ndim (int): The number of dimensions in the parameter space.
            log_like (callable): The log-likelihood function.
            log_prior (callable): The log-prior function.
            betas (Optional[Iterable[float]]): The inverse temperatures of the parallel chains.
            ntemps (Optional[int]): The number of temperatures. If None, determined from betas.
            pool (Optional[Pool]): A pool object for parallel processing.
            moves: A move, a list of moves or a list of (move, weight) pairs.
            loglargs (Optional[tuple]): Positional arguments for the log-likelihood function.
            loglkwargs (Optional[dict]): Keyword arguments for the log-likelihood function.
            logpargs (Optional[tuple]): Positional arguments for the log-prior function.
            logpkwargs (Optional[dict]): Keyword arguments for the log-prior function.
            backend (Optional[Backend]): A backend object for storing the chain.
            vectorise (Optional[bool]): Evaluate the prior and likelihood on
                arrays of shape (npoints, ndim), returning one value per point
                or a scalar constant. Likelihoods skip prior-rejected points.
                This bypasses pool and does not support parameter_names.
            blobs_dtype (Optional[dtype]): The dtype of the blobs.
            smd_history (Optional[bool]): Whether to store swap mean distance history.
            tsw_history (Optional[bool]): Whether to store temperature swap history.
            adapt_tau (Optional[int]): Halflife of adaptation.
            adapt_nu (Optional[int]): Adaptation rate.
            adapt_mode (Optional[int]): Adaptation mode.
            parameter_names (Optional[Union[Dict[str, int], List[str]]]): Parameter names.
            batch_temperatures (bool): Batch vectorised evaluations across all
                temperatures. Supports built-in two-split Stretch, DE and DE-snooker moves
                individually or in weighted mixtures.
                This changes random draw ordering, not the target distribution.
            jit (bool): Compile batched proposals, swaps and reweighting with Numba.
                Requires batch_temperatures=True; first use includes compilation.
            seed (Optional[int]): Seed a private stream for both proposals and
                swaps. A saved checkpoint takes precedence when resuming.
            vectorise_workers (int): Split vectorised likelihood batches across
                this many local processes using shared memory. Default: one
                (no subprocesses). Incompatible with an external pool.

        """
        # Parse Move
        self._parse_moves(moves, tsw_history, smd_history)
        self.batch_temperatures = bool(batch_temperatures)
        self.jit = bool(jit)
        if self.batch_temperatures:
            if not vectorise:
                raise ValueError("batch_temperatures=True requires vectorise=True")
            _TemperedMoves.validate(self._moves)
        if self.jit:
            if not self.batch_temperatures:
                raise ValueError("jit=True requires batch_temperatures=True")
            from ._compiled import get_batch_kernels
            get_batch_kernels()
        
        self.config_adaptation_halflife = adapt_tau
        self.config_adaptation_rate = adapt_nu
        self.config_adaptation_mode = adapt_mode
        self.select_adjustment(self.config_adaptation_mode)

        self.z_ngrid = 10001
        self.z_nsim = 1000 

        self.pool = pool
        self.vectorise = vectorise
        if (not isinstance(vectorise_workers, (int, np.integer))
                or isinstance(vectorise_workers, bool) or vectorise_workers < 1):
            raise ValueError("vectorise_workers must be a positive integer")
        self.vectorise_workers = int(vectorise_workers)
        if self.vectorise_workers > 1 and (not vectorise or pool is not None):
            raise ValueError("vectorise_workers > 1 requires vectorise=True and pool=None")
        self.blobs_dtype = blobs_dtype

        self.ndim = ndim
        self.nwalkers = nwalkers
        self.ntemps = ntemps or len(betas)

        if betas is not None:
            if type(betas) is np.ndarray:
                betas = list(betas)
        self.betas = betas or set_temp_ladder(ntemps, ndim)


        # Initialize random number generator
        self._random = np.random.RandomState(seed)
        # Initialize the Backend
        self._init_backend(backend, seed)

        # Wrap the log-probability functions
        self.log_prob_fn = PTWrapper(log_like, log_prior, loglargs, loglkwargs, logpargs, logpkwargs)

        # Save the parameter names
        self._parameter_names(parameter_names)


    @contextmanager
    def vectorised_pool(self):
        """Optionally keep workers alive across multiple sampling calls."""
        if self.vectorise_workers == 1 or self.log_prob_fn._parallel is not None:
            yield self
            return
        from ._parallel import shared_likelihood
        capacity = self.nwalkers * (self.ntemps if self.batch_temperatures else 1)
        with shared_likelihood(self.log_prob_fn, self.vectorise_workers, capacity, self.ndim):
            yield self

    def sample(
        self,
        initial_state, 
        nsweeps=1,
        nsteps=1,
        tune=False,
        thin_by=1,
        store=True,
        progress=False
    ):
        """Advance the chain as a generator

        Args:
            initial_state (State or ndarray[nwalkers, ndim]): The initial state of the walkers.
            nsweeps (Optional[int]): The number of sweeps to generate.
            nsteps (Optional[int]): The number of steps to generate.
            tune (Optional[bool]): If True, tune the parameters of some moves.
            thin_by (Optional[int]): Store every `thin_by` samples.
            store (Optional[bool]): If True, store the positions and log-probabilities.
            progress (Optional[bool or str]): Show a progress bar if True.

        Yields:
            State (State): The state of the ensemble at each step.

        """
        yield from self._sample(initial_state, nsweeps, nsteps, tune, thin_by, store, progress)

    def _sample(self, initial_state, nsweeps, nsteps, tune=False, thin_by=1,
                store=True, progress=False, defer_rng=False):
        self._check_sample_init(nsteps, store, thin_by)
        if self.batch_temperatures and tune:
            raise ValueError("Batched temperatures do not support tune=True")
        if self.batch_temperatures:
            batch = _TemperedMoves(self._moves, self._weights, (self.ntemps, self.nwalkers, self.ndim))
        # modify swap move in case of smd
        #self._swap_move.D_ = self.D_

        # Interpret the input as a walker state.
        state = PTState(initial_state, copy=True)
        state.seeded = self._swap_move.random is not None

        # Check and Initialize states
        self._init_states(state)
        if self.batch_temperatures and any(part.blobs is not None for part in state):
            raise ValueError("Batched temperatures do not support blobs")

        # Thin
        thin_by = int(thin_by)
        yield_step = checkpoint_step = thin_by
        nrecent = (1000 + self.nwalkers - 1) // self.nwalkers

        iterations = int(nsweeps * nsteps)
        # Store
        if store:
            self._log_like_window = None
            self.backend.grow(nsweeps)
            for t in range(self.ntemps):
                self.backend[t].grow(iterations, state[t].blobs)
        elif self._log_like_window is None:
            self._log_like_window = [deque(maxlen=nrecent) for _ in range(self.ntemps)]
            for t, backend in enumerate(self.backend):
                if backend.iteration > 0:
                    discard = max(0, backend.iteration - nrecent)
                    self._log_like_window[t].extend(row.copy() for row in backend.get_log_like(discard=discard))

        # Set up a wrapper around the relevant model functions
        map_fn = self.pool.map if self.pool is not None else map
        model = self._create_model(map_fn)
        kernels = None
        if self.jit:
            from ._compiled import get_batch_kernels
            kernels = get_batch_kernels()

        # Defer the endpoint until after swaps, except for custom hooks that
        # may inspect intermediate backend state during a sweep.
        single_write = (store and not tune and type(self) is PTSampler and
                        all(type(move) in _BATCH_MOVES for move in self._moves))
        if single_write and type(self.backend) is not PTBackend:
            from .hdf import PTHDFBackend
            single_write = type(self.backend) is PTHDFBackend
        history_modes = (self.calc_adjust_SGG, self.calc_adjust_GAO, self.calc_adjust_ETL,
                         self.calc_adjust_5, self.calc_adjust_6, self.calc_adjust_7,
                         self.calc_adjust_9)
        recent = None
        endpoint_accepted = [None] * self.ntemps
        proposals = nsteps * yield_step
        first_recent = max(0, nsteps - nrecent) * yield_step
        # Pool together the independent ensembles at each red-blue split.
        # Bound the random tape for unusually long sweeps (32 bytes/point).
        pool_batch = (
            self.pool is not None and not self.vectorise and not self.params_are_named
            and self.ntemps > 1 and len(self._moves) == 1 and not tune
            and type(self._moves[0]) is StretchMove and self._moves[0].nsplits == 2
            and self._weights[0] == 1. and not any(part.blobs is not None for part in state)
            and getattr(self.compute_log_prob, '__func__', None) is PTSampler.compute_log_prob
            and not {'propose', 'get_proposal', 'setup', 'update'} & vars(self._moves[0]).keys()
            and self.ntemps * self.nwalkers * proposals <= 2**21
        )

        native = _moves_module._ck if self.batch_temperatures else None
        workspace = None
        if (native is not None and kernels is None and type(self.log_prob_fn) is PTWrapper
                and getattr(self.compute_log_prob, '__func__', None) is PTSampler.compute_log_prob
                and 'vectorised' not in vars(self.log_prob_fn)):
            workspace = {}
        bulk = native is not None and single_write and type(self.backend) is PTBackend
        defer_rng = (defer_rng and not tune and type(self._random) is np.random.RandomState
                     and (not store or (bulk and state.seeded and nsweeps > 2)))

        # Inject the progress bar
        total = None if nsteps is None else iterations * yield_step * self.ntemps

        with ExitStack() as stack, tqdm(total=total, disable=not progress) as pbar:
            if self.vectorise_workers > 1:
                stack.enter_context(self.vectorised_pool())
            if store and hasattr(self.backend, '_write_session'):
                stack.enter_context(self.backend._write_session())
            if store and defer_rng:
                commit = stack.enter_context(self._memory_checkpoints())
            for sweep in range(nsweeps):
                # SELECT SWAP FROM RANDOM CHOICE
                swap_move = self._swap_move
                # Only the final swap diagnostics enter adaptation and history.
                if kernels is None:
                    state, self.ts_accepted, self.smd = swap_move.swap(state, compute_smd=False)
                else:
                    state, self.ts_accepted, self.smd = swap_move.swap(state, compute_smd=False, kernel=kernels[2])

                # The caller can switch adaptation modes between yields.
                if single_write and self.batch_temperatures and self.adjustment_fn in history_modes:
                    if recent is None:
                        recent = self._start_likelihood_window(nrecent - nsteps)
                else:
                    recent = None
                defer_endpoint = recent is not None or (single_write and self.adjustment_fn in (
                    self.calc_adjust_NONE, self.calc_adjust_SAR, self.calc_adjust_SMD))
                if self.batch_temperatures or pool_batch:
                    if pool_batch:
                        pooled = self._moves[0].propose_pool(model, state, proposals)
                    for step in range(proposals):
                        if pool_batch:
                            accepted = next(pooled)
                        else:
                            state, accepted = batch.propose(model, state, kernels, workspace)
                        if progress:
                            pbar.update(self.ntemps)
                        if (step + 1) % checkpoint_step == 0:
                            if recent is not None and step >= first_recent:
                                recent = self._append_likelihoods(recent, state)
                            if defer_endpoint and step + 1 == proposals:
                                endpoint_accepted = accepted
                                continue
                            if bulk and self.backend._save_batch(native, state, state.betas, accepted):
                                continue
                            for t in range(self.ntemps):
                                if store:
                                    self.backend[t].save_step(state[t], accepted[t])
                                else:
                                    self._log_like_window[t].append(state[t].log_like.copy())
                else:
                    for t in range(self.ntemps):
                        for step in range(proposals):
                            # Choose a random move
                            if len(self._moves) == 1 and self._weights[0] == 1.0:
                                # Preserve the draw used by choice(..., p=[1.0]).
                                self._random.random_sample()
                                move = self._moves[0]
                            else:
                                index = self._random.choice(len(self._moves), p=self._weights)
                                move = self._moves[index]

                            # Propose
                            state[t], accepted = move.propose(model, state[t])
                            if tune:
                                state.random_state = self._random.get_state()
                                move.tune(state[t], accepted)

                            # Save the new step
                            if (step + 1) % checkpoint_step == 0:
                                if defer_endpoint and step + 1 == proposals:
                                    endpoint_accepted[t] = accepted
                                elif store:
                                    self.backend[t].save_step(state[t], accepted)
                                else:
                                    self._log_like_window[t].append(state[t].log_like.copy())

                            if progress:
                                pbar.update(1)

                # TEMPERATURE SWAP
                if kernels is None:
                    state, self.ts_accepted, self.smd = swap_move.swap(state)
                else:
                    state, self.ts_accepted, self.smd = swap_move.swap(state, kernel=kernels[2])

                # Seeded swaps share the proposal stream, so checkpoint after
                # the final swap, not just after the final proposal.
                if (not tune or state.seeded) and (not defer_rng or sweep == nsweeps-1):
                    state.random_state = self._random.get_state()

                # TEMPERATURE LADDER ADAPTATION
                self._adaptation_iteration += nsteps
                if recent is None and kernels is None and self._adapt_rates(state, swap_move, native):
                    adjustment = None
                elif recent is None:
                    adjustment = self.calc_dss()
                else:
                    # Adapt using the pre-swap checkpoint. The next sweep
                    # must see the swapped endpoint, just like stored history.
                    self._log_like_window = recent
                    try:
                        adjustment = self.calc_dss()
                    finally:
                        self._log_like_window = None
                    recent[:, -self.nwalkers:] = state._pack()[2][:, -1000:]
                if adjustment is not None:
                    if kernels is None:
                        state = swap_move.adapt(state, adjustment)
                    else:
                        state = swap_move.adapt(state, adjustment, kernel=kernels[3])

                # SAVE
                self.betas = state.betas
                if defer_endpoint:
                    if not (bulk and self.backend._save_batch(native, state, self.betas, endpoint_accepted)):
                        for t, backend in enumerate(self.backend):
                            backend.save_step(state[t], endpoint_accepted[t])
                    self.backend._save_diagnostics(state, self.ts_accepted, self.smd)
                elif store:
                    self.backend.save_step(state, self.ts_accepted, self.smd)
                else:
                    for t in range(self.ntemps):
                        self._log_like_window[t][-1] = state[t].log_like.copy()

                if defer_rng and store and (sweep + 1) % 64 == 0 and sweep + 1 < nsweeps:
                    state.random_state = self.backend.random_state = commit()

                # Yield the result as an iterator
                yield state
                if self.batch_temperatures or pool_batch:
                    state._check_packed_views()


    def run_mcmc(self, initial_state, nsweeps=1, nsteps=1, **kwargs):
        """
        Iterate :func:`sample` for ``nsweeps`` times ``nsteps`` iterations and return the result

        Args:
            initial_state (State or ndarray[nwalkers, ndim]): The initial state or position vector. Can also be
                ``None`` to resume from where :func:``run_mcmc`` left off the
                last time it executed.
            nsteps (int): The number of steps to run.
            nsweeps (int): The number of sweeps to run.


        Other parameters are directly passed to :func:`sample`.

        This method returns the most recent result from :func:`sample`.

        """
        if initial_state is None:
            if self._previous_state is None:
                raise ValueError(
                    "Cannot have `initial_state=None` if run_mcmc has never "
                    "been called."
                )
            initial_state = self._previous_state
        
        #self.ntemps__ = initial_state.shape[0]

        results = None
        if type(self) is PTSampler and 'sample' not in vars(self):
            samples = self._sample(initial_state, nsweeps, nsteps, defer_rng=True, **kwargs)
        else:
            samples = self.sample(initial_state, nsweeps=nsweeps, nsteps=nsteps, **kwargs)
        for results in samples:
            pass

        # Store so that the ``initial_state=None`` case will work
        self._previous_state = results

        return results


    def run_auto_mcmc(self, initial_state, maxiter,
                      init_steps=100, repeats=1, **kwargs):
        """
        Iterate :func:`sample` for ``nsweeps`` times ``nsteps`` iterations and return the result

        Args:
            initial_state (State or ndarray[nwalkers, ndim]): The initial state or position vector. Can also be
                ``None`` to resume from where :func:``run_mcmc`` left off the
                last time it executed.
            nsweeps (int): The number of sweeps to run.
            nsteps (int): The number of steps to run.


        Other parameters are directly passed to :func:`sample`.

        This method returns the most recent result from :func:`sample`.

        """
        if initial_state is None:
            if self._previous_state is None:
                raise ValueError(
                    "Cannot have `initial_state=None` if run_mcmc has never "
                    "been called."
                )
            initial_state = self._previous_state

        self.steps_per_sweep = []
        results = None
        ns_ = 0
        rp_ = 0
        act = init_steps
        while ns_ <= maxiter:
            for results in self.sample(initial_state,
                                    nsweeps=repeats,
                                    nsteps=act,
                                    **kwargs):
                pass
            ns_ += act
            self.steps_per_sweep.append(act)
            #if rp_ % repeats == 0:
            x = self.backend[0].get_log_like(discard=ns_//2)
            act = round(autocorr.integrated_time(x, tol=0)[0])
            #act = round(self.backend[0].get_autocorr_time(tol=0)))
            print(f'{ns_=} | {act=}')
            #if remaining == 1:
            #    self.select_adjustment(self.config_adaptation_mode)
            #    remaining = int(np.mean(self.backend[0].get_autocorr_time(tol=0)))
            #    print(f'{remaining=}')
            #else:
            #    self.select_adjustment('00')
            #    remaining -= 1
            # Store so that the ``initial_state=None`` case will work
            
            self._previous_state = results

        return results


    def compute_log_prob(self, coords, beta):
        """Calculate the vector of log-probability for the walkers.

        This method calculates the log-probability for each walker given their
        coordinates and the inverse temperature. It handles parameter naming,
        vectorisation, and parallel processing.

        Args:
            coords (ndarray): The coordinates of the walkers.
            beta (float): The inverse temperature.

        Returns:
            Tuple[ndarray, ndarray, Optional[ndarray]]: A tuple containing the log
                probability, log likelihood, and blobs (if any).

        Raises:
            ValueError: If any parameter value is infinite or NaN, or if the
                probability function returns NaN.
        """
        p = coords

        # Check that the parameters are in physical ranges.
        if not np.isfinite(p).all():
            if np.any(np.isinf(p)):
                raise ValueError("At least one parameter value was infinite")
            raise ValueError("At least one parameter value was NaN")

        if self.params_are_named:
            p = ndarray_to_list_of_dicts(p, self.parameter_names)

        if self.vectorise:
            log_prob, log_like = self.log_prob_fn.vectorised(p, beta)
            blobs = None
        else:
            map_func = self.pool.map if self.pool is not None else map
            # Keep NumPy's beta scalar dtype without allocating per walker.
            betas = np.asarray(beta)
            if betas.ndim and betas.shape != (len(p),):
                raise ValueError("Supply one beta per point in a temperature batch")
            values_by_point = betas if betas.ndim else repeat(betas[()])
            results = list(map_func(self.log_prob_fn, zip(p, values_by_point)))

            # Most callbacks return two scalars without blobs. Fortran order
            # makes the two output columns contiguous without another copy.
            values = None
            if results:
                try:
                    if len(results[0]) == 2:
                        values = np.asarray(results, dtype=float, order='F')
                except (TypeError, ValueError, OverflowError):
                    pass
            if values is not None and values.shape == (len(p), 2):
                log_prob, log_like = values.T
                blobs = None
            else:
                try:
                    log_prob = np.array([_scalar(l[0]) for l in results])
                    log_like = np.array([_scalar(l[1]) for l in results])
                    blobs = [l[2:] for l in results if len(l) > 2]
                    blobs = self._process_blobs(blobs) if blobs else None
                except Exception as e:
                    raise ValueError(f"Error in log_prob_fn: {e}") from e

        max_log_prob = log_prob.max(initial=-np.inf)
        if np.isnan(max_log_prob):
            raise ValueError("Probability function returned NaN")
        if max_log_prob == np.inf:
            raise ValueError("Probability function returned positive infinity")

        return log_prob, log_like, blobs


    def reset(self):
        """Reset the book-keeping parameters.

        This method resets the backend, clearing all stored data and resetting the
        iteration counter. It also re-initializes the backend with the current
        number of temperatures, walkers, dimensions, and swap history settings.
        """
        self.backend.reset(self.ntemps, self.nwalkers, self.ndim,
                           smd_hist=self._swap_move.smd_hist, tsw_hist=self._swap_move.tsw_hist)
        self._previous_state = None
        self._log_like_window = None
        self._adaptation_iteration = 0


    def get_evidence_ti(self, discard=0, thin=1, mode='obm',
                        ba=None, bb=None, pchip=True,
                        fixed_ladder=True, batch_size=None,
                        spe_kernel='bartlett'):

        L = self.get_log_like(discard=discard, thin=thin)  # shape=(ntemps, nsweeps, nwalkers)
        B = self.get_betas(discard=discard, thin=thin)  # shape=(ntemps, nsweeps)

        from .utils import get_ti
        return get_ti(B, L,
                      pchip=pchip,
                      ba=ba,
                      bb=bb,
                      fixed_ladder=fixed_ladder,
                      mode=mode,
                      batch_size=batch_size,
                      spe_kernel=spe_kernel)


    def get_evidence_ss(self, discard=0, thin=1, mode='obm',
                        ba=None, bb=None, bridge=True,
                        fixed_ladder=True, batch_size=None,
                        spe_kernel='bartlett'):
        
        L = self.get_log_like(discard=discard, thin=thin)  # shape=(ntemps, nsweeps, nwalkers)
        B = self.get_betas(discard=discard, thin=thin)  # shape=(ntemps, nsweeps)

        from .utils import get_ss
        return get_ss(B, L,
                      mode=mode,
                      ba=ba, bb=bb, bridge=bridge,
                      fixed_ladder=fixed_ladder, batch_size=batch_size,
                      spe_kernel=spe_kernel)


    def get_evidence_mbar(self, discard=0, thin=1, mode='obm',
                          ba=None, bb=None, fixed_ladder=True,
                          batch_size=None, spe_kernel='bartlett',
                          allow_partial=False, return_diagnostics=False,
                          tol=1e-10, maxiter=10000, overlap_threshold=1e-3):
        """Combine all temperatures with MBAR on a frozen ladder.

        Adapt during warmup, freeze the ladder, settle, then retain production
        draws. Absolute evidence requires a normalized prior, finite stored
        log likelihoods, and both beta=0 and beta=1. No new probability
        evaluations are performed.

        Args:
            discard (int): Stored iterations to discard before estimation.
            thin (int): Retain every ``thin``-th stored iteration, using the
                same selection as :meth:`get_log_like` and :meth:`get_betas`.
            mode (str): Long-run variance estimator, ``'obm'`` (overlapping
                batch means) or ``'spe'`` (spectral/HAC).
            ba (int or None): Inclusive lower index in ascending-beta order.
            bb (int or None): Inclusive upper index in ascending-beta order.
            fixed_ladder (bool): Compatibility argument. Drifting retained
                ladders are rejected regardless of this value.
            batch_size (int or None): OBM batch length or spectral bandwidth.
            spe_kernel (str): Spectral kernel; defaults to ``'bartlett'``.
            allow_partial (bool): Permit a partial ladder, returning
                ``log Z(beta_max) - log Z(beta_min)`` instead of absolute
                log evidence. Defaults to False.
            return_diagnostics (bool): Also return convergence and overlap
                diagnostics, including all fitted log normalizers.
            tol (float): Positive numerical solver tolerance.
            maxiter (int): Maximum MBAR solver function evaluations.
            overlap_threshold (float): Minimum overlap spectral gap for a
                finite MCSE. Below this threshold, warn and return infinity.

        Returns:
            tuple: ``(log_evidence, mcse)``, or
            ``(log_evidence, mcse, diagnostics)`` when requested. The MCSE
            accounts for ensemble, cross-temperature, and serial dependence;
            it does not measure missed modes or incomplete equilibration.

        Raises:
            ValueError: The retained data have a changing ladder, missing
                endpoints, fewer than three iterations, or unidentified
                normalizing-constant differences.
            RuntimeError: The MBAR equations fail to converge.

        See :func:`reddemcee.evidence.get_mbar` for standalone array input.
        """
        from .evidence import get_mbar
        return get_mbar(self.get_betas(discard=discard, thin=thin),
                        self.get_log_like(discard=discard, thin=thin),
                        mode=mode, ba=ba, bb=bb, fixed_ladder=fixed_ladder,
                        batch_size=batch_size, spe_kernel=spe_kernel,
                        allow_partial=allow_partial,
                        return_diagnostics=return_diagnostics, tol=tol,
                        maxiter=maxiter, overlap_threshold=overlap_threshold)


    def get_evidence_hybrid(self, discard=0, nbetacut=None,
                            nbetacut_crit='max',
                            ti_args=None, ss_args=None):
        if ti_args is None:
            ti_args = {'mode':'obm',
                       'ba':None, 'bb':None, 'pchip':True,
                       'fixed_ladder':True, 'batch_size':None,
                       'spe_kernel':'bartlett'}

        if ss_args is None:
            ss_args = {'mode':'obm',
                       'ba':None, 'bb':None, 'bridge':True,
                       'fixed_ladder':True, 'batch_size':None,
                       'spe_kernel':'bartlett'}


        L = self.get_log_like(discard=discard)  # shape=(ntemps, nsweeps, nwalkers)
        B = self.get_betas(discard=discard)  # shape=(ntemps, nsweeps)    

        

        if nbetacut is None:
            if nbetacut_crit == 'max':
                all_cuts = self._hybrid_max(B)
                        #print(f'{max_index=}')
            elif nbetacut_crit=='tri':
                all_cuts = self._hybrid_tri(B, L)
                        #print(max_index)
            else:
                print('MODE NOT DETECTED')
        else:
            all_cuts = self._hybrid_def(nbetacut)
        
        ti_args['ba'] = all_cuts[0]
        ti_args['bb'] = all_cuts[1]

        ss_args['ba'] = all_cuts[2]
        ss_args['bb'] = all_cuts[3]

        from .utils import get_ss, get_ti

        zti, ztierr = get_ti(B, L, **ti_args)

        zss, zsserr = get_ss(B, L, **ss_args)

        z_hat = zti + zss
        err_tot = np.sqrt(zsserr**2 + ztierr**2)

        return z_hat, err_tot




    def _hybrid_max(self, B):
        betas = B[::-1, -1].copy()
        if betas[0] == 0:
            betas[0] = np.finfo(np.float32).eps
        y = 1/np.diff(np.log(betas))
        max_index = np.argmax(y)
        return self._hybrid_def(max_index)

    def _hybrid_tri(self, B, L):
        x = B[::-1, -1]
        y = np.mean(np.mean(L, axis=2), axis=1)[::-1]

        cuad = np.diff(x) * y[:-1]
        triang = np.diff(x) * np.diff(y)/2
        mask = triang<=cuad

        max_index = np.sum(mask)
        return self._hybrid_def(max_index)

    def _hybrid_def(self, nbetacut):
        ba_ti = 0
        bb_ti = nbetacut
        ba_ss = nbetacut
        bb_ss = self.ntemps - 1

        return ba_ti, bb_ti, ba_ss, bb_ss




    def get_autocorr_time(self, **kwargs):
        """Get the estimated autocorrelation time.

        This method returns the estimated autocorrelation time from the backend. It is useful
        for assessing the convergence of the chains.

        Args:
            **kwargs (Optional[dict]): Additional keyword arguments passed to the backend.

        Returns:
            (ndarray): The estimated autocorrelation time.
        """
        return self.backend.get_autocorr_time(**kwargs)

    def get_betas(self, **kwargs):
        """Get the betas of the chains.

        This method returns the betas history of the chains from the backend. It is useful
        for checking the temperature ladder adaptation.

        Args:
            **kwargs (Optional[dict]): Additional keyword arguments passed to the backend.

        Returns:
            (ndarray): The betas of the chains.
        """
        return self.get_value("beta_history", **kwargs)

    def get_chain(self, **kwargs):
        """Get the chain of samples.

        This method returns the chain of samples from the backend. It is useful
        for analyzing the posterior distribution.

        Args:
            **kwargs (Optional[dict]): Additional keyword arguments passed to the backend.

        Returns:
            (ndarray): The chain of samples.
        """
        return self.get_value("chain", **kwargs)

    def get_blobs(self, **kwargs):
        """Get the blobs.

        This method returns the blobs from the backend. Blobs are extra information
        returned by the log-probability function.
        Args:
            **kwargs (Optional[dict]): Additional keyword arguments passed to the backend.

        Returns:
            (ndarray): The chain of samples.
        """
        return self.get_value("blobs", **kwargs)

    def get_log_prob(self, **kwargs):
        """Get the log probability.

        This method returns the log probability from the backend. It is useful for
        analyzing the convergence of the chains.

        Args:
            **kwargs (Optional[dict]): Additional keyword arguments passed to the backend.

        Returns:
            (ndarray): The log probability.
        """
        return self.get_value("log_prob", **kwargs)

    def get_log_like(self, **kwargs):
        """Get the log likelihood.

        This method returns the log likelihood from the backend. It is useful for
        analyzing the posterior distribution.

        Args:
            **kwargs (Optional[dict]): Additional keyword arguments passed to the backend.

        Returns:
            (ndarray): The log likelihood.
        """
        return self.get_value("log_like", **kwargs)

    def get_last_sample(self, **kwargs):
        """Get the last sample.

        This method returns the last sample from the backend. It is useful for
        checking the current state of the chains.

        Args:
            **kwargs (Optional[dict]): Additional keyword arguments passed to the backend.

        Returns:
            (State): The last sample.
        """
        return self.backend.get_last_sample()

    def get_value(self, name, **kwargs):
        """Get a value from the backend.

        This method returns a value from the backend by its name. It is useful for
        accessing specific data stored during sampling.

        Args:
            name (str): The name of the value to retrieve.
            **kwargs (Optional[dict]): Additional keyword arguments passed to the backend.

        Returns:
            The value from the backend.
        """
        return self.backend.get_value(name, **kwargs)


    def _parse_moves(self, moves, tsw_history, smd_history):
        """Parse and initialize the moves"""
        if moves is None:
            self._moves = [StretchMove()]
            self._weights = [1.0]
        elif isinstance(moves, Iterable):
            # Check if moves is a sequence of (move, weight) tuples
            moves = list(moves)
            if not moves:
                raise ValueError("Provide at least one move")
            first_elem = moves[0]
            if isinstance(first_elem, tuple) and len(first_elem) == 2:
                self._moves, self._weights = zip(*moves)
            else:
                self._moves = moves
                self._weights = np.ones(len(self._moves))
        else:
            self._moves = [moves]
            self._weights = [1.0]

        self._weights = np.array(self._weights, dtype=float)
        total = np.sum(self._weights)
        if not np.isfinite(total) or total <= 0. or np.any(self._weights < 0.):
            raise ValueError("Move weights must be finite, non-negative and sum to a positive value")
        self._weights /= total

        # Parse the APT move schedule
        self._swap_move = PTMove()
        self._swap_move.tsw_hist = bool(tsw_history)

        if smd_history:
            self._swap_move.smd_hist = True

    def _process_blobs(self, blobs):
        """Process blobs to ensure consistent dtype and shape"""
        if self.blobs_dtype is not None:
            dt = self.blobs_dtype
        else:
            try:
                dt = np.array(blobs[0]).dtype
            except Exception:
                dt = np.dtype('object')
        return np.array(blobs, dtype=dt)

    def _check_sample_init(self, nsteps, store, thin_by):
        if nsteps is None and store:
            raise ValueError("'store' must be False when 'nsteps' is None")
        if thin_by <= 0:
            raise ValueError("Invalid thinning argument")

    def _check_states(self, states):
        states_shape = np.shape(states)
        if states_shape != (self.ntemps, self.nwalkers, self.ndim):
            raise ValueError(f"incompatible input dimensions {states_shape}")
        
        for st in states:
            if not walkers_independent(st.coords):
                raise ValueError(
                    "Initial state has a large condition number. "
                    "Make sure that your walkers are linearly independent for the "
                    "best performance"
                )

    def _init_states(self, states):
        # Check the dimensions and walker independence
        self._check_states(states)

        for t in range(self.ntemps):
            state = states[t]
            beta = self.betas[t]

            if state.log_prob is None:
                state.beta = beta
                state.log_prob, state.log_like, state.blobs = self.compute_log_prob(state.coords, beta)

            if np.shape(state.log_prob) != (self.nwalkers,):
                raise ValueError("incompatible input dimensions")
            if np.any(np.isnan(state.log_prob)):
                raise ValueError("The initial log_prob was NaN")        
            if beta > 0 and not np.all(np.isfinite(state.log_prob)):
                raise ValueError("Initial walkers at positive temperature must have finite log probability")

    def _create_model(self, map_fn):
        """Create a model for log probability calculations."""
        return namedtuple("Model", ("log_prob_fn", "compute_log_prob_fn", "map_fn", "random"))(
            self.log_prob_fn, self.compute_log_prob, map_fn, self._random
        )

    def _init_backend(self, backend, seed=None):

        self.backend = PTBackend() if backend is None else backend
        self._previous_state = None
        self._log_like_window = None
        if not self.backend.initialized:
            self.backend.reset(self.ntemps, self.nwalkers, self.ndim,
                               smd_hist=self._swap_move.smd_hist, tsw_hist=self._swap_move.tsw_hist)

            self.backend.random_state = (np.random.get_state() if seed is None
                                         else self._random.get_state())

        seeded = seed is not None
        if self.backend.iteration > 0:
            self._previous_state = self.get_last_sample()
            self.betas = self._previous_state.betas
            seeded = getattr(self.backend, 'seeded', False)
            rstate = self._previous_state.random_state
        elif seeded:
            rstate = self._random.get_state()
        else:
            rstate = self.backend.random_state

        self._adaptation_iteration = self.backend[0].iteration
        self._random.set_state(np.random.get_state() if rstate is None else rstate)
        self._swap_move.random = self._random if seeded else None

    def _parameter_names(self, parameter_names):
        self.params_are_named: bool = parameter_names is not None
        if self.params_are_named:
            assert isinstance(parameter_names, (list, dict))
            assert not self.vectorise, "Named parameters with vectorisation unsupported for now"

            if isinstance(parameter_names, list):
                assert len(parameter_names) == self.ndim, "Name all parameters or set `parameter_names` to `None`"
                parameter_names = {name: i for i, name in enumerate(parameter_names)}

            values = [
                v if isinstance(v, list) else [v]
                for v in parameter_names.values()
            ]
            values = {item for sublist in values for item in sublist}
            assert values == set(range(self.ndim)), f"Not all values appear -- set should be 0 to {self.ndim-1}"
            self.parameter_names = parameter_names

    @property
    def iteration(self):
        return self.backend.iteration


    @property
    def acceptance_fraction(self):
        """The fraction of proposed steps that were accepted."""
        return self.backend.accepted / float(self.backend[0].iteration)


    #@property
    def get_tsw(self, **kwargs):
        #temperature_swap_fraction
        """The fraction of proposed swaps that were accepted."""
        return self.backend.get_tsw(**kwargs)


    #@property
    def get_smd(self, **kwargs):
        # swap_mean_distance
        """The swap mean distance, normalised."""
        return self.backend.get_smd(**kwargs)


    def __getstate__(self):
        # In order to be generally picklable, we need to discard the pool
        # object before trying.
        d = self.__dict__.copy()
        d["pool"] = None
        return d



def walkers_independent(coords):
    if not np.all(np.isfinite(coords)):
        return False
    C = coords - np.mean(coords, axis=0)[None, :]
    C_colmax = np.amax(np.abs(C), axis=0)
    if np.any(C_colmax == 0):
        return False
    C /= C_colmax
    C_colsum = np.sqrt(np.sum(C**2, axis=0))
    C /= C_colsum
    return np.linalg.cond(C.astype(float)) <= 1e8


def ndarray_to_list_of_dicts(
    x: np.ndarray, key_map: Dict[str, Union[int, List[int]]]
) -> List[Dict[str, Union[np.number, np.ndarray]]]:
    """
    A helper function to convert a ``np.ndarray`` into a list
    of dictionaries of parameters. Used when parameters are named.

    Args:
      x (np.ndarray): parameter array of shape ``(N, n_dim)``, where
        ``N`` is an integer
      key_map (Dict[str, Union[int, List[int]]):

    Returns:
      list of dictionaries of parameters
    """
    return [{key: xi[val] for key, val in key_map.items()} for xi in x]


def _scalar(fx):
    # Make sure a value is a true scalar
    # 1.0, np.float64(1.0), np.array([1.0]), np.array(1.0)
    if not np.isscalar(fx):
        try:
            fx = np.asarray(fx).item()
        except (TypeError, ValueError) as e:
            raise ValueError("log_prob_fn should return scalar") from e
    return float(fx)
