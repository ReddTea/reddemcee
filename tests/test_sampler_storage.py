"""Stored sweep endpoints must agree with the returned, tempered state."""

import numpy as np
import pytest

from reddemcee import PTSampler
from reddemcee.moves import StretchMove
from reddemcee.utils import get_ss
import reddemcee.sampler as sampler_module


def log_like(coords):
    return -0.5 * np.sum((coords - 1) ** 2)


def log_prior(coords):
    return -0.5 * np.sum(coords ** 2) / 9


@pytest.fixture(autouse=True)
def preserve_random_state():
    previous = np.random.get_state()
    np.random.seed(216)
    try:
        yield
    finally:
        np.random.set_state(previous)


@pytest.mark.parametrize("nsteps", [1, 3])
def test_stored_endpoint_matches_swapped_adapted_state(nsteps):
    sampler = PTSampler(12, 2, log_like, log_prior, betas=[1, 0.1, 0],
                        adapt_mode="SAR", adapt_nu=10)
    initial = np.random.RandomState(91).normal(size=(3, 12, 2))
    for sweep, state in enumerate(sampler.sample(initial, 5, nsteps), 1):
        stored = sampler.get_last_sample()
        for t in range(3):
            assert sampler.backend[t].iteration == sweep * nsteps
            for name in ("coords", "log_like", "log_prob", "beta"):
                np.testing.assert_array_equal(getattr(stored[t], name), getattr(state[t], name))
        chain = sampler.get_chain()
        likelihood = -0.5 * np.sum((chain - 1) ** 2, axis=-1)
        prior = -0.5 * np.sum(chain ** 2, axis=-1) / 9
        np.testing.assert_allclose(sampler.get_log_like(), likelihood)
        np.testing.assert_allclose(sampler.get_log_prob(),
                                   prior + likelihood * sampler.get_betas()[..., None], atol=1e-12)


@pytest.mark.parametrize("store", [True, False])
def test_single_temperature_without_adaptation_can_resume(store):
    sampler = PTSampler(8, 2, log_like, log_prior, betas=[1], adapt_mode="NONE")
    initial = np.random.RandomState(123).normal(size=(1, 8, 2))
    sampler.run_mcmc(initial, 3, 2, store=store)
    state = sampler.run_mcmc(None, 2, 3, store=store)
    assert np.all(np.isfinite(state[0].log_prob))
    assert state[0].beta == 1
    assert sampler.backend[0].iteration == (12 if store else 0)


@pytest.mark.parametrize("mode", ["NONE", "SAR", "SMD"])
@pytest.mark.parametrize("nsteps", [1, 3])
def test_ordinary_stretch_deferred_endpoint_matches_custom_backend(mode, nsteps):
    from reddemcee.backend import PTBackend

    class ReferenceBackend(PTBackend):
        def save_step(self, states, ts_accepted, smd=None):
            assert all(child.iteration == (self.iteration+1)*nsteps for child in self)
            super().save_step(states, ts_accepted, smd)

    results = []
    for backend in (ReferenceBackend(), PTBackend()):
        np.random.seed(11)
        sampler = PTSampler(9, 2, log_like, log_prior, betas=[1., .4, .1, 0.],
                            backend=backend, adapt_mode=mode, smd_history=True)
        sampler.run_mcmc(np.random.randn(4, 9, 2), 5, nsteps, thin_by=3)
        sampler.run_mcmc(None, 2, nsteps, thin_by=2)
        results.append((sampler.get_chain(), sampler.get_log_prob(), sampler.get_log_like(),
                        sampler.get_betas(), sampler.get_smd(), sampler.get_tsw(),
                        backend.accepted, backend.ts_accepted))
    for expected, actual in zip(*results):
        np.testing.assert_array_equal(actual, expected)


def test_stepping_stone_evidence_honors_retained_sample_thinning():
    sampler = PTSampler(12, 2, log_like, log_prior, betas=[1, 0.1, 0],
                        adapt_mode="NONE")
    sampler.run_mcmc(np.random.RandomState(8).normal(size=(3, 12, 2)), 18)
    expected = get_ss(sampler.get_betas(discard=2, thin=3),
                       sampler.get_log_like(discard=2, thin=3))
    np.testing.assert_allclose(sampler.get_evidence_ss(discard=2, thin=3), expected)


def test_hybrid_cut_selection_does_not_modify_temperature_history():
    sampler = PTSampler(8, 2, log_like, log_prior, betas=[1, 0.3, 0],
                        adapt_mode="NONE")
    history = np.tile(np.array([1., .3, 0.])[:, None], (1, 4))
    original = history.copy()
    sampler._hybrid_max(history)
    np.testing.assert_array_equal(history, original)


@pytest.mark.parametrize("store", [True, False])
@pytest.mark.parametrize("tune", [True, False])
def test_weighted_identical_moves_preserve_single_move_trajectory_and_rng(store, tune):
    initial = np.random.RandomState(91).normal(size=(3, 12, 2))
    reference = None
    for moves in (None, [(StretchMove(), .3), (StretchMove(), .7)]):
        np.random.seed(22)
        sampler = PTSampler(12, 2, log_like, log_prior, betas=[1, .5, 0],
                            adapt_mode="NONE", moves=moves)
        state = sampler.run_mcmc(initial, 4, 2, store=store, tune=tune)
        arrays = [np.stack([getattr(part, name) for part in state])
                  for name in ("coords", "log_prob", "log_like")]
        if store:
            arrays.extend([sampler.get_chain(), sampler.get_log_prob(), sampler.get_betas()])
        for random_state in (sampler._random.get_state(), np.random.get_state(), state.random_state):
            arrays.extend([random_state[1], np.asarray(random_state[2:])])
        if reference is None:
            reference = arrays
        else:
            for actual, expected in zip(arrays, reference):
                np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("store", [True, False])
@pytest.mark.parametrize("mode", ["SAR", "SMD", "ETL"])
@pytest.mark.parametrize("nsteps", [1, 3])
def test_skipping_initial_smd_preserves_adaptation_histories_and_rng(store, mode, nsteps):
    initial = np.random.RandomState(91).normal(size=(4, 12, 2))
    reference = None
    for always_compute_smd in (True, False):
        np.random.seed(22)
        sampler = PTSampler(12, 2, log_like, log_prior, betas=[1, .5, .1, 0],
                            adapt_mode=mode, smd_history=True, tsw_history=True)
        if always_compute_smd:
            original_swap = sampler._swap_move.swap
            sampler._swap_move.swap = lambda state, compute_smd=True: original_swap(state)
        state = sampler.run_mcmc(initial, 4, nsteps, store=store, thin_by=2)
        state = sampler.run_mcmc(None, 3, nsteps, store=store, thin_by=2)
        arrays = [np.stack([getattr(part, name) for part in state])
                  for name in ("coords", "log_prob", "log_like", "beta")]
        arrays.extend([sampler.ts_accepted, sampler.smd])
        if store:
            arrays.extend([sampler.get_chain(), sampler.get_log_prob(),
                           sampler.get_log_like(), sampler.get_betas(),
                           sampler.get_tsw(), sampler.get_smd(), sampler.backend.accepted])
        for rng in (sampler._random.get_state(), np.random.get_state()):
            arrays.extend([rng[1], np.asarray(rng[2:])])
        if reference is None:
            reference = arrays
        else:
            for actual, expected in zip(arrays, reference):
                np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("nsteps,thin_by", [(1, 1), (2, 3), (3, 2)])
def test_progress_counts_all_proposals_and_does_not_change_thinned_sampling(monkeypatch, nsteps, thin_by):
    bars = []

    class Progress:
        def __init__(self, total, disable):
            self.total = total
            self.disable = disable
            self.updates = 0
            bars.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def update(self, count):
            self.updates += count

    monkeypatch.setattr(sampler_module, "tqdm", Progress)
    initial = np.random.RandomState(91).normal(size=(3, 12, 2))
    reference = None
    for progress in (False, True):
        np.random.seed(22)
        sampler = PTSampler(12, 2, log_like, log_prior, betas=[1, .5, 0])
        sampler.run_mcmc(initial, 4, nsteps, thin_by=thin_by, progress=progress)
        assert sampler.get_chain().shape == (3, 4*nsteps, 12, 2)
        assert bars[-1].total == 4*nsteps*thin_by*3
        assert bars[-1].updates == (bars[-1].total if progress else 0)
        actual = sampler.get_chain()
        if reference is None:
            reference = actual
        else:
            np.testing.assert_array_equal(actual, reference)
