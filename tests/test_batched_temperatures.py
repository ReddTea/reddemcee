"""Batched red-blue kernels: tempering, storage and analytic posterior checks."""

import numpy as np
import pytest

from reddemcee import PTSampler
from reddemcee.backend import PTBackend
from reddemcee.moves import DESnookerMove, DifferentialEvolutionMove, PTMove, StretchMove
from reddemcee.state import PTState, State


def log_like(x):
    return -.5 * np.sum((x - 1.)**2, axis=-1) - x.shape[-1]*np.log(2*np.pi)/2


def log_prior(x):
    return -.125 * np.sum(x**2, axis=-1) - x.shape[-1]*np.log(8*np.pi)/2


@pytest.fixture(autouse=True)
def preserve_random_state():
    previous = np.random.get_state()
    try:
        yield
    finally:
        np.random.set_state(previous)


@pytest.fixture(params=[False, True], ids=['numpy', 'jit'])
def compiled(request):
    if request.param:
        pytest.importorskip('numba')
    return request.param


def make_sampler(compiled=False, **kwargs):
    return PTSampler(11, 2, log_like, log_prior, betas=[1., .5, .1, 0.],
                     vectorise=True, batch_temperatures=True, jit=compiled,
                     smd_history=True, tsw_history=True, **kwargs)


@pytest.mark.parametrize('constant_prior', [False, True])
def test_mixed_beta_probabilities_match_separate_temperature_evaluations(constant_prior):
    coords = np.random.RandomState(21).normal(size=(15, 2))
    coords[1] = 10
    betas = np.repeat([1., .2, 0.], 5)

    def likelihood(x):
        return np.where(x[:, 0] > 0, -np.inf, -.5*np.sum(x*x, axis=-1))

    def prior(x):
        return 0. if constant_prior else np.where(np.all(np.abs(x) < 4, axis=-1), -2., -np.inf)

    sampler = PTSampler(8, 2, likelihood, prior, betas=[1, .2, 0], vectorise=True)
    with np.errstate(invalid='raise'):
        actual = sampler.compute_log_prob(coords, betas)
        separate = [sampler.compute_log_prob(coords[5*t:5*t+5], beta)
                    for t, beta in enumerate([1., .2, 0.])]
    for i in (0, 1):
        np.testing.assert_array_equal(actual[i], np.concatenate([part[i] for part in separate]))
    assert not np.shares_memory(actual[0], actual[1])
    with pytest.raises(ValueError, match='one beta per point'):
        sampler.compute_log_prob(coords, np.ones(14))


@pytest.mark.parametrize('invalid', [np.nan, np.inf])
def test_mixed_betas_reject_invalid_likelihood_even_at_beta_zero(invalid):
    sampler = PTSampler(8, 2, lambda x: invalid, lambda x: 0.,
                        betas=[1., 0.], vectorise=True)
    with np.errstate(invalid='ignore'):
        with pytest.raises(ValueError, match='returned'):
            sampler.compute_log_prob(np.zeros((8, 2)), np.zeros(8))


@pytest.mark.parametrize('options', [
    dict(vectorise=False, batch_temperatures=True),
    dict(vectorise=True, jit=True),
    dict(vectorise=True, batch_temperatures=True, moves=DifferentialEvolutionMove(nsplits=3)),
    dict(vectorise=True, batch_temperatures=True, moves=DESnookerMove(nsplits=4)),
    dict(vectorise=True, batch_temperatures=True, moves=StretchMove(nsplits=3)),
    dict(vectorise=True, batch_temperatures=True, moves=[StretchMove(), object()]),
])
def test_unsupported_configurations_fail_explicitly(options):
    with pytest.raises(ValueError):
        PTSampler(8, 2, log_like, log_prior, betas=[1., 0.], **options)


@pytest.mark.parametrize('weights', [(0., 0.), (-1., -2.), (np.nan, .5), (1., np.inf)])
def test_invalid_mixture_weights_are_rejected(weights):
    with pytest.raises(ValueError, match='weights'):
        make_sampler(moves=zip([StretchMove(), DifferentialEvolutionMove()], weights))


def test_move_generator_keeps_first_entry():
    moves = [StretchMove(), DifferentialEvolutionMove()]
    sampler = make_sampler(moves=zip(moves, [2., 3.]))
    assert list(sampler._moves) == moves
    np.testing.assert_array_equal(sampler._weights, [.4, .6])


def test_batched_tuning_fails_before_history_allocation():
    sampler = make_sampler()
    with pytest.raises(ValueError, match='tune=True'):
        sampler.run_mcmc(np.zeros((4, 11, 2)), 2, tune=True)
    assert sampler.backend[0].chain.shape[0] == 0


def test_de_requires_two_complementary_walkers_even_when_live_dangerously():
    sampler = PTSampler(3, 1, log_like, log_prior, betas=[1., 0.],
                        vectorise=True, batch_temperatures=True,
                        moves=DifferentialEvolutionMove(live_dangerously=True))
    with pytest.raises(RuntimeError, match='2 complementary walkers'):
        sampler.run_mcmc(np.zeros((2, 3, 1)), 1)


def test_mixture_selects_once_per_temperature_for_both_splits(compiled):
    from types import SimpleNamespace
    from reddemcee._compiled import get_batch_kernels
    from reddemcee.moves import _TemperedMoves

    # Identity stretch vs a nonzero DE step. With flat probabilities both
    # moves accept every proposal; the unchanged rows identify the schedule.
    coords = np.arange(12*7, dtype=float).reshape(12, 7, 1)
    state = PTState([State(x.copy(), beta=1., log_prob=np.zeros(7),
                           log_like=np.zeros(7)) for x in coords])
    moves = [StretchMove(a=1.), DifferentialEvolutionMove(gamma0=.3, sigma=0.,
                                                           randomize_split=False)]
    weights = [.4, .6]
    rng = np.random.RandomState(12)
    choices = rng.choice(2, size=12, p=weights)
    assert set(choices) == {0, 1}
    model = SimpleNamespace(random=np.random.RandomState(12),
                            compute_log_prob_fn=lambda q, b: (np.zeros(len(q)), np.zeros(len(q)), None))
    batch = _TemperedMoves(moves, weights, state.shape)
    _, accepted = batch.propose(model, state, get_batch_kernels() if compiled else None)
    assert accepted.all()
    changed = state._pack()[0] != coords
    np.testing.assert_array_equal(changed, np.broadcast_to(choices[:, None, None], changed.shape))
    # Temperature offsets must cancel; partners never come from another row.
    assert np.max(np.abs(state._pack()[0] - coords)) < 3.


def test_numba_is_optional_and_missing_dependency_has_actionable_error(monkeypatch):
    import sys
    from reddemcee._compiled import get_batch_kernels
    monkeypatch.setitem(sys.modules, 'numba', None)
    sampler = make_sampler(False)
    sampler.run_mcmc(np.random.RandomState(9).normal(size=(4, 11, 2)), 2)
    with pytest.raises(ImportError, match=r'reddemcee\[fast\]'):
        get_batch_kernels.__wrapped__()


def test_legacy_sampler_pickle_defaults_to_original_sampling_path():
    import pickle
    sampler = PTSampler(8, 2, log_like, log_prior, betas=[1., .5, 0.], vectorise=True)
    del sampler.batch_temperatures
    del sampler.jit
    restored = pickle.loads(pickle.dumps(sampler))
    assert restored.batch_temperatures is False
    assert restored.jit is False
    restored.run_mcmc(np.random.RandomState(3).normal(size=(3, 8, 2)), 2)
    assert restored.get_chain().shape == (3, 2, 8, 2)


@pytest.mark.parametrize('moves', [None, DifferentialEvolutionMove(), DESnookerMove(),
                                   [StretchMove(), DifferentialEvolutionMove(), DESnookerMove()],
                                   [(StretchMove(a=1.6), .4), (DifferentialEvolutionMove(), .6)]])
def test_batched_likelihood_call_count_is_independent_of_temperature_count(compiled, moves):
    sizes = []

    def likelihood(x):
        sizes.append(len(x))
        return -.5*np.sum(x*x, axis=-1)

    np.random.seed(7)
    sampler = PTSampler(7, 2, likelihood, lambda x: 0., betas=[1., .5, 0.],
                        vectorise=True, batch_temperatures=True, jit=compiled, moves=moves)
    sampler.run_mcmc(np.random.randn(3, 7, 2), 2, 2, thin_by=2)
    assert sizes[:3] == [7, 7, 7]
    assert sizes[3:] == [12, 9]*8
    assert sampler.get_chain().shape == (3, 4, 7, 2)


@pytest.mark.parametrize('ntemps', [1, 4])
def test_batched_seed_repeats_and_supports_single_temperature(compiled, ntemps):
    chains = []
    for _ in range(2):
        np.random.seed(71)
        sampler = PTSampler(8, 2, log_like, log_prior,
                            betas=list(np.linspace(1., 0., ntemps)),
                            vectorise=True, batch_temperatures=True, jit=compiled,
                            adapt_mode='NONE')
        sampler.run_mcmc(np.random.randn(ntemps, 8, 2), 4)
        chains.append(sampler.get_chain())
    np.testing.assert_array_equal(*chains)


def test_packed_sweeps_honour_replaced_child_arrays_between_yields(compiled):
    checking = [False]

    def likelihood(x):
        if checking[0]:
            assert np.all(x[:, 0] > 49.)
        return log_like(x)

    np.random.seed(5)
    sampler = PTSampler(8, 2, likelihood, log_prior, betas=[1., .5, 0.],
                        vectorise=True, batch_temperatures=True, jit=compiled,
                        adapt_mode='NONE')
    samples = sampler.sample(np.random.randn(3, 8, 2), 2)
    state = next(samples)
    for part in state:
        part.coords = 50. + .01*np.random.randn(8, 2)
        part.log_like = log_like(part.coords)
        part.log_prob = log_prior(part.coords) + part.beta*part.log_like
    checking[0] = True
    next(samples)
    with pytest.raises(StopIteration):
        next(samples)


def test_packed_state_roundtrip_preserves_edits_and_detaches_history():
    import pickle
    np.random.seed(71)
    sampler = make_sampler()
    samples = sampler.sample(np.random.randn(4, 11, 2), 3)
    state = next(samples)
    first = sampler.get_chain()
    next(samples)
    restored = pickle.loads(pickle.dumps(state))
    restored[0].coords[0, 0] = 123.
    coords, prob, like = restored._pack()
    assert coords[0, 0, 0] == 123.
    assert np.shares_memory(restored[0].log_like, like)
    assert np.shares_memory(restored[0].log_prob, prob)
    assert not np.shares_memory(state[0].coords, coords)
    np.testing.assert_array_equal(sampler.get_chain()[:, :1], first)


@pytest.mark.parametrize('nsteps', [1, 3])
def test_single_endpoint_write_matches_two_writes_across_mode_changes(compiled, nsteps):
    class ReferenceBackend(PTBackend):
        # Custom backends must retain the original pre-swap and overwrite API.
        def save_step(self, states, ts_accepted, smd=None):
            assert all(b.iteration == (self.iteration + 1)*nsteps for b in self)
            super().save_step(states, ts_accepted, smd)

    histories = []
    for backend in (ReferenceBackend(), PTBackend()):
        np.random.seed(42)
        sampler = make_sampler(compiled, backend=backend, adapt_nu=10)
        samples = sampler.sample(np.random.randn(4, 11, 2), 6, nsteps, thin_by=2)
        for mode in ('SAR', 'ETL', 'NONE', 'SMD', 'GAO', 'SAR'):
            sampler.select_adjustment(mode)
            next(samples)
        histories.append([sampler.get_chain(), sampler.get_log_like(), sampler.get_log_prob(),
                          sampler.get_betas(), sampler.get_tsw(), sampler.get_smd(),
                          backend.accepted, backend.ts_accepted])
    for reference, actual in zip(*histories):
        np.testing.assert_array_equal(actual, reference)


def test_mixed_beta_constant_rejection_skips_likelihood():
    def likelihood(x):
        raise AssertionError('rejected points should not reach the likelihood')

    sampler = PTSampler(8, 2, likelihood, lambda x: -np.inf, betas=[1., 0.],
                        vectorise=True, batch_temperatures=True)
    prob, like, _ = sampler.compute_log_prob(np.zeros((4, 2)), np.array([1., 1., 0., 0.]))
    np.testing.assert_array_equal(prob, np.full(4, -np.inf))
    np.testing.assert_array_equal(like, prob)
    assert not np.shares_memory(prob, like)


@pytest.mark.parametrize('mode', ['SGG', 'GAO', 'ETL', '5'])
@pytest.mark.parametrize('walkers', [33, 256, 1001])
def test_adaptation_window_matches_storage_after_rollover_and_resume(mode, walkers):
    class ReferenceBackend(PTBackend):
        """Use the generic two-write path, reading recent history every sweep."""

    results = []
    for backend in (ReferenceBackend(dtype=np.float32), PTBackend(dtype=np.float32)):
        np.random.seed(27)
        sampler = PTSampler(walkers, 2, log_like, log_prior, betas=[1., .5, .1, .02],
                            vectorise=True, batch_temperatures=True, backend=backend,
                            adapt_mode=mode, adapt_nu=1000)
        sampler.run_mcmc(np.random.randn(4, walkers, 2), 1 + 1000//walkers, thin_by=2)
        sampler.run_mcmc(None, 4, nsteps=3, thin_by=2)
        results.append((sampler.get_betas(), sampler.get_chain(), sampler.get_log_prob(),
                        sampler.get_log_like(), sampler.get_tsw(), backend.accepted))
    for expected, actual in zip(*results):
        np.testing.assert_array_equal(actual, expected)


def test_hdf_history_reads_only_on_resume_and_writes_final_endpoints_once(tmp_path, monkeypatch):
    pytest.importorskip('h5py')
    from reddemcee.hdf import PTHDFBackend

    path = tmp_path / 'history.h5'
    np.random.seed(88)
    sampler = make_sampler(backend=PTHDFBackend(path), adapt_mode='ETL', adapt_nu=100)
    sampler.run_mcmc(np.random.randn(4, 11, 2), 3)
    backend = PTHDFBackend(path)
    sampler = make_sampler(backend=backend, adapt_mode='ETL', adapt_nu=100)
    reads = []
    get_likes = sampler.get_log_like

    def read(**kwargs):
        reads.append(kwargs)
        return get_likes(**kwargs)

    def overwrite(*args):
        pytest.fail('sweep endpoint was written twice')

    monkeypatch.setattr(sampler, 'get_log_like', read)
    for child in backend:
        monkeypatch.setattr(child, 'swap_step', overwrite)
    sampler.run_mcmc(None, 5, nsteps=2, thin_by=2)
    assert len(reads) == 1
    stored = PTHDFBackend(path, read_only=True)
    assert stored.get_chain().shape == (4, 13, 11, 2)
    np.testing.assert_allclose(stored.get_log_like(), log_like(stored.get_chain()))
    np.testing.assert_array_equal(stored.get_betas()[:, -1], sampler.betas)


def test_compiled_reweight_preserves_hot_zero_support_and_exact_ladder():
    pytest.importorskip('numba')
    from reddemcee._compiled import get_batch_kernels
    rng = np.random.RandomState(29)
    parts = []
    for beta in (1., .5, .1, 0.):
        coords = rng.normal(size=(17, 3))
        ll = log_like(coords)
        prob = log_prior(coords) + beta*ll
        if beta == 0:
            ll[::2] = -np.inf
        parts.append(State(coords, log_prob=prob, log_like=ll, beta=beta))
    actual, expected = PTState(parts, copy=True), PTState(parts, copy=True)
    move = PTMove()
    for adjustment in (np.zeros(2), np.array([.03, -.05]), np.array([.01, .02])):
        move.adapt(actual, adjustment, kernel=get_batch_kernels()[3])
        move.adapt(expected, adjustment)
        np.testing.assert_array_equal(actual.betas, expected.betas)
        for part, reference in zip(actual, expected):
            np.testing.assert_array_equal(part.log_prob, reference.log_prob)


def test_batched_hard_likelihood_support_keeps_prior_only_hot_chain(compiled):
    def prior(x):
        return np.where(np.abs(x[:, 0]) < 2, -np.log(4.), -np.inf)

    def likelihood(x):
        assert np.all(np.abs(x[:, 0]) < 2)
        return np.where(x[:, 0] < 0, -x[:, 0]**2, -np.inf)

    np.random.seed(12)
    sampler = PTSampler(12, 1, likelihood, prior, betas=[1., .5, 0.],
                        vectorise=True, batch_temperatures=True, jit=compiled)
    initial = np.tile(np.linspace(-.9, -.1, 12)[None, :, None], (3, 1, 1))
    with np.errstate(invalid='raise', divide='raise'):
        sampler.run_mcmc(initial, 100)
    assert np.isneginf(sampler.get_log_like()[-1]).any()
    assert np.isfinite(sampler.get_log_like()[:-1]).all()
    assert np.isfinite(sampler.get_log_prob()).all()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_compiled_and_numpy_proposals_agree_with_identical_random_tapes(dtype):
    pytest.importorskip('numba')
    from types import SimpleNamespace
    from reddemcee._compiled import get_batch_kernels
    rng = np.random.RandomState(19)
    parts = []
    for beta in [1., .5, .1, 0.]:
        coords = rng.normal(size=(11, 2)).astype(dtype)
        ll = log_like(coords)
        parts.append(State(coords, log_prob=log_prior(coords) + beta*ll, log_like=ll, beta=beta))
    actual, expected = PTState(parts, copy=True), PTState(parts, copy=True)
    sampler = make_sampler()
    actual_model = SimpleNamespace(random=np.random.RandomState(15), compute_log_prob_fn=sampler.compute_log_prob)
    expected_model = SimpleNamespace(random=np.random.RandomState(15), compute_log_prob_fn=sampler.compute_log_prob)
    move = StretchMove()
    for _ in range(5):
        _, accepted = move.propose_tempered(actual_model, actual, get_batch_kernels())
        _, expected_accepted = move.propose_tempered(expected_model, expected)
        np.testing.assert_array_equal(accepted, expected_accepted)
        for a, b in zip(actual, expected):
            np.testing.assert_allclose(a.coords, b.coords, rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(a.log_like, b.log_like, rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(a.log_prob, b.log_prob, rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(actual_model.random.get_state()[1], expected_model.random.get_state()[1])


@pytest.mark.parametrize('mode', ['NONE', 'SAR', 'SMD', 'ETL'])
@pytest.mark.parametrize('nsteps,thin_by', [(1, 1), (2, 3)])
def test_batched_storage_does_not_change_seeded_resumed_sampling(compiled, mode, nsteps, thin_by):
    initial = np.random.RandomState(12).normal(size=(4, 11, 2))
    reference = None
    for store in (True, False):
        np.random.seed(33)
        sampler = make_sampler(compiled, adapt_mode=mode)
        sampler.run_mcmc(initial, 4, nsteps, thin_by=thin_by, store=store)
        state = sampler.run_mcmc(None, 2, nsteps, thin_by=thin_by, store=store)
        values = [np.stack([getattr(part, name) for part in state])
                  for name in ('coords', 'log_prob', 'log_like', 'beta')]
        values.extend([sampler.ts_accepted, sampler.smd, sampler._random.get_state()[1],
                       np.random.get_state()[1]])
        if reference is None:
            reference = values
            chain = sampler.get_chain()
            np.testing.assert_allclose(sampler.get_log_like(), log_like(chain), atol=1e-12)
            expected = log_prior(chain) + sampler.get_betas()[..., None]*log_like(chain)
            np.testing.assert_allclose(sampler.get_log_prob(), expected, atol=1e-12)
            assert chain.shape == (4, 6*nsteps, 11, 2)
            assert sampler.get_smd().shape == sampler.get_tsw().shape == (6, 3)
            for t, part in enumerate(state):
                np.testing.assert_array_equal(chain[t, -1], part.coords)
            assert np.isfinite(sampler.get_smd()).all()
        else:
            for actual, expected in zip(values, reference):
                np.testing.assert_array_equal(actual, expected)
            assert sampler.backend[0].iteration == 0
            assert sampler.backend.iteration == 0


def test_batched_hdf_and_memory_backends_store_identical_samples(tmp_path, compiled):
    pytest.importorskip('h5py')
    from reddemcee.hdf import PTHDFBackend
    initial = np.random.RandomState(12).normal(size=(4, 11, 2))
    results = []
    for backend in (None, PTHDFBackend(tmp_path / 'chain.h5')):
        np.random.seed(33)
        sampler = make_sampler(compiled, backend=backend, adapt_mode='SAR')
        sampler.run_mcmc(initial, 3, 2, thin_by=2)
        results.append([sampler.get_chain(), sampler.get_log_like(), sampler.get_log_prob(),
                        sampler.get_betas(), sampler.get_tsw(), sampler.get_smd(),
                        sampler.backend.accepted])
    for actual, expected in zip(*results):
        np.testing.assert_array_equal(actual, expected)
    reopened = PTHDFBackend(tmp_path / 'chain.h5', read_only=True)
    np.testing.assert_array_equal(reopened.get_chain(), results[0][0])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('smd', [False, True])
def test_compiled_swaps_match_numpy_transitions_and_random_draws(dtype, smd):
    pytest.importorskip('numba')
    from reddemcee._compiled import get_batch_kernels
    rng = np.random.RandomState(19)
    parts = []
    for beta in [1., .5, .1, 0.]:
        coords = rng.normal(size=(17, 3)).astype(dtype)
        ll = log_like(coords)
        parts.append(State(coords, log_prob=log_prior(coords) + beta*ll, log_like=ll, beta=beta))
    actual, expected = PTState(parts, copy=True), PTState(parts, copy=True)
    move, reference = PTMove(), PTMove()
    move.smd_hist = reference.smd_hist = smd
    for seed in range(5):
        np.random.seed(seed)
        _, acceptance, distances = move.swap(actual, kernel=get_batch_kernels()[2])
        random_state = np.random.get_state()
        np.random.seed(seed)
        _, expected_acceptance, expected_distances = reference.swap(expected)
        for a, b in zip(actual, expected):
            np.testing.assert_array_equal(a.coords, b.coords)
            np.testing.assert_array_equal(a.log_like, b.log_like)
            np.testing.assert_allclose(a.log_prob, b.log_prob, rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(acceptance, expected_acceptance)
        if smd:
            np.testing.assert_allclose(distances, expected_distances, rtol=1e-6, atol=1e-6)
        else:
            assert distances is expected_distances is None
        np.testing.assert_array_equal(random_state[1], np.random.get_state()[1])
        assert random_state[2:] == np.random.get_state()[2:]


@pytest.mark.statistical
@pytest.mark.parametrize('moves', [None, DifferentialEvolutionMove(), DESnookerMove(),
                                   [StretchMove(), DifferentialEvolutionMove(), DESnookerMove()],
                                   [(StretchMove(a=1.6), .4), (DifferentialEvolutionMove(), .6)]])
def test_batched_sampler_recovers_analytic_gaussian_posterior_and_evidence(compiled, moves):
    np.random.seed(203)
    betas = np.array([1., .5, .1, 0.])
    sampler = PTSampler(32, 2, log_like, log_prior, betas=betas,
                        vectorise=True, batch_temperatures=True, jit=compiled,
                        adapt_mode='NONE', moves=moves)
    state = sampler.run_mcmc(np.random.normal(0, 2, (4, 32, 2)), 200)
    sampler.reset()
    sampler.run_mcmc(state, 1000)
    chain = sampler.get_chain(flat=True)
    variance = 1/(.25 + betas)
    mean = betas*variance
    np.testing.assert_allclose(chain.mean(axis=1), np.repeat(mean[:, None], 2, axis=1), atol=.15)
    np.testing.assert_allclose(chain.var(axis=1), np.repeat(variance[:, None], 2, axis=1), rtol=.15)
    logz, mcse, diagnostics = sampler.get_evidence_mbar(return_diagnostics=True)
    truth = -np.log(10*np.pi) - .2
    assert diagnostics['converged']
    assert mcse > 0 and abs(logz - truth) < max(5*mcse, .07)
