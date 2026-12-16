"""Reproducible trajectories, cross-temperature pools and optional C paths."""

import multiprocessing as mp
from collections import Counter

import numpy as np
import pytest

from reddemcee import PTSampler, evidence, moves
from reddemcee.backend import PTBackend


def likelihood(x):
    return -.5 * np.sum((x - .25)**2, axis=-1)


def prior(x):
    return np.where(np.all(np.abs(x) < 4, axis=-1), -2*np.log(8.), -np.inf)


def initial():
    return np.random.RandomState(18).normal(size=(4, 13, 2))


def sampler(seed=1234, **options):
    return PTSampler(13, 2, likelihood, prior, betas=[1., .5, .1, 0.],
                     seed=seed, smd_history=True, adapt_nu=10, **options)


def assert_rng(a, b):
    assert a[0] == b[0]
    np.testing.assert_array_equal(a[1], b[1])
    assert tuple(a[2:]) == tuple(b[2:])


def assert_same(a, b):
    for name in ('get_chain', 'get_log_like', 'get_log_prob', 'get_betas',
                 'get_tsw', 'get_smd'):
        np.testing.assert_array_equal(getattr(a, name)(), getattr(b, name)())
    np.testing.assert_array_equal(a.backend.accepted, b.backend.accepted)
    assert_rng(a._random.get_state(), b._random.get_state())
    assert_rng(a.backend.random_state, b.backend.random_state)


@pytest.fixture(autouse=True)
def preserve_global_rng():
    original = np.random.get_state()
    yield
    np.random.set_state(original)


@pytest.mark.parametrize('options', [
    {}, dict(vectorise=True), dict(vectorise=True, batch_temperatures=True),
    dict(vectorise=True, batch_temperatures=True, jit=True),
    dict(moves=moves.DifferentialEvolutionMove()),
])
def test_seed_is_private_and_deterministic(options):
    if options.get('jit'):
        pytest.importorskip('numba')
    np.random.seed(5)
    before = np.random.get_state()
    a = sampler(seed=0, **options)
    a.run_mcmc(initial(), 8, 2, thin_by=2)
    assert_rng(before, np.random.get_state())
    b = sampler(seed=0, **options)
    for _ in b.sample(initial(), 8, 2, thin_by=2):
        np.random.rand(731)
    assert_same(a, b)
    c = sampler(seed=1, **options)
    c.run_mcmc(initial(), 8, 2, thin_by=2)
    assert not np.array_equal(a.get_chain(), c.get_chain())


@pytest.mark.parametrize('disk', [False, True])
@pytest.mark.parametrize('mode', ['SAR', 'ETL'])
def test_checkpoint_restores_private_rng_and_swapped_endpoint(tmp_path, disk, mode):
    if disk:
        pytest.importorskip('h5py')
        from reddemcee.hdf import PTHDFBackend
        path = tmp_path / 'seeded.h5'
        backend = PTHDFBackend(path, compression='gzip')
    else:
        backend = PTBackend()
    options = dict(vectorise=True, batch_temperatures=True, adapt_mode=mode)
    expected = sampler(**options)
    expected.run_mcmc(initial(), 73, 2, thin_by=2)
    first = sampler(backend=backend, **options)
    first.run_mcmc(initial(), 67, 2, thin_by=2)
    np.random.seed(999)
    if disk:
        backend = PTHDFBackend(path)
    resumed = sampler(seed=None, backend=backend, **options)
    resumed.run_mcmc(None, 6, 2, thin_by=2)
    assert_same(expected, resumed)


def test_buffered_generator_flush_and_close(tmp_path):
    h5py = pytest.importorskip('h5py')
    from reddemcee.hdf import PTHDFBackend
    path = tmp_path / 'partial.h5'
    backend = PTHDFBackend(path)
    s = sampler(backend=backend)
    before = h5py.h5f.get_obj_count(types=h5py.h5f.OBJ_FILE)
    gen = s.sample(initial(), 10)
    next(gen)
    backend.flush()
    reader = PTHDFBackend(path, read_only=True)
    assert reader.iteration == 1
    next(gen)
    gen.close()
    assert h5py.h5f.get_obj_count(types=h5py.h5f.OBJ_FILE) == before
    assert reader.iteration == 2
    np.testing.assert_array_equal(reader.get_chain(), s.get_chain())
    assert_rng(reader.random_state, s._random.get_state())


def test_hdf_failed_sweep_resumes_from_last_complete_checkpoint(tmp_path):
    pytest.importorskip('h5py')
    from reddemcee.hdf import PTHDFBackend

    path = tmp_path / 'interrupted.h5'
    s = sampler(backend=PTHDFBackend(path), vectorise=True)
    gen = s.sample(initial(), 2, nsteps=35)
    next(gen)
    calls = 0

    def interrupted(x):
        nonlocal calls
        calls += 1
        if calls == 65:  # first temperature has crossed the 64-row boundary
            raise RuntimeError("interrupted")
        return likelihood(x)

    s.log_prob_fn.logl = interrupted
    with pytest.raises(RuntimeError, match="interrupted"):
        next(gen)
    backend = PTHDFBackend(path)
    assert backend.iteration == 1
    assert all(child.iteration == 35 for child in backend)
    resumed = sampler(seed=None, backend=backend, vectorise=True)
    resumed.run_mcmc(None, 1, nsteps=35)
    reference = sampler(vectorise=True)
    reference.run_mcmc(initial(), 2, nsteps=35)
    assert_same(reference, resumed)


def test_spawned_pool_batches_both_splits_and_preserves_serial_order():
    class CountCalls:
        def __init__(self, pool):
            self.pool = pool
            self.sizes = []

        def map(self, fn, args):
            args = list(args)
            self.sizes.append(len(args))
            return self.pool.map(fn, args)

    reference = sampler()
    reference.run_mcmc(initial(), 4, 2, thin_by=2)
    with mp.get_context('spawn').Pool(2) as pool:
        counted = CountCalls(pool)
        pooled = sampler(pool=counted)
        pooled.run_mcmc(initial(), 4, 2, thin_by=2)
    # Initialization still evaluates each temperature separately.
    assert counted.sizes == [13]*4 + [4*7, 4*6]*16
    assert_same(reference, pooled)


def worker_likelihood(x, scale, *, shift):
    if np.any(np.abs(x) >= 4):
        raise AssertionError("prior-rejected points reached a worker")
    if np.any(x[:, 0] == 3.75):
        raise ValueError("invalid test point")
    return scale * likelihood(x) + shift


def worker_size(x):
    # A scalar result should be expanded only over its own worker's slice.
    return float(len(x))


@pytest.mark.parametrize('options', [
    dict(vectorise_workers=2),
    dict(vectorise=True, vectorise_workers=2, pool=object()),
    dict(vectorise=True, vectorise_workers=0),
    dict(vectorise=True, vectorise_workers=1.5),
    dict(vectorise=True, vectorise_workers=True),
])
def test_invalid_worker_configuration(options):
    with pytest.raises(ValueError, match='vectorise_workers'):
        sampler(**options)


@pytest.mark.parametrize('batch,jit', [(False, False), (True, False), (True, True)])
def test_shared_likelihood_matches_serial_across_resumes(batch, jit):
    if jit:
        pytest.importorskip('numba')
    options = dict(vectorise=True, batch_temperatures=batch, jit=jit, adapt_mode='ETL')
    serial = sampler(**options)
    parallel = sampler(vectorise_workers=2, **options)
    serial.run_mcmc(initial(), 9, 2, thin_by=2)
    with parallel.vectorised_pool():
        parallel.run_mcmc(initial(), 5, 2, thin_by=2)
        parallel.run_mcmc(None, 4, 2, thin_by=2)
    assert_same(serial, parallel)


def test_shared_worker_order_rejections_args_failure_and_buffer_ownership():
    s = PTSampler(13, 2, worker_likelihood, prior, betas=[1., .5, 0.],
                  vectorise=True, vectorise_workers=2, loglargs=[2.],
                  loglkwargs={'shift': .5})
    points = np.random.RandomState(19).normal(size=(13, 2))
    points[[2, 8]] = 9
    betas = np.linspace(1., 0., len(points))
    expected = s.compute_log_prob(points, betas)
    with s.vectorised_pool():
        actual = s.compute_log_prob(points, betas)
        with pytest.raises(ValueError, match='invalid test point'):
            s.compute_log_prob(np.full((7, 2), 3.75), 0.)
        s.compute_log_prob(np.zeros((9, 2)), 1.)
        for a, b in zip(actual[:2], expected[:2]):
            np.testing.assert_array_equal(a, b)
        lp, ll, _ = s.compute_log_prob(np.full((7, 2), 6.), 0.)
        assert np.isneginf(lp).all() and np.isneginf(ll).all()
    assert s.log_prob_fn._parallel is None


def test_shared_pool_partitions_uneven_batches_and_closes_on_early_exit():
    s = PTSampler(13, 2, worker_size, prior, betas=[1., .5, 0.],
                  vectorise=True, vectorise_workers=2, seed=10)
    before = {child.pid for child in mp.active_children()}
    gen = s.sample(initial()[:3], nsweeps=4)
    try:
        next(gen)
        _, values, _ = s.compute_log_prob(np.zeros((9, 2)), 1.)
        np.testing.assert_array_equal(values, [4.]*4 + [5.]*5)
        assert {c.pid for c in mp.active_children()} - before
    finally:
        gen.close()
    assert not ({c.pid for c in mp.active_children()} - before)


@pytest.fixture
def native(monkeypatch):
    ck = pytest.importorskip('reddemcee._ckernels')
    calls = Counter()

    def counted(name, fn):
        def call(*args):
            calls[name] += 1
            return fn(*args)
        return call

    for name in ('split_indices', 'stretch', 'differential_evolution', 'de_snooker',
                 'accept_split', 'temperature_swaps',
                 'gather_valid', 'rate_adjustment', 'reweight', 'save_batch',
                 'mbar_eval', 'bar_pairs'):
        monkeypatch.setattr(ck, name, counted(name, getattr(ck, name)))
    return calls


def de_schedule():
    return [(moves.StretchMove(a=1.6), .4),
            (moves.DifferentialEvolutionMove(gamma0=.81, sigma=.02), .6)]


def snooker_schedule():
    return [(moves.StretchMove(a=1.6), .3), (moves.DifferentialEvolutionMove(), .4),
            (moves.DESnookerMove(gammas=1.5), .3)]


@pytest.mark.parametrize('batch,mixed', [(False, False), (False, True), (True, False), (True, True)])
def test_native_snooker_matches_numpy(native, monkeypatch, batch, mixed):
    options = dict(moves=snooker_schedule() if mixed else moves.DESnookerMove(),
                   vectorise=batch, batch_temperatures=batch, adapt_mode='SAR')
    actual = sampler(**options)
    actual.run_mcmc(initial(), 12, 2)
    assert native['de_snooker'] > 0
    if mixed:
        assert native['stretch'] and native['differential_evolution']
    if batch:
        assert native['accept_split'] == 48
        assert native['save_batch'] == 24
    monkeypatch.setattr(moves, '_ck', None)
    expected = sampler(**options)
    expected.run_mcmc(initial(), 12, 2)
    assert_same(actual, expected)


@pytest.mark.parametrize('jit', [False, True])
def test_snooker_workers_and_checkpoint_match_serial(jit, tmp_path):
    if jit:
        pytest.importorskip('numba')
    pytest.importorskip('h5py')
    from reddemcee.hdf import PTHDFBackend
    path = tmp_path / 'snooker.h5'
    options = dict(moves=snooker_schedule(), vectorise=True, batch_temperatures=True)
    expected = sampler(**options)
    expected.run_mcmc(initial(), 9, 2)
    first = sampler(jit=jit, backend=PTHDFBackend(path), vectorise_workers=2, **options)
    first.run_mcmc(initial(), 5, 2)
    resumed = sampler(seed=None, jit=jit, backend=PTHDFBackend(path), **options)
    resumed.run_mcmc(None, 4, 2)
    assert_same(expected, resumed)


@pytest.mark.parametrize('batch', [False, True])
@pytest.mark.parametrize('mixed', [False, True])
def test_de_native_matches_emcee_or_batched_numpy(native, monkeypatch, batch, mixed):
    schedule = de_schedule() if mixed else moves.DifferentialEvolutionMove()
    options = dict(moves=schedule, vectorise=True, batch_temperatures=batch)
    actual = sampler(**options)
    actual.run_mcmc(initial(), 9, 2)
    assert native['differential_evolution'] > 0
    assert bool(native['stretch']) == mixed
    if batch:
        assert native['accept_split'] == 36
        assert native['save_batch'] == 18
    monkeypatch.setattr(moves, '_ck', None)
    expected = sampler(**options)
    expected.run_mcmc(initial(), 9, 2)
    assert_same(actual, expected)


@pytest.mark.parametrize('mixed', [False, True])
def test_de_numba_matches_numpy_with_workers_and_resume(monkeypatch, mixed):
    pytest.importorskip('numba')
    from reddemcee._compiled import get_batch_kernels
    monkeypatch.setattr(moves, '_ck', None)
    schedule = de_schedule() if mixed else moves.DifferentialEvolutionMove()
    options = dict(moves=schedule, vectorise=True, batch_temperatures=True, adapt_mode='SAR')
    expected = sampler(**options)
    expected.run_mcmc(initial(), 9, 2)
    actual = sampler(jit=True, vectorise_workers=2, **options)
    with actual.vectorised_pool():
        actual.run_mcmc(initial(), 5, 2)
        actual.run_mcmc(None, 4, 2)
    assert get_batch_kernels()[4].nopython_signatures
    assert_same(actual, expected)


@pytest.mark.parametrize('disk', [False, True])
def test_de_checkpoint_preserves_cached_gaussian(tmp_path, disk):
    if disk:
        pytest.importorskip('h5py')
        from reddemcee.hdf import PTHDFBackend
        path = tmp_path / 'de.h5'
        backend = PTHDFBackend(path)
    else:
        backend = PTBackend()
    options = dict(vectorise=True, batch_temperatures=True, moves=de_schedule())
    expected = sampler(**options)
    expected.run_mcmc(initial(), 11)
    first = sampler(backend=backend, **options)
    for n, state in enumerate(first.sample(initial(), 10), 1):
        if state.random_state[3]:
            break
    assert state.random_state[3] == 1
    if disk:
        backend = PTHDFBackend(path)
    resumed = sampler(seed=None, backend=backend, **options)
    resumed.run_mcmc(None, 11-n)
    assert_same(expected, resumed)


@pytest.mark.parametrize('vectorise,batch', [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize('mode', ['NONE', 'SAR', 'SMD', 'ETL'])
def test_native_matches_fallback(native, monkeypatch, vectorise, batch, mode):
    options = dict(vectorise=vectorise, batch_temperatures=batch, adapt_mode=mode)
    actual = sampler(**options)
    actual.run_mcmc(initial(), 7, 2, thin_by=2)
    assert native['stretch'] == native['accept_split'] > 0
    assert native['temperature_swaps'] == 14
    assert native['split_indices'] == (28 if batch else 0)
    if batch:
        assert native['save_batch'] == 14
        assert native['gather_valid'] == 56
        if mode in ('SAR', 'SMD'):
            assert native['rate_adjustment'] == 7
            assert native['reweight'] > 0
    monkeypatch.setattr(moves, '_ck', None)
    expected = sampler(**options)
    expected.run_mcmc(initial(), 7, 2, thin_by=2)
    assert_same(actual, expected)


@pytest.mark.parametrize('jit', [False, True])
def test_bulk_run_checkpoints_match_generator_and_resume(native, jit):
    if jit:
        pytest.importorskip('numba')
    options = dict(vectorise=True, batch_temperatures=True, jit=jit)
    direct, iterator = sampler(**options), sampler(**options)
    final = direct.run_mcmc(initial(), 69, 2, thin_by=2)
    assert_rng(final.random_state, direct._random.get_state())
    assert native['save_batch'] == 138
    for state in iterator.sample(initial(), 69, 2, thin_by=2):
        assert_rng(state.random_state, iterator._random.get_state())
        assert_rng(state.random_state, iterator.backend.random_state)
    assert_same(direct, iterator)
    direct.run_mcmc(None, 5)
    iterator.run_mcmc(state, 5)
    assert_same(direct, iterator)


def test_failed_deferred_run_keeps_last_matching_rng_checkpoint(native):
    options = dict(vectorise=True, batch_temperatures=True)
    calls = 0

    def fail_after_checkpoint(x):
        nonlocal calls
        calls += 1
        if calls == 4 + 2*66 + 1:
            raise RuntimeError('failed callback')
        return likelihood(x)

    actual = sampler(**options)
    actual.log_prob_fn.logl = fail_after_checkpoint
    with pytest.raises(RuntimeError, match='failed callback'):
        actual.run_mcmc(initial(), 70)
    assert actual.iteration == 64
    actual.run_mcmc(None, 6)
    expected = sampler(**options)
    expected.run_mcmc(initial(), 70)
    assert_same(actual, expected)


def test_native_reused_buffers_handle_shared_callback_output_and_rejections(native, monkeypatch):
    scratch = np.empty(52)

    def box(x):
        scratch[:len(x)] = np.where(np.all(np.abs(x) < 3.5, axis=1), -1., -np.inf)
        return scratch[:len(x)]

    def supported(x):
        assert np.all(np.abs(x) < 3.5)
        scratch[:len(x)] = likelihood(x)
        return scratch[:len(x)]

    def run():
        s = PTSampler(13, 2, supported, box, betas=[1., .5, .1, 0.],
                      seed=17, vectorise=True, batch_temperatures=True, smd_history=True)
        s.run_mcmc(initial(), 31)
        return s

    actual = run()
    assert native['gather_valid'] == 62
    monkeypatch.setattr(moves, '_ck', None)
    assert_same(actual, run())


def test_native_evidence_matches_scipy(native, monkeypatch):
    betas = np.linspace(1., 0., 8)
    draws = np.random.RandomState(42).normal(size=(8, 250, 32))
    log_like = -.5 * draws**2 * (4 / (1 + 4*betas))[:, None, None]
    fns = (evidence.get_bar, evidence.get_mbar)
    actual = [fn(betas, log_like, return_diagnostics=True) for fn in fns]
    assert native['bar_pairs'] >= 2 and native['mbar_eval'] >= 2
    monkeypatch.setattr(evidence, '_ck', None)
    for fn, result in zip(fns, actual):
        expected = fn(betas, log_like, return_diagnostics=True)
        np.testing.assert_allclose(result[:2], expected[:2], rtol=1e-11, atol=1e-13)
        if fn is evidence.get_mbar:
            np.testing.assert_allclose(result[2]['log_normalizers'], expected[2]['log_normalizers'],
                                       rtol=1e-11, atol=1e-13)


def test_parallel_evidence_does_not_drop_chunks_past_64(native):
    # 65 chunks, all weights exactly 1/2. Total mass must equal sample count.
    values = np.zeros(1300000)
    psum, cross = evidence._ck.mbar_eval(values, np.array([0., 1.]), np.zeros(2),
                                         2, 6500, 100, 0, 1)
    np.testing.assert_array_equal(psum, np.full(2, 650000.))
    np.testing.assert_array_equal(cross, np.full((2, 2), 325000.))
