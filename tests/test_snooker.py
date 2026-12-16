"""Independent projection, Jacobian and partner checks for DE-snooker."""

import numpy as np
import pytest

from reddemcee import PTSampler
from reddemcee.moves import DESnookerMove


@pytest.fixture(params=['numpy', 'native', 'numba'])
def kernel(request):
    if request.param == 'native':
        return pytest.importorskip('reddemcee._ckernels').de_snooker
    if request.param == 'numba':
        pytest.importorskip('numba')
        from reddemcee._compiled import get_batch_kernels
        return get_batch_kernels()[5]
    return None


def test_snooker_triplets_are_ordered_draws_without_replacement():
    rng = np.random.RandomState(27)
    z, a, b = DESnookerMove._partners(rng, 5, (60000,))
    assert np.all((z != a) & (a != b) & (z != b))
    counts = np.bincount(25*z + 5*a + b, minlength=125)
    assert np.count_nonzero(counts) == 5*4*3
    np.testing.assert_allclose(counts[counts > 0], 1000, atol=150)


@pytest.mark.parametrize('gamma', [0., -1., np.nan, np.inf])
def test_invalid_snooker_scale(gamma):
    with pytest.raises(ValueError, match='gammas'):
        DESnookerMove(gammas=gamma)


@pytest.mark.parametrize('ndim', [1, 3, 22])
def test_snooker_projection_and_log_jacobian(kernel, ndim):
    # Compare with an independent orthogonal projection and Euclidean norms,
    # including an untouched temperature between two snooker ensembles.
    move = DESnookerMove(gammas=1.35)
    rng = np.random.RandomState(89)
    coords = rng.normal(size=(3, 11, ndim))
    indices = np.array([rng.permutation(11) for _ in range(3)], dtype=np.intp)
    active, comp = indices[:, :6], indices[:, 6:]
    rows = np.array([0, 2], dtype=np.intp)
    q = np.full((3, 6, ndim), np.nan)
    factors = np.full((3, 6), np.nan)
    move._fill_de(coords, active, comp, rows, np.random.RandomState(71), kernel, q, factors)
    assert np.isnan(q[1]).all() and np.isnan(factors[1]).all()
    partners = move._partners(np.random.RandomState(71), 5, (2, 6))
    for i, t in enumerate(rows):
        for j, walker in enumerate(active[t]):
            x = coords[t, walker]
            z, a, b = (coords[t, comp[t, p[i, j]]] for p in partners)
            direction = (x-z) / np.linalg.norm(x-z)
            expected = x + move.gammas * np.dot(a-b, direction) * direction
            log_jac = (ndim-1)*np.log(np.linalg.norm(expected-z)/np.linalg.norm(x-z))
            np.testing.assert_allclose(q[t, j], expected, atol=1e-13)
            np.testing.assert_allclose(factors[t, j], log_jac, atol=1e-13)


@pytest.mark.parametrize('scale', [1., 1e-200, 1e200])
def test_snooker_crossing_and_singular_radii(kernel, scale):
    # Fixed triplet z=(0,0), a-b=(-3,0). Walkers respectively cross z,
    # start at z, and land exactly on z. The last two must be rejected.
    move = DESnookerMove(gammas=1.)
    move._partners = lambda rng, nc, shape: tuple(
        np.full(shape, k, dtype=np.intp) for k in range(3))
    coords = scale*np.array([[[1., 0.], [0., 0.], [3., 0.], [0., 0.], [-3., 1.], [0., 1.]]])
    indices = np.arange(6, dtype=np.intp)[None]
    q = np.empty((1, 3, 2))
    factors = np.empty((1, 3))
    with np.errstate(all='raise'):
        move._fill_de(coords, indices[:, :3], indices[:, 3:], np.array([0], dtype=np.intp),
                      None, kernel, q, factors)
    np.testing.assert_allclose(q[0, 0]/scale, [-2., 0.])
    np.testing.assert_allclose(factors[0, 0], np.log(2.))
    np.testing.assert_array_equal(q[0, 1:], coords[0, 1:3])
    assert np.isneginf(factors[0, 1:]).all()


def test_snooker_minimum_complement():
    with pytest.raises(RuntimeError, match='3 complementary'):
        DESnookerMove().get_proposal(np.ones((3, 2)), np.ones((2, 2)), np.random.RandomState(9))


@pytest.mark.parametrize('batched', [False, True])
def test_snooker_requires_three_partners_even_with_live_dangerously(batched):
    sampler = PTSampler(5, 2, lambda x: 0., lambda x: 0., betas=[1., 0.],
                        vectorise=True, batch_temperatures=batched, seed=1,
                        moves=DESnookerMove(live_dangerously=True))
    with pytest.raises(RuntimeError, match='3 complementary'):
        sampler.run_mcmc(np.random.RandomState(91).normal(size=(2, 5, 2)), 1)


def test_float32_snooker_matches_numpy_with_numba():
    pytest.importorskip('numba')
    from reddemcee._compiled import get_batch_kernels
    coords = np.random.RandomState(79).normal(size=(2, 13, 5)).astype(np.float32)
    indices = np.tile(np.arange(13, dtype=np.intp), (2, 1))
    results = []
    for kernel in (None, get_batch_kernels()[5]):
        q, factors = np.empty((2, 7, 5)), np.empty((2, 7))
        DESnookerMove()._fill_de(coords, indices[:, :7], indices[:, 7:], np.arange(2),
                                 np.random.RandomState(25), kernel, q, factors)
        results.append((q, factors))
    np.testing.assert_array_equal(results[0][0], results[1][0])
    np.testing.assert_allclose(results[0][1], results[1][1], atol=1e-14)


def test_native_snooker_rejects_invalid_partner_indices():
    ck = pytest.importorskip('reddemcee._ckernels')
    idx = np.arange(6, dtype=np.intp)[None]
    q = np.empty((1, 3, 2))
    for triplet in [(0, 0, 1), (-1, 0, 1), (0, 1, 3)]:
        partners = [np.full((1, 3), k, dtype=np.intp) for k in triplet]
        with pytest.raises(ValueError, match='partner indices'):
            ck.de_snooker(np.ones((1, 6, 2)), idx[:, :3], idx[:, 3:], idx[0, :1],
                          *partners, 1.7, q, np.empty((1, 3)))
