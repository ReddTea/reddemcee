# Faster vectorised sampling

For inexpensive vectorised likelihoods, batch the red–blue updates across
temperatures. A source installation builds the optional C extension when a
compiler is available:

```sh
python -m pip install -e .
```

```python
import numpy as np
import reddemcee

def log_like(x):
    return -.5 * np.sum((x - 1.)**2, axis=-1)

def log_prior(x):
    return -.125 * np.sum(x**2, axis=-1)

ntemps, nwalkers, ndim = 10, 100, 2
p0 = np.random.default_rng(42).normal(size=(ntemps, nwalkers, ndim))
sampler = reddemcee.PTSampler(
    nwalkers, ndim, log_like, log_prior,
    betas=list(np.linspace(1., 0., ntemps)),
    vectorise=True,
    batch_temperatures=True,
    seed=1234,
)
sampler.run_mcmc(p0, nsweeps=1000, nsteps=1)
```

## Reproducible runs

An integer `seed` gives the built-in proposals and both temperature swaps one
private NumPy RandomState. It does not seed your initial positions, likelihood,
prior, or any external worker. For a repeat, construct a fresh sampler with
the same seed, starting points, deterministic callbacks, configuration and
software environment. Omitting the seed retains the legacy global swap RNG.
Switching batching modes changes the draw order.

`run_mcmc(None, ...)` continues the stream. Reopening a populated memory or
HDF backend restores its saved state and RNG mode, even if a new seed is
supplied. Use the same sampler settings to continue a run. Legacy unseeded
files do not capture the global swap RNG. Resetting storage does not rewind
the sampler or undo adaptation.

## Native kernels and workers

With `jit=False` (default), eligible float64 Stretch, differential evolution
(DE) and DE-snooker proposals, acceptance and swaps use C when available. Check the build with
`python -c "from reddemcee import _ckernels; print(_ckernels.__file__)"`.
The extension also accelerates BAR and MBAR, independently of the sampler.
For batched float64 moves, the native path reuses split and proposal
buffers, filters unsupported points before the likelihood call, and applies
tempering and acceptance in C. Treat callback inputs as temporary: copy any
coordinates you want to keep. SAR/SMD rate adjustments and posterior
reweighting use C, with NumPy's exponential to preserve ladder rounding.
For the alternative Numba path, install `python -m pip install -e '.[fast]'`
and pass `jit=True` with temperature batching. Time JIT warmup separately.
Callbacks need not be compiled in either mode.

For expensive scalar callbacks, supply a multiprocessing pool with
`vectorise=False`. One built-in two-split stretch move combines all temperatures
in two ordered pool maps per proposal step after initialisation. The sampler
draws the random numbers in serial order before each sweep. Named parameters,
blobs, tuning, custom moves and sweeps needing more than 64 MiB of random
draws use the ordinary per-temperature path. Vectorised callbacks bypass the
external scalar pool.

## Mixing Stretch, differential evolution and DE-snooker

Both the native and Numba paths support each move alone or a weighted
mixture. To choose DE 60% of the time:

```python
from reddemcee.moves import DifferentialEvolutionMove, StretchMove

sampler = reddemcee.PTSampler(
    nwalkers, ndim, log_like, log_prior, ntemps=ntemps,
    moves=[(StretchMove(a=1.6), .4), (DifferentialEvolutionMove(), .6)],
    vectorise=True, batch_temperatures=True, jit=False, seed=1234,
)
```

Use `moves=DifferentialEvolutionMove()` for pure DE. Each temperature draws
one move independently per step and keeps it for both halves. All moves
write into the same proposal batch, so mixing does not add likelihood calls.
DE samples two distinct walkers from the complementary half at the same
temperature. It requires at least four walkers, even with `live_dangerously`.
The usual minimum of twice the dimension also applies by default.

DE uses emcee's default scale `2.38 / sqrt(2 * ndim)` and multiplicative
Gaussian jitter (`sigma=1e-5`); set `gamma0` and `sigma` on the move to change
them. NumPy draws the pair indices and normals for both compiled kernels,
preserving the sampler's cached Gaussian on resume. Unbatched DE falls back
to emcee without the extension; batched sampling has a NumPy fallback.

### DE-snooker

Use `moves=DESnookerMove()` for pure snooker, or pass a schedule like this
to the same sampler:

```python
from reddemcee.moves import DESnookerMove, DifferentialEvolutionMove, StretchMove

moves = [(StretchMove(a=1.6), .4),
         (DifferentialEvolutionMove(), .5),
         (DESnookerMove(gammas=1.7), .1)]
```

The [ter Braak & Vrugt snooker update](https://doi.org/10.1007/s11222-008-9104-9)
draws three distinct complementary walkers at the same temperature. One
anchors a line through the current point. The proposal projects the other
two walkers' difference onto this line and scales it by `gammas` (default
1.7). The log acceptance correction is `(ndim - 1) * log(new_distance /
old_distance)`, with distances measured from the anchor. A zero radius is
rejected without passing invalid coordinates to the likelihood.

The default two splits require at least six walkers and normally at least
twice the dimension. This schedule differs from emcee's four-split move.
NumPy draws the same triplets for all three implementations. As with DE,
use `jit=True` with batching for Numba; the C kernel also runs unbatched.

## Shared-memory vectorised likelihoods

When evaluating a batch costs more than dispatching it to workers, use
`vectorise_workers` with `vectorise=True`. Setting it to 1 (the default) runs
locally. An integer above 1 starts that many worker processes on demand.
Keep `pool=None`; this mode manages its own workers. Batching temperatures
usually supplies more points per dispatch but is not required.

```python
# In a script, define log_like at module scope. In a notebook, import it
# from a Python module that workers can also import.
if __name__ == "__main__":
    sampler = reddemcee.PTSampler(
        nwalkers, ndim, log_like, log_prior, ntemps=ntemps, seed=1234,
        vectorise=True, batch_temperatures=True, vectorise_workers=4,
    )
    with sampler.vectorised_pool():  # reuse workers across sampling calls
        sampler.run_mcmc(p0, nsweeps=100)
        sampler.run_mcmc(None, nsweeps=500)
```

For one call, `sample()` or `run_mcmc()` manages the pool automatically.
Close an iterator when breaking early. The explicit context also parallelises
direct `compute_log_prob` calls and allows a separate worker warmup.

The parent evaluates the prior, skips rejected points and retains the RNG,
swaps, adaptation and storage. Workers read disjoint contiguous slices of a
shared coordinate array and write results back in the same order. The
likelihood and its arguments must be picklable under `spawn`; each worker
has its own model instance. Return one value per point or a scalar constant.
Do not depend on batch size, mutate the inputs, or retain views between calls.
Singleton, non-float64 and oversized batches run locally.

Time both startup and repeated sampling on your own data. Cheap likelihoods
often run faster with one worker. If BLAS or another numerical runtime also
uses threads, limit those threads before starting workers to avoid oversubscription.

## HDF5 sessions

With `h5py` installed, `PTHDFBackend` keeps files open while sampling and
buffers up to 64 rows per dataset (blob-bearing chains use direct writes).
The session drains pending rows on exit. Call `backend.flush()` at a yielded
sweep to persist a checkpoint before reading from another handle. When
breaking out of `sample()` early, close the generator, for example with
`contextlib.closing`. A process crash can lose unflushed rows.

## What changes

Each half-ensemble update makes **one probability call across all temperatures**,
instead of one per temperature. Callbacks still receive `(npoints, ndim)` and
must return `(npoints,)` or a scalar constant. Larger, variable-sized batches
are normal. Prior-rejected points are excluded from likelihood evaluation.

Walkers choose partners only at their own temperature. The first half of every
ensemble is updated before proposing the second half. The stretch Hastings
factor, two temperature swaps per sweep, ladder adaptation, thinning, stored
sweep endpoints and SMD/TSW diagnostics are retained. The sampler reuses
contiguous live-ensemble buffers across sweeps, rebuilding them if you replace
a child array between yields. Saved history remains separate.

With the built-in memory and HDF backends, ordinary and batched built-in moves
write each sweep endpoint once for SAR, SMD and fixed ladders (`NONE`) when
tuning is off. Batched likelihood-based adjustments such as ETL do the same
by retaining the last 1,000 likelihoods per temperature in memory. Adaptation
sees the pre-swap checkpoint, then the window and stored chain both use the
swapped endpoint. Resuming a run reads only the previous rows still needed.
JIT also updates the tempered log probabilities after ladder changes.

With the extension installed, both batched paths can append all temperatures
to the standard float64 memory backend in one native call. For seeded runs
using this backend, `run_mcmc` takes RNG checkpoints every 64 sweeps and at
completion. If a callback fails, the unfinished block rolls back to the
last checkpoint. Use `sample()` if you need a checkpoint at every yield.
Tuning, custom RNGs and HDF sessions retain their separate snapshot rules.

The new schedule changes random-draw ordering. A fixed seed is reproducible
within a mode and environment, but **does not reproduce the old mode's chain**.
Compiled and NumPy floating-point results can also differ in the last bits;
compiled kernels do not enable fast-math approximations.

Temperature batching requires `vectorise=True` and built-in two-split
`StretchMove`, `DifferentialEvolutionMove` or `DESnookerMove` moves. It supports odd walker counts, adaptation,
`thin_by`, repeated/resumed runs, `store=False`, and memory or HDF backends.
Custom moves, blobs and `tune=True` are rejected explicitly. Keep
`batch_temperatures=False` (the default) for the original move API and random
ordering. Expensive likelihoods can still dominate runtime, so speedups are
workload-dependent.

## Reproduce the timing comparison

From the repository root:

```sh
python tests/benchmark_sampling.py --fast --sweeps 500 --repeat 5
python tests/benchmark_sampling.py --fast --de-weight .6 --temperatures 12 --walkers 256
python tests/benchmark_sampling.py --fast --de-weight 1
python tests/benchmark_sampling.py --fast --de-weight .5 --snooker-weight .1
python tests/benchmark_sampling.py --fast --adapt ETL --hdf --temperatures 4 --walkers 64 --sweeps 25 --repeat 5
```

This times scalar, per-temperature vectorised, batched native/NumPy and batched JIT
sampling on Gaussian and egg-model workloads. Every timed repeat starts from
the same seed, and full-history checksums must repeat within each mode. JIT
warmup is printed separately and is not included in the medians. Use
`--temperatures`, `--walkers` and `--steps` to investigate other configurations.
Use `--adapt` to select a ladder adjustment, and `--hdf` with `h5py` installed
to time disk writes to fresh temporary files. History reads for checksums are
outside the timer.
These are throughput comparisons, not cross-library convergence benchmarks.
