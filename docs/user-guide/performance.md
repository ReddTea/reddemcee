# Faster vectorised sampling

For inexpensive vectorised likelihoods, batch the red–blue updates across
temperatures and optionally compile the proposal, acceptance and swap kernels:

```sh
python -m pip install -e '.[fast]'
```

```python
import numpy as np
import reddemcee

def log_like(x):
    return -.5 * np.sum((x - 1.)**2, axis=-1)

def log_prior(x):
    return -.125 * np.sum(x**2, axis=-1)

np.random.seed(1234)
ntemps, nwalkers, ndim = 10, 100, 2
p0 = np.random.normal(size=(ntemps, nwalkers, ndim))
sampler = reddemcee.PTSampler(
    nwalkers, ndim, log_like, log_prior,
    betas=list(np.linspace(1., 0., ntemps)),
    vectorise=True,
    batch_temperatures=True,
    jit=True,
)
sampler.run_mcmc(p0, nsweeps=1000, nsteps=1)
```

`batch_temperatures=True` works without Numba when `jit=False`. JIT is an
optional extra; ordinary imports and sampling do not require it. First use
compiles or loads cached kernels, so measure warmed runs separately from that
startup cost. User likelihood and prior functions remain ordinary NumPy
callbacks; they do not need to be Numba-compatible.

## What changes

Each half-ensemble update makes **one probability call across all temperatures**,
instead of one per temperature. Callbacks still receive `(npoints, ndim)` and
must return `(npoints,)` or a scalar constant. Larger, variable-sized batches
are normal. Prior-rejected points are excluded from likelihood evaluation.

Walkers choose partners only at their own temperature. The first half of every
ensemble is updated before proposing the second half. The stretch Hastings
factor, two temperature swaps per sweep, ladder adaptation, thinning, stored
sweep endpoints and SMD/TSW diagnostics are retained. Contiguous live-ensemble
buffers are shared within a sweep; chain history is still saved separately.

The new schedule changes random-draw ordering. A fixed seed is reproducible
within a mode and environment, but **does not reproduce the old mode's chain**.
Compiled and NumPy floating-point results can also differ in the last bits;
compiled kernels do not enable fast-math approximations.

The fast path currently requires `vectorise=True` and one built-in
`StretchMove` with two splits. It supports odd walker counts, adaptation,
`thin_by`, repeated/resumed runs, `store=False`, and memory or HDF backends.
Custom moves, blobs and `tune=True` are rejected explicitly. Keep
`batch_temperatures=False` (the default) for the original move API and random
ordering. Expensive likelihoods can still dominate runtime, so speedups are
workload-dependent.

## Reproduce the timing comparison

From the repository root:

```sh
python tests/benchmark_sampling.py --fast --sweeps 500 --repeat 5
```

This times scalar, per-temperature vectorised, batched NumPy and batched JIT
sampling on Gaussian and egg-model workloads. Every timed repeat starts from
the same seed, and full-history checksums must repeat within each mode. JIT
warmup is printed separately and is not included in the medians. Use
`--temperatures`, `--walkers` and `--steps` to investigate other configurations.
These are throughput comparisons, not cross-library convergence benchmarks.
