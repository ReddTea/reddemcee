"""Seeded sampling benchmark, run from the repository root.

    python tests/benchmark_sampling.py --output /tmp/reddemcee-before.json
    python tests/benchmark_sampling.py --compare /tmp/reddemcee-before.json

Times include sampler initialization and chain storage, but not imports. Each
case has an untimed warmup followed by repeated fresh, identically seeded runs.
Chain digests check that optimization preserves the full sampling trajectory.
This measures sampler overhead, not convergence or cross-library efficiency.
Add --fast to include batched temperatures and optional JIT. Their random draw
ordering differs from legacy sampling; JIT compilation is reported separately
and excluded from the warm-run medians.
"""

import argparse
import cProfile
import hashlib
import json
import platform
from pathlib import Path
import statistics
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from reddemcee import PTSampler
from reddemcee.moves import DESnookerMove, DifferentialEvolutionMove, StretchMove


def loglike_egg(theta):
    return (2 + np.prod(np.cos(theta/4), axis=-1))**5


def logprior_egg(theta):
    limit = (2*np.pi)**2
    inside = np.all((-limit < theta) & (theta < limit), axis=-1)
    return np.where(inside, -2*np.log(2*limit), -np.inf)


def loglike_gaussian(theta):
    return -0.5 * np.sum(theta**2, axis=-1)


def logprior_gaussian(theta):
    return 0.


def run_case(model, vectorise, sweeps, batch_temperatures=False, jit=False,
             ntemps=10, nwalkers=100, nsteps=1, adapt='SAR', hdf=False,
             de_weight=0., snooker_weight=0.):
    moves = None
    if de_weight or snooker_weight:
        schedule = [(StretchMove(a=1.6), 1. - (de_weight + snooker_weight)),
                    (DifferentialEvolutionMove(), de_weight), (DESnookerMove(), snooker_weight)]
        moves = [(move, weight) for move, weight in schedule if weight > 0.]
    if hdf:
        from reddemcee.hdf import PTHDFBackend
        with tempfile.TemporaryDirectory() as directory:
            backend = PTHDFBackend(Path(directory) / 'chain.h5')
            return _sample(model, vectorise, sweeps, batch_temperatures, jit,
                           ntemps, nwalkers, nsteps, adapt, backend, moves)
    return _sample(model, vectorise, sweeps, batch_temperatures, jit,
                   ntemps, nwalkers, nsteps, adapt, None, moves)


def _sample(model, vectorise, sweeps, batch_temperatures, jit,
            ntemps, nwalkers, nsteps, adapt, backend, moves):
    np.random.seed(1234)
    ndim = 2
    initial = np.random.uniform(-np.pi, np.pi, (ntemps, nwalkers, ndim))
    loglike, logprior = (
        (loglike_egg, logprior_egg) if model == 'egg' else
        (loglike_gaussian, logprior_gaussian)
    )
    start = time.perf_counter()
    sampler = PTSampler(nwalkers, ndim, loglike, logprior,
                        betas=list(np.linspace(1, 0, ntemps)),
                        vectorise=vectorise, smd_history=True,
                        tsw_history=True, batch_temperatures=batch_temperatures,
                        jit=jit, adapt_mode=adapt, backend=backend, moves=moves)
    if model == 'egg':
        sampler._swap_move.D_ = np.repeat(2*(2*np.pi)**2, ndim)
    sampler.run_mcmc(initial, nsweeps=sweeps, nsteps=nsteps)
    elapsed = time.perf_counter() - start
    digest = hashlib.sha256()
    for values in (sampler.get_chain(), sampler.get_log_prob(),
                   sampler.get_log_like(), sampler.get_betas(),
                   sampler.get_tsw(), sampler.get_smd()):
        digest.update(np.ascontiguousarray(values).tobytes())
    return elapsed, digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sweeps', type=int, default=200)
    parser.add_argument('--repeat', type=int, default=3)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--compare', type=Path)
    parser.add_argument('--profile', type=Path)
    parser.add_argument('--fast', action='store_true')
    parser.add_argument('--de-weight', type=float, default=0.,
                        help='DE fraction; any remaining weight uses Stretch(a=1.6) in mixtures')
    parser.add_argument('--snooker-weight', type=float, default=0.,
                        help='DE-snooker fraction; use 1 for pure snooker')
    parser.add_argument('--temperatures', type=int, default=10)
    parser.add_argument('--walkers', type=int, default=100)
    parser.add_argument('--steps', type=int, default=1)
    parser.add_argument('--adapt', choices=['NONE', 'SAR', 'SMD', 'ETL', 'GAO', 'SGG'],
                        default='SAR')
    parser.add_argument('--hdf', action='store_true', help='Write to a fresh temporary HDF5 backend')
    args = parser.parse_args()
    if not (0. <= args.de_weight <= 1. and 0. <= args.snooker_weight <= 1.
            and args.de_weight + args.snooker_weight <= 1.):
        parser.error('DE and snooker weights must be nonnegative and sum to at most 1')
    if args.snooker_weight and args.walkers < 6:
        parser.error('snooker requires at least six walkers')
    if args.sweeps < 1 or args.repeat < 1:
        parser.error('sweeps and repeat must be positive')
    if args.temperatures < 1 or args.walkers < 4 or args.steps < 1:
        parser.error('temperatures and steps must be positive; use at least four walkers')
    result = dict(python=platform.python_version(), numpy=np.__version__,
                  platform=platform.platform(), sweeps=args.sweeps,
                  repeat=args.repeat, temperatures=args.temperatures,
                  walkers=args.walkers, steps=args.steps, adapt=args.adapt,
                  hdf=args.hdf, de_weight=args.de_weight, snooker_weight=args.snooker_weight, cases={})
    previous = json.loads(args.compare.read_text()) if args.compare else None
    if previous is not None and previous['sweeps'] != args.sweeps:
        parser.error('comparison must use the same number of sweeps')
    if previous is not None:
        for key, default in [('temperatures', 10), ('walkers', 100), ('steps', 1),
                             ('adapt', 'SAR'), ('hdf', False), ('de_weight', 0.), ('snooker_weight', 0.)]:
            if previous.get(key, default) != result[key]:
                parser.error('comparison must use the same ' + key)
    sizes = (args.temperatures, args.walkers, args.steps, args.adapt, args.hdf,
             args.de_weight, args.snooker_weight)
    for model in ('gaussian', 'egg'):
        modes = [(False, False, False), (True, False, False)]
        if args.fast:
            modes.extend([(True, True, False), (True, True, True)])
        for vectorise, batched, jit in modes:
            suffix = '_batched_jit' if jit else '_batched' if batched else '_vectorised' if vectorise else '_scalar'
            name = model + suffix
            warmup, _ = run_case(model, vectorise, min(10, args.sweeps), batched, jit, *sizes)
            if jit:
                print(f'{name}: first/warmup run {warmup:.3f} s (not in medians)', flush=True)
            runs = [run_case(model, vectorise, args.sweeps, batched, jit, *sizes)
                    for _ in range(args.repeat)]
            assert len({digest for _, digest in runs}) == 1, name
            times = [elapsed for elapsed, _ in runs]
            median = statistics.median(times)
            case = dict(seconds=times, median_seconds=median, digest=runs[0][1])
            if jit:
                case['first_use_seconds'] = warmup
            result['cases'][name] = case
            message = f'{name:<22} median {median:.3f} s'
            if batched:
                serial = result['cases'][model + '_vectorised']['median_seconds']
                message += f'  {serial/median:.2f}x vs per-temperature vectorised'
            if previous is not None:
                reference = previous['cases'][name]
                assert case['digest'] == reference['digest'], name + ' trajectory changed'
                message += f"  speedup {reference['median_seconds']/median:.2f}x (identical chain)"
            print(message, flush=True)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + '\n')
    if args.profile:
        profiler = cProfile.Profile()
        profiler.runcall(run_case, 'egg', True, args.sweeps, args.fast, args.fast, *sizes)
        profiler.dump_stats(str(args.profile))


if __name__ == '__main__':
    main()
