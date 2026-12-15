"""Benchmark chain and diagnostic writes independently of sampling.

    python tests/benchmark_storage.py --output /tmp/storage-before.json
    python tests/benchmark_storage.py --compare /tmp/storage-before.json

Each run appends proposals and then replaces the swapped sweep endpoints.
Allocation, imports and reading/checksumming the result are outside the timer.
"""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from reddemcee.backend import PTBackend
from reddemcee.state import PTState, State


def run_case(storage, steps):
    with tempfile.TemporaryDirectory() as directory:
        if storage == 'hdf':
            from reddemcee.hdf import PTHDFBackend
            backend = PTHDFBackend(Path(directory) / 'chain.h5')
        else:
            backend = PTBackend()
        backend.reset(4, 100, 8, tsw_hist=True, smd_hist=True)
        backend.grow(steps)
        states = PTState([State(np.full((100, 8), float(t)),
                                log_prob=np.full(100, -1.),
                                log_like=np.full(100, -2.), beta=1/(t+1))
                          for t in range(4)])
        states.random_state = np.random.RandomState(1234).get_state()
        for child in backend:
            child.grow(steps, None)
        accepted = np.ones(100, dtype=bool)
        swaps, distances = np.full(3, .5), np.full(3, .25)
        start = time.perf_counter()
        for _ in range(steps):
            for child, state in zip(backend, states):
                state.coords += .01
                child.save_step(state, accepted)
                state.coords += .02
                state.log_prob -= .1
                state.log_like -= .2
            backend.save_step(states, swaps, distances)
        elapsed = time.perf_counter() - start
        digest = hashlib.sha256()
        for values in (backend.get_chain(), backend.get_log_prob(),
                       backend.get_log_like(), backend.get_betas(),
                       backend.get_tsw(), backend.get_smd(), backend.accepted):
            digest.update(np.ascontiguousarray(values).tobytes())
        return elapsed, digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=100)
    parser.add_argument('--repeat', type=int, default=5)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--compare', type=Path)
    args = parser.parse_args()
    if args.steps < 1 or args.repeat < 1:
        parser.error('steps and repeat must be positive')
    result = dict(steps=args.steps, cases={})
    previous = json.loads(args.compare.read_text()) if args.compare else None
    if previous is not None and previous['steps'] != args.steps:
        parser.error('comparison must use the same number of steps')
    for storage in ('memory', 'hdf'):
        run_case(storage, 2)
        runs = [run_case(storage, args.steps) for _ in range(args.repeat)]
        assert len({digest for _, digest in runs}) == 1, storage
        median = statistics.median(seconds for seconds, _ in runs)
        case = dict(seconds=[seconds for seconds, _ in runs],
                    median_seconds=median, digest=runs[0][1])
        result['cases'][storage] = case
        message = f'{storage:<8} median {median:.4f} s'
        if previous is not None:
            reference = previous['cases'][storage]
            assert case['digest'] == reference['digest'], storage + ' history changed'
            message += f"  speedup {reference['median_seconds']/median:.2f}x (identical history)"
        print(message, flush=True)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
