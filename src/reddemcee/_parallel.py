"""Shared-memory likelihood batches for a single sampling process."""

from concurrent.futures import ProcessPoolExecutor, wait
from contextlib import contextmanager
import multiprocessing as mp

import numpy as np


def _initialise(logl, args, kwargs, inputs, outputs, ndim):
    # Each spawned process belongs to one executor. Send the model only once;
    # subsequent tasks contain just two offsets into the shared arrays.
    global _worker
    _worker = (logl, args, kwargs,
               np.frombuffer(inputs, dtype=np.float64).reshape(-1, ndim),
               np.frombuffer(outputs, dtype=np.float64))


def _evaluate(start, stop):
    logl, args, kwargs, inputs, outputs = _worker
    values = np.asarray(logl(inputs[start:stop], *args, **kwargs), dtype=float)
    if values.ndim and values.shape != (stop - start,):
        raise ValueError("Vectorised probability function must return one value per walker")
    outputs[start:stop] = values


@contextmanager
def shared_likelihood(wrapper, workers, capacity, ndim):
    """Keep one model per worker and reuse a bounded pair of shared buffers."""
    context = mp.get_context('spawn')
    inputs = context.RawArray('d', capacity * ndim)
    outputs = context.RawArray('d', capacity)
    points = np.frombuffer(inputs, dtype=np.float64).reshape(capacity, ndim)
    result = np.frombuffer(outputs, dtype=np.float64)
    initargs = (wrapper.logl, wrapper.loglargs, wrapper.loglkwargs, inputs, outputs, ndim)
    with ProcessPoolExecutor(max_workers=workers, mp_context=context,
                             initializer=_initialise, initargs=initargs) as executor:
        def evaluate(coords):
            n = len(coords)
            # Initial positions and public probability calls can have a
            # different dtype or size. Never silently change callback precision.
            if n < 2 or n > capacity or coords.dtype != np.float64:
                return wrapper.logl(coords, *wrapper.loglargs, **wrapper.loglkwargs)
            points[:n] = coords
            chunks = min(workers, n)
            pending = [executor.submit(_evaluate, n*i//chunks, n*(i+1)//chunks)
                       for i in range(chunks)]
            # Even if one callback fails, no writer may outlive this batch.
            wait(pending)
            for task in pending:
                task.result()
            # PTWrapper copies this view before the next likelihood call.
            return result[:n]

        wrapper._parallel = evaluate
        try:
            yield
        finally:
            wrapper._parallel = None
