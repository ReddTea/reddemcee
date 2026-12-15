# @auto-fold regex /^\s*if/ /^\s*else/ /^\s*def/
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# my coding convention
# **EVAL : evaluate the performance of this method
# **RED  : redo this
# **DEB  : debugging needed in this part
# **DEL  : DELETE AT SOME POINT

import numpy as np
import os
from contextlib import contextmanager, ExitStack
try:
    import h5py
except ImportError:
    h5py = None

from .state import State, PTState

from .backend import Backend_plus


class _RowBuffer:
    """Write consecutive rows to open datasets, retaining at most 64 rows."""

    capacity = 64

    def __init__(self, group, names, counter):
        self.group = group
        self.start = self.iteration = int(group.attrs['iteration'])
        self.counter = counter
        self.accepted = group[counter][...]
        self.committed = self.iteration
        self.committed_accepted = self.accepted.copy()
        self.datasets = {name: group[name] for name in names}
        self.rows = {name: np.empty((self.capacity,) + ds.shape[1:], dtype=ds.dtype)
                     for name, ds in self.datasets.items()}

    def append(self, values, accepted):
        index = self.iteration - self.start
        for name, value in values.items():
            self.rows[name][index] = value
        self.accepted += accepted
        self.iteration += 1

    def commit(self):
        self.committed = self.iteration
        self.committed_accepted[:] = self.accepted

    def discard_partial_sweep(self):
        # A callback can fail after only some temperatures have advanced.
        # Ignore reserved tail rows and keep the last complete RNG checkpoint.
        if self.iteration != self.committed:
            self.iteration = self.committed
            self.accepted[:] = self.committed_accepted
            if self.start > self.iteration:
                self.start = self.iteration
                self.group.attrs['iteration'] = self.iteration
                self.group[self.counter][:] = self.accepted

    def flush(self):
        count = self.iteration - self.start
        if count:
            for name, ds in self.datasets.items():
                ds[self.start:self.iteration] = self.rows[name][:count]
            self.group[self.counter][:] = self.accepted
            self.group.attrs['iteration'] = self.iteration
            self.start = self.iteration
            self.group.file.flush()


class HDFBackend_plus(Backend_plus):
    """A backend that stores the chain in an HDF5 file using h5py"""
    _buffer = None

    @contextmanager
    def _write_session(self):
        with self.open('a') as f:
            g = f[self.name]
            # Leave arbitrary blob dtypes to h5py's regular conversion path.
            if g.attrs['has_blobs']:
                yield
                return
            names = ('chain', 'log_like', 'log_prob', 'beta_history')
            self._buffer = _RowBuffer(g, names, 'accepted')
            self._buffer.shape = tuple(g['chain'].shape[1:])
            try:
                yield
            finally:
                try:
                    self.flush()
                finally:
                    self._buffer = None

    def flush(self):
        if self._buffer is not None:
            self._buffer.flush()
    
    def __init__(
        self,
        filename,
        name="mcmc",
        read_only=False,
        dtype=None,
        compression=None,
        compression_opts=None,
    ):
        if h5py is None:
            raise ImportError("you must install 'h5py' to use the HDFBackend")
        self.filename = filename
        self.name = name
        self.read_only = read_only
        self.compression = compression
        self.compression_opts = compression_opts
        if dtype is None:
            self.dtype_set = False
            self.dtype = np.float64
        else:
            self.dtype_set = True
            self.dtype = dtype

    @property
    def initialized(self):
        if not os.path.exists(self.filename):
            return False
        try:
            with self.open() as f:
                return self.name in f
        except (OSError, IOError):
            return False


    def open(self, mode="r"):
        if self.read_only and mode != "r":
            raise RuntimeError(
                "The backend has been loaded in read-only "
                "mode. Set `read_only = False` to make "
                "changes."
            )
        f = h5py.File(self.filename, mode)
        if not self.dtype_set and self.name in f:
            g = f[self.name]
            if "chain" in g:
                self.dtype = g["chain"].dtype
                self.dtype_set = True
        return f
    

    def reset(self, nwalkers, ndim):
        """Clear the state of the chain and empty the backend

        Args:
            nwakers (int): The size of the ensemble
            ndim (int): The number of dimensions

        """
        with self.open("a") as f:
            if self.name in f:
                del f[self.name]

            g = f.create_group(self.name)
            g.attrs["nwalkers"] = nwalkers
            g.attrs["ndim"] = ndim
            g.attrs["has_blobs"] = False
            g.attrs["iteration"] = 0
            g.create_dataset(
                "accepted",
                data=np.zeros(nwalkers),
                compression=self.compression,
                compression_opts=self.compression_opts,
            )
            g.create_dataset(
                "chain",
                (0, nwalkers, ndim),
                maxshape=(None, nwalkers, ndim),
                dtype=self.dtype,
                compression=self.compression,
                compression_opts=self.compression_opts,
            )
            g.create_dataset(
                "log_prob",
                (0, nwalkers),
                maxshape=(None, nwalkers),
                dtype=self.dtype,
                compression=self.compression,
                compression_opts=self.compression_opts,
            )
            g.create_dataset(
                "log_like",
                (0, nwalkers),
                maxshape=(None, nwalkers),
                dtype=self.dtype,
                compression=self.compression,
                compression_opts=self.compression_opts,
            )
            g.create_dataset(
                "beta_history",
                (0,),
                maxshape=(None,),
                dtype=self.dtype,
                compression=self.compression,
                compression_opts=self.compression_opts,
            )

    def has_blobs(self):
        with self.open() as f:
            return f[self.name].attrs["has_blobs"]

    def get_value(self, name, flat=False, thin=1, discard=0):
        self.flush()
        if not self.initialized:
            raise AttributeError(
                "You must run the sampler with "
                "'store == True' before accessing the "
                "results"
            )
        with self.open() as f:
            g = f[self.name]
            iteration = g.attrs["iteration"]
            if iteration <= 0:
                raise AttributeError(
                    "You must run the sampler with "
                    "'store == True' before accessing the "
                    "results"
                )

            if name == "blobs" and not g.attrs["has_blobs"]:
                return None

            v = g[name][discard + thin - 1 : iteration : thin]
            if flat:
                s = list(v.shape[1:])
                s[0] = np.prod(v.shape[:2])
                return v.reshape(s)
            return v


    @property
    def shape(self):
        with self.open() as f:
            g = f[self.name]
            return g.attrs["nwalkers"], g.attrs["ndim"]

    @property
    def iteration(self):
        if self._buffer is not None:
            return self._buffer.iteration
        with self.open() as f:
            return f[self.name].attrs["iteration"]

    @property
    def accepted(self):
        if self._buffer is not None:
            return self._buffer.accepted.copy()
        with self.open() as f:
            return f[self.name]["accepted"][...]
        

    def grow(self, ngrow, blobs):
        """Expand the storage space by some number of samples

        Args:
            ngrow (int): The number of steps to grow the chain.
            blobs: The current array of blobs. This is used to compute the
                dtype for the blobs array.

        """
        with self.open("a") as f:
            g = f[self.name]
            self._check_blobs(blobs, g.attrs["has_blobs"], g.attrs["iteration"])
            ntot = g.attrs["iteration"] + ngrow
            g["chain"].resize(ntot, axis=0)
            g["log_like"].resize(ntot, axis=0)
            g["log_prob"].resize(ntot, axis=0)
            g["beta_history"].resize(ntot, axis=0)

            if blobs is not None:
                has_blobs = g.attrs["has_blobs"]
                if not has_blobs:
                    nwalkers = g.attrs["nwalkers"]
                    dt = np.dtype((blobs.dtype, blobs.shape[1:]))
                    g.create_dataset(
                        "blobs",
                        (ntot, nwalkers),
                        maxshape=(None, nwalkers),
                        dtype=dt,
                        compression=self.compression,
                        compression_opts=self.compression_opts,
                    )
                else:
                    g["blobs"].resize(ntot, axis=0)
                    if g["blobs"].dtype.shape != blobs.shape[1:]:
                        raise ValueError(
                            f'Existing blobs have shape {g["blobs"].dtype.shape} but new blobs requested with shape {blobs.shape[1:]}'
                        )
                g.attrs["has_blobs"] = True

    def save_step(self, state, accepted):
        """Save a step to the backend

        Args:
            state (State): The :class:`State` of the ensemble.
            accepted (ndarray): An array of boolean flags indicating whether
                or not the proposal for each walker was accepted.

        """
        buf = self._buffer
        if buf is not None:
            self._check(state, accepted, shape=buf.shape, has_blobs=False,
                        iteration=buf.iteration)
            if buf.iteration - buf.start == buf.capacity:
                buf.flush()
            buf.append(dict(chain=state.coords, log_like=state.log_like,
                            log_prob=state.log_prob, beta_history=state.beta), accepted)
            return

        with self.open("a") as f:
            g = f[self.name]
            iteration = g.attrs["iteration"]
            self._check(state, accepted,
                        shape=(g.attrs["nwalkers"], g.attrs["ndim"]),
                        has_blobs=g.attrs["has_blobs"], iteration=iteration)

            g["chain"][iteration, :, :] = state.coords
            g["log_like"][iteration, :] = state.log_like
            g["log_prob"][iteration, :] = state.log_prob
            g["beta_history"][iteration] = state.beta

            if state.blobs is not None:
                g["blobs"][iteration, :] = state.blobs
            g["accepted"][:] += accepted

            g.attrs["iteration"] = iteration + 1


    def swap_step(self, state):
        buf = self._buffer
        if buf is not None and buf.iteration > buf.start:
            last = buf.iteration - buf.start - 1
            buf.rows['chain'][last] = state.coords
            buf.rows['log_like'][last] = state.log_like
            buf.rows['log_prob'][last] = state.log_prob
            buf.rows['beta_history'][last] = state.beta
            return
        with self.open("a") as f:
            g = f[self.name]
            last = g.attrs["iteration"] - 1

            g["chain"][last, :, :] = state.coords
            g["log_like"][last, :] = state.log_like
            g["log_prob"][last, :] = state.log_prob
            g["beta_history"][last] = state.beta

            if state.blobs is not None:
                g["blobs"][last, :] = state.blobs



class PTHDFBackend(object):
    _buffer = None

    @contextmanager
    def _write_session(self):
        """Keep files open for sampling, including early generator close."""
        if self._buffer is not None:
            raise RuntimeError("This HDF backend already has an active writer")
        with ExitStack() as stack:
            f = stack.enter_context(self.open('a'))
            g = f[self.name]
            for child in self.backends:
                stack.enter_context(child._write_session())
            names = [name for name in ('tsw_history', 'smd_history') if name in g]
            self._buffer = _RowBuffer(g, names, 'ts_accepted')
            try:
                yield
            except BaseException:
                for child in self.backends:
                    if child._buffer is not None:
                        child._buffer.discard_partial_sweep()
                raise
            finally:
                try:
                    self.flush()
                finally:
                    self._buffer = None

    def flush(self):
        """Make buffered samples and their matching checkpoint visible on disk."""
        buf = self._buffer
        if buf is not None:
            for child in self.backends:
                child.flush()
            if buf.iteration > buf.start:
                self._save_random_state(buf.group, buf.random_state)
                buf.group.attrs['seeded'] = buf.seeded
                buf.flush()

    @property
    def seeded(self):
        if self._buffer is not None and self._buffer.iteration > self._buffer.start:
            return self._buffer.seeded
        with self.open() as f:
            return bool(f[self.name].attrs.get('seeded', False))

    def __init__(
        self,
        filename,
        name="mcmc",
        read_only=False,
        dtype=None,
        compression=None,
        compression_opts=None,
    ):
        if h5py is None:
            raise ImportError("you must install 'h5py' to use the HDFBackend")
        self.filename = os.fspath(filename)
        self.filename_raw = os.path.splitext(self.filename)[0]
        self.name = name
        self.read_only = read_only
        self.compression = compression
        self.compression_opts = compression_opts
        self.backends = []
        if dtype is None:
            self.dtype_set = False
            self.dtype = np.float64
        else:
            self.dtype_set = True
            self.dtype = dtype

        if self.initialized:
            with self.open() as f:
                self._init_backends(f[self.name].attrs["ntemps"])


    def _init_backends(self, ntemps):
        self.backends = [HDFBackend_plus(
            f'{self.filename_raw}_{t}.h5', name=self.name,
            read_only=self.read_only,
            dtype=self.dtype if self.dtype_set else None,
            compression=self.compression,
            compression_opts=self.compression_opts,
        ) for t in range(ntemps)]
        if not self.dtype_set and self.backends and self.backends[0].initialized:
            self.dtype = self.backends[0].dtype
            self.dtype_set = True

    
    @property
    def initialized(self):
        if not os.path.exists(self.filename):
            return False
        try:
            with self.open() as f:
                return self.name in f
        except (OSError, IOError):
            return False
        
    
    def open(self, mode="r"):
        if self.read_only and mode != "r":
            raise RuntimeError(
                "The backend has been loaded in read-only "
                "mode. Set `read_only = False` to make "
                "changes."
            )
        f = h5py.File(self.filename, mode)

        if not self.dtype_set and self.name in f:
            g = f[self.name]
            if "dtype" in g.attrs:
                self.dtype = np.dtype(g.attrs["dtype"])
                self.dtype_set = True
        return f
    

    def reset(self, ntemps, nwalkers, ndim, tsw_hist=True, smd_hist=False):
        """Clear the state of the chain and empty the backend

        Args:
            ntemps (int): Number of temperatures.
            nwalkers (int): The size of the ensemble
            ndim (int): The number of dimensions

        """
        with self.open("a") as f:
            if self.name in f:
                del f[self.name]

            g = f.create_group(self.name)
            g.attrs["ntemps"] = ntemps
            g.attrs["nwalkers"] = nwalkers
            g.attrs["ndim"] = ndim
            g.attrs["has_blobs"] = False
            g.attrs["iteration"] = 0
            g.attrs["dtype"] = np.dtype(self.dtype).str
            g.create_dataset(
                "ts_accepted",
                data=np.zeros(ntemps-1),
                compression=self.compression,
                compression_opts=self.compression_opts,
            )
            
            g.attrs['tsw_history_bool'] = tsw_hist
            g.attrs['smd_history_bool'] = smd_hist
            
            if tsw_hist:
                g.create_dataset(
                    "tsw_history",
                    (0, ntemps-1),
                    maxshape=(None, ntemps-1),
                    dtype=self.dtype,
                    compression=self.compression,
                    compression_opts=self.compression_opts,
                )

            if smd_hist:
                g.create_dataset(
                    "smd_history",
                    (0, ntemps-1),
                    maxshape=(None, ntemps-1),
                    dtype=self.dtype,
                    compression=self.compression,
                    compression_opts=self.compression_opts,
                )

            self._init_backends(ntemps)
            for backend in self.backends:
                backend.reset(nwalkers, ndim)


    def grow(self, ngrow):
        with self.open("a") as f:
            g = f[self.name]
            ntot = g.attrs["iteration"] + ngrow
            if g.attrs["tsw_history_bool"]:
                g["tsw_history"].resize(ntot, axis=0)

            if g.attrs["smd_history_bool"]:
                g["smd_history"].resize(ntot, axis=0)


    def save_step(self, states, ts_accepted, smd=None):
        """Save a step to the backend

        Args:
            state (State): The :class:`State` of the ensemble.
            accepted (ndarray): An array of boolean flags indicating whether
                or not the proposal for each walker was accepted.

        """
        for t, backend in enumerate(self.backends):
            backend.swap_step(states[t])

        self._save_diagnostics(states, ts_accepted, smd)

    def _save_diagnostics(self, states, ts_accepted, smd):
        """Record a completed sweep whose final chain rows are already saved."""
        buf = self._buffer
        if buf is not None:
            values = {}
            if 'tsw_history' in buf.rows:
                values['tsw_history'] = ts_accepted
            if 'smd_history' in buf.rows:
                values['smd_history'] = smd
            buf.append(values, ts_accepted)
            buf.random_state = states.random_state
            buf.seeded = getattr(states, 'seeded', False)
            for child in self.backends:
                if child._buffer is not None:
                    child._buffer.commit()
            if buf.iteration - buf.start == buf.capacity:
                self.flush()
            return
        with self.open("a") as f:
            g = f[self.name]
            iteration = g.attrs["iteration"]
            tsw_history_bool = g.attrs["tsw_history_bool"]
            smd_history_bool = g.attrs["smd_history_bool"]

            if tsw_history_bool:
                g["tsw_history"][iteration] = ts_accepted

            if smd_history_bool:
                g["smd_history"][iteration] = smd

            g["ts_accepted"][:] += ts_accepted
            self._save_random_state(g, states.random_state)
            g.attrs['seeded'] = getattr(states, 'seeded', False)
            g.attrs["iteration"] = iteration + 1
    


    def get_autocorr_time(self, discard=0, thin=1, **kwargs):
        return [b.get_autocorr_time(discard=discard, thin=thin, **kwargs) for b in self.backends]

    def get_log_prob(self, **kwargs):
        """Get log probabilities from all temperatures."""
        return self.get_value('log_prob', **kwargs)

    def get_log_like(self, **kwargs):
        """Get log likelihoods from all temperatures."""
        return self.get_value('log_like', **kwargs)

    def get_chain(self, **kwargs):
        """Get chains from all temperatures."""
        return self.get_value('chain', **kwargs)

    def get_betas(self, **kwargs):
        return self.get_value('beta_history', **kwargs)

    def get_value(self, name, **kwargs):
        if not self.backends:
            return np.array([])
        v = self.backends[0].get_value(name, **kwargs)
        if v is None:
            return np.array([None for _ in self.backends])
        values = np.empty((len(self.backends),) + v.shape, dtype=v.dtype)
        values[0] = v
        del v
        for t, backend in enumerate(self.backends[1:], 1):
            values[t] = backend.get_value(name, **kwargs)
        return values


    def get_tsw(self, **kwargs):
        return self.get_value_over('tsw_history', **kwargs)


    def get_smd(self, **kwargs):
        return self.get_value_over('smd_history', **kwargs)
        

    def get_value_over(self, name, flat=False, thin=1, discard=0):
        self.flush()
        if not self.initialized:
            raise AttributeError(
                "You must run the sampler with "
                "'store == True' before accessing the "
                "results"
            )
        with self.open() as f:
            g = f[self.name]
            iteration = g.attrs["iteration"]
            if iteration <= 0:
                raise AttributeError(
                    "You must run the sampler with "
                    "'store == True' before accessing the "
                    "results"
                )

            if name == "blobs" and not g.attrs["has_blobs"]:
                return None

            v = g[name][discard + thin - 1 : iteration : thin]
            if flat:
                s = list(v.shape[1:])
                s[0] = np.prod(v.shape[:2])
                return v.reshape(s)
            return v


    @property
    def shape(self):
        """The dimensions of the ensemble `(ntemps, nwalkers, ndim)`."""
        with self.open() as f:
            g = f[self.name]
            return g.attrs["ntemps"], g.attrs["nwalkers"], g.attrs["ndim"]

    @property
    def accepted(self):
        """Acceptance arrays from all temperatures."""
        return np.array([b.accepted for b in self.backends])

    
    @property
    def random_state(self):
        if self._buffer is not None and self._buffer.iteration > self._buffer.start:
            return self._buffer.random_state
        with self.open() as f:
            elements = [
                v
                for k, v in sorted(f[self.name].attrs.items())
                if k.startswith("random_state_")
            ]
        return elements if len(elements) else None


    @random_state.setter
    def random_state(self, state):
        self.flush()
        with self.open("a") as f:
            self._save_random_state(f[self.name], state)


    def _save_random_state(self, group, state):
        for key in list(group.attrs):
            if key.startswith("random_state_"):
                del group.attrs[key]
        if state is not None:
            for i, value in enumerate(state):
                group.attrs[f"random_state_{i}"] = value


    @property
    def tsw_history_bool(self):
        with self.open() as f:
            return f[self.name].attrs["tsw_history_bool"]


    @property
    def smd_history_bool(self):
        with self.open() as f:
            return f[self.name].attrs["smd_history_bool"]
        
    @property
    def iteration(self):
        if self._buffer is not None:
            return self._buffer.iteration
        with self.open() as f:
            return f[self.name].attrs["iteration"]
        

    def get_last_sample(self):
        """Access the most recent sample in the chain"""
        if (not self.initialized) or self.iteration <= 0:
            raise AttributeError(
                "you must run the sampler with "
                "'store == True' before accessing the "
                "results"
            )

        states = PTState([b.get_last_sample() for b in self.backends])
        states.random_state = self.random_state
        return states


    def __getitem__(self, n):
        return self.backends[n]


    def __iter__(self):
        return iter(self.backends)
    
    def __enter__(self):
        return self

    def __exit__(self, exception_type, exception_value, traceback):
        pass
