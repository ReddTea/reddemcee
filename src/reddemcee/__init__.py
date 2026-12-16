# @auto-fold regex /^\s*if/ /^\s*else/ /^\s*def/
#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from importlib import import_module

__name__ = 'reddemcee'
__version__ = '1.2.0'
__url__ = "https://reddemcee.readthedocs.io"
__all__ = ['PTSampler', 'PTState', 'PTBackend', 'get_mbar']


def __getattr__(name):
    """Spawned likelihood workers only need _parallel, not the sampler stack."""
    modules = {'PTSampler': 'sampler', 'PTState': 'state',
               'PTBackend': 'backend', 'get_mbar': 'evidence'}
    if name in modules:
        value = getattr(import_module('.' + modules[name], __name__), name)
    elif name in ('sampler', 'state', 'backend', 'evidence', 'moves', 'wrapper', 'utils'):
        value = import_module('.' + name, __name__)
    else:
        raise AttributeError(name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
