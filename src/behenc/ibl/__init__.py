"""Placeholder for the IBL ``neurencoding`` design matrix.

This package used to vendor a copy of ``DesignMatrix`` and the brain-wide-map
``generate_design`` helper from https://github.com/int-brain-lab/neurencoding.
That copy is gone; use upstream instead::

    pip install neurencoding        # or: uv add behenc[ibl]

Once installed, names resolve straight through to the upstream package, so
``from behenc.ibl import DesignMatrix`` gives you ``neurencoding``'s class.
Upstream modules are ``design_matrix``, ``linear``, ``poisson`` and ``utils``.
"""

__all__ = ['NEURENCODING_URL']

NEURENCODING_URL = 'https://github.com/int-brain-lab/neurencoding'

_MISSING = (
    'behenc.ibl is a placeholder: the vendored IBL design matrix was removed in favour '
    f'of upstream neurencoding ({NEURENCODING_URL}).\n'
    'Install it with `pip install neurencoding` or `uv add behenc[ibl]`.'
)


def __getattr__(name: str):
    if name.startswith('_'):
        raise AttributeError(name)

    try:
        import neurencoding
    except ImportError as e:
        raise ImportError(f'{_MISSING}\n(looking up {name!r})') from e

    try:
        return getattr(neurencoding, name)
    except AttributeError:
        pass

    from importlib import import_module

    for mod in ('design_matrix', 'linear', 'poisson', 'utils'):
        try:
            return getattr(import_module(f'neurencoding.{mod}'), name)
        except (ImportError, AttributeError):
            continue

    raise AttributeError(f'{name!r} not found in neurencoding ({NEURENCODING_URL})')
