"""Behavioral encoding models: design matrix construction and GLM fitting."""
from . import ibl, lnp, persistence, timelag, trial
from .lnp import LNPInput, LNPResult, cross_validate
from .timelag import TimelagDesignMatrix, TimelagDesignMatrixCache, RegressorDict
from .trial import TrialDesignMatrix, CovariateDict

__all__ = [
    'ibl',
    'lnp',
    'persistence',
    'timelag',
    'trial',
    'TimelagDesignMatrix',
    'TimelagDesignMatrixCache',
    'RegressorDict',
    'TrialDesignMatrix',
    'CovariateDict',
    'LNPInput',
    'LNPResult',
    'cross_validate',
]
