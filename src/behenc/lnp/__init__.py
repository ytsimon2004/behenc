"""Linear-Nonlinear-Poisson encoding models for behavioral covariates."""
from ._model import (
    BinParams,
    LNPInput,
    FoldResult,
    LNPResult,
    cross_validate,
    foreach_evaluate,
)
from ._plot import (
    plot_tuning,
    plot_prediction,
    plot_score_comparison,
    plot_score_distribution,
)

__all__ = [
    'BinParams',
    'LNPInput',
    'FoldResult',
    'LNPResult',
    'cross_validate',
    'foreach_evaluate',
    'plot_tuning',
    'plot_prediction',
    'plot_score_comparison',
    'plot_score_distribution',
]
