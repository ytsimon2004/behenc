"""Linear-Nonlinear-Poisson encoding model.

Fits binned neural activity as a Poisson GLM over a one-hot binned behavioral
covariate (position, speed, lick rate, acceleration, ...), following the LN model
of Hardcastle et al. (2017), and scores it with k-fold cross-validation.
"""
from __future__ import annotations

import dataclasses
from typing import Iterator

import numpy as np
from scipy.interpolate import interp1d
from scipy.stats import pearsonr
from sklearn.linear_model import PoissonRegressor
from sklearn.model_selection import KFold

__all__ = [
    'BinParams',
    'LNPInput',
    'FoldResult',
    'LNPResult',
    'cross_validate',
    'foreach_evaluate',
]


@dataclasses.dataclass(frozen=True)
class BinParams:
    """Binning for one behavioral covariate.

    :param temporal_hz: Temporal resolution of the design matrix, in Hz. Sets how many
        samples collapse into one row. `float`
    :param n_bins: Number of bins the covariate is discretized into, i.e. the number of
        design matrix columns. `int`
    :param covariate_range: ``(low, high)`` edges of the binning. Taken from the data when
        ``None``, which makes bins session-dependent. `tuple[float, float] | None`
    """
    temporal_hz: float = 10.0
    n_bins: int = 50
    covariate_range: tuple[float, float] | None = None


@dataclasses.dataclass
class LNPInput:
    """A behavioral covariate and neural activity on a shared time base.

    :param t: Sample times in seconds. `Array[float, N]`
    :param covariate: Behavioral variable at each sample. `Array[float, N]`
    :param activity: Neural signal, either one neuron or ``(n_neurons, N)``.
        `Array[float, N] | Array[float, [U, N]]`
    """
    t: np.ndarray
    covariate: np.ndarray
    activity: np.ndarray

    def __post_init__(self):
        self.t = np.asarray(self.t, dtype=float)
        self.covariate = np.asarray(self.covariate, dtype=float)
        self.activity = np.asarray(self.activity, dtype=float)

        if self.t.ndim != 1:
            raise ValueError('t must be 1D')
        if self.covariate.shape != self.t.shape:
            raise ValueError(f'covariate {self.covariate.shape} does not match t {self.t.shape}')
        if self.activity.shape[-1] != self.t.shape[0]:
            raise ValueError(f'activity {self.activity.shape} does not match t {self.t.shape}')

    @property
    def n_neurons(self) -> int:
        return 1 if self.activity.ndim == 1 else self.activity.shape[0]

    @classmethod
    def of(cls, covariate_t: np.ndarray,
           covariate: np.ndarray,
           activity_t: np.ndarray,
           activity: np.ndarray) -> LNPInput:
        """Build an input by resampling the covariate onto the activity time base.

        Nearest-neighbour interpolation keeps discrete covariates (lick, cue) intact;
        values outside the covariate's time range are dropped.

        :param covariate_t: Sample times of the covariate, in seconds. `Array[float, N]`
        :param covariate: Behavioral variable. `Array[float, N]`
        :param activity_t: Sample times of the neural signal, in seconds. `Array[float, M]`
        :param activity: Neural signal, ``(M,)`` or ``(n_neurons, M)``. `Array[float, M] | Array[float, [U, M]]`
        """
        covariate_t = np.asarray(covariate_t, dtype=float)
        activity_t = np.asarray(activity_t, dtype=float)
        activity = np.asarray(activity, dtype=float)

        keep = (activity_t >= covariate_t[0]) & (activity_t <= covariate_t[-1])
        t = activity_t[keep]
        interp = interp1d(covariate_t, np.asarray(covariate, dtype=float), kind='nearest')

        return cls(t=t, covariate=interp(t), activity=activity[..., keep])

    def prepare_xy(self, params: BinParams = BinParams(),
                   neuron: int | None = None,
                   normalize: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Bin into a design matrix and a spike-count vector.

        :param params: Binning parameters. `BinParams`
        :param neuron: Which neuron to take from a 2D ``activity``. Required if there is
            more than one. `int | None`
        :param normalize: Scale each design matrix row to sum to 1, giving fractional
            occupancy instead of sample counts. `bool`
        :return: ``(X, y)`` with shapes ``(n_time_bins, params.n_bins)`` and ``(n_time_bins,)``.
            `tuple[Array[float, [T, B]], Array[float, T]]`
        """
        activity = self.activity if self.activity.ndim == 1 else self.activity[self._neuron_index(neuron)]

        t_edges = np.arange(self.t[0], self.t[-1] + 1 / params.temporal_hz, 1 / params.temporal_hz)
        if len(t_edges) < 2:
            raise ValueError('recording is shorter than one time bin')

        low, high = params.covariate_range or (np.nanmin(self.covariate), np.nanmax(self.covariate))
        if not high > low:
            raise ValueError(f'covariate range must be increasing, got ({low}, {high})')
        c_edges = np.linspace(low, high, params.n_bins + 1)

        x, _, _ = np.histogram2d(self.t, self.covariate, bins=[t_edges, c_edges])
        y, _ = np.histogram(self.t, bins=t_edges, weights=activity)

        if normalize:
            total = x.sum(axis=1, keepdims=True)
            x = np.divide(x, total, out=np.zeros_like(x), where=total > 0)

        return x, y

    def _neuron_index(self, neuron: int | None) -> int:
        if neuron is not None:
            return neuron
        if self.activity.shape[0] == 1:
            return 0
        raise ValueError(f'activity holds {self.activity.shape[0]} neurons, specify which one')


@dataclasses.dataclass(frozen=True)
class FoldResult:
    """Held-out prediction for a single cross-validation fold."""
    index: int
    test_index: np.ndarray
    y_true: np.ndarray
    y_pred: np.ndarray
    mse: float
    d2: float
    """Fraction of Poisson deviance explained, i.e. ``PoissonRegressor.score``."""
    coef: np.ndarray
    """Tuning weights fitted on this fold, one per covariate bin. `Array[float, B]`"""


@dataclasses.dataclass(frozen=True)
class LNPResult:
    """Cross-validated fit of one neuron."""
    folds: list[FoldResult]

    @property
    def best(self) -> FoldResult:
        """Fold with the highest deviance explained."""
        return self.folds[int(np.argmax([f.d2 for f in self.folds]))]

    @property
    def coef(self) -> np.ndarray:
        """Tuning weights of the best fold, one per covariate bin. `Array[float, B]`"""
        return self.best.coef

    @property
    def mse(self) -> float:
        """Mean squared error across folds."""
        return float(np.mean([f.mse for f in self.folds]))

    @property
    def d2(self) -> float:
        """Mean deviance explained across folds."""
        return float(np.mean([f.d2 for f in self.folds]))

    @property
    def cc(self) -> float:
        """Pearson correlation between observed and predicted activity, pooled over folds."""
        y_true = np.concatenate([f.y_true for f in self.folds])
        y_pred = np.concatenate([f.y_pred for f in self.folds])
        if np.all(y_true == y_true[0]) or np.all(y_pred == y_pred[0]):
            return float('nan')
        return float(pearsonr(y_true, y_pred)[0])


def cross_validate(x: np.ndarray,
                   y: np.ndarray,
                   n_splits: int = 5,
                   alpha: float = 1.0,
                   max_iter: int = 300) -> LNPResult:
    """Fit a Poisson GLM with k-fold cross-validation.

    Folds are contiguous blocks of time: the split is not shuffled, so training and
    test data stay temporally separated and autocorrelated behavior cannot leak across.

    :param x: Design matrix, ``(n_time_bins, n_covariate_bins)``. `Array[float, [T, B]]`
    :param y: Binned activity, non-negative as the Poisson likelihood requires. `Array[float, T]`
    :param n_splits: Number of folds. `int`
    :param alpha: L2 regularization strength passed to ``PoissonRegressor``. `float`
    :param max_iter: Solver iteration cap. `int`
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if x.shape[0] != y.shape[0]:
        raise ValueError(f'X has {x.shape[0]} rows but y has {y.shape[0]}')
    if np.any(y < 0):
        raise ValueError('y must be non-negative for a Poisson model; rectify or offset the signal')

    folds = []
    for i, (train, test) in enumerate(KFold(n_splits=n_splits, shuffle=False).split(x)):
        model = PoissonRegressor(alpha=alpha, max_iter=max_iter)
        model.fit(x[train], y[train])

        y_pred = model.predict(x[test])
        folds.append(FoldResult(
            index=i,
            test_index=test,
            y_true=y[test],
            y_pred=y_pred,
            mse=float(np.mean((y[test] - y_pred) ** 2)),
            d2=float(model.score(x[test], y[test])),
            coef=model.coef_,
        ))

    return LNPResult(folds=folds)


def foreach_evaluate(data: LNPInput,
                     params: BinParams = BinParams(),
                     n_splits: int = 5,
                     alpha: float = 1.0,
                     normalize: bool = False) -> Iterator[tuple[int, LNPResult]]:
    """Cross-validate every neuron in turn, yielding ``(neuron_index, result)``.

    :param data: Aligned covariate and activity. `LNPInput`
    :param params: Binning parameters. `BinParams`
    :param n_splits: Number of cross-validation folds. `int`
    :param alpha: L2 regularization strength. `float`
    :param normalize: Pass fractional occupancy rather than counts to the model. `bool`
    """
    for i in range(data.n_neurons):
        neuron = None if data.activity.ndim == 1 else i
        x, y = data.prepare_xy(params, neuron=neuron, normalize=normalize)
        yield i, cross_validate(x, y, n_splits=n_splits, alpha=alpha)
