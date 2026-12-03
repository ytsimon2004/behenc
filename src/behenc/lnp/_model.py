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
from sklearn.model_selection import GroupKFold, KFold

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

    @property
    def sample_rate(self) -> float:
        """Samples per second, from the median interval between samples.

        The median rather than the mean, so that a masked recording — running samples
        only, one block of a session — still reports the rate it was sampled at instead
        of an average flattened by the gaps.
        """
        if self.t.size < 2:
            raise ValueError('sample rate needs at least two samples')
        dt = float(np.median(np.diff(self.t)))
        if not dt > 0:
            raise ValueError(f'sample times must increase, got a median interval of {dt}')
        return 1.0 / dt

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

        if activity_t.shape[0] != activity.shape[-1]:
            raise ValueError(
                f'activity_t has {activity_t.shape[0]} samples but activity has '
                f'{activity.shape[-1]}. Acquisition logs often record a few more frame '
                'triggers than the imaging pipeline returns; truncate the longer one '
                'yourself, since which end to drop is a property of the rig, not of the data'
            )

        keep = (activity_t >= covariate_t[0]) & (activity_t <= covariate_t[-1])
        t = activity_t[keep]
        interp = interp1d(covariate_t, np.asarray(covariate, dtype=float), kind='nearest')

        return cls(t=t, covariate=interp(t), activity=activity[..., keep])

    def time_edges(self, params: BinParams = BinParams()) -> np.ndarray:
        """Edges of the design matrix time bins."""
        ret = np.arange(self.t[0], self.t[-1] + 1 / params.temporal_hz, 1 / params.temporal_hz)
        if len(ret) < 2:
            raise ValueError('recording is shorter than one time bin')
        return ret

    def bin_labels(self, label_t: np.ndarray,
                   label: np.ndarray,
                   params: BinParams = BinParams()) -> np.ndarray:
        """Carry a per-sample label onto the design matrix time bins.

        Cross-validation groups are naturally defined on the behavioral clock — a lap
        counter, a trial index, a block — while ``groups`` in :func:`cross_validate`
        wants one label per design matrix row. This resamples the first onto the second,
        taking the nearest sample so a label never lands between two values.

        :param label_t: Sample times of the label, in seconds, increasing. `Array[float, N]`
        :param label: Label at each of those times. `Array[Any, N]`
        :param params: Binning parameters. `BinParams`
        :return: ``(n_time_bins,)``, with ``label``'s dtype. `Array[Any, T]`
        """
        label_t = np.asarray(label_t, dtype=float)
        label = np.asarray(label)

        if label_t.shape[0] != label.shape[0]:
            raise ValueError(f'label_t has {label_t.shape[0]} samples but label has '
                             f'{label.shape[0]}; both describe the same clock')
        if np.any(np.diff(label_t) < 0):
            raise ValueError('label_t must be increasing')

        edges = self.time_edges(params)[:-1]
        idx = np.clip(np.searchsorted(label_t, edges), 1, label_t.size - 1)
        nearer_left = edges - label_t[idx - 1] <= label_t[idx] - edges

        return label[np.where(nearer_left, idx - 1, idx)]

    def covariate_edges(self, params: BinParams = BinParams()) -> np.ndarray:
        """Edges of the covariate bins, i.e. of the design matrix columns.

        :param params: Binning parameters. `BinParams`
        :return: ``(params.n_bins + 1,)``. `Array[float, B1]`
        """
        low, high = params.covariate_range or (np.nanmin(self.covariate), np.nanmax(self.covariate))
        if not high > low:
            raise ValueError(f'covariate range must be increasing, got ({low}, {high})')
        return np.linspace(low, high, params.n_bins + 1)

    def covariate_centers(self, params: BinParams = BinParams()) -> np.ndarray:
        """Midpoint of each covariate bin, for plotting against a tuning curve.

        :param params: Binning parameters. `BinParams`
        :return: ``(params.n_bins,)``. `Array[float, B]`
        """
        edges = self.covariate_edges(params)
        return edges[:-1] + np.diff(edges) / 2

    def empirical_tuning(self, params: BinParams = BinParams(),
                         neuron: int | None = None) -> np.ndarray:
        """Mean activity per covariate bin, normalized by occupancy.

        The tuning curve the data shows, with no model in it, so it can be compared
        against :meth:`LNPResult.tuning`. Bins the animal never visited come back as 0.

        :param params: Binning parameters. `BinParams`
        :param neuron: Which neuron to take from a 2D ``activity``. Required if there is
            more than one. `int | None`
        :return: ``(params.n_bins,)``. `Array[float, B]`
        """
        activity = self.activity if self.activity.ndim == 1 else self.activity[self._neuron_index(neuron)]
        edges = self.covariate_edges(params)

        occupancy, _ = np.histogram(self.covariate, bins=edges)
        total, _ = np.histogram(self.covariate, bins=edges, weights=activity)

        return np.divide(total, occupancy, out=np.zeros_like(total, dtype=float),
                         where=occupancy > 0)

    def empirical_tuning_sem(self, params: BinParams = BinParams(),
                             neuron: int | None = None) -> np.ndarray:
        """Standard error of :meth:`empirical_tuning`, over the samples in each bin.

        Mostly a readout of how well each bin was sampled: a bin the animal crossed twice
        gets a wide error, one it dwelt in for a minute a narrow one. Treat it as that
        rather than as a confidence interval, because samples within a bin are
        autocorrelated — consecutive samples of a slowly varying covariate are not
        independent observations, so this understates the true uncertainty. An interval
        you can test against has to resample whole laps or trials.

        Bins holding fewer than two samples come back as 0.

        :param params: Binning parameters. `BinParams`
        :param neuron: Which neuron to take from a 2D ``activity``. Required if there is
            more than one. `int | None`
        :return: ``(params.n_bins,)``. `Array[float, B]`
        """
        activity = self.activity if self.activity.ndim == 1 else self.activity[self._neuron_index(neuron)]
        edges = self.covariate_edges(params)

        occupancy, _ = np.histogram(self.covariate, bins=edges)
        total, _ = np.histogram(self.covariate, bins=edges, weights=activity)
        squares, _ = np.histogram(self.covariate, bins=edges, weights=activity ** 2)

        enough = occupancy > 1
        mean = np.divide(total, occupancy, out=np.zeros_like(total, dtype=float), where=enough)
        second = np.divide(squares, occupancy, out=np.zeros_like(squares, dtype=float), where=enough)
        variance = np.maximum(second - mean ** 2, 0.0)

        return np.sqrt(np.divide(variance, occupancy, out=np.zeros_like(variance), where=enough))

    def design_matrix(self, params: BinParams = BinParams(),
                      normalize: bool = False) -> np.ndarray:
        """Bin the covariate into a design matrix.

        The result does not depend on the neuron, so fitting many neurons against the
        same covariate should build it once and reuse it.

        :param params: Binning parameters. `BinParams`
        :param normalize: Scale each row to sum to 1, giving fractional occupancy
            instead of sample counts. `bool`
        :return: ``(n_time_bins, params.n_bins)``. `Array[float, [T, B]]`
        """
        ret, _, _ = np.histogram2d(self.t, self.covariate,
                                   bins=[self.time_edges(params), self.covariate_edges(params)])

        if normalize:
            total = ret.sum(axis=1, keepdims=True)
            ret = np.divide(ret, total, out=np.zeros_like(ret), where=total > 0)

        return ret

    def binned_activity(self, params: BinParams = BinParams(),
                        neuron: int | None = None) -> np.ndarray:
        """Sum one neuron's activity into the design matrix time bins.

        :param params: Binning parameters. `BinParams`
        :param neuron: Which neuron to take from a 2D ``activity``. Required if there is
            more than one. `int | None`
        :return: ``(n_time_bins,)``. `Array[float, T]`
        """
        activity = self.activity if self.activity.ndim == 1 else self.activity[self._neuron_index(neuron)]
        ret, _ = np.histogram(self.t, bins=self.time_edges(params), weights=activity)
        return ret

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
        return (self.design_matrix(params, normalize=normalize),
                self.binned_activity(params, neuron=neuron))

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
    intercept: float
    """Fitted log baseline; ``exp(intercept + coef)`` is the predicted rate per bin."""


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

    def tuning(self) -> np.ndarray:
        """Predicted activity per covariate bin, in units of ``y``.

        The rate a one-hot design matrix row would predict, i.e.
        ``exp(intercept + coef)`` of the best fold. Multiply by the design matrix
        row rate to read it in Hz.
        """
        return np.exp(self.best.intercept + self.best.coef)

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
                   max_iter: int = 300,
                   shuffle: bool = False,
                   random_state: int | None = 0,
                   groups: np.ndarray | None = None) -> LNPResult:
    """Fit a Poisson GLM with k-fold cross-validation.

    The fold strategy is a real trade-off, so pick it deliberately. Contiguous folds
    (``shuffle=False``) keep training and test data temporally separated, so
    autocorrelated behavior cannot leak across and inflate the score. But they assume
    the recording is stationary: if firing rates drift over the session, the model
    carries the wrong baseline into the held-out block and the deviance penalty for
    that offset can swamp real tuning, driving ``d2`` negative. Shuffled folds remove
    the drift sensitivity at the cost of some optimism, since neighbouring time bins
    then land on both sides of the split.

    ``groups`` escapes that trade-off where the recording has a natural repeating unit,
    such as a lap on a belt or a trial. Whole groups are held out together, so no time
    bin is ever scored against its own neighbours, while the folds still spread over the
    whole session rather than sitting in one block of it. Prefer it whenever the signal
    outlasts one time bin — calcium transients above all — because shuffled folds then
    score a transient against its own tail.

    :param x: Design matrix, ``(n_time_bins, n_covariate_bins)``. `Array[float, [T, B]]`
    :param y: Binned activity, non-negative as the Poisson likelihood requires. `Array[float, T]`
    :param n_splits: Number of folds. `int`
    :param alpha: L2 regularization strength passed to ``PoissonRegressor``. `float`
    :param max_iter: Solver iteration cap. `int`
    :param shuffle: Draw folds at random instead of as contiguous blocks of time.
        Ignored when ``groups`` is given. `bool`
    :param random_state: Seed used when ``shuffle`` is set. `int | None`
    :param groups: Group label per time bin, e.g. a lap or trial index. Held out whole,
        via ``GroupKFold``. `Array[int, T] | None`
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if x.shape[0] != y.shape[0]:
        raise ValueError(f'X has {x.shape[0]} rows but y has {y.shape[0]}')
    if np.any(y < 0):
        raise ValueError('y must be non-negative for a Poisson model; rectify or offset the signal')

    if groups is None:
        kf = KFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state if shuffle else None)
        splits = kf.split(x)
    else:
        groups = np.asarray(groups)
        if groups.shape[0] != x.shape[0]:
            raise ValueError(f'groups has {groups.shape[0]} entries but X has {x.shape[0]} rows')
        n_groups = np.unique(groups).size
        if n_groups < n_splits:
            raise ValueError(f'groups holds {n_groups} distinct values, fewer than n_splits={n_splits}')
        splits = GroupKFold(n_splits=n_splits).split(x, y, groups=groups)

    folds = []
    for i, (train, test) in enumerate(splits):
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
            intercept=float(model.intercept_),
        ))

    return LNPResult(folds=folds)


def foreach_evaluate(data: LNPInput,
                     params: BinParams = BinParams(),
                     n_splits: int = 5,
                     alpha: float = 1.0,
                     normalize: bool = False,
                     shuffle: bool = False,
                     groups: np.ndarray | None = None) -> Iterator[tuple[int, LNPResult]]:
    """Cross-validate every neuron in turn, yielding ``(neuron_index, result)``.

    :param data: Aligned covariate and activity. `LNPInput`
    :param params: Binning parameters. `BinParams`
    :param n_splits: Number of cross-validation folds. `int`
    :param alpha: L2 regularization strength. `float`
    :param normalize: Pass fractional occupancy rather than counts to the model. `bool`
    :param shuffle: Draw folds at random; see :func:`cross_validate` for the trade-off. `bool`
    :param groups: Group label per time bin, held out whole; see :func:`cross_validate`.
        `Array[int, T] | None`
    """
    x = data.design_matrix(params, normalize=normalize)

    for i in range(data.n_neurons):
        neuron = None if data.activity.ndim == 1 else i
        y = data.binned_activity(params, neuron=neuron)
        yield i, cross_validate(x, y, n_splits=n_splits, alpha=alpha,
                                shuffle=shuffle, groups=groups)
