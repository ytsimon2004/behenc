"""Plotting helpers for LNP fits.

Each function draws into a single ``Axes`` and returns it, so callers compose their own
figures. Passing ``ax=None`` creates a figure, which is convenient in a notebook but
rarely what you want inside a loop.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
from matplotlib.axes import Axes

from ._model import BinParams, LNPInput, LNPResult

__all__ = [
    'plot_tuning',
    'plot_prediction',
    'plot_score_comparison',
    'plot_score_distribution',
]

_OBSERVED = '#2b6cb0'
_FITTED = '#dd6b20'


def _axes(ax: Axes | None, **kwargs) -> Axes:
    if ax is not None:
        return ax
    import matplotlib.pyplot as plt
    return plt.subplots(**kwargs)[1]


def plot_tuning(data: LNPInput,
                result: LNPResult,
                params: BinParams = BinParams(),
                neuron: int | None = None,
                ax: Axes | None = None,
                scale: str = 'mean',
                error: bool = False) -> Axes:
    """Draw the observed tuning curve and the one the model learned.

    The two curves arrive in different units: :meth:`LNPInput.empirical_tuning` is
    activity per sample, while :meth:`LNPResult.tuning` predicts activity per design
    matrix time bin, so they differ by the number of samples a bin collapses. ``scale``
    decides what to do about that:

    - ``'mean'`` divides each curve by its own mean, comparing shape alone. The default,
      and what you want when the activity is not in countable units — a deconvolved
      calcium amplitude has no rate to report.
    - ``'rate'`` puts both on one axis in activity per second, by multiplying the
      observed curve by :attr:`LNPInput.sample_rate` and the fitted one by
      ``params.temporal_hz``. For spike counts that is a firing rate, and the gap between
      the curves becomes readable as spikes the model is missing rather than as shape.
    - ``'raw'`` leaves each in the unit it came in, which only makes sense when the two
      already share a scale.

    :param data: The input the result was fitted from. `LNPInput`
    :param result: Cross-validated fit of ``neuron``. `LNPResult`
    :param params: The binning the fit used. `BinParams`
    :param neuron: Which neuron to take from a 2D ``activity``. `int | None`
    :param ax: Axes to draw into; a new figure is made when ``None``. `Axes | None`
    :param scale: ``'mean'``, ``'rate'`` or ``'raw'``; see above. `str`
    :param error: Shade +/-1 SEM around the observed curve. Reads as how well each bin
        was sampled rather than as a testable interval; see
        :meth:`LNPInput.empirical_tuning_sem`. `bool`
    """
    if scale not in ('mean', 'rate', 'raw'):
        raise ValueError(f"scale must be 'mean', 'rate' or 'raw', got {scale!r}")

    ax = _axes(ax)

    centers = data.covariate_centers(params)
    observed = data.empirical_tuning(params, neuron=neuron)
    fitted = result.tuning()
    sem = data.empirical_tuning_sem(params, neuron=neuron) if error else None

    if scale == 'mean':
        if sem is not None:
            sem = sem / observed.mean()
        observed = observed / observed.mean()
        fitted = fitted / fitted.mean()
    elif scale == 'rate':
        observed = observed * data.sample_rate
        fitted = fitted * params.temporal_hz
        if sem is not None:
            sem = sem * data.sample_rate

    if sem is not None:
        ax.fill_between(centers, observed - sem, observed + sem,
                        color=_OBSERVED, alpha=0.25, lw=0, label='observed +/- SEM')

    ax.plot(centers, observed, color=_OBSERVED, lw=1.6, label='observed')
    ax.plot(centers, fitted, color=_FITTED, lw=2.4, label='Poisson GLM')

    ax.set_ylabel({'mean': 'activity / mean', 'rate': 'activity / s',
                   'raw': 'activity'}[scale])
    ax.legend(frameon=False, fontsize=9)
    ax.spines[['top', 'right']].set_visible(False)

    return ax


def plot_prediction(data: LNPInput,
                    result: LNPResult,
                    params: BinParams = BinParams(),
                    neuron: int | None = None,
                    ax: Axes | None = None,
                    time_range: tuple[float, float] | None = None,
                    scale: str = 'rate',
                    normalize: bool = True) -> Axes:
    """Draw measured activity and the model's prediction against time.

    The companion view to :func:`plot_tuning`: the same fit, read along the recording
    instead of along the covariate. It answers the question a tuning curve cannot — does
    this neuron go up when the model says it should, on this lap, at this moment — and it
    is where a model that fits the average but misses the dynamics shows itself.

    The prediction is the model's expectation given the covariate, ``exp(intercept +
    X w)`` from the best fold's weights. It is **not** an out-of-sample trace: most of the
    window was in that fold's training data, so read it as what the model can express,
    and take :attr:`LNPResult.d2` as the held-out number. Bins the animal supplied no
    samples for are left blank rather than predicted from an empty design matrix row.

    A whole session at 10 Hz is tens of thousands of points, which plots as a solid
    block; pass ``time_range`` to cut a window worth looking at.

    :param data: The input the result was fitted from. `LNPInput`
    :param result: Cross-validated fit of ``neuron``. `LNPResult`
    :param params: The binning the fit used. `BinParams`
    :param neuron: Which neuron to take from a 2D ``activity``. `int | None`
    :param ax: Axes to draw into; a new figure is made when ``None``. `Axes | None`
    :param time_range: ``(start, stop)`` in seconds; the whole recording when ``None``.
        `tuple[float, float] | None`
    :param scale: ``'rate'`` for activity per second, ``'raw'`` for activity per time
        bin. `str`
    :param normalize: Row-normalize the design matrix before predicting. Must match what
        the fit used, or the prediction is drawn from weights that mean something else.
        `bool`
    """
    if scale not in ('rate', 'raw'):
        raise ValueError(f"scale must be 'rate' or 'raw', got {scale!r}")

    ax = _axes(ax, figsize=(10, 3.2))

    edges = data.time_edges(params)
    centers = edges[:-1] + np.diff(edges) / 2
    design = data.design_matrix(params, normalize=normalize)

    observed = data.binned_activity(params, neuron=neuron)
    predicted = np.exp(result.best.intercept + design @ result.best.coef)
    predicted[design.sum(axis=1) <= 0] = np.nan

    if scale == 'rate':
        observed = observed * params.temporal_hz
        predicted = predicted * params.temporal_hz

    if time_range is not None:
        start, stop = time_range
        if not stop > start:
            raise ValueError(f'time_range must be increasing, got ({start}, {stop})')
        keep = (centers >= start) & (centers < stop)
        if not keep.any():
            raise ValueError(f'no time bins fall in ({start}, {stop}); the recording '
                             f'spans {centers[0]:.1f} to {centers[-1]:.1f} s')
        centers, observed, predicted = centers[keep], observed[keep], predicted[keep]

    ax.plot(centers, observed, color=_OBSERVED, lw=1.0, label='observed')
    ax.plot(centers, predicted, color=_FITTED, lw=1.8, label='Poisson GLM')

    ax.set_xlabel('time (s)')
    ax.set_ylabel('activity / s' if scale == 'rate' else 'activity / bin')
    ax.set_xlim(centers[0], centers[-1])
    ax.legend(frameon=False, fontsize=9)
    ax.spines[['top', 'right']].set_visible(False)

    return ax


def plot_score_comparison(x: np.ndarray,
                          y: np.ndarray,
                          xlabel: str,
                          ylabel: str,
                          ax: Axes | None = None,
                          lower: float | None = None) -> Axes:
    """Scatter one score against another over a unity line, on shared square limits.

    Points above the line gained from whatever ``y`` changed. Shared limits are what make
    that readable, so a few extreme points can squash the rest; ``lower`` clips them off
    and the count that fell outside is written into the axis label.

    :param x: Score per neuron on one setting. `Array[float, U]`
    :param y: The same neurons on another. `Array[float, U]`
    :param xlabel: Axis label for ``x``. `str`
    :param ylabel: Axis label for ``y``. `str`
    :param ax: Axes to draw into; a new figure is made when ``None``. `Axes | None`
    :param lower: Clip the axes at this value instead of at the data minimum. `float | None`
    """
    ax = _axes(ax, figsize=(4.6, 4.4))

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape:
        raise ValueError(f'x has {x.shape[0]} scores but y has {y.shape[0]}')

    finite = np.isfinite(x) & np.isfinite(y)
    lo = float(min(x[finite].min(), y[finite].min())) if lower is None else lower
    hi = float(max(x[finite].max(), y[finite].max()))
    pad = (hi - lo) * 0.05

    ax.scatter(x, y, s=14, alpha=.5, color=_OBSERVED)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], 'k--', lw=1, alpha=.5)
    ax.axhline(0, color='k', lw=.6)
    ax.axvline(0, color='k', lw=.6)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)

    clipped = int((finite & ((x < lo - pad) | (y < lo - pad))).sum())
    ax.set_xlabel(f'{xlabel} ({clipped} off axis)' if clipped else xlabel)
    ax.set_ylabel(ylabel)
    ax.spines[['top', 'right']].set_visible(False)

    return ax


def plot_score_distribution(scores: Mapping[str, Sequence[float]],
                            ax: Axes | None = None,
                            ylabel: str = 'd2') -> Axes:
    """Box-plot one score across several settings, one box per key.

    :param scores: Setting name to that setting's score per neuron. `Mapping[str, Array[float, U]]`
    :param ax: Axes to draw into; a new figure is made when ``None``. `Axes | None`
    :param ylabel: Label for the score axis. `str`
    """
    ax = _axes(ax, figsize=(5, 4))

    if not scores:
        raise ValueError('scores is empty')

    values = [np.asarray(v, dtype=float) for v in scores.values()]
    ax.boxplot([v[np.isfinite(v)] for v in values],
               tick_labels=list(scores), showfliers=False)
    ax.axhline(0, color='k', lw=.6)
    ax.set_ylabel(ylabel)
    ax.spines[['top', 'right']].set_visible(False)

    return ax
