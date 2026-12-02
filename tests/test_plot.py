import matplotlib
import numpy as np
import pytest

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from behenc.lnp import (BinParams, LNPInput, cross_validate, plot_score_comparison,
                        plot_score_distribution, plot_tuning)

SAMPLING_RATE = 30.0
DURATION = 300.0
FIELD_CENTRE = 50.0
TRACK_LENGTH = 100.0


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close('all')


@pytest.fixture
def params() -> BinParams:
    return BinParams(temporal_hz=10.0, n_bins=50)


@pytest.fixture
def data() -> LNPInput:
    times = np.arange(0, DURATION, 1 / SAMPLING_RATE)
    position = (times * 12) % TRACK_LENGTH
    rng = np.random.default_rng(0)
    tuned = 0.3 + 3.0 * np.exp(-((position - FIELD_CENTRE) ** 2) / (2 * 8 ** 2))
    return LNPInput(t=times, covariate=position,
                    activity=rng.poisson(tuned / SAMPLING_RATE * 10).astype(float))


@pytest.fixture
def result(data, params):
    return cross_validate(*data.prepare_xy(params))


def test_plot_tuning_draws_both_curves(data, result, params):
    ax = plot_tuning(data, result, params)

    assert len(ax.lines) == 2
    assert [line.get_label() for line in ax.lines] == ['observed', 'Poisson GLM']


def test_plot_tuning_uses_the_given_axes(data, result, params):
    _, ax = plt.subplots()

    assert plot_tuning(data, result, params, ax=ax) is ax


def test_plot_tuning_normalizes_both_curves(data, result, params):
    ax = plot_tuning(data, result, params)

    for line in ax.lines:
        assert line.get_ydata().mean() == pytest.approx(1.0)


def test_plot_tuning_without_normalize_keeps_raw_scale(data, result, params):
    ax = plot_tuning(data, result, params, normalize=False)

    observed, fitted = (line.get_ydata() for line in ax.lines)
    assert observed.mean() == pytest.approx(data.empirical_tuning(params).mean())
    assert fitted.mean() == pytest.approx(result.tuning().mean())


def test_plot_tuning_peaks_agree(data, result, params):
    ax = plot_tuning(data, result, params)
    observed, fitted = (line.get_ydata() for line in ax.lines)

    assert abs(int(np.argmax(observed)) - int(np.argmax(fitted))) <= 2


def test_plot_tuning_x_is_the_covariate(data, result, params):
    ax = plot_tuning(data, result, params)

    assert np.allclose(ax.lines[0].get_xdata(), data.covariate_centers(params))


def test_plot_score_comparison_is_square_around_unity():
    x = np.array([0.0, 0.1, 0.2])
    y = np.array([0.05, 0.15, 0.3])
    ax = plot_score_comparison(x, y, 'a', 'b')

    assert ax.get_xlim() == ax.get_ylim()
    assert ax.get_xlabel() == 'a'
    assert ax.get_ylabel() == 'b'


def test_plot_score_comparison_counts_clipped_points():
    x = np.array([-5.0, 0.1, 0.2])
    y = np.array([0.05, 0.15, 0.3])
    ax = plot_score_comparison(x, y, 'a', 'b', lower=0.0)

    assert '1 off axis' in ax.get_xlabel()
    assert ax.get_xlim()[0] >= -0.1


def test_plot_score_comparison_ignores_nan_for_limits():
    x = np.array([np.nan, 0.1, 0.2])
    y = np.array([0.05, 0.15, 0.3])
    ax = plot_score_comparison(x, y, 'a', 'b')

    assert np.isfinite(ax.get_xlim()).all()


def test_plot_score_comparison_rejects_shape_mismatch():
    with pytest.raises(ValueError, match='scores'):
        plot_score_comparison(np.zeros(3), np.zeros(4), 'a', 'b')


def test_plot_score_distribution_one_box_per_key():
    ax = plot_score_distribution({'contiguous': np.zeros(10),
                                  'shuffled': np.ones(10),
                                  'lap': np.full(10, 2.0)})

    assert [t.get_text() for t in ax.get_xticklabels()] == ['contiguous', 'shuffled', 'lap']


def test_plot_score_distribution_rejects_empty():
    with pytest.raises(ValueError, match='empty'):
        plot_score_distribution({})
