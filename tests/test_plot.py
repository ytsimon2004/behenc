import matplotlib
import numpy as np
import pytest

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from behenc.lnp import (BinParams, LNPInput, cross_validate, plot_prediction,
                        plot_score_comparison, plot_score_distribution, plot_tuning)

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


def test_plot_tuning_raw_scale_keeps_each_curve_as_it_came(data, result, params):
    ax = plot_tuning(data, result, params, scale='raw')

    observed, fitted = (line.get_ydata() for line in ax.lines)
    assert observed.mean() == pytest.approx(data.empirical_tuning(params).mean())
    assert fitted.mean() == pytest.approx(result.tuning().mean())


def test_plot_tuning_rate_scale_puts_both_curves_in_activity_per_second(data, result, params):
    ax = plot_tuning(data, result, params, scale='rate')

    observed, fitted = (line.get_ydata() for line in ax.lines)
    assert observed == pytest.approx(data.empirical_tuning(params) * SAMPLING_RATE)
    assert fitted == pytest.approx(result.tuning() * params.temporal_hz)


def test_plot_tuning_rate_scale_makes_the_two_curves_comparable(data, result, params):
    """The whole point of 'rate': a fitted curve that tracks the data now overlies it."""
    ax = plot_tuning(data, result, params, scale='rate')
    observed, fitted = (line.get_ydata() for line in ax.lines)

    assert fitted.mean() == pytest.approx(observed.mean(), rel=0.1)


def test_plot_tuning_rejects_an_unknown_scale(data, result, params):
    with pytest.raises(ValueError, match='scale'):
        plot_tuning(data, result, params, scale='hz')


def test_plot_tuning_error_band_is_drawn_only_when_asked(data, result, params):
    assert len(plot_tuning(data, result, params).collections) == 0
    assert len(plot_tuning(data, result, params, error=True).collections) == 1


def test_plot_tuning_error_band_scales_with_the_curve(data, result, params):
    """A band left in per-sample units while the curve is in Hz would be invisible."""
    ax = plot_tuning(data, result, params, scale='rate', error=True)

    (band,) = ax.collections
    lower, upper = band.get_paths()[0].vertices[:, 1].min(), band.get_paths()[0].vertices[:, 1].max()
    observed = ax.lines[0].get_ydata()
    expected = data.empirical_tuning_sem(params) * SAMPLING_RATE

    assert lower == pytest.approx((observed - expected).min())
    assert upper == pytest.approx((observed + expected).max())


def test_plot_prediction_draws_both_traces_against_time(data, result, params):
    ax = plot_prediction(data, result, params)

    assert [line.get_label() for line in ax.lines] == ['observed', 'Poisson GLM']
    assert ax.get_xlabel() == 'time (s)'
    observed = ax.lines[0].get_ydata()
    assert observed == pytest.approx(data.binned_activity(params) * params.temporal_hz)


def test_plot_prediction_follows_the_fitted_weights(data, result, params):
    ax = plot_prediction(data, result, params)

    design = data.design_matrix(params, normalize=True)
    expected = np.exp(result.best.intercept + design @ result.best.coef) * params.temporal_hz

    assert ax.lines[1].get_ydata() == pytest.approx(expected)


def test_plot_prediction_restricts_to_the_time_window(data, result, params):
    ax = plot_prediction(data, result, params, time_range=(100.0, 110.0))

    t = ax.lines[0].get_xdata()
    assert t.size == pytest.approx(10 * params.temporal_hz, abs=1)
    assert 100.0 <= t.min() and t.max() < 110.0


def test_plot_prediction_window_matches_the_full_trace(data, result, params):
    """Cutting a window must not change the values inside it."""
    whole = plot_prediction(data, result, params).lines[0].get_ydata()
    window = plot_prediction(data, result, params, time_range=(100.0, 110.0)).lines[0].get_ydata()

    start = int(100.0 * params.temporal_hz)
    assert window == pytest.approx(whole[start:start + window.size])


def test_plot_prediction_raw_scale_is_activity_per_bin(data, result, params):
    ax = plot_prediction(data, result, params, scale='raw')

    assert ax.lines[0].get_ydata() == pytest.approx(data.binned_activity(params))
    assert ax.get_ylabel() == 'activity / bin'


def test_plot_prediction_leaves_unsampled_bins_blank(params):
    """A gap in the recording must break the line, not predict from an empty row."""
    times = np.arange(0, DURATION, 1 / SAMPLING_RATE)
    keep = (times < 100) | (times > 110)
    gapped = LNPInput(t=times[keep], covariate=(times[keep] * 12) % TRACK_LENGTH,
                      activity=np.ones(keep.sum()))
    result = cross_validate(*gapped.prepare_xy(params, normalize=True))

    predicted = plot_prediction(gapped, result, params).lines[1].get_ydata()
    assert np.isnan(predicted).any()
    assert not np.isnan(predicted[:int(100 * params.temporal_hz)]).any()


def test_plot_prediction_rejects_an_empty_window(data, result, params):
    with pytest.raises(ValueError, match='no time bins'):
        plot_prediction(data, result, params, time_range=(DURATION + 10, DURATION + 20))


def test_plot_prediction_rejects_a_backwards_window(data, result, params):
    with pytest.raises(ValueError, match='increasing'):
        plot_prediction(data, result, params, time_range=(110.0, 100.0))


def test_plot_tuning_peaks_agree(data, result, params):
    ax = plot_tuning(data, result, params)
    observed, fitted = (line.get_ydata() for line in ax.lines)

    assert abs(int(np.argmax(observed)) - int(np.argmax(fitted))) <= 2


def test_plot_tuning_x_is_the_covariate(data, result, params):
    ax = plot_tuning(data, result, params)

    assert np.allclose(ax.lines[0].get_xdata(), data.covariate_centers(params))


@pytest.fixture
def two_neurons() -> LNPInput:
    """Two neurons with fields at opposite ends, so a swap is unmissable."""
    times = np.arange(0, DURATION, 1 / SAMPLING_RATE)
    position = (times * 12) % TRACK_LENGTH
    rng = np.random.default_rng(1)
    rates = [0.3 + 3.0 * np.exp(-((position - c) ** 2) / (2 * 8 ** 2)) for c in (25.0, 75.0)]
    return LNPInput(t=times, covariate=position,
                    activity=np.stack([rng.poisson(r / SAMPLING_RATE * 10) for r in rates]).astype(float))


def test_plot_tuning_draws_the_requested_neuron(two_neurons, params):
    for neuron, centre in ((0, 25.0), (1, 75.0)):
        result = cross_validate(*two_neurons.prepare_xy(params, neuron=neuron))
        ax = plot_tuning(two_neurons, result, params, neuron=neuron)

        observed = ax.lines[0].get_ydata()
        expected = two_neurons.empirical_tuning(params, neuron=neuron)
        assert np.allclose(observed, expected / expected.mean())

        peak = two_neurons.covariate_centers(params)[np.argmax(observed)]
        assert abs(peak - centre) < 5.0
        plt.close('all')


def test_plot_tuning_neurons_do_not_collide(two_neurons, params):
    curves = []
    for neuron in (0, 1):
        result = cross_validate(*two_neurons.prepare_xy(params, neuron=neuron))
        curves.append(plot_tuning(two_neurons, result, params, neuron=neuron).lines[0].get_ydata())

    assert not np.allclose(curves[0], curves[1])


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
