import numpy as np
import pytest

from behenc.lnp import BinParams, LNPInput, cross_validate, foreach_evaluate

SAMPLING_RATE = 30.0
DURATION = 600.0
FIELD_CENTRE = 50.0
TRACK_LENGTH = 100.0


@pytest.fixture
def times() -> np.ndarray:
    return np.arange(0, DURATION, 1 / SAMPLING_RATE)


@pytest.fixture
def position(times) -> np.ndarray:
    """Repeated linear-track traversals, 0 to 100 cm."""
    return (times * 12) % TRACK_LENGTH


@pytest.fixture
def activity(times, position) -> np.ndarray:
    """One place-tuned neuron and one untuned neuron."""
    rng = np.random.default_rng(0)
    tuned = 0.3 + 3.0 * np.exp(-((position - FIELD_CENTRE) ** 2) / (2 * 8 ** 2))
    untuned = np.full_like(times, 1.0)
    return np.stack([
        rng.poisson(tuned / SAMPLING_RATE * 10),
        rng.poisson(untuned / SAMPLING_RATE * 10),
    ]).astype(float)


@pytest.fixture
def data(times, position, activity) -> LNPInput:
    return LNPInput(t=times, covariate=position, activity=activity)


@pytest.fixture
def params() -> BinParams:
    return BinParams(temporal_hz=10.0, n_bins=50)


def test_n_neurons(data):
    assert data.n_neurons == 2


def test_n_neurons_for_single_neuron(times, position):
    assert LNPInput(t=times, covariate=position, activity=np.zeros_like(times)).n_neurons == 1


def test_prepare_xy_shapes(data, params):
    x, y = data.prepare_xy(params, neuron=0)

    assert x.shape == (int(DURATION * params.temporal_hz), params.n_bins)
    assert y.shape == (x.shape[0],)


def test_prepare_xy_rows_count_samples(data, params):
    x, _ = data.prepare_xy(params, neuron=0)
    per_row = SAMPLING_RATE / params.temporal_hz

    # float bin edges put the occasional sample in a neighbouring row
    assert x.sum(axis=1).mean() == pytest.approx(per_row, rel=0.01)
    assert np.all(np.abs(x.sum(axis=1) - per_row) <= 1)
    assert x.sum() == pytest.approx(data.t.shape[0], rel=1e-6)


def test_prepare_xy_normalize_makes_rows_sum_to_one(data, params):
    x, _ = data.prepare_xy(params, neuron=0, normalize=True)

    assert np.allclose(x.sum(axis=1), 1.0)


def test_prepare_xy_y_is_binned_activity(data, params):
    _, y = data.prepare_xy(params, neuron=0)

    assert y.sum() == pytest.approx(data.activity[0].sum(), rel=1e-6)
    assert np.all(y >= 0)


def test_prepare_xy_respects_covariate_range(data):
    params = BinParams(temporal_hz=10.0, n_bins=10, covariate_range=(0.0, TRACK_LENGTH))
    x, _ = data.prepare_xy(params, neuron=0)

    assert x.shape[1] == 10


def test_prepare_xy_requires_neuron_when_ambiguous(data, params):
    with pytest.raises(ValueError, match='specify which one'):
        data.prepare_xy(params)


def test_prepare_xy_rejects_flat_covariate(times, params):
    flat = LNPInput(t=times, covariate=np.ones_like(times), activity=np.zeros_like(times))
    with pytest.raises(ValueError, match='must be increasing'):
        flat.prepare_xy(params)


def test_tuned_neuron_is_predictable(data, params):
    x, y = data.prepare_xy(params, neuron=0)
    res = cross_validate(x, y)

    assert res.d2 > 0.05
    assert res.cc > 0.5


def test_tuned_neuron_recovers_field_location(data, params):
    x, y = data.prepare_xy(params, neuron=0)
    res = cross_validate(x, y)

    expected = FIELD_CENTRE / TRACK_LENGTH * params.n_bins
    assert abs(int(np.argmax(res.coef)) - expected) <= 2


def test_untuned_neuron_is_not_predictable(data, params):
    x, y = data.prepare_xy(params, neuron=1)
    res = cross_validate(x, y)

    assert res.d2 < 0.01
    assert abs(res.cc) < 0.2


def test_cross_validate_fold_count(data, params):
    x, y = data.prepare_xy(params, neuron=0)
    res = cross_validate(x, y, n_splits=4)

    assert len(res.folds) == 4
    assert [f.index for f in res.folds] == [0, 1, 2, 3]


def test_folds_partition_the_data(data, params):
    x, y = data.prepare_xy(params, neuron=0)
    res = cross_validate(x, y, n_splits=5)

    covered = np.concatenate([f.test_index for f in res.folds])
    assert np.array_equal(np.sort(covered), np.arange(x.shape[0]))


def test_best_fold_has_highest_d2(data, params):
    x, y = data.prepare_xy(params, neuron=0)
    res = cross_validate(x, y)

    assert res.best.d2 == max(f.d2 for f in res.folds)
    assert np.array_equal(res.coef, res.best.coef)


def test_fold_shapes(data, params):
    x, y = data.prepare_xy(params, neuron=0)
    fold = cross_validate(x, y).folds[0]

    assert fold.y_true.shape == fold.y_pred.shape == fold.test_index.shape
    assert fold.coef.shape == (params.n_bins,)
    assert fold.mse >= 0


def test_cross_validate_rejects_negative_y(data, params):
    x, y = data.prepare_xy(params, neuron=0)
    with pytest.raises(ValueError, match='non-negative'):
        cross_validate(x, -y - 1)


def test_cross_validate_rejects_shape_mismatch(data, params):
    x, y = data.prepare_xy(params, neuron=0)
    with pytest.raises(ValueError, match='rows'):
        cross_validate(x, y[:-5])


def test_foreach_evaluate_yields_every_neuron(data, params):
    results = dict(foreach_evaluate(data, params))

    assert list(results) == [0, 1]
    assert results[0].d2 > results[1].d2


def test_input_rejects_mismatched_covariate(times):
    with pytest.raises(ValueError, match='covariate'):
        LNPInput(t=times, covariate=times[:-1], activity=times)


def test_input_rejects_mismatched_activity(times):
    with pytest.raises(ValueError, match='activity'):
        LNPInput(t=times, covariate=times, activity=times[:-1])


def test_input_rejects_2d_time(times):
    with pytest.raises(ValueError, match='t must be 1D'):
        LNPInput(t=np.stack([times, times]), covariate=times, activity=times)


def test_of_aligns_onto_activity_clock(times, activity):
    behaviour_t = np.arange(0, DURATION, 1 / 50.0)
    aligned = LNPInput.of(behaviour_t, (behaviour_t * 12) % TRACK_LENGTH, times, activity)

    assert aligned.t.shape == aligned.covariate.shape
    assert aligned.activity.shape[-1] == aligned.t.shape[0]
    assert aligned.n_neurons == 2


def test_of_drops_samples_outside_covariate_window(times, activity):
    behaviour_t = np.arange(10.0, DURATION - 10.0, 1 / 50.0)
    aligned = LNPInput.of(behaviour_t, behaviour_t % TRACK_LENGTH, times, activity)

    assert aligned.t[0] >= behaviour_t[0]
    assert aligned.t[-1] <= behaviour_t[-1]
    assert aligned.t.shape[0] < times.shape[0]
