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


def test_design_matrix_does_not_depend_on_neuron(data, params):
    x = data.design_matrix(params)

    assert np.array_equal(x, data.prepare_xy(params, neuron=0)[0])
    assert np.array_equal(x, data.prepare_xy(params, neuron=1)[0])


def test_binned_activity_differs_per_neuron(data, params):
    a = data.binned_activity(params, neuron=0)
    b = data.binned_activity(params, neuron=1)

    assert a.shape == b.shape
    assert not np.array_equal(a, b)
    assert a.sum() == pytest.approx(data.activity[0].sum(), rel=1e-6)


def test_bin_labels_one_label_per_time_bin(data, params, times):
    lap = ((times * 12) // TRACK_LENGTH).astype(int)
    labels = data.bin_labels(times, lap, params)

    assert labels.shape == (data.design_matrix(params).shape[0],)
    assert labels.dtype == lap.dtype


def test_bin_labels_are_monotonic_for_a_lap_counter(data, params, times):
    lap = ((times * 12) // TRACK_LENGTH).astype(int)
    labels = data.bin_labels(times, lap, params)

    assert np.all(np.diff(labels) >= 0)
    assert labels[0] == 0
    assert labels[-1] == lap[-1]


def test_bin_labels_resamples_a_coarser_clock(data, params):
    """The label may be sampled far more slowly than the design matrix."""
    coarse_t = np.arange(0, DURATION, 1.0)
    coarse = np.arange(coarse_t.size)
    labels = data.bin_labels(coarse_t, coarse, params)

    assert labels.shape[0] == data.design_matrix(params).shape[0]
    assert set(np.unique(labels)) <= set(coarse)


def test_bin_labels_takes_the_nearest_sample(data, params):
    """Each bin takes the closer of the two labels straddling it, not the later one."""
    edges = data.time_edges(params)
    label_t = np.array([edges[0] - 0.01, edges[5], DURATION])
    labels = data.bin_labels(label_t, np.array([10, 20, 30]), params)

    assert labels[0] == 10   # 0.01 before the first label, 0.5 after
    assert labels[1] == 10   # still nearer the first label than the second
    assert labels[5] == 20   # lands exactly on the second


def test_bin_labels_rejects_length_mismatch(data, params, times):
    with pytest.raises(ValueError, match='same clock'):
        data.bin_labels(times, times[:-1], params)


def test_bin_labels_rejects_unsorted_times(data, params, times):
    with pytest.raises(ValueError, match='must be increasing'):
        data.bin_labels(times[::-1], times, params)


def test_bin_labels_feed_cross_validate(data, params, times):
    lap = ((times * 12) // TRACK_LENGTH).astype(int)
    x, y = data.prepare_xy(params, neuron=0)
    res = cross_validate(x, y, groups=data.bin_labels(times, lap, params))

    assert len(res.folds) == 5


def test_covariate_edges_span_the_range(data, params):
    edges = data.covariate_edges(params)

    assert edges.size == params.n_bins + 1
    assert edges[0] == pytest.approx(data.covariate.min())
    assert edges[-1] == pytest.approx(data.covariate.max())


def test_covariate_edges_honour_an_explicit_range(data):
    params = BinParams(temporal_hz=10.0, n_bins=10, covariate_range=(0.0, TRACK_LENGTH))

    assert data.covariate_edges(params)[[0, -1]] == pytest.approx([0.0, TRACK_LENGTH])


def test_covariate_centers_sit_between_edges(data, params):
    edges = data.covariate_edges(params)
    centers = data.covariate_centers(params)

    assert centers.size == params.n_bins
    assert np.all(centers > edges[:-1])
    assert np.all(centers < edges[1:])


def test_empirical_tuning_recovers_the_field(data, params):
    tuning = data.empirical_tuning(params, neuron=0)

    expected = FIELD_CENTRE / TRACK_LENGTH * params.n_bins
    assert tuning.shape == (params.n_bins,)
    assert abs(int(np.argmax(tuning)) - expected) <= 2


def test_empirical_tuning_is_flat_for_an_untuned_neuron(data, params):
    tuning = data.empirical_tuning(params, neuron=1)

    assert tuning.std() / tuning.mean() < 0.2


def test_empirical_tuning_is_zero_where_unvisited(times, params):
    """A covariate range wider than the data leaves the outer bins empty."""
    half = LNPInput(t=times, covariate=(times * 12) % TRACK_LENGTH,
                    activity=np.ones_like(times))
    wide = BinParams(temporal_hz=params.temporal_hz, n_bins=10,
                     covariate_range=(0.0, TRACK_LENGTH * 2))

    tuning = half.empirical_tuning(wide)
    assert np.all(tuning[5:] == 0)
    assert np.all(tuning[:5] > 0)


def test_empirical_tuning_divides_by_occupancy(data, params):
    """Uniform activity gives a flat curve even where occupancy is not uniform."""
    uniform = LNPInput(t=data.t, covariate=data.covariate,
                       activity=np.full_like(data.t, 3.0))

    assert np.allclose(uniform.empirical_tuning(params), 3.0)


def test_empirical_tuning_sem_is_zero_for_constant_activity(data, params):
    flat = LNPInput(t=data.t, covariate=data.covariate,
                    activity=np.full_like(data.t, 3.0))

    assert np.allclose(flat.empirical_tuning_sem(params), 0.0)


def test_empirical_tuning_sem_matches_the_per_bin_standard_error(data, params):
    sem = data.empirical_tuning_sem(params, neuron=0)
    edges = data.covariate_edges(params)
    activity = data.activity[0]

    for i in (10, 25, 40):
        inside = activity[(data.covariate >= edges[i]) & (data.covariate < edges[i + 1])]
        assert sem[i] == pytest.approx(inside.std() / np.sqrt(inside.size), rel=1e-6)


def test_empirical_tuning_sem_is_zero_where_a_bin_holds_too_few_samples(times, params):
    sparse = LNPInput(t=times[:2], covariate=np.array([0.0, TRACK_LENGTH]),
                      activity=np.array([1.0, 5.0]))
    wide = BinParams(temporal_hz=params.temporal_hz, n_bins=2,
                     covariate_range=(0.0, TRACK_LENGTH))

    assert np.allclose(sparse.empirical_tuning_sem(wide), 0.0)


def test_sample_rate_reads_the_sampling_interval(data):
    assert data.sample_rate == pytest.approx(SAMPLING_RATE)


def test_sample_rate_survives_a_masked_recording(data):
    """Dropping the samples between laps must not flatten the rate into the gaps."""
    keep = data.covariate < TRACK_LENGTH / 2
    masked = LNPInput(t=data.t[keep], covariate=data.covariate[keep],
                      activity=data.activity[:, keep])

    assert masked.sample_rate == pytest.approx(SAMPLING_RATE)


def test_sample_rate_rejects_a_recording_it_cannot_measure(times):
    one = LNPInput(t=times[:1], covariate=times[:1], activity=times[:1])

    with pytest.raises(ValueError, match='two samples'):
        _ = one.sample_rate


def test_time_edges_span_the_recording(data, params):
    edges = data.time_edges(params)

    assert edges[0] == data.t[0]
    assert np.allclose(np.diff(edges), 1 / params.temporal_hz)
    assert edges.size - 1 == data.design_matrix(params).shape[0]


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


def test_shuffled_folds_still_partition_the_data(data, params):
    x, y = data.prepare_xy(params, neuron=0)
    res = cross_validate(x, y, shuffle=True)

    covered = np.concatenate([f.test_index for f in res.folds])
    assert np.array_equal(np.sort(covered), np.arange(x.shape[0]))


def test_shuffled_folds_are_not_contiguous(data, params):
    x, y = data.prepare_xy(params, neuron=0)
    contiguous = cross_validate(x, y, shuffle=False).folds[0].test_index
    shuffled = cross_validate(x, y, shuffle=True).folds[0].test_index

    assert np.array_equal(contiguous, np.arange(contiguous.size))
    assert not np.array_equal(shuffled, np.sort(shuffled)[:shuffled.size]) or shuffled.max() > contiguous.max()


def test_shuffle_is_reproducible(data, params):
    x, y = data.prepare_xy(params, neuron=0)
    a = cross_validate(x, y, shuffle=True, random_state=7)
    b = cross_validate(x, y, shuffle=True, random_state=7)

    assert np.array_equal(a.folds[0].test_index, b.folds[0].test_index)
    assert a.d2 == b.d2


def test_contiguous_folds_penalise_drift(times, position, params):
    """A drifting baseline tanks contiguous d2 but not shuffled d2."""
    rng = np.random.default_rng(1)
    tuned = 0.3 + 3.0 * np.exp(-((position - FIELD_CENTRE) ** 2) / (2 * 8 ** 2))
    drift = np.linspace(1.6, 0.4, times.size)
    counts = rng.poisson(tuned * drift / SAMPLING_RATE * 10).astype(float)

    drifting = LNPInput(t=times, covariate=position, activity=counts)
    x, y = drifting.prepare_xy(params)

    assert cross_validate(x, y, shuffle=False).d2 < cross_validate(x, y, shuffle=True).d2


@pytest.fixture
def laps(times, params) -> np.ndarray:
    """Lap index per design-matrix row, for the 0-100 cm sawtooth in ``position``."""
    edges = np.arange(times[0], times[-1] + 1 / params.temporal_hz, 1 / params.temporal_hz)
    return ((edges[:-1] * 12) // TRACK_LENGTH).astype(int)


def test_group_folds_hold_out_whole_laps(data, params, laps):
    x, y = data.prepare_xy(params, neuron=0)
    res = cross_validate(x, y, groups=laps)

    for fold in res.folds:
        held_out = set(laps[fold.test_index])
        trained_on = set(np.delete(laps, fold.test_index))
        assert not (held_out & trained_on)


def test_group_folds_partition_the_data(data, params, laps):
    x, y = data.prepare_xy(params, neuron=0)
    res = cross_validate(x, y, groups=laps)

    covered = np.concatenate([f.test_index for f in res.folds])
    assert np.array_equal(np.sort(covered), np.arange(x.shape[0]))


def test_group_folds_still_recover_the_field(data, params, laps):
    x, y = data.prepare_xy(params, neuron=0)
    res = cross_validate(x, y, groups=laps)

    expected = FIELD_CENTRE / TRACK_LENGTH * params.n_bins
    assert res.d2 > 0.05
    assert abs(int(np.argmax(res.coef)) - expected) <= 2


def test_shuffled_folds_inflate_an_autocorrelated_signal(times, position, params, laps):
    """A slow untuned signal scores above zero on shuffled folds but not on lap folds."""
    rng = np.random.default_rng(3)
    slow = np.convolve(rng.poisson(1.0, times.size).astype(float),
                       np.ones(int(SAMPLING_RATE)) / SAMPLING_RATE, mode='same')

    smeared = LNPInput(t=times, covariate=position, activity=slow)
    x, y = smeared.prepare_xy(params)

    assert cross_validate(x, y, shuffle=True).d2 > cross_validate(x, y, groups=laps).d2


def test_groups_rejects_wrong_length(data, params, laps):
    x, y = data.prepare_xy(params, neuron=0)
    with pytest.raises(ValueError, match='groups has'):
        cross_validate(x, y, groups=laps[:-1])


def test_groups_rejects_too_few_groups(data, params):
    x, y = data.prepare_xy(params, neuron=0)
    with pytest.raises(ValueError, match='fewer than n_splits'):
        cross_validate(x, y, n_splits=5, groups=np.zeros(x.shape[0], dtype=int))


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


def test_tuning_recovers_the_place_field(data, params):
    x, y = data.prepare_xy(params, neuron=0)
    tuning = cross_validate(x, y).tuning()

    expected = FIELD_CENTRE / TRACK_LENGTH * params.n_bins
    assert tuning.shape == (params.n_bins,)
    assert np.all(tuning > 0)
    assert abs(int(np.argmax(tuning)) - expected) <= 2


def test_tuning_predicts_observed_rate_scale(data, params):
    x, y = data.prepare_xy(params, neuron=0)
    res = cross_validate(x, y)

    # a one-hot row predicts per-bin counts, so the mean tuning tracks mean activity
    assert res.tuning().mean() == pytest.approx(y.mean(), rel=0.5)


def test_intercept_is_recorded(data, params):
    x, y = data.prepare_xy(params, neuron=0)
    fold = cross_validate(x, y).folds[0]

    assert isinstance(fold.intercept, float)
    assert np.isfinite(fold.intercept)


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


def test_of_rejects_activity_length_mismatch(times, activity):
    """Rigs log a few more frame triggers than the imaging pipeline returns."""
    with pytest.raises(ValueError, match='activity_t has'):
        LNPInput.of(times, times % TRACK_LENGTH, times, activity[:, :-2])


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
