import numpy as np
import pytest
from scipy.sparse import issparse

from behenc.timelag import TimelagDesignMatrix

SAMPLING_RATE = 30.0
DURATION = 10.0
N_FRAMES = 300


@pytest.fixture
def dm() -> TimelagDesignMatrix:
    return TimelagDesignMatrix(duration=DURATION, sampling_rate=SAMPLING_RATE)


@pytest.fixture
def event() -> np.ndarray:
    ret = np.zeros(N_FRAMES)
    ret[50] = 1
    return ret


def test_n_timepoints_from_duration(dm):
    assert dm.n_timepoints == N_FRAMES


def test_event_column_count(dm, event):
    dm.add_event('stim', event, pre=0.2, post=0.5)
    dm.compile_design_matrix()

    # (0.2 + 0.5) * 30 Hz = 21 lags
    assert dm.dm.shape == (N_FRAMES, 21)


def test_event_lags_are_shifted_copies(dm, event):
    """Column j holds the event shifted by ``j - pre_shift`` frames."""
    pre_shift = 6
    dm.add_event('stim', event, pre=0.2, post=0.5)
    dm.compile_design_matrix()

    for j in range(dm.dm.shape[1]):
        assert np.argmax(dm.dm[:, j]) == 50 - pre_shift + j
        assert dm.dm[:, j].sum() == 1


def test_continuous_passes_through_unlagged(dm):
    trace = np.random.default_rng(0).random(N_FRAMES)
    dm.add_continuous('motion', trace)
    dm.compile_design_matrix()

    assert dm.dm.shape == (N_FRAMES, 1)
    assert np.allclose(dm.dm[:, 0], trace)


def test_continuous_multichannel(dm):
    trace = np.random.default_rng(0).random((4, N_FRAMES))
    dm.add_continuous('motion', trace)
    dm.compile_design_matrix()

    assert dm.dm.shape == (N_FRAMES, 4)


def test_continuous_with_lags(dm):
    trace = np.random.default_rng(0).random((2, N_FRAMES))
    dm.add_continuous('motion', trace, pre=0.1, post=0.1)
    dm.compile_design_matrix()

    # 2 channels * (0.1 + 0.1) * 30 Hz = 12 columns
    assert dm.dm.shape == (N_FRAMES, 12)


def test_mixed_regressors_concatenate(dm, event):
    dm.add_event('stim', event, pre=0.2, post=0.5)
    dm.add_continuous('motion', np.random.default_rng(0).random(N_FRAMES))
    dm.compile_design_matrix()

    assert dm.dm.shape == (N_FRAMES, 22)
    assert dm.regressor_list == ['stim', 'motion']
    assert np.array_equal(dm.regressors['stim']['dmcol_idx'], np.arange(21))
    assert np.array_equal(dm.regressors['motion']['dmcol_idx'], np.array([21]))


def test_add_regressor_dispatches(dm, event):
    dm.add_regressor('stim', event, regressor_type='event', pre=0.2, post=0.5)
    assert dm.regressors['stim']['regressor_type'] == 'event'

    dm.add_regressor('motion', np.zeros(N_FRAMES), regressor_type='continuous')
    assert dm.regressors['motion']['regressor_type'] == 'continuous'


def test_add_regressor_rejects_unknown_type(dm, event):
    with pytest.raises(ValueError, match='must be'):
        dm.add_regressor('stim', event, regressor_type='bogus')


@pytest.mark.parametrize('n', [N_FRAMES - 40, N_FRAMES + 40])
def test_vector_length_is_matched_to_frame_count(dm, n):
    dm.add_continuous('motion', np.ones(n))
    dm.compile_design_matrix()

    assert dm.dm.shape == (N_FRAMES, 1)


def test_short_vector_is_zero_padded(dm):
    dm.add_continuous('motion', np.ones(N_FRAMES - 40))
    dm.compile_design_matrix()

    assert dm.dm[:N_FRAMES - 40, 0].all()
    assert not dm.dm[N_FRAMES - 40:, 0].any()


def test_interpolation_to_target_times(event):
    target = np.linspace(0, DURATION, 77)
    dm = TimelagDesignMatrix(DURATION, SAMPLING_RATE, target_times=target)
    dm.add_continuous('motion', np.ones(N_FRAMES))
    dm.compile_design_matrix()

    assert dm.dm.shape == (77, 1)


def test_sparse_output(dm, event):
    dm.add_event('stim', event, pre=0.2, post=0.5)
    dm.compile_design_matrix(dense=False)

    assert issparse(dm.dm)


def test_getitem_before_compile_raises(dm, event):
    dm.add_event('stim', event, pre=0.2, post=0.5)
    with pytest.raises(AttributeError, match='not been compiled'):
        _ = dm[0]


def test_getitem_after_compile(dm, event):
    dm.add_event('stim', event, pre=0.2, post=0.5)
    dm.compile_design_matrix()

    assert dm[:, 0].shape == (N_FRAMES,)


def test_duplicate_regressor_name_raises(dm, event):
    dm.add_event('stim', event)
    with pytest.raises(AttributeError, match='already exists'):
        dm.add_event('stim', event)


def test_add_after_compile_raises(dm, event):
    dm.add_event('stim', event, pre=0.2, post=0.5)
    dm.compile_design_matrix()

    with pytest.raises(RuntimeError, match='already been compiled'):
        dm.add_event('other', event)


def test_non_array_regressor_raises(dm):
    with pytest.raises(TypeError, match='numpy array'):
        dm.add_event('stim', [0, 1, 0])


def test_two_dimensional_event_raises(dm):
    with pytest.raises(ValueError, match='must be 1D'):
        dm.add_event('stim', np.zeros((2, N_FRAMES)))


def test_compile_without_regressors_raises(dm):
    with pytest.raises(RuntimeError, match='No regressors'):
        dm.compile_design_matrix()
