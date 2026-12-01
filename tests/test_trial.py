import numpy as np
import polars as pl
import pytest

from behenc.trial import TrialDesignMatrix, conv_basis, dense_conv


def test_dense_conv_matches_numpy_convolve():
    rng = np.random.default_rng(0)
    x = rng.random((40, 1))
    bases = rng.random((5, 3))

    out = dense_conv(x, bases)

    assert out.shape == (40, 3)
    for j in range(3):
        assert np.allclose(out[:, j], np.convolve(x[:, 0], bases[:, j])[:40])


def test_conv_basis_copies_bases_onto_the_event():
    stim = np.zeros((50, 1))
    stim[10] = 1

    out = conv_basis(stim, np.eye(5))

    assert out.shape == (50, 5)
    for j in range(5):
        assert np.argmax(out[:, j]) == 10 + j


def test_conv_basis_positive_offset_delays():
    stim = np.zeros((50, 1))
    stim[10] = 1

    out = conv_basis(stim, np.eye(1), offset=3)

    assert out.shape == (50, 1)
    assert np.argmax(out[:, 0]) == 13


def test_conv_basis_negative_offset_advances():
    stim = np.zeros((50, 1))
    stim[10] = 1

    out = conv_basis(stim, np.eye(1), offset=-3)

    assert out.shape == (50, 1)
    assert np.argmax(out[:, 0]) == 7


@pytest.mark.xfail(strict=True, reason='TrialDesignMatrix is an unfinished polars port; see README')
def test_trial_design_matrix_can_be_constructed():
    df = pl.DataFrame({
        'trial_start': [0.0, 10.0, 20.0],
        'trial_end': [9.0, 19.0, 29.0],
        'stim_time': [1.0, 11.0, 21.0],
    })
    schema = {'trial_start': 'timing', 'trial_end': 'timing', 'stim_time': 'timing'}

    TrialDesignMatrix(df, schema, binwidth=0.02)
