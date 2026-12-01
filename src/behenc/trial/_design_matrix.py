import logging
from typing import Literal, Callable, get_args, TypedDict

import numpy as np
import polars as pl
from numba import njit
from scipy.sparse import lil_matrix, vstack

__all__ = ['TrialDesignMatrix', 'CovariateDict']

_logger = logging.getLogger(__name__)

VT = Literal['timing', 'continuous', 'value']


class CovariateDict(TypedDict):
    description: str
    bases: np.ndarray | None
    valid_trials: np.ndarray
    offset: float
    regressor: pl.Series
    dmcol_idx: np.ndarray


class TrialDesignMatrix[C: str, T: str]:

    def __init__(self, df: pl.DataFrame,
                 schema_vartypes: dict[T, VT],
                 binwidth: float = 0.02):

        self._check_valid_dataframe(df, schema_vartypes)
        df, schema_vartypes = self._with_duration(df, schema_vartypes)

        self.bin_width = binwidth
        self.df = df
        self.schema_vartypes = schema_vartypes

        # add
        self.covars: dict[C, CovariateDict] = {}
        self._cur_col = 0

        # compile mtx
        self.compiled = False
        self.dm: np.ndarray | None = None
        self.tr_labels: np.ndarray | None = None

    def __getitem__(self, item):
        if not self.compiled:
            raise AttributeError('DesignMatrix has not been compiled yet')
        return self.dm[item]

    @staticmethod
    def _check_valid_dataframe(df, schema_vartypes):
        if not all([col in schema_vartypes for col in df.columns]):
            raise KeyError('Some columns were not described in schema_vartypes')

        if not all([v in get_args(VT) for v in schema_vartypes.values()]):
            raise ValueError('Invalid values in schema_vartypes')

        required_cols = ('trial_start', 'trial_end')
        for col in required_cols:
            if col not in df.columns:
                raise ValueError(f'{col} is missing in df')

    @staticmethod
    def _with_duration(df, schema_vartypes) -> tuple[pl.DataFrame, dict[T, VT]]:
        schema_vartypes['duration'] = 'value'
        df['duration'] = np.nan
        df['trial_index'] = np.arange(len(df))  # add index for record

        nan_mask = pl.col('trial_start').is_nan() | pl.col('trial_end').is_nan()
        df = df.filter(~nan_mask)

        timing_vars = [col for col in df.columns if schema_vartypes[col] == 'timing']
        tr_bounds = df[['trial_start', 'trial_end']]  # type: pl.DataFrame

        for i, row in enumerate(tr_bounds.filter(nan_mask).iter_rows(named=True)):
            _logger.warning('nan found in trial %d, discard the trial.', i)

            for col in timing_vars:
                # Round values for the timing variables to the 5th decimal place and subtract
                df[col][i] = np.round(df[col][i] - row['trial_start'], decimals=5)

            df['duration'][i] = row['trial_end'] - row['trial_start']

        return df, schema_vartypes

    def binf(self, t: float) -> int:
        """bin time t into binwidth of DM"""
        return np.ceil(t / self.bin_width).astype(int)

    def add_covar(self, cov: C,
                  regressor: pl.Series,
                  bases: np.ndarray | None = None,
                  offset: float = 0.0,
                  cond: np.ndarray | Callable[[T], bool] | None = None,
                  desc: str = ''):
        """

        :param cov: Label for the covariate being added
        :param regressor:
        :param bases: T x M array of M basis functions over T timesteps. Columns will be convolved with the
            elements of `regressor` to produce elements of the design matrix
        :param offset:
        :param cond:
        :param desc:
        :return:
        """
        self._check_covar(cov, regressor)
        self._add_cover_dict(cov, regressor, bases, offset, cond, desc)

    def _check_covar(self, cov, regressor):
        if cov in self.covars:
            raise AttributeError(f'{cov} is already exists')

        if self.compiled:
            raise RuntimeError('DesignMatrix has already been compiled')

        if len(regressor) != self.df.shape[0]:
            raise RuntimeError('Different shape')

        # check df
        mismatch = np.zeros(self.df.shape[0], dtype=bool)
        nans = np.zeros(self.df['trial_index'].max(), dtype=bool)
        for i, row in enumerate(self.df.iter_rows(named=True)):
            cur_tr = row
            nt = self.binf(cur_tr['duration'])

            if regressor[i].shape[0] != nt:
                mismatch[i] = True
            if np.any(np.isnan(regressor[i])):
                nans[i - 1] = True  # TODO might not use?

        if np.any(mismatch):
            raise ValueError(f'Length mismatch between regressor and trial on trials: {np.argwhere(mismatch)}.')

    def _add_cover_dict(self, cov, regressor, bases, offset, cond, desc):
        if callable(cond):
            mask = [cond(row) for row in self.df.iter_rows(named=True)]
            cond = [i for i, keep in enumerate(mask) if keep]

        nan_trials = regressor.select(
            pl.any_horizontal(pl.col("*").is_nan()).alias("has_nan")
        )["has_nan"]

        if cond is not None:
            if nan_trials.take(cond).any():
                raise ValueError("NaNs in regressor on trials")
        else:
            if nan_trials.any():
                raise ValueError("NaNs in regressor on trials")

        covar_dict = CovariateDict(
            description=desc,
            bases=bases,
            valid_trials=cond if cond is not None else self.df['trial_index'],
            offset=offset,
            regressor=regressor,
            dmcol_idx=np.arange(self._cur_col, self._cur_col + bases.shape[1]) if bases is not None else self._cur_col
        )

        if bases is None:
            self._cur_col += 1
        else:
            self._cur_col += bases.shape[1]

        self.covars[cov] = covar_dict

    def compile_design_matrix(self, dense: bool = True):
        covars = self.covars

        mini_dm = []
        row_trials = []

        for i, row in enumerate(self.df.iter_rows(named=True)):
            nt = self.binf(row['duration'])
            mini_x = np.zeros((nt, self._cur_col))
            row_labs = np.ones((nt, 1), dtype=int) * i

            for cov in covars.values():
                sidx = cov['dmcol_idx']

                if i not in cov['valid_trials']:
                    continue

                # Convolve Kernel or basis function with stimulus or regressor
                stim = cov['regressor'][i]
                if cov['bases'] is None:
                    mini_x[:, sidx] = stim
                else:
                    if len(stim.shape) == 1:
                        stim = stim.reshape(-1, 1)
                    mini_x[:, sidx] = conv_basis(stim, cov['bases'], self.binf(cov['offset']))

            if dense:
                mini_dm.append(mini_x)
            else:
                mini_dm.append(lil_matrix(mini_x))

            row_trials.append(row_labs)

        if dense:
            dm = np.vstack(mini_dm)
        else:
            dm = vstack(mini_dm).tocsc()

        self.dm = dm
        self.tr_labels = np.vstack(row_trials)
        self.compiled = True


@njit
def dense_conv(X, bases):
    T, dx = X.shape
    TB, M = bases.shape
    indices = np.ones((dx, M))
    sI = np.sum(indices, axis=1)
    BX = np.zeros((T, int(np.sum(sI))))
    sI = np.cumsum(sI)
    k = 0
    for kCov in range(dx):
        A = np.zeros((T + TB - 1, int(np.sum(indices[kCov, :]))))
        for i, j in enumerate(np.argwhere(indices[kCov, :]).flat):
            A[:, i] = np.convolve(X[:, kCov], bases[:, j])
        BX[:, k:sI[kCov]] = A[:T, :]
        k = sI[kCov]
    return BX


def conv_basis(stim, bases, offset=0):
    if offset < 0:
        stim = np.pad(stim, ((0, -offset), (0, 0)), 'constant')
    elif offset > 0:
        stim = np.pad(stim, ((offset, 0), (0, 0)), 'constant')

    X = dense_conv(stim, bases)

    if offset < 0:
        X = X[-offset:, :]
    elif offset > 0:
        X = X[:-offset, :]
    return X
