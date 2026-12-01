from typing import Literal, TypedDict

import numpy as np
from scipy.interpolate import interp1d
from scipy.sparse import lil_matrix

from behenc import persistence

__all__ = ['TimelagDesignMatrix',
           'RegressorDict',
           'TimelagDesignMatrixCache']


class RegressorDict(TypedDict):
    """
    Dictionary containing regressor information.

    Attributes
    ------
    description : str
        Text description of the regressor.
    vector : np.ndarray
        The underlying data vector (event train or continuous signal).
        Shape is typically ``(N,)``.
    pre : float
        Time (in seconds) before each event to include for event-type regressors.
        Set to ``0.0`` for continuous regressors.
    post : float
        Time (in seconds) after each event to include for event-type regressors.
        Set to ``0.0`` for continuous regressors.
    regressor_type : Literal['event', 'continuous']
        Specifies how the regressor is interpreted: event-aligned (time-lagged)
        or continuous (included directly).
    dmcol_idx : np.ndarray | int
        Column index (or indices) assigned to this regressor in the compiled
        design matrix. Multi-column regressors have an array of indices.
    """
    description: str
    vector: np.ndarray
    pre: float
    post: float
    regressor_type: Literal['event', 'continuous']
    dmcol_idx: np.ndarray | int


class TimelagDesignMatrix[C: str]:
    """
    Design matrix constructor using time-lagged windows

    Similar to DesignMatrix but simpler temporal model:
    - Events: Creates time-lagged copies (rows) of binary event vectors
    - Continuous: Directly includes continuous signals

    Example:
        dm = TimelagDesignMatrix(duration=100.0, sampling_rate=30.0)
        dm.add_event('stimulus', stim_vector, pre=0.6, post=5.0)
        dm.add_continuous('whisker_motion', whisker_trace)
        dm.compile_design_matrix()

        # Use in regression: neural_data ~ dm.dm @ weights
    """

    def __init__(self, duration: float,
                 sampling_rate: float,
                 target_times: np.ndarray | None = None):
        """
        Initialize design matrix with timing parameters.

        :param duration: Total duration of the recording in seconds (used to calculate n_timepoints). `float`
        :param sampling_rate: Sampling rate in Hz for building the design matrix. `float`
        :param target_times: Target time vector (in seconds) to interpolate columns to. Useful for aligning to imaging frame times. `Array[float, N] | None`
        """
        self.sampling_rate = sampling_rate
        self.n_timepoints = int(np.ceil(duration * sampling_rate))
        self.target_times = target_times

        # Regressor storage
        self.regressors: dict[C, RegressorDict] = {}
        self._cur_col = 0

        # Compiled matrix
        self.compiled = False
        self.dm: np.ndarray | None = None

    def __getitem__(self, item):
        if not self.compiled:
            raise AttributeError('TimelagDesignMatrix has not been compiled yet')
        return self.dm[item]

    @property
    def regressor_list(self) -> list[C]:
        """Get list of all regressor names"""
        return list(self.regressors.keys())

    def add_event(self, name: C,
                  event_vector: np.ndarray,
                  pre: float = 0.0,
                  post: float = 0.0,
                  desc: str = ''):
        """
        Add an event-based regressor with time-lagged windows.

        Creates multiple rows in the design matrix, each representing a different
        time lag relative to the event.

        :param name: Label for this regressor. `str`
        :param event_vector: Binary vector indicating event onsets (1 at event time, 0 elsewhere). `Array[float, N]`
        :param pre: Seconds before the event to include in time window. `float`
        :param post: Seconds after the event to include in time window. `float`
        :param desc: Description of this regressor. `str`

        Example
        -------
        >>> dm.add_event('stimulus_onset', stim_times, pre=0.6, post=5.0)
        # Creates ~168 rows (0.6 + 5.0) * 30 Hz for time-lagged versions
        """
        self._check_regressor(name, event_vector)

        if event_vector.ndim != 1:
            raise ValueError(f'Event vector for {name} must be 1D')

        event_vector = self._match_n_timepoints(event_vector, name)

        # Calculate number of time lags
        pre_shift = int(round(self.sampling_rate * pre))
        post_shift = int(round(self.sampling_rate * post))
        n_lags = pre_shift + post_shift

        regressor_dict = RegressorDict(
            description=desc,
            vector=event_vector,
            pre=pre,
            post=post,
            regressor_type='event',
            dmcol_idx=np.arange(self._cur_col, self._cur_col + n_lags)
        )

        self._cur_col += n_lags
        self.regressors[name] = regressor_dict

    def add_continuous(self, name: C,
                       continuous_vector: np.ndarray,
                       pre: float = 0.0,
                       post: float = 0.0,
                       desc: str = ''):
        """
        Add a continuous regressor (e.g., motion, pupil area).

        Continuous regressors can be directly included or expanded into time-shifted copies.
        Can be 1D (single signal) or 2D (multiple channels).

        :param name: Label for this regressor. `str`
        :param continuous_vector: Signal data. Shape: (n_timepoints,) or (n_channels, n_timepoints). `Array[float, N] | Array[float, [C, N]]`
        :param pre: Seconds before each sample to include as shifted copies. `float`
        :param post: Seconds after each sample to include as shifted copies. `float`
        :param desc: Description of this regressor. `str`

        """
        self._check_regressor(name, continuous_vector)

        # Ensure 2D: (n_channels, n_timepoints)
        if continuous_vector.ndim == 1:
            continuous_vector = continuous_vector.reshape(1, -1)

        if continuous_vector.shape[1] != self.n_timepoints:
            continuous_vector = self._match_n_timepoints(continuous_vector, name)

        n_channels = continuous_vector.shape[0]
        pre_shift = int(round(self.sampling_rate * pre))
        post_shift = int(round(self.sampling_rate * post))
        n_lags = pre_shift + post_shift
        n_cols = n_channels if n_lags == 0 else n_channels * n_lags

        regressor_dict = RegressorDict(
            description=desc,
            vector=continuous_vector,
            pre=pre,
            post=post,
            regressor_type='continuous',
            dmcol_idx=np.arange(self._cur_col, self._cur_col + n_cols)
        )

        self._cur_col += n_cols
        self.regressors[name] = regressor_dict

    def add_regressor(self, name: C,
                      vector: np.ndarray,
                      regressor_type: Literal['event', 'continuous'] = 'event',
                      pre: float = 0.0,
                      post: float = 0.0,
                      desc: str = ''):
        """
        General method to add any type of regressor.

        Convenience wrapper that calls add_event() or add_continuous()
        based on regressor_type.

        :param name: Label for this regressor. `str`
        :param vector: Regressor data. `Array[float, N] | Array[float, [C, N]]`
        :param regressor_type: Type of regressor to add. `Literal['event', 'continuous']`
        :param pre: Seconds before the event (for event regressors, ignored for continuous). `float`
        :param post: Seconds after the event (for event regressors, ignored for continuous). `float`
        :param desc: Description of this regressor. `str`
        """
        if regressor_type == 'event':
            self.add_event(name, vector, pre, post, desc)
        elif regressor_type == 'continuous':
            self.add_continuous(name, vector, pre, post, desc)
        else:
            raise ValueError(f"regressor_type must be 'event' or 'continuous', got {regressor_type}")

    def _check_regressor(self, name: str, vector: np.ndarray):
        """Validate regressor before adding"""
        if name in self.regressors:
            raise AttributeError(f'Regressor {name} already exists')

        if self.compiled:
            raise RuntimeError('TimelagDesignMatrix has already been compiled')

        if not isinstance(vector, np.ndarray):
            raise TypeError(f'Regressor must be numpy array, got {type(vector)}')

    def _match_n_timepoints(self, vector: np.ndarray, name: str) -> np.ndarray:
        """Pad or truncate a regressor vector to the design matrix frame count."""
        n = vector.shape[-1]
        if n == self.n_timepoints:
            return vector

        if n > self.n_timepoints:
            return vector[..., :self.n_timepoints]

        pad_width = [(0, 0)] * vector.ndim
        pad_width[-1] = (0, self.n_timepoints - n)
        return np.pad(vector, pad_width, mode='constant')

    def compile_design_matrix(self, dense: bool = True,
                              interpolate: bool = True,
                              fill_value: float = 0.0):
        """
        Compile the design matrix from all added regressors.

        For event regressors: Creates time-lagged copies
        For continuous regressors: Directly includes the signal

        If target_times was provided, interpolates the matrix to align
        with those times (useful for matching imaging frame timestamps).

        :param dense: If True, return dense array. If False, return sparse CSC matrix. `bool`
        :param interpolate: If True and target_times is set, interpolate to target times. `bool`
        :param fill_value: Value used for extrapolation in interpolation (if any). `float`
        """
        if self._cur_col == 0:
            raise RuntimeError('No regressors added yet')

        dm_list = []
        for name, reg in self.regressors.items():
            if reg['regressor_type'] == 'event':
                # Create time-lagged event matrix
                event_matrix = self._get_event_matrix(
                    reg['vector'],
                    reg['pre'],
                    reg['post']
                )
                dm_list.append(event_matrix)

            elif reg['regressor_type'] == 'continuous':
                pre_shift = int(round(self.sampling_rate * reg['pre']))
                post_shift = int(round(self.sampling_rate * reg['post']))
                if pre_shift + post_shift == 0:
                    # Directly include continuous signal
                    dm_list.append(reg['vector'])
                else:
                    # Create time-lagged copies for each continuous channel
                    for channel in reg['vector']:
                        dm_list.append(self._get_event_matrix(channel, reg['pre'], reg['post']))

        # Stack all regressors: shape (n_regressors, n_timepoints)
        dm = np.vstack(dm_list)

        # Interpolate to target times if needed
        if interpolate and self.target_times is not None:
            dm = self._interpolate_to_targets(dm, fill_value)

        # Transpose to (n_timepoints, n_regressors) for standard design matrix format
        dm = dm.T

        # Convert to sparse if requested
        if not dense:
            dm = lil_matrix(dm).tocsc()

        self.dm = dm
        self.compiled = True

    def _get_event_matrix(self, event_vector: np.ndarray, pre: float, post: float) -> np.ndarray:
        """
        Create time-lagged event matrix.

        :param event_vector: Binary vector indicating event onsets. `Array[float, N]`
        :param pre: Seconds before the event. `float`
        :param post: Seconds after the event. `float`
        :return: Event matrix where each row is a time-shifted version of the event vector. Shape: (n_lags, n_timepoints). `Array[float, [T, F]]`
        """
        pre_shift = int(round(self.sampling_rate * pre))
        post_shift = int(round(self.sampling_rate * post))
        total_shift = pre_shift + post_shift
        n_frames = len(event_vector)

        ret = np.empty((total_shift, n_frames), dtype=event_vector.dtype)

        # Use zero-padding (not circular) for accurate alignment
        pad_size = max(pre_shift, post_shift)
        padded = np.pad(event_vector, (pad_size, pad_size), mode='constant')
        time_range = np.arange(-pre_shift, post_shift)

        for i, shift in enumerate(time_range):
            start_idx = pad_size - shift
            ret[i, :] = padded[start_idx: start_idx + n_frames]

        return ret

    def _interpolate_to_targets(self, dm: np.ndarray, fill_value: float) -> np.ndarray:
        """
        Interpolate design matrix to target time points.

        :param dm: Design matrix with shape (n_regressors, n_original_timepoints). `Array[float, [R, T]]`
        :param fill_value: Value for extrapolation. `float`
        :return: Interpolated design matrix with shape (n_regressors, len(target_times)). `Array[float, [R, T']]`
        """
        original_times = np.arange(self.n_timepoints) / self.sampling_rate

        n_regressors = dm.shape[0]
        interpolated = np.empty((n_regressors, len(self.target_times)))

        for i in range(n_regressors):
            # Use 'nearest' for binary-like data, 'linear' otherwise
            kind = 'nearest' if np.array_equal(dm[i], dm[i].astype(bool)) else 'linear'

            interp_func = interp1d(
                original_times, dm[i],
                kind=kind,
                bounds_error=False,
                fill_value=fill_value
            )
            interpolated[i] = interp_func(self.target_times)

        return interpolated


@persistence.cache_class
class TimelagDesignMatrixCache[C: str]:
    exp_date: str = persistence.field(validator=True, filename=True)
    name: str = persistence.field(validator=True, filename=True)

    regressors: dict[C, RegressorDict]  # TODO batch processing and validate
    compiled_matrix: np.ndarray | None = None
    sampling_rate: float | None = None
    n_timepoints: int | None = None
    target_times: np.ndarray | None = None

    def construct(self) -> TimelagDesignMatrix:
        """
        Reconstruct a TimelagDesignMatrix from cached data.

        :return: Reconstructed design matrix with all regressors and compiled matrix. `TimelagDesignMatrix`
        """
        return self._construct(self.regressors)

    def select(self, reg_name: C | list[C]) -> TimelagDesignMatrix:
        if isinstance(reg_name, str):
            reg_name = [reg_name]

        missing = [n for n in reg_name if n not in self.regressors]
        if missing:
            raise KeyError(f'Regressors not found: {missing}, must be {list(self.regressors.keys())}')

        regressor = {
            k: v
            for k, v in self.regressors.items()
            if k in reg_name
        }

        return self._construct(regressor)

    def _construct(self, regressors: dict[C, RegressorDict]):
        if self.compiled_matrix is None or self.sampling_rate is None or self.n_timepoints is None:
            raise ValueError('Cache does not contain a compiled design matrix')

        duration = self.n_timepoints / self.sampling_rate

        dm = TimelagDesignMatrix(
            duration=duration,
            sampling_rate=self.sampling_rate,
            target_times=self.target_times
        )

        dm.n_timepoints = self.n_timepoints

        if regressors:
            col_indices = []
            for reg in regressors.values():
                col_idx = reg['dmcol_idx']
                if isinstance(col_idx, np.ndarray):
                    col_indices.extend(col_idx.tolist())
                else:
                    col_indices.append(col_idx)

            col_indices = sorted(col_indices)
            old_to_new = {old: new for new, old in enumerate(col_indices)}

            remapped = {}
            for k, reg in regressors.items():
                reg_copy = dict(reg)
                col_idx = reg['dmcol_idx']
                if isinstance(col_idx, np.ndarray):
                    reg_copy['dmcol_idx'] = np.array([old_to_new[c] for c in col_idx])
                else:
                    reg_copy['dmcol_idx'] = old_to_new[col_idx]
                remapped[k] = reg_copy

            dm.regressors = remapped
            dm._cur_col = len(col_indices)
            dm.dm = self.compiled_matrix[:, col_indices]
        else:
            dm.regressors = {}
            dm._cur_col = 0
            dm.dm = self.compiled_matrix[:, []]

        dm.compiled = True
        return dm
