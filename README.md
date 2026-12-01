# behenc

Behavioral encoding models: design matrix construction and GLM fitting, isolated
from the `wfanalysis` project as standalone algorithms with no data-loading or
CLI dependencies.

## Layout

| Module | Contents |
| --- | --- |
| `behenc.timelag` | `TimelagDesignMatrix` — time-lagged copies of event vectors plus continuous regressors, for continuously sampled recordings. |
| `behenc.trial` | `TrialDesignMatrix` — trial-structured design matrix built by convolving regressors with basis functions. |
| `behenc.lnp` | Linear-Nonlinear-Poisson model: bin a behavioral covariate, fit a Poisson GLM, cross-validate. |
| `behenc.ibl` | Placeholder forwarding to [`neurencoding`](https://github.com/int-brain-lab/neurencoding). |
| `behenc.persistence` | Small cache layer (`cache_class` / `field`) for storing fitted results. |

## Install

```bash
uv sync
uv sync --extra ibl   # also pulls in neurencoding
```

## Usage

Time-lagged design matrix:

```python
from behenc.timelag import TimelagDesignMatrix

dm = TimelagDesignMatrix(duration=600.0, sampling_rate=30.0)
dm.add_event('stimulus', stim_vector, pre=0.6, post=5.0)
dm.add_continuous('whisker_motion', whisker_trace)
dm.compile_design_matrix()
```

LNP model, following Hardcastle et al. (2017):

```python
from behenc.lnp import LNPInput, BinParams, foreach_evaluate

data = LNPInput(t=times, covariate=position, activity=dff)
for neuron, res in foreach_evaluate(data, BinParams(temporal_hz=10.0, n_bins=50)):
    print(neuron, res.d2, res.mse, res.cc)
```

## Note on `behenc.ibl`

The IBL design matrix was previously vendored here. It now lives upstream in
`neurencoding` (MIT); `behenc.ibl` forwards attribute lookups there and raises a
pointed `ImportError` if the package is not installed.
