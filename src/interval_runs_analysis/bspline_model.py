from dataclasses import InitVar, dataclass, field
from pathlib import Path

import arviz as az
import numpy as np
import pymc as pm
import xarray as xr
from sklearn.preprocessing import SplineTransformer

RANDOM_SEED = 42


@dataclass(frozen=True)
class MedianHdi:
    """Summary over the first axis of samples: a single value, or one per time step."""
    median: float | np.ndarray
    hdi: np.ndarray  # (lower, upper) on the last axis

    @classmethod
    def from_samples(cls, samples, hdi_prob=0.89):
        return cls(np.median(samples, axis=0), az.hdi(samples, prob=hdi_prob, axis=0))

    @property
    def hdi_lower(self):
        return self.hdi[..., 0]

    @property
    def hdi_upper(self):
        return self.hdi[..., 1]


def fit_bayesian_spline(hr_data, knot_basis,  sample_size):
    """
    Factored model definition.
    Returns the basis matrix (B), its derivative (dB_dt), and the MAP weights.
    """

    # 2. Compute Derivative Basis
    # We use gradient here to get the slope of the basis functions
    dB_dt = np.gradient(knot_basis, axis=0)

    # 3. Bayesian Model Definition
    with pm.Model():
        # tau = pm.Exponential("tau", 0.002)
        # w = pm.GaussianRandomWalk("w", sigma=tau, shape=B.shape[1])
        w = pm.Normal("w", mu=130, sigma=40, shape=knot_basis.shape[1])
        mu = pm.Deterministic("mu", pm.math.dot(knot_basis, w))
        # Derivative/Punch at every time step
        pm.Deterministic("accel", pm.math.dot(w, dB_dt.T))

        sigma = pm.HalfNormal("sigma", sigma=5)
        pm.StudentT("obs", nu=4, mu=mu, sigma=sigma, observed=hr_data)

        # Sampling 1000 draws to build the HDI
        chains = 2
        trace = pm.sample(int(sample_size / chains), tune=1000, chains=chains, target_accept=0.9, progressbar=False,
                          random_seed=RANDOM_SEED)

    return trace


@dataclass
class BsplineModel:
    knots: np.ndarray
    time_sec: np.ndarray
    hr: np.ndarray
    n_samples: int = 1000

    load_cache: InitVar[bool] = False
    cache_path: InitVar[Path | None] = None

    trace: xr.DataTree = field(init=False, repr=False)

    def __post_init__(self, load_cache: bool, cache_path: Path | None):
        """Coordinates the model fitting and signal generation."""

        self.knots = np.sort(np.asarray(self.knots).reshape(-1, 1), axis=0)
        if load_cache and cache_path is not None and cache_path.exists():
            self.trace = az.from_netcdf(cache_path)
            if not np.array_equal(self.trace.observed_data.obs.values, self.hr):
                raise ValueError(f'{cache_path}: cached observations differ from input; check trimming or refit')
            if not np.array_equal(self.trace.posterior.attrs['spline_knots'], self.knots.ravel()):
                raise ValueError(f'{cache_path}: knot settings changed; restore them or explicitly refit')
        else:
            self.trace = fit_bayesian_spline(self.hr, self._spline_basis(), self.n_samples)
            self.trace.posterior.attrs['spline_knots'] = self.knots.flatten().tolist()
            if cache_path is not None:
                self.trace.to_netcdf(str(cache_path))

    def _spline_basis(self):
        transformer = SplineTransformer(knots=self.knots, degree=3, include_bias=True)
        return transformer.fit_transform(self.time_sec.reshape(-1, 1))
