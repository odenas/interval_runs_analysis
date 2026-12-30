import warnings
from dataclasses import InitVar, dataclass, field, replace
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import xarray as xr
from sklearn.preprocessing import SplineTransformer

from .workout import AnalysisConfig, WorkoutConfig, WorkoutPhase, repeated_efforts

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


@dataclass
class TreadmillAnalytic:
    model: BsplineModel
    config: WorkoutConfig
    session_id: str
    start_sec: float  # workout time of the first usable sample
    analysis: AnalysisConfig = repeated_efforts
    bad_phases: tuple[str, ...] = ()

    @property
    def selected_phases(self):
        return self.analysis.selected_phases(self.config)

    @property
    def time(self):
        return self.model.time_sec + self.start_sec

    @property
    def knots(self):
        return self.model.knots + self.start_sec

    # Storage for processed curves
    post_mu: np.ndarray = field(init=False, repr=False)  # samples x seconds
    post_accel: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        """Coordinates the model fitting and signal generation."""
        if unknown := set(self.bad_phases) - {p.name for p in self.config.phases}:
            raise ValueError(f'{self.session_id}: unknown bad_phases {sorted(unknown)}')
        if self.knots.max() < self.config.get_cooldown_window()[0]:
            warnings.warn(f'{self.session_id}: spline ends at {self.knots.max()}s before cooldown; '
                          'later metrics reflect constant extrapolation', stacklevel=2)

        # Extract posteriors
        samples = az.extract(self.model.trace, var_names=['mu', 'accel'])
        self.post_mu = samples.mu.values.T
        self.post_accel = samples.accel.values.T
        assert self.post_mu.shape == (self.model.n_samples, self.time.shape[0])
        assert self.post_accel.shape == (self.model.n_samples, self.time.shape[0])

    def get_acceleration_peaks(self) -> list[tuple[WorkoutPhase, MedianHdi]]:
        return [(phase, MedianHdi.from_samples(values)) for phase, values in self.acceleration_samples()]

    def get_first_last_punch(self) -> tuple[MedianHdi, MedianHdi]:
        """The first and last selected sprints, which are NaN when unusable."""
        peaks = {phase.name: peak for phase, peak in self.get_acceleration_peaks()}
        sprints = [phase.name for phase in self.selected_phases if phase.intensity == 'high']
        missing = MedianHdi(np.nan, np.full(2, np.nan))
        return peaks.get(sprints[0], missing), peaks.get(sprints[-1], missing)

    def acceleration_samples(self):
        """
        maximum rate of change in your heart rate when you shift phase intensity

        Sprints only count the rise during the sprint itself, so earlier sensor errors are not taken for a punch.
        """
        results = []
        windows = [(start, end) for (phase, (start, end)) in self.config.iter_phases()]
        selected = self.selected_phases
        for i, phase in enumerate(self.config.phases):
            if phase not in selected or phase.name in self.bad_phases:
                continue
            if phase.intensity == 'high':
                prev_center, next_center = windows[i]
            elif i == 0:
                prev_center = 0
                next_center = windows[0][1]
            elif i == len(windows) - 1:
                prev_center = (windows[i-1][1] + windows[i-1][0]) // 2
                next_center = windows[i][1]
            else:
                prev_center = (windows[i-1][1] + windows[i-1][0]) // 2
                next_center = (windows[i+1][1] + windows[i+1][0]) // 2

            left, right = np.searchsorted(self.time, [prev_center, next_center])
            if left == right or self.time[0] > windows[i][0]:
                continue
            samples = self.post_accel[:, left:right]
            peak_dist = samples.max(axis=1) if i == 0 or phase.intensity == 'high' else samples.min(axis=1)
            results.append((phase, peak_dist))
            # print(prev_center, next_center, MedianHdi.from_samples(peak_dist))

        return results

    def get_hrr60(self) -> tuple[WorkoutPhase, MedianHdi]:
        samples = self.hrr60_samples()
        summary = MedianHdi.from_samples(samples) if samples is not None else MedianHdi(np.nan, np.full(2, np.nan))
        return self.config.phases[-1], summary

    def hrr60_samples(self):
        """
        the decrease in heart rate precisely 60 seconds after the final high-intensity phase ends and the cooldown begins.
        """
        # find the last peak
        ss, se = self.config.get_windows('high')[-1]
        s_center = (ss + se) // 2
        cds, cde = self.config.get_windows('cooldown')[-1]
        cd_center = (cds + cde) // 2
        assert se == cds

        if not self.analysis.include_cooldown or {p.name for p in self.config.phases[-2:]} & set(self.bad_phases):
            return None
        left, right = np.searchsorted(self.time, [s_center, cd_center])
        if left == right:
            return None
        peak_arg_dist = np.argmax(self.post_mu[:, left:right], axis=1) + left
        valley_arg_dist = peak_arg_dist + 60
        if self.knots.max() < cds:
            return None
        if valley_arg_dist.max() >= self.post_mu.shape[1]:
            warnings.warn(f'{self.session_id}: insufficient recovery data for HRR60', stacklevel=2)
            return None
        row_args = np.arange(self.post_mu.shape[0])
        return self.post_mu[row_args, peak_arg_dist] - self.post_mu[row_args, valley_arg_dist]

    def get_cardiac_costs(self) -> pd.DataFrame:
        """
        the total number of heartbeats spent during a specific phase"""
        costs = []
        # Get the window for each phase
        selected = self.selected_phases
        for phase, (phase_start, phase_end) in self.config.iter_phases():
            if phase not in selected or phase.name in self.bad_phases:
                continue
            if self.time[0] > phase_start or self.time[-1] < phase_end:
                warnings.warn(f'{self.session_id}: omitting incomplete {phase.name} cardiac cost', stacklevel=2)
                continue
            win = (self.time >= phase_start) & (self.time <= phase_end)
            # 2. Calculate the cost for every single sample (HR is in BPM, so we divide by 60)
            # This gives you a distribution of 2000 'Total Beats' values
            cardiac_costs_dist = np.trapezoid(self.post_mu[:, win], self.time[win], axis=1) / 60
            # costs.append((phase, MedianHdi.from_samples(cardiac_costs_dist)))
            (costs.append(pd.DataFrame({"cc": cardiac_costs_dist})
                          .assign(interval=phase.name, intensity=phase.intensity, session_id=self.session_id)))
        return pd.concat(costs)


@dataclass
class TreadmillReport:
    workout_structure: WorkoutConfig
    sessions: list[TreadmillAnalytic]

    @property
    def selected_phases(self):
        return self.sessions[0].selected_phases

    def with_analysis(self, analysis: AnalysisConfig):
        analysis.selected_phases(self.workout_structure)
        return TreadmillReport(self.workout_structure, [replace(s, analysis=analysis) for s in self.sessions])

    def recovery_samples(self):
        rows = []
        for session in self.sessions:
            for phase, values in session.acceleration_samples():
                if phase.intensity != 'cooldown':
                    intensity = 'onset' if phase == session.config.phases[0] else phase.intensity
                    rows.append(pd.DataFrame({'session_id': session.session_id, 'interval': phase.name,
                                                  'intensity': intensity, 'value': values}))
            recovery = session.hrr60_samples()
            if recovery is not None:
                rows.append(pd.DataFrame({'session_id': session.session_id, 'interval': 'HRR60',
                                              'intensity': 'cooldown', 'value': recovery}))
        return pd.concat(rows, ignore_index=True)
