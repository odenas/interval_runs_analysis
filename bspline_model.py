import warnings
from dataclasses import InitVar, dataclass, field
from pathlib import Path

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm
import seaborn as sns
from matplotlib.patches import FancyArrowPatch
from sklearn.preprocessing import SplineTransformer

from workout import AnalysisConfig, WorkoutConfig, WorkoutPhase, repeated_efforts


@dataclass(frozen=True)
class MedianHdi:
    median: float
    hdi: tuple[float, float]


    @classmethod
    def from_samples(cls, samples, hdi_prob=0.89):
        return cls(np.median(samples, axis=0), tuple(az.hdi(samples, hdi_prob=hdi_prob)))

    @property
    def hdi_width(self):
        return self.hdi[1] - self.hdi[0]
    @property
    def hdi_lower(self):
        return self.hdi[0]
    @property
    def hdi_upper(self):
        return self.hdi[1]

@dataclass(frozen=True)
class MedianHdiSample:
    median: np.ndarray
    hdi: np.ndarray

    @classmethod
    def from_samples(cls, samples, n_samples, hdi_prob=0.89):
        assert samples.shape[0] == n_samples
        return cls(np.median(samples, axis=0), az.hdi(samples[None, ...], hdi_prob=hdi_prob))

    @property
    def hdi_width(self):
        return self.hdi[:, 1] - self.hdi[:, 0]
    @property
    def hdi_lower(self):
        return self.hdi[:, 0]
    @property
    def hdi_upper(self):
        return self.hdi[:, 1]


@dataclass
class KnotGenerator:
    time: np.ndarray
    degree: int

    @property
    def total_duration(self):
        return self.time.shape[0]

    def _basis(self, knots):
        transformer = SplineTransformer(knots=knots, degree=self.degree, include_bias=True)
        return transformer.fit_transform(self.time.reshape(-1, 1))

    def equally_spaced_cadence(self, knot_spacing):
        knots = np.array(range(0, self.total_duration+1, knot_spacing)).reshape((-1, 1))
        return self._basis(knots)

    def equally_spaced_n(self, n_knots):
        freq = int(self.total_duration / n_knots)
        return self.equally_spaced_cadence(freq)

    def custom(self, knots):
        return self._basis(knots)



def apply_workout_grid(ax, config: WorkoutConfig):
    """
    Overlays the workout structure onto a heart rate plot.
    Shades 'high' intensity regions and labels each phase.
    """

    _y_min, y_max = ax.get_ylim()

    xticks = []
    for phase, (start, end) in config.iter_phases():
        if phase.intensity == 'low' or phase.intensity == 'cooldown':
            xticks.append(start)
        # 1. Shade the High Intensity windows
        if phase.intensity == 'high':
            ax.axvspan(start, end, color='red', alpha=0.05, label='_nolegend_')

        # 2. Draw vertical transition lines
        ax.axvline(start, color='grey', linestyle='--', alpha=0.3, linewidth=1)

        # 3. Add Phase Labels at the top of the plot
        midpoint = start + (phase.duration_sec / 2)
        # Only label if the phase is long enough to avoid clutter
        if phase.duration_sec >= 60:
            ax.text(midpoint, y_max * 0.98, phase.name,
                    fontsize=8, ha='center', color='grey', alpha=0.7)
    # Mark the final boundary
    ax.axvline(config.total_duration, color='grey', linestyle='--', alpha=0.3, linewidth=1)
    ax.set_xticks(xticks + [config.total_duration])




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
        trace = pm.sample(int(sample_size / chains), tune=1000, chains=chains, target_accept=0.9, progressbar=False)

    return trace


@dataclass
class BsplineModel:
    knots: np.ndarray
    time_sec: np.ndarray
    hr: np.ndarray | None
    n_samples: int = 1000

    load_cache: InitVar[bool] = False
    cache_path: InitVar[Path | None] = None

    trace: az.InferenceData = field(init=False, repr=False)

    legacy_knots: InitVar[tuple[int, ...]] = ()

    def __post_init__(self, load_cache: bool, cache_path: Path | None, legacy_knots):
        """Coordinates the model fitting and signal generation."""

        self.knots = np.sort(np.asarray(self.knots).reshape(-1, 1), axis=0)
        basis = KnotGenerator(self.time_sec, degree=3).custom(self.knots)
        if load_cache and cache_path is not None and cache_path.exists():
            self.trace = az.from_netcdf(cache_path)
            if self.hr is not None and not np.array_equal(self.trace.observed_data.obs.values, self.hr):
                raise ValueError(f'{cache_path}: cached observations differ from input; check trimming or refit')
            posterior = self.trace.posterior
            weights = posterior.w.values[0, 0]
            if 'spline_knots' in posterior.attrs:
                if not np.array_equal(posterior.attrs['spline_knots'], self.knots.ravel()):
                    raise ValueError(f'{cache_path}: knot settings changed; restore them or explicitly refit')
            else:
                if legacy_knots:
                    self.knots = np.asarray(legacy_knots).reshape(-1, 1)
                    basis = KnotGenerator(self.time_sec, degree=3).custom(self.knots)
                if len(weights) != basis.shape[1] or not np.allclose(np.einsum('ij,j->i', basis, weights), posterior.mu.values[0, 0]):
                    warnings.warn(f'{cache_path}: legacy knots could not be verified; hiding markers', stacklevel=2)
                    self.knots = np.empty((0, 1))
        else:
            self.trace = fit_bayesian_spline(self.hr, basis, self.n_samples)
            self.trace.posterior.attrs['spline_knots'] = self.knots.flatten().tolist()
            if cache_path is not None:
                self.trace.to_netcdf(str(cache_path))


@dataclass
class TreadmillAnalytic:
    model: BsplineModel
    config: WorkoutConfig
    session_id: str
    analysis: AnalysisConfig = repeated_efforts

    @property
    def selected_phases(self):
        return self.analysis.selected_phases(self.config)

    # useful variables
    time: np.ndarray = field(init=False, repr=False)
    hr: np.ndarray | None = field(init=False, repr=False)

    trace: az.InferenceData = field(init=False, repr=False)
    # Storage for processed curves
    post_mu: np.ndarray = field(init=False, repr=False)  # samples x seconds
    post_accel: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        """Coordinates the model fitting and signal generation."""
        # shortcut vars
        self.time = self.model.time_sec
        self.hr = self.model.hr
        self.trace = self.model.trace
        if self.model.knots.size and self.model.knots.max() < self.config.get_cooldown_window()[0]:
            warnings.warn(f'{self.session_id}: spline ends at {self.model.knots.max()}s before cooldown; '
                          'later metrics reflect constant extrapolation', stacklevel=2)

        # Extract posteriors
        samples = az.extract(self.trace, var_names=['mu', 'accel'])
        self.post_mu = samples.mu.values.T
        self.post_accel = samples.accel.values.T
        assert self.post_mu.shape == (self.model.n_samples, self.time.shape[0])
        assert self.post_accel.shape == (self.model.n_samples, self.time.shape[0])

    def get_acceleration_peaks(self) -> list[tuple[WorkoutPhase, MedianHdi]]:
        return [(phase, MedianHdi.from_samples(values)) for phase, values in self.acceleration_samples()]

    def acceleration_samples(self):
        """
        maximum rate of change in your heart rate when you shift phase intensity
        """
        results = []
        windows = [(start, end) for (phase, (start, end)) in self.config.iter_phases()]
        selected = self.selected_phases
        for i, phase in enumerate(self.config.phases):
            if phase not in selected:
                continue
            if i == 0:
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
        summary = MedianHdi.from_samples(samples) if samples is not None else MedianHdi(np.nan, (np.nan, np.nan))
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

        if not self.analysis.include_cooldown:
            return None
        left, right = np.searchsorted(self.time, [s_center, cd_center])
        if left == right:
            return None
        peak_arg_dist = np.argmax(self.post_mu[:, left:right], axis=1) + left
        valley_arg_dist = peak_arg_dist + 60
        if self.model.knots.size and self.model.knots.max() < cds:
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
            if phase not in selected:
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
        return TreadmillReport(self.workout_structure, [
            TreadmillAnalytic(s.model, s.config, s.session_id, analysis) for s in self.sessions
        ])

    def plot_raw_data(self):
        _fig, ax = plt.subplots(1, 1, figsize=(8, 4))
        for session in self.sessions:
            if session.hr is None:
                continue
            ax.plot(session.time, session.hr, color='gray', linewidth=1, label=session.session_id)

        ax.set_title(f"Heart Rate Data ({len(self.sessions)} Sessions)")
        ax.set_ylabel("HR (bpm)")
        ax.set_xlabel("Time (seconds)")
        apply_workout_grid(ax, self.workout_structure)


    def plot_fit_accel(self, fig, axes):
        try:
            n_sessions = len(axes[1])
        except TypeError:
                n_sessions = 1
        for i, session in enumerate(self.sessions[-n_sessions:]):
            if n_sessions == 1:
                ax1, ax2 = axes[0], axes[1]
            else:
                ax1, ax2 = axes[0, i], axes[1, i]
            hr_stats = MedianHdiSample.from_samples(session.post_mu, session.post_mu.shape[0])
            acc_stats = MedianHdiSample.from_samples(session.post_accel, session.post_accel.shape[0])

            # --- Top Plot: Heart Rate ---
            if session.hr is not None:
                ax1.scatter(session.time, session.hr, color='black', s=1, alpha=0.2)
            ax1.plot(session.time, hr_stats.median, color="#2b88b4", linewidth=1, label='Posterior Median HR')
            ax1.fill_between(session.time, hr_stats.hdi_lower, hr_stats.hdi_upper, color="#2b88b4", alpha=0.2)
            ax1.set_ylabel("Heart Rate (bpm)")
            ax1.set_title(session.session_id)
            apply_workout_grid(ax1, self.workout_structure)


            # --- Bottom Plot: Acceleration ---
            ax2.plot(session.time, acc_stats.median, color="#2b88b4", linewidth=1, label='HR Acceleration')
            ax2.axhline(0, color='black', linewidth=1, alpha=0.5)
            ax2.fill_between(session.time, acc_stats.hdi_lower, acc_stats.hdi_upper, color="#2b88b4", alpha=0.2)
            ax2.set_ylabel("Acceleration ($\\Delta$BPM/sec)", fontweight='bold')
            ax2.set_xlabel("Time (seconds)", fontweight='bold')
            # add peak markers
            windows = dict(session.config.iter_phases())
            for phase, peak in session.get_acceleration_peaks():
                start, end = windows[phase]
                if phase.intensity in ('low', 'high'):
                    ax2.plot([start, end], [peak.hdi_lower, peak.hdi_lower], color="#0b0c0c", linewidth=0.2, alpha=0.8, linestyle='-')
                    ax2.plot([start, end], [peak.hdi_upper, peak.hdi_upper], color="#0b0c0c", linewidth=0.2, alpha=0.8, linestyle='-')
                    # ax2.errorbar(x=(start+ end) / 2, y=peak.median, yerr=peak.hdi_width,
                    #              fmt='o', color="#0b0c0c", capsize=0, elinewidth=.5, markersize=2)
            apply_workout_grid(ax2, self.workout_structure)


    def plot_trend_vector(self, fig, ax, code):
        """Plots historical sessions with a vector arrow and session name annotations."""

        all_coords = []
        for s in self.sessions:
            punches = [punch for (phase, punch) in s.get_acceleration_peaks() if phase.intensity == 'high']
            x_stat = punches[0]
            y_stat = s.get_hrr60()[1] if code == 'ph' else punches[-1]
            all_coords.append((x_stat.median, y_stat.median,
                               (x_stat.median - x_stat.hdi_lower, x_stat.hdi_upper - x_stat.median),
                               (y_stat.median - y_stat.hdi_lower, y_stat.hdi_upper - y_stat.median)))

        for i, (session, (x_mu, y_mu, x_err, y_err)) in enumerate(zip(self.sessions, all_coords)):
            if not np.isfinite(y_mu):
                continue
            endpoint = i in (0, len(self.sessions) - 1)
            color = '#bd580e' if i == len(self.sessions) - 1 else '#24698b' if i == 0 else '#64748b'
            ax.errorbar(x_mu, y_mu, xerr=np.asarray(x_err)[:, None], yerr=np.asarray(y_err)[:, None],
                        fmt='o', color=color, capsize=2, elinewidth=.8, markersize=6 if endpoint else 3)

            ax.annotate(session.session_id, xy=(x_mu, y_mu),
                        xytext=(5, 6 if i % 2 == 0 else -12), textcoords='offset points', fontsize=7, color=color)

            if i > 0 and np.isfinite(all_coords[i-1][1]):
                prev_x, prev_y, _, _ = all_coords[i-1]
                arrow = FancyArrowPatch((prev_x, prev_y), (x_mu, y_mu),
                                        arrowstyle='-|>', mutation_scale=15, color='grey',
                                        linestyle='-', linewidth=.5, alpha=0.4, shrinkA=5, shrinkB=5)
                ax.add_patch(arrow)

        # Formatting
        fig.suptitle('Session progression · median and 89% HDI')
        ax.margins(x=.18, y=.12)
        ax.set_xlabel("1st Punch (Max Accel - BPM/s)")
        if code == 'ph':
            ax.set_ylabel("Recovery (HRR60 - BPM)")
        else:
            ax.set_ylabel("Last Punch (Max Accel - BPM/s)")
        ax.grid(True, linestyle=':', alpha=0.2)


    def plot_cardiac_cost(self):
        costs = pd.concat([s.get_cardiac_costs() for s in self.sessions])
        return self._plot_history(costs, 'cc', 'Cardiac cost · mean ± 2 SD', ('sd', 2))

    def plot_recovery_history(self):
        return self._plot_history(self.recovery_samples(), 'value', 'Heart rate response · mean and central 89% interval', ('pi', 89))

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

    def _plot_history(self, data, column, title, errorbar):
        data = data.assign(date=data.session_id.map(pd.Timestamp))
        groups = [key for key in ('onset', 'low', 'high', 'cooldown') if key in data.intensity.values]
        fig, axes = plt.subplots(len(groups), 1, sharex=True, squeeze=False, figsize=(12, 2.2 * len(groups)), layout='constrained')
        fig.suptitle(title)
        for ax, intensity in zip(axes[:, 0], groups):
            subset = data[data.intensity == intensity]
            sns.lineplot(data=subset, x='date', y=column, hue='interval', marker='o', markersize=4,
                         errorbar=errorbar, err_style='bars', palette='colorblind', ax=ax)
            unit = 'beats' if column == 'cc' else 'BPM' if intensity == 'cooldown' else 'BPM/s'
            ax.set(xlabel='', ylabel=f'{intensity.title()} ({unit})')
            sns.move_legend(ax, 'upper left', bbox_to_anchor=(1, 1), title=None, frameon=False)
        axes[-1, 0].tick_params(axis='x', labelrotation=30)
        return fig


        # g = sns.relplot(x='session_date', y='cc', hue='interval', data=lldf,
        #         legend='brief', height=3, aspect=2.0,  kind='line', err_style='bars',
        #         row='intensity',
        #         errorbar=("sd", 2))
        # g.axes[-1].tick_params(axis='x', labelrotation=60)

        # return g
