import logging
import re
import warnings
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd

from .bspline_model import BsplineModel, MedianHdi
from .metadata import METADATA_PATH, SessionMetadata, load_metadata
from .workout import WorkoutConfig, WorkoutPhase

logger = logging.getLogger(__name__)

KNOT_SPACING_SEC = 40
ONSET = ("R1",)  # heart rate is still climbing from rest, so R1 is not a recovery
MAX_JUMP_BPM = 15  # clean recordings change by at most 9 BPM in one second


def read_recording(path: str | Path):
    """Seconds since the recording started and heart rate, unchecked and with NaN for missing readings."""
    data = pd.read_csv(path, skiprows=2, usecols=["Time", "HR (bpm)"])
    seconds = pd.to_timedelta(data["Time"]).dt.total_seconds().to_numpy()
    return seconds - seconds[0], data["HR (bpm)"].to_numpy(dtype=float)


def read_session(path: str | Path, workout: WorkoutConfig, recording_offset_sec: int):
    seconds, hr = read_recording(path)
    valid = np.flatnonzero(np.isfinite(hr))
    if len(valid) < 2 or not np.isfinite(hr[valid[0] : valid[-1] + 1]).all():
        raise ValueError(f"{path}: check missing HR readings")
    if not np.all(np.diff(seconds) == 1):
        raise ValueError(f"{path}: expected one reading per second without gaps")
    time = seconds[valid] + recording_offset_sec
    hr = hr[valid]
    if (
        time[-1] < workout.get_cooldown_window()[0]
        or time[0] > workout.get_windows("high")[0][1]
    ):
        raise ValueError(f"{path}: check workout and recording offset")
    return time, hr


@dataclass
class TreadmillAnalytic:
    """One recorded and modeled realization of a workout.

    Measures leave out bad_phases, whose readings are unusable, and skip_phases, which are not being compared.
    """

    session_id: str
    model: BsplineModel
    workout: WorkoutConfig
    skip_phases: tuple[
        str, ...
    ]  # set by the report, so that every session compares the same phases
    start_sec: float = 0  # workout time of the first usable sample
    bad_phases: tuple[str, ...] = ()

    @classmethod
    def from_polar_file(
        cls,
        path: str | Path,
        session_id: str,
        skip_phases: tuple,
        metadata: SessionMetadata,
        load_cache: bool = True,
        knot_spacing: int = KNOT_SPACING_SEC,
    ):
        time, hr = read_session(
            path, metadata.workout, metadata.recording_offset_sec
        )
        jumps = np.abs(np.diff(hr))
        if jumps.max() > MAX_JUMP_BPM and not metadata.bad_phases:
            warnings.warn(
                f"{path}: heart rate jumps {jumps.max():.0f} BPM in one second at "
                f"{time[jumps.argmax() + 1]:.0f}s; list any affected phases in bad_phases",
                stacklevel=3,
            )
        knots = sorted({*range(0, len(time), knot_spacing), len(time) - 1})
        model = BsplineModel(
            knots,
            time - time[0],
            hr,
            load_cache=load_cache,
            cache_path=path.with_suffix(".nc") if load_cache else None,
        )
        return cls(
            session_id,
            model,
            metadata.workout,
            skip_phases,
            time[0],
            metadata.bad_phases,
        )

    @property
    def selected_phases(self):
        return self.workout.phases_except(self.skip_phases)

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
        if unknown := set(self.bad_phases) - {p.name for p in self.workout.phases}:
            raise ValueError(f"{self.session_id}: unknown bad_phases {sorted(unknown)}")
        if self.knots.max() < self.workout.get_cooldown_window()[0]:
            warnings.warn(
                f"{self.session_id}: spline ends at {self.knots.max()}s before cooldown; "
                "later metrics reflect constant extrapolation",
                stacklevel=2,
            )

        # Extract posteriors
        samples = az.extract(self.model.trace, var_names=["mu", "accel"])
        self.post_mu = samples.mu.values.T
        self.post_accel = samples.accel.values.T
        assert self.post_mu.shape == (self.model.n_samples, self.time.shape[0])
        assert self.post_accel.shape == (self.model.n_samples, self.time.shape[0])

    def get_acceleration_peaks(self) -> list[tuple[WorkoutPhase, MedianHdi]]:
        return [
            (phase, MedianHdi.from_samples(values))
            for phase, values in self.acceleration_samples()
        ]

    def get_first_last_punch(self) -> tuple[MedianHdi, MedianHdi]:
        """The first and last selected sprints, which are NaN when unusable."""
        peaks = {phase.name: peak for phase, peak in self.get_acceleration_peaks()}
        sprints = [
            phase.name for phase in self.selected_phases if phase.intensity == "high"
        ]
        missing = MedianHdi(np.nan, np.full(2, np.nan))
        return peaks.get(sprints[0], missing), peaks.get(sprints[-1], missing)

    def acceleration_samples(self):
        """
        maximum rate of change in your heart rate when you shift phase intensity

        Sprints only count the rise during the sprint itself, so earlier sensor errors are not taken for a punch.
        """
        results = []
        windows = [(start, end) for (phase, (start, end)) in self.workout.iter_phases()]
        selected = self.selected_phases
        for i, phase in enumerate(self.workout.phases):
            if phase not in selected or phase.name in self.bad_phases:
                continue
            if phase.intensity == "high":
                prev_center, next_center = windows[i]
            elif i == 0:
                prev_center = 0
                next_center = windows[0][1]
            elif i == len(windows) - 1:
                prev_center = (windows[i - 1][1] + windows[i - 1][0]) // 2
                next_center = windows[i][1]
            else:
                prev_center = (windows[i - 1][1] + windows[i - 1][0]) // 2
                next_center = (windows[i + 1][1] + windows[i + 1][0]) // 2

            left, right = np.searchsorted(self.time, [prev_center, next_center])
            if left == right or self.time[0] > windows[i][0]:
                continue
            samples = self.post_accel[:, left:right]
            peak_dist = (
                samples.max(axis=1)
                if i == 0 or phase.intensity == "high"
                else samples.min(axis=1)
            )
            results.append((phase, peak_dist))
            # print(prev_center, next_center, MedianHdi.from_samples(peak_dist))

        return results

    def get_hrr60(self) -> tuple[WorkoutPhase, MedianHdi]:
        samples = self.hrr60_samples()
        summary = (
            MedianHdi.from_samples(samples)
            if samples is not None
            else MedianHdi(np.nan, np.full(2, np.nan))
        )
        return self.workout.phases[-1], summary

    def hrr60_samples(self):
        """
        the decrease in heart rate precisely 60 seconds after the final high-intensity phase ends and the cooldown begins.
        """
        # find the last peak
        ss, se = self.workout.get_windows("high")[-1]
        s_center = (ss + se) // 2
        cds, cde = self.workout.get_windows("cooldown")[-1]
        cd_center = (cds + cde) // 2
        assert se == cds

        sprint, cooldown = (phase.name for phase in self.workout.phases[-2:])
        if cooldown in self.skip_phases or {sprint, cooldown} & set(self.bad_phases):
            return None
        left, right = np.searchsorted(self.time, [s_center, cd_center])
        if left == right:
            return None
        peak_arg_dist = np.argmax(self.post_mu[:, left:right], axis=1) + left
        valley_arg_dist = peak_arg_dist + 60
        if self.knots.max() < cds:
            return None
        if valley_arg_dist.max() >= self.post_mu.shape[1]:
            warnings.warn(
                f"{self.session_id}: insufficient recovery data for HRR60", stacklevel=2
            )
            return None
        row_args = np.arange(self.post_mu.shape[0])
        return (
            self.post_mu[row_args, peak_arg_dist]
            - self.post_mu[row_args, valley_arg_dist]
        )

    def get_cardiac_costs(self) -> pd.DataFrame:
        """
        the total number of heartbeats spent during a specific phase"""
        costs = []
        # Get the window for each phase
        selected = self.selected_phases
        for phase, (phase_start, phase_end) in self.workout.iter_phases():
            if phase not in selected or phase.name in self.bad_phases:
                continue
            if self.time[0] > phase_start or self.time[-1] < phase_end:
                warnings.warn(
                    f"{self.session_id}: omitting incomplete {phase.name} cardiac cost",
                    stacklevel=2,
                )
                continue
            win = (self.time >= phase_start) & (self.time <= phase_end)
            # 2. Calculate the cost for every single sample (HR is in BPM, so we divide by 60)
            # This gives you a distribution of 2000 'Total Beats' values
            cardiac_costs_dist = (
                np.trapezoid(self.post_mu[:, win], self.time[win], axis=1) / 60
            )
            # costs.append((phase, MedianHdi.from_samples(cardiac_costs_dist)))
            (
                costs.append(
                    pd.DataFrame({"cc": cardiac_costs_dist}).assign(
                        interval=phase.name,
                        intensity=phase.intensity,
                        session_id=self.session_id,
                    )
                )
            )
        return pd.concat(costs)


@dataclass
class TreadmillReport:
    workout: WorkoutConfig
    sessions: list[TreadmillAnalytic]

    def __post_init__(self):
        if not self.sessions:
            raise ValueError("No sessions passed to report")

    @classmethod
    def from_folder(
        cls,
        workout: WorkoutConfig,
        directory: str | Path = "polar_data",
        metadata_path: str | Path = METADATA_PATH,
        load_cache: bool = True,
        skip_phases: tuple[str] = ONSET,
        knot_spacing=KNOT_SPACING_SEC,
    ):
        """Load every session of a workout type, fitting those without a cached fit.

        Sessions are described by the metadata file, which register_session.py writes. Those without an entry are left out.
        """
        registered = load_metadata(metadata_path)
        sessions = []
        for path in sorted(Path(directory).glob("*.[cC][sS][vV]")):
            match = re.search(
                r"^oo_dd_(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})$", path.stem
            )
            if not match:
                logger.warning("cannot parse %s. skipping ...", path)
                continue
            stamp = match.group(1)
            stamp_dt = datetime.strptime(stamp, "%Y-%m-%d_%H-%M-%S")
            metadata = registered.get(path.stem)
            if metadata is None:
                logger.warning(
                    "%s is not registered in %s. skipping ...", path, metadata_path
                )
                continue
            if metadata.exclude:
                logger.info("%s is excluded: %s. skipping ...", path, metadata.note)
                continue
            if workout.name != metadata.workout.name:
                logger.info(
                    "workout for %s = %s. Filtering for %s. skipping ...",
                    path,
                    metadata.workout.name,
                    workout.name,
                )
                continue

            analytic = TreadmillAnalytic.from_polar_file(
                path,
                stamp_dt.strftime("%Y-%m-%d %H:%M:%S"),
                skip_phases,
                metadata,
                load_cache=load_cache,
                knot_spacing=knot_spacing,
            )
            sessions.append(analytic)
        return cls(workout, sessions)

    @property
    def selected_phases(self):
        return self.sessions[0].selected_phases

    def skipping(self, *phases: str):
        """The same fits, comparing every phase except these. Without arguments, compare the full workout."""
        self.workout.phases_except(phases)
        return TreadmillReport(
            self.workout, [replace(s, skip_phases=phases) for s in self.sessions]
        )

    def recovery_samples(self):
        rows = []
        for session in self.sessions:
            for phase, values in session.acceleration_samples():
                if phase.intensity != "cooldown":
                    intensity = (
                        "onset"
                        if phase == session.workout.phases[0]
                        else phase.intensity
                    )
                    rows.append(
                        pd.DataFrame(
                            {
                                "session_id": session.session_id,
                                "interval": phase.name,
                                "intensity": intensity,
                                "value": values,
                            }
                        )
                    )
            recovery = session.hrr60_samples()
            if recovery is not None:
                rows.append(
                    pd.DataFrame(
                        {
                            "session_id": session.session_id,
                            "interval": "HRR60",
                            "intensity": "cooldown",
                            "value": recovery,
                        }
                    )
                )
        return pd.concat(rows, ignore_index=True)
