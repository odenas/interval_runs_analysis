import re
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .bspline_model import BsplineModel, TreadmillAnalytic, TreadmillReport
from .workout import WorkoutConfig, l2h2_4x4, l3h1_4x4, repeated_efforts, xtrainer_4x4


KNOT_SPACING_SEC = 40
MAX_JUMP_BPM = 15  # clean recordings change by at most 9 BPM in one second


@dataclass(frozen=True)
class SessionOptions:
    """recording_offset_sec is the workout time at the first recorded sample.

    Sessions whose readings jump by more than max_jump_bpm in one second are left out.
    """
    workout: WorkoutConfig = l3h1_4x4
    recording_offset_sec: int = 0
    spacing: int = KNOT_SPACING_SEC
    knots: tuple[int, ...] = ()
    max_jump_bpm: float = MAX_JUMP_BPM


OVERRIDES = {
    '2025-12-24_18-32-17': SessionOptions(recording_offset_sec=110),
    '2026-01-05_16-54-37': None,
    '2026-01-15_16-59-15': SessionOptions(xtrainer_4x4),
    '2026-02-13_17-05-31': SessionOptions(l2h2_4x4),
    '2026-03-16_16-56-12': SessionOptions(l2h2_4x4),
    '2026-03-18_18-34-06': SessionOptions(l2h2_4x4),
    '2026-03-30_16-56-54': SessionOptions(l2h2_4x4),
    '2026-09-11_16-36-35': SessionOptions(l2h2_4x4),
}


def discover_sessions(directory='polar_data', overrides=None):
    options = OVERRIDES | (overrides or {})
    sessions = {}
    for path in Path(directory).glob('*.[cC][sS][vV]'):
        match = re.search(r'(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})$', path.stem)
        if not match:
            continue
        stamp = match.group(1)
        datetime.strptime(stamp, '%Y-%m-%d_%H-%M-%S')
        opt = options.get(stamp, SessionOptions())
        if opt is None:
            continue
        if stamp in sessions:
            raise ValueError(f'Duplicate Polar session: {stamp}')
        sessions[stamp] = (path, opt)
    return dict(sorted(sessions.items()))


def read_session(path, opt):
    data = pd.read_csv(path, skiprows=2, usecols=['Time', 'HR (bpm)'])
    seconds = pd.to_timedelta(data['Time']).dt.total_seconds().to_numpy()
    hr = data['HR (bpm)'].to_numpy(dtype=float)
    valid = np.flatnonzero(np.isfinite(hr))
    if len(valid) < 2 or not np.isfinite(hr[valid[0]:valid[-1]+1]).all():
        raise ValueError(f'{path}: check missing HR readings')
    if not np.all(np.diff(seconds) == 1):
        raise ValueError(f'{path}: expected one reading per second without gaps')
    time = seconds[valid] - seconds[0] + opt.recording_offset_sec
    hr = hr[valid]
    if time[-1] < opt.workout.get_cooldown_window()[0] or time[0] > opt.workout.get_windows('high')[0][1]:
        raise ValueError(f'{path}: check workout and recording offset')
    if opt.spacing <= 0:
        raise ValueError('Knot spacing must be positive')
    knots = opt.knots or sorted(set(range(0, len(time), opt.spacing)) | {len(time) - 1})
    return time, hr, np.asarray(knots).reshape(-1, 1) + time[0]


def load_report(workout=l3h1_4x4, directory='polar_data', overrides=None, load_cache=True, analysis=repeated_efforts):
    analysis.selected_phases(workout)
    selected = {stamp: (path, opt) for stamp, (path, opt) in discover_sessions(directory, overrides).items()
                if opt.workout == workout}
    if not selected:
        raise ValueError(f'No sessions for {workout.name} in {directory}')
    dates = [stamp[:10] for stamp in selected]
    sessions = []
    for stamp, (path, opt) in selected.items():
        time, hr, knots = read_session(path, opt)
        jumps = np.abs(np.diff(hr))
        if jumps.max() > opt.max_jump_bpm:
            warnings.warn(f'{stamp}: left out; heart rate jumps {jumps.max():.0f} BPM in one second '
                          f'at {time[jumps.argmax() + 1]:.0f}s', stacklevel=2)
            continue
        if stamp == '2026-09-11_16-36-35' and not opt.recording_offset_sec:
            warnings.warn(f'{stamp}: verify recording offset; last peak appears early', stacklevel=2)
        cache_path = path.with_suffix('.nc') if load_cache else None
        model = BsplineModel(knots - time[0], time - time[0], hr, load_cache=load_cache,
                             cache_path=cache_path)
        label = stamp[:10]
        if dates.count(label) > 1:
            label += ' ' + stamp[11:].replace('-', ':')
        sessions.append(TreadmillAnalytic(model, workout, label, time[0], analysis))
    if not sessions:
        raise ValueError(f'Every {workout.name} session in {directory} has heart rate jumps')
    return TreadmillReport(workout, sessions)
