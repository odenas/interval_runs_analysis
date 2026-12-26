
from dataclasses import dataclass


@dataclass(frozen=True)
class WorkoutPhase:
    name: str
    duration_sec: int
    intensity: str  # 'low', 'high', or 'cooldown'

@dataclass(frozen=True)
class WorkoutConfig:
    phases: list[WorkoutPhase]
    name: str

    @property
    def total_duration(self) -> int:
        return sum(p.duration_sec for p in self.phases)

    def iter_phases(self):
        current_time = 0
        for phase in self.phases:
            yield phase, (current_time, current_time + phase.duration_sec)
            current_time += phase.duration_sec

    def get_windows(self, intensity: str) -> list[tuple[int, int]]:
        """Calculates (start, end) timestamps for all intervals of given intensity."""
        windows = []
        for phase, (start, end) in self.iter_phases():
            if phase.intensity == intensity:
                windows.append((start, end))
        return windows

    def get_cooldown_window(self) -> tuple[int, int]:
        """Calculates the recovery window (start of cooldown to 60s in)."""
        current_time = 0
        for phase in self.phases:
            # We look for the start of the final 'cooldown' phase
            if phase.intensity == 'cooldown':
                return (current_time, current_time + 60)
            current_time += phase.duration_sec
        raise ValueError("No cooldown phase defined in config.")






@dataclass(frozen=True)
class AnalysisConfig:
    exclude_initial_reps: int = 0
    include_cooldown: bool = True
    exclude_onset: bool = True

    def selected_phases(self, workout: WorkoutConfig):
        starts = [i for i, p in enumerate(workout.phases) if p.intensity == 'low']
        if not 0 <= self.exclude_initial_reps < len(starts):
            raise ValueError('Select at least one repetition and exclude a nonnegative number')
        start = starts[self.exclude_initial_reps]
        if self.exclude_onset and self.exclude_initial_reps == 0:
            start += 1
        return [phase for phase in workout.phases[start:]
                if self.include_cooldown or phase.intensity != 'cooldown']


full_workout = AnalysisConfig(exclude_onset=False)
repeated_efforts = AnalysisConfig()


def _interval_workout(name, low, high):
    phases = []
    for i in range(1, 5):
        phases.extend([WorkoutPhase(f'R{i}', low, 'low'), WorkoutPhase(f'S{i}', high, 'high')])
    return WorkoutConfig(phases + [WorkoutPhase('Cd', 120, 'cooldown')], name)


l3h1_4x4 = _interval_workout('l3h1_4x4', 180, 60)
l2h2_4x4 = _interval_workout('l2h2_4x4', 120, 120)
xtrainer_4x4 = _interval_workout('xtrainer_4x4', 180, 180)

# Your current specific workout: 3 reps of (3m low, 1m high) + 2m cooldown
standard_3x4 = l3h1_4x4
