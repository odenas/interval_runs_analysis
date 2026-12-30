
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

    def phases_except(self, names) -> list[WorkoutPhase]:
        if unknown := set(names) - {phase.name for phase in self.phases}:
            raise ValueError(f'{self.name} has no phases named {sorted(unknown)}')
        phases = [phase for phase in self.phases if phase.name not in names]
        if not any(phase.intensity == 'high' for phase in phases):
            raise ValueError('Keep at least one sprint')
        return phases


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
