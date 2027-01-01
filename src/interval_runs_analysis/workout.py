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
            if phase.intensity == "cooldown":
                return (current_time, current_time + 60)
            current_time += phase.duration_sec
        raise ValueError("No cooldown phase defined in config.")

    def phases_except(self, names: tuple[str]) -> list[WorkoutPhase]:
        if unknown := set(names) - {phase.name for phase in self.phases}:
            raise ValueError(f"{self.name} has no phases named {sorted(unknown)}")
        phases = [phase for phase in self.phases if phase.name not in names]
        if not any(phase.intensity == "high" for phase in phases):
            raise ValueError("Keep at least one sprint")
        return phases


l3h1_4x4 = WorkoutConfig(
    [
        WorkoutPhase("R1", 180, "low"),
        WorkoutPhase("S1", 60, "high"),
        WorkoutPhase("R2", 180, "low"),
        WorkoutPhase("S2", 60, "high"),
        WorkoutPhase("R3", 180, "low"),
        WorkoutPhase("S3", 60, "high"),
        WorkoutPhase("R4", 180, "low"),
        WorkoutPhase("S4", 60, "high"),
        WorkoutPhase("Cd", 120, "cooldown"),
    ],
    "l3h1_4x4",
)

l2h2_4x4 = WorkoutConfig(
    [
        WorkoutPhase("R1", 120, "low"),
        WorkoutPhase("S1", 120, "high"),
        WorkoutPhase("R2", 120, "low"),
        WorkoutPhase("S2", 120, "high"),
        WorkoutPhase("R3", 120, "low"),
        WorkoutPhase("S3", 120, "high"),
        WorkoutPhase("R4", 120, "low"),
        WorkoutPhase("S4", 120, "high"),
        WorkoutPhase("Cd", 120, "cooldown"),
    ],
    "l2h2_4x4",
)

xtrainer_4x4 = WorkoutConfig(
    [
        WorkoutPhase("R1", 180, "low"),
        WorkoutPhase("S1", 180, "high"),
        WorkoutPhase("R2", 180, "low"),
        WorkoutPhase("S2", 180, "high"),
        WorkoutPhase("R3", 180, "low"),
        WorkoutPhase("S3", 180, "high"),
        WorkoutPhase("R4", 180, "low"),
        WorkoutPhase("S4", 180, "high"),
        WorkoutPhase("Cd", 120, "cooldown"),
    ],
    "xtrainer_4x4",
)

WORKOUTS = {workout.name: workout for workout in (l3h1_4x4, l2h2_4x4, xtrainer_4x4)}

# Your current specific workout: 3 reps of (3m low, 1m high) + 2m cooldown
standard_3x4 = l3h1_4x4
