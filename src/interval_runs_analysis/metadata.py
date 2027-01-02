"""Facts about each session that its CSV does not contain, stored in one JSON file and keyed by the stem of the CSV."""

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from .workout import WORKOUTS, WorkoutConfig

METADATA_PATH = "polar_data_metadata.json"


@dataclass(frozen=True)
class SessionMetadata:
    """Every field is required, here and in the JSON file, so that nothing about a session is assumed."""

    workout: WorkoutConfig
    recording_offset_sec: int | None
    bad_phases: tuple[str, ...]  # phases with unusable readings
    exclude: bool
    note: str
    polar_data_path: Path

    def __post_init__(self):
        if not self.polar_data_path.exists():
            raise ValueError(f"Path to the CSV {self.polar_data_path} not found")

    @property
    def key(self):
        return self.polar_data_path.stem

    @classmethod
    def from_json(cls, entry: dict):
        names = {f.name for f in fields(cls)}
        if missing := names - entry.keys():
            raise ValueError(f"missing {sorted(missing)}")
        if unknown := entry.keys() - names:
            raise ValueError(f"unknown fields {sorted(unknown)}")
        if entry["workout"] not in WORKOUTS:
            raise ValueError(
                f"unknown workout {entry['workout']!r}, expected one of {list(WORKOUTS)}"
            )
        if not isinstance(entry["bad_phases"], list):
            raise ValueError("bad_phases must be a list")  # noqa: TRY004
        return cls(
            **{
                **entry,
                "workout": WORKOUTS[entry["workout"]],
                "bad_phases": tuple(entry["bad_phases"]),
                "polar_data_path": Path(entry["polar_data_path"])
            }
        )

    def to_json(self) -> dict:
        return {
            **asdict(self),
            "workout": self.workout.name,
            "bad_phases": list(self.bad_phases),
            "polar_data_path": str(self.polar_data_path),
        }


def load_metadata(path: str | Path = METADATA_PATH) -> dict[str, SessionMetadata]:
    sessions = {}
    for stem, entry in json.loads(Path(path).read_text()).items():
        try:
            sessions[stem] = SessionMetadata.from_json(entry)
        except ValueError as error:
            raise ValueError(f"{path}: {stem}: {error}") from error
    return sessions


def save_metadata(
    metadata: SessionMetadata, path: str | Path = METADATA_PATH
):
    """Add or replace the entry of one session."""
    path = Path(path)
    sessions = load_metadata(path) if path.exists() else {}
    sessions[metadata.key] = metadata
    entries = {stem: sessions[stem].to_json() for stem in sorted(sessions)}
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(entries, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)
    return path, metadata.to_json()
