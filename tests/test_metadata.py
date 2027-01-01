import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from interval_runs_analysis.metadata import load_metadata, save_metadata
from interval_runs_analysis.workout import l2h2_4x4

from .support import make_metadata


class MetadataTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "metadata.json"

    def test_saving_keeps_other_sessions(self):
        a, b = (self.path.with_name(name) for name in ("a.csv", "b.csv"))
        a.touch()
        b.touch()
        first = make_metadata(
            workout=l2h2_4x4,
            recording_offset_sec=-5,
            bad_phases=("S1",),
            note="é",
            polar_data_path=a,
        )
        unknown = make_metadata(
            recording_offset_sec=None, exclude=True, polar_data_path=b
        )
        save_metadata(make_metadata(polar_data_path=b), self.path)
        save_metadata(first, self.path)
        save_metadata(unknown, self.path)
        self.assertEqual(load_metadata(self.path), {"a": first, "b": unknown})
        self.assertEqual(list(json.loads(self.path.read_text())), ["a", "b"])

    def test_every_field_is_required(self):
        entry = make_metadata().to_json()
        for name in entry:
            self.path.write_text(
                json.dumps({"a": {k: v for k, v in entry.items() if k != name}})
            )
            with (
                self.subTest(name),
                self.assertRaisesRegex(ValueError, f"a: missing.*{name}"),
            ):
                load_metadata(self.path)

    def test_invalid_entries_are_rejected(self):
        for change, message in [
            ({"bad_phase": []}, "unknown fields"),
            ({"workout": "5k"}, "unknown workout"),
            ({"bad_phases": "S1"}, "must be a list"),
        ]:
            self.path.write_text(json.dumps({"a": make_metadata().to_json() | change}))
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                load_metadata(self.path)
