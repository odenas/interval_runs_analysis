import unittest
from dataclasses import replace

from interval_runs_analysis.sessions import ONSET
from interval_runs_analysis.workout import (
    l2h2_4x4,
    l3h1_4x4,
    xtrainer_4x4,
)

DURATIONS = [(l3h1_4x4, 1080), (l2h2_4x4, 1080), (xtrainer_4x4, 1560)]


class WorkoutTests(unittest.TestCase):
    def test_durations_and_cooldown(self):
        for workout, duration in DURATIONS:
            with self.subTest(workout.name):
                self.assertEqual(workout.total_duration, duration)
                self.assertEqual(workout.get_cooldown_window(), (duration - 120, duration - 60))

    def test_phases_have_no_gaps_or_overlaps(self):
        for workout, duration in DURATIONS:
            with self.subTest(workout.name):
                starts, ends = zip(*(window for _, window in workout.iter_phases()))
                self.assertEqual(starts, (0, *ends[:-1]))
                self.assertEqual(ends[-1], duration)

    def test_windows_by_intensity(self):
        for workout, duration in DURATIONS:
            with self.subTest(workout.name):
                low, high = (phase.duration_sec for phase in workout.phases[:2])
                starts = [i * (low + high) for i in range(4)]
                self.assertEqual(workout.get_windows('low'), [(start, start + low) for start in starts])
                self.assertEqual(workout.get_windows('high'), [(start + low, start + low + high) for start in starts])
                self.assertEqual(workout.get_windows('cooldown'), [(4 * (low + high), duration)])

    def test_cooldown_is_required(self):
        with self.assertRaisesRegex(ValueError, 'No cooldown'):
            replace(l3h1_4x4, phases=l3h1_4x4.phases[:-1]).get_cooldown_window()

    def test_phase_selection(self):
        for workout, _ in DURATIONS:
            with self.subTest(workout.name):
                self.assertEqual([p.name for p in workout.phases_except(ONSET)],
                                 ['S1', 'R2', 'S2', 'R3', 'S3', 'R4', 'S4', 'Cd'])
                self.assertEqual(workout.phases_except(('R1', 'S1')), workout.phases[2:])
                self.assertEqual(workout.phases_except(()), workout.phases)

    def test_invalid_selections_are_rejected(self):
        for workout, _ in DURATIONS:
            for names, message in [(('S1', 'S2', 'S3', 'S4'), 'sprint'), (('S5',), 'no phases named')]:
                with self.subTest(workout.name, names=names), self.assertRaisesRegex(ValueError, message):
                    workout.phases_except(names)
