import unittest
import warnings

import numpy as np

from interval_runs_analysis.sessions import read_session
from interval_runs_analysis.workout import l2h2_4x4, l3h1_4x4, xtrainer_4x4

from .support import (
    LENGTH,
    PolarTestCase,
    known_session,
    make_report,
    make_session,
    signal,
)


class ReadingTests(PolarTestCase):
    def test_alignment(self):
        time, hr = read_session(self.path, self.workout, recording_offset_sec=-5)
        np.testing.assert_array_equal(hr, self.hr)
        np.testing.assert_array_equal(time, np.arange(LENGTH) - 5)

    def test_missing_edge_readings_keep_workout_time(self):
        self.hr[:20] = self.hr[-10:] = np.nan
        time, hr = read_session(
            self.write(self.hr), self.workout, recording_offset_sec=5
        )
        np.testing.assert_array_equal(time, np.arange(25, LENGTH - 5))
        np.testing.assert_array_equal(hr, self.hr[20:-10])

    def test_gaps_are_rejected(self):
        with (
            self.subTest("missing second"),
            self.assertRaisesRegex(ValueError, "without gaps"),
        ):
            read_session(
                self.write(
                    np.delete(self.hr, 5), seconds=np.delete(np.arange(LENGTH), 5)
                ),
                self.workout,
                0,
            )
        self.hr[500] = np.nan
        with (
            self.subTest("missing reading"),
            self.assertRaisesRegex(ValueError, "missing HR"),
        ):
            read_session(self.write(self.hr), self.workout, 0)

    def test_recordings_that_do_not_fit_the_workout_are_rejected(self):
        first_sprint_end = l3h1_4x4.get_windows("high")[0][1]
        cooldown_start = l3h1_4x4.get_cooldown_window()[0]
        for name, workout, offset in [
            ("longer workout", xtrainer_4x4, 0),
            ("starts after S1", l3h1_4x4, first_sprint_end + 1),
            ("ends before cooldown", l3h1_4x4, cooldown_start - LENGTH),
        ]:
            with (
                self.subTest(name),
                self.assertRaisesRegex(
                    ValueError, "check workout and recording offset"
                ),
            ):
                read_session(self.path, workout, offset)


class LoadingTests(PolarTestCase):
    def test_fit_is_cached_and_stale_inputs_are_rejected(self):
        first, cached = self.load().sessions[0], self.load().sessions[0]
        np.testing.assert_array_equal(first.post_mu, cached.post_mu)
        with self.assertRaisesRegex(ValueError, "knot settings"):
            self.load(knot_spacing=30)
        self.hr[0] += 1
        self.write(self.hr)
        with self.assertRaisesRegex(ValueError, "observations differ"):
            self.load()
        self.fit.assert_called_once()

    def test_fitting_in_memory_neither_writes_nor_reads_the_cache(self):
        self.load(load_cache=False)
        self.assertEqual(list(self.root.glob("*.nc")), [])
        self.load()
        self.load(load_cache=False)
        self.assertEqual(self.fit.call_count, 3)

    def test_views_share_fit_and_physical_clock(self):
        report = self.load({"recording_offset_sec": -10})
        full = report.skipping()
        self.assertIs(report.sessions[0].model, full.sessions[0].model)
        self.assertEqual(
            (report.selected_phases[0].name, full.selected_phases[0].name), ("S1", "R1")
        )
        for view in (full, report):
            session = view.sessions[0]
            self.assertEqual(
                (session.model.time_sec[0], session.model.knots[0, 0]), (0, 0)
            )
            np.testing.assert_array_equal(session.time, np.arange(LENGTH) - 10)
            self.assertEqual(
                (session.knots[0, 0], session.knots[-1, 0]), (-10, LENGTH - 11)
            )
        self.fit.assert_called_once()

    def test_only_sessions_of_the_workout_are_loaded(self):
        self.write(self.hr, "2027-01-02_12-00-00")
        self.register("2027-01-02_12-00-00")
        options = {"workout": l2h2_4x4}
        self.assertEqual(
            [s.session_id for s in self.load(options).sessions], ["2027-01-02 12:00:00"]
        )
        self.assertEqual(
            [s.session_id for s in self.load(options, workout=l2h2_4x4).sessions],
            ["2027-01-01 12:00:00"],
        )
        with self.assertRaisesRegex(ValueError, "No sessions"):
            self.load(workout=l2h2_4x4)

    def test_sessions_on_the_same_day_are_labeled_by_time(self):
        self.write(self.hr, "2027-01-01_18-30-00")
        self.register("2027-01-01_18-30-00")
        self.assertEqual(
            [s.session_id for s in self.load().sessions],
            ["2027-01-01 12:00:00", "2027-01-01 18:30:00"],
        )

    def test_jumps_warn_until_bad_phases_are_marked(self):
        self.hr[130:] += 40
        self.write(self.hr)
        with self.assertWarnsRegex(UserWarning, "jumps.*at 130s"):
            self.assertEqual(len(self.load().sessions), 1)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            self.load({"bad_phases": ("R1",)})

    def test_unregistered_and_excluded_recordings_are_left_out(self):
        self.write(self.hr, "2027-01-02_12-00-00")
        self.write(self.hr, "2027-01-03_12-00-00")
        self.register(
            "2027-01-03_12-00-00", recording_offset_sec=None, exclude=True, note="noisy"
        )
        with self.assertLogs("interval_runs_analysis.sessions", "INFO") as logs:
            sessions = self.load().sessions
        self.assertEqual([s.session_id for s in sessions], ["2027-01-01 12:00:00"])
        unregistered, excluded = logs.records
        self.assertEqual(unregistered.levelname, "WARNING")
        self.assertIn("2027-01-02_12-00-00", unregistered.getMessage())
        self.assertIn("noisy", excluded.getMessage())


class MeasureTests(unittest.TestCase):
    def peaks(self, session):
        return {
            phase.name: peak.median for phase, peak in session.get_acceleration_peaks()
        }

    def test_punches(self):
        session = known_session(first=5, last=3)
        self.assertEqual(
            [stat.median for stat in session.get_first_last_punch()], [5, 3]
        )

    def test_punch_ignores_rises_outside_the_sprint(self):
        session = make_session(
            signal({}, 120), signal({130: 9, 200: 2, 245: 8}), skip_phases=()
        )
        self.assertEqual(self.peaks(session)["S1"], 2)
        self.assertEqual(self.peaks(session)["R1"], 9)

    def test_punch_uses_workout_time(self):
        for start_sec, expected in [(0, 4), (10, 4), (60, 0)]:
            with self.subTest(start_sec=start_sec):
                session = make_session(
                    signal({}, 120), signal({185: 4}), start_sec=start_sec
                )
                self.assertEqual(self.peaks(session)["S1"], expected)

    def test_recovery_is_the_steepest_fall(self):
        session = make_session(signal({}, 120), signal({300: -2, 320: -4, 340: 6}))
        self.assertEqual(self.peaks(session)["R2"], -4)

    def test_bad_phases_leave_gaps(self):
        session = known_session(last=3, bad_phases=("S1",))
        first, last = session.get_first_last_punch()
        self.assertTrue(np.isnan(first.median))
        self.assertEqual(last.median, 3)
        self.assertNotIn("S1", self.peaks(session))
        self.assertNotIn("S1", session.get_cardiac_costs().interval.values)
        self.assertIsNotNone(session.hrr60_samples())

    def test_hrr60(self):
        for skip_phases in [(), ("R1",)]:
            with self.subTest(skip_phases=skip_phases):
                self.assertAlmostEqual(
                    known_session(hrr60=30, skip_phases=skip_phases)
                    .get_hrr60()[1]
                    .median,
                    30,
                )

    def test_hrr60_needs_last_sprint_and_cooldown(self):
        for options in [
            {"bad_phases": ("S4",)},
            {"bad_phases": ("Cd",)},
            {"skip_phases": ("Cd",)},
        ]:
            with self.subTest(options):
                session = known_session(**options)
                self.assertIsNone(session.hrr60_samples())
                self.assertTrue(np.isnan(session.get_hrr60()[1].median))

    def test_hrr60_needs_sixty_seconds_after_the_peak(self):
        session = make_session(170 - np.abs(np.arange(1000) - 960) / 2)
        with self.assertWarnsRegex(UserWarning, "insufficient recovery"):
            self.assertIsNone(session.hrr60_samples())

    def test_cardiac_cost_counts_beats(self):
        costs = (
            make_session(signal({}, 120), skip_phases=())
            .get_cardiac_costs()
            .groupby("interval")
            .cc.mean()
        )
        np.testing.assert_allclose(costs[["R1", "S1", "Cd"]], [360, 120, 240])

    def test_cardiac_cost_leaves_out_skipped_phases(self):
        costs = make_session(
            signal({}, 120), skip_phases=("R1", "Cd")
        ).get_cardiac_costs()
        self.assertEqual(
            list(costs.interval.unique()), ["S1", "R2", "S2", "R3", "S3", "R4", "S4"]
        )

    def test_cardiac_cost_leaves_out_incomplete_phases(self):
        session = make_session(
            signal({}, 120, length=1000), skip_phases=(), start_sec=10
        )
        with self.assertWarnsRegex(UserWarning, "omitting incomplete"):
            intervals = session.get_cardiac_costs().interval.unique()
        self.assertEqual(list(intervals), ["S1", "R2", "S2", "R3", "S3", "R4", "S4"])

    def test_recovery_samples(self):
        sessions = [
            known_session(skip_phases=()),
            known_session(skip_phases=(), session_id="2027-01-02", bad_phases=("S4",)),
        ]
        samples = make_report(*sessions).recovery_samples()
        complete, partial = (
            samples[samples.session_id == s.session_id].groupby("interval")
            for s in sessions
        )
        names = ["R1", "S1", "R2", "HRR60"]
        self.assertEqual(
            complete.intensity.first()[names].tolist(),
            ["onset", "high", "low", "cooldown"],
        )
        np.testing.assert_allclose(
            complete.value.mean()[names], [0, 5, -2, 30], atol=1e-9
        )
        self.assertNotIn("Cd", complete.groups)
        self.assertEqual(set(complete.groups) - set(partial.groups), {"S4", "HRR60"})
