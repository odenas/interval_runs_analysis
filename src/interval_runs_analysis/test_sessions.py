import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import arviz as az
import numpy as np
import pandas as pd

from interval_runs_analysis.cardiac_cost import CardiacCostCharts
from interval_runs_analysis.sessions import SESSION_OPTIONS, TreadmillReport, discover_sessions, read_session
from interval_runs_analysis.workout import (
    AnalysisConfig,
    full_workout,
    l2h2_4x4,
    l3h1_4x4,
    repeated_efforts,
    xtrainer_4x4,
)


class SessionTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.stamp = '2027-01-01_12-00-00'
        self.path = self.root / f'polar_{self.stamp}.csv'
        self.hr = np.abs(np.arange(1100) % 40 - 20) + 110
        self.data = pd.DataFrame({'Time': pd.to_timedelta(np.arange(1100), unit='s'), 'HR (bpm)': self.hr})
        self.save()

    def save(self):
        self.path.write_text('Name\nTest\n' + self.data.to_csv(index=False))

    def set_options(self, options):
        patcher = patch.dict(SESSION_OPTIONS, {self.stamp: options})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_discovery_and_alignment(self):
        path, options = discover_sessions(self.root)[self.stamp]
        self.assertEqual(options, {})
        time, hr = read_session(path, recording_offset_sec=-5)
        np.testing.assert_array_equal(hr, self.hr)
        np.testing.assert_array_equal(time, np.arange(1100) - 5)
        self.set_options(None)
        self.assertEqual(discover_sessions(self.root), {})

    def test_physical_windows_and_selection(self):
        for workout, duration in [(l3h1_4x4, 1080), (l2h2_4x4, 1080), (xtrainer_4x4, 1560)]:
            self.assertEqual(workout.total_duration, duration)
            self.assertEqual(workout.get_cooldown_window()[0], duration - 120)
            self.assertEqual([p.name for p in repeated_efforts.selected_phases(workout)],
                             ['S1', 'R2', 'S2', 'R3', 'S3', 'R4', 'S4', 'Cd'])
            self.assertEqual(AnalysisConfig(exclude_initial_reps=1).selected_phases(workout), workout.phases[2:])
            self.assertEqual(full_workout.selected_phases(workout), workout.phases)
            with self.assertRaises(ValueError):
                AnalysisConfig(4).selected_phases(workout)

    @patch('interval_runs_analysis.bspline_model.fit_bayesian_spline')
    def test_analysis_reuses_fit_and_physical_clock(self, fit):
        t = np.arange(len(self.hr)) - 10
        mu = np.broadcast_to(170 - np.abs(t - 960) / 2, (2, 500, len(t)))
        accel = np.broadcast_to(np.where(t == 30, 5., -1.), mu.shape)
        fit.return_value = az.from_dict({'posterior': {'mu': mu, 'accel': accel, 'w': np.ones((2, 500, 31))},
                                         'observed_data': {'obs': self.hr}})
        self.set_options({'recording_offset_sec': -10})
        report = TreadmillReport.load(directory=self.root)
        full = report.with_analysis(full_workout)
        self.assertIs(report.sessions[0].model, full.sessions[0].model)
        for view in (full, report):
            self.assertEqual(view.sessions[0].model.time_sec[0], 0)
            self.assertEqual(view.sessions[0].model.knots[0, 0], 0)
            np.testing.assert_array_equal(view.sessions[0].time, t)
            self.assertEqual(view.sessions[0].knots[0, 0], -10)
            self.assertEqual(view.sessions[0].knots[-1, 0], t[-1])
        self.assertEqual(full.sessions[0].get_acceleration_peaks()[0][1].median, 5)
        self.assertEqual(report.sessions[0].get_acceleration_peaks()[0][1].median, -1)
        for view in (full, report):
            self.assertEqual(view.sessions[0].get_hrr60()[1].median, 30)
        charts = CardiacCostCharts(report)
        self.assertEqual(charts.history().data[0].name, 'R2')
        differences = [t.name for t in charts.differences().data]
        self.assertIn('R4 − R2', differences)
        self.assertIn('S4 − S1', differences)
        self.assertEqual(charts.heatmap().data[0].x[0], 'S1')
        self.assertAlmostEqual(charts.stats['S4'][0, 0], 155)
        no_cd = report.with_analysis(AnalysisConfig(include_cooldown=False))
        self.assertIsNone(no_cd.sessions[0].hrr60_samples())
        self.assertNotIn('Cd', no_cd.sessions[0].get_cardiac_costs().interval.values)
        fit.assert_called_once()

    @patch('interval_runs_analysis.bspline_model.fit_bayesian_spline')
    def test_punch_ignores_rises_outside_the_sprint(self, fit):
        t = np.arange(len(self.hr))
        accel = np.select([t == 130, t == 200, t == 245], [9., 2., 8.], 0.)
        fit.return_value = az.from_dict({'posterior': {'mu': np.broadcast_to(self.hr, (2, 500, len(t))),
                                                       'accel': np.broadcast_to(accel, (2, 500, len(t)))},
                                         'observed_data': {'obs': self.hr}})
        phase, peak = TreadmillReport.load(directory=self.root).sessions[0].get_acceleration_peaks()[0]
        self.assertEqual((phase.name, peak.median), ('S1', 2))

    @patch('interval_runs_analysis.bspline_model.fit_bayesian_spline')
    def test_jumps_warn_and_bad_phases_leave_gaps(self, fit):
        self.data.loc[130:, 'HR (bpm)'] += 40
        self.save()
        hr = self.data['HR (bpm)'].to_numpy()
        values = np.broadcast_to(hr, (2, 500, len(hr)))
        fit.return_value = az.from_dict({'posterior': {'mu': values, 'accel': values}, 'observed_data': {'obs': hr}})
        with self.assertWarnsRegex(UserWarning, 'jumps.*at 130s'):
            self.assertEqual(len(TreadmillReport.load(directory=self.root, load_cache=False).sessions), 1)

        def marked(*phases):
            self.set_options({'bad_phases': phases})
            return TreadmillReport.load(directory=self.root, load_cache=False)

        report = marked('S1').with_analysis(full_workout)
        session = report.sessions[0]
        self.assertNotIn('S1', [phase.name for phase, _ in session.get_acceleration_peaks()])
        first, last = session.get_first_last_punch()
        self.assertTrue(np.isnan(first.median))
        self.assertTrue(np.isfinite(last.median))
        self.assertTrue(np.isnan(CardiacCostCharts(report).stats['S1'][0, 0]))
        self.assertIsNotNone(session.hrr60_samples())
        self.assertIsNone(marked('S4').sessions[0].hrr60_samples())
        with self.assertRaisesRegex(ValueError, 'unknown bad_phases'):
            marked('S9')

    def test_misspelled_options_are_rejected(self):
        self.set_options({'bad_phase': ('S1',)})
        with self.assertRaisesRegex(TypeError, 'bad_phase'):
            TreadmillReport.load(directory=self.root)

    def test_start_includes_missing_first_readings(self):
        self.data['HR (bpm)'] = self.data['HR (bpm)'].astype(float)
        self.data.loc[:19, 'HR (bpm)'] = np.nan
        self.save()
        self.assertEqual(read_session(self.path, recording_offset_sec=5)[0][0], 25)

    def test_missing_second(self):
        self.data = self.data.drop(5)
        self.save()
        with self.assertRaisesRegex(ValueError, 'without gaps'):
            read_session(self.path)

    @patch('interval_runs_analysis.bspline_model.fit_bayesian_spline')
    def test_new_cache_and_stale_inputs(self, fit):
        mu = np.broadcast_to(self.hr, (2, 500, len(self.hr)))
        fit.return_value = az.from_dict({'posterior': {'mu': mu, 'accel': mu, 'w': np.ones((2, 500, 25))},
                                         'observed_data': {'obs': self.hr}})
        first = TreadmillReport.load(directory=self.root).sessions[0]
        cached = TreadmillReport.load(directory=self.root).sessions[0]
        np.testing.assert_array_equal(first.post_mu, cached.post_mu)
        with self.assertRaisesRegex(ValueError, 'knot settings'):
            TreadmillReport.load(directory=self.root, knot_spacing=30)
        self.data.loc[0, 'HR (bpm)'] += 1
        self.save()
        with self.assertRaisesRegex(ValueError, 'observations differ'):
            TreadmillReport.load(directory=self.root)
        fit.assert_called_once()


class CardiacCostTests(unittest.TestCase):
    def setUp(self):
        sessions = []
        for day in (1, 2):
            session = Mock(session_id=f'2026-01-0{day}')
            session.get_cardiac_costs.return_value = pd.concat([
                pd.DataFrame({'session_id': session.session_id, 'interval': p.name,
                                  'cc': 300 + np.arange(21) + day * 20 + i * 5})
                for i, p in enumerate(l3h1_4x4.phases) if day == 2 or p.name != 'Cd'])
            sessions.append(session)
        self.charts = CardiacCostCharts(Mock(sessions=sessions, selected_phases=l3h1_4x4.phases))

    def test_paired_differences(self):
        traces = {t.name: t for t in self.charts.differences().data}
        np.testing.assert_allclose(traces['R3 − R1'].y, [20, 20])
        np.testing.assert_allclose(traces['R3 − R1'].customdata, [[20, 20], [20, 20]])
        np.testing.assert_allclose(traces['R3 − R2'].y, [10, 10])

    def test_units_and_missing_cooldown(self):
        history = self.charts.history()
        bpm = history.layout.updatemenus[2].buttons[1].args[0]
        np.testing.assert_allclose(bpm['y'][0], np.array(history.data[0].y) / 3)
        self.assertTrue(np.isnan(history.data[-1].y[0]))
        median, average, baseline = self.charts.heatmap().data
        self.assertTrue(np.isnan(median.z[0, -1]))
        self.assertEqual(baseline.z[1, -1], 0)
        self.assertAlmostEqual(median.z[0, 0], 100 * (330 / 340 - 1))
        self.assertAlmostEqual(average.z[0, 0], 110)
