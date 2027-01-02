import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from interval_runs_analysis.bspline_model import MedianHdi
from interval_runs_analysis.charts import CardiacCostCharts, recording_chart
from interval_runs_analysis.workout import l3h1_4x4

from .support import LENGTH, make_report, make_session


def rising_session(base, **options):
    """Heart rate rising by 1 BPM per minute, so that it averages base + 1.5 BPM in R1. Draws spread by 5 BPM."""
    return make_session(base + np.arange(LENGTH) / 60, spread=5, skip_phases=(), **options)


class CardiacCostTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.charts = CardiacCostCharts(make_report(
            rising_session(110, session_id='2027-01-02'),
            rising_session(100, session_id='2027-01-01', bad_phases=('Cd',))))

    def test_statistics_are_medians_and_hdis(self):
        draws = np.random.default_rng(0).exponential(size=1000)
        costs = pd.DataFrame({'session_id': 'a', 'interval': 'S1', 'cc': draws})
        session = SimpleNamespace(session_id='a', get_cardiac_costs=lambda: costs)
        stats = CardiacCostCharts(SimpleNamespace(sessions=[session], selected_phases=l3h1_4x4.phases[1:2])).stats['S1']
        expected = MedianHdi.from_samples(draws)
        np.testing.assert_array_equal(stats, [[expected.median, *expected.hdi]])

    def test_statistics_in_date_order(self):
        median, low, high = self.charts.stats['R1'].T
        np.testing.assert_allclose(median, [101.5 * 3, 111.5 * 3])
        np.testing.assert_allclose(high - low, .89 * 10 * 3, rtol=.01)

    def test_differences_are_paired_by_draw(self):
        np.testing.assert_allclose(self.charts._series('R3', 'R1'), [[24] * 3] * 2)

    def test_missing_phases_have_no_statistics(self):
        for stats in (self.charts.stats['Cd'], self.charts._series('Cd', 'R1'), self.charts._series('R1', 'Cd')):
            np.testing.assert_array_equal(np.isnan(stats), [[True] * 3, [False] * 3])

    def test_sessions_are_required(self):
        with self.assertRaisesRegex(ValueError, 'at least one session'):
            CardiacCostCharts(SimpleNamespace(sessions=[], selected_phases=[]))

    def test_units_and_missing_cooldown(self):
        history = self.charts.history()
        bpm = history.layout.updatemenus[2].buttons[1].args[0]
        np.testing.assert_allclose(bpm['y'][0], np.array(history.data[0].y) / 3)
        self.assertTrue(np.isnan(history.data[-1].y[0]))
        median, average, baseline = self.charts.heatmap().data
        self.assertTrue(np.isnan(median.z[0, -1]))
        self.assertEqual(baseline.z[1, -1], 0)
        self.assertAlmostEqual(median.z[0, 0], 100 * (101.5 / 106.5 - 1))
        self.assertAlmostEqual(average.z[0, 0], 101.5)


class RecordingChartTests(unittest.TestCase):
    def test_readings_are_shifted_and_jumps_marked(self):
        hr = np.full(100, 120.)
        hr[40:] += 30
        hr[60] = np.nan
        fig = recording_chart(np.arange(100), hr, l3h1_4x4, 10, ('S1',))
        readings, jumps = fig.data
        self.assertEqual((readings.x[0], list(jumps.x)), (10, [50]))
        shaded = {(shape.x0, shape.x1): shape.fillcolor for shape in fig.layout.shapes}
        self.assertEqual(shaded[180, 240], '#64748b')
        self.assertNotEqual(shaded[420, 480], '#64748b')
