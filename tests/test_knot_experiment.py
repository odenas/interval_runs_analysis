import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.stats import t as student_t

from interval_runs_analysis.knot_experiment import (
    CURRENT,
    _score_fold,
    block_cv,
    fitness_metrics,
    load_variants,
    log_density,
    loo,
)

from .support import (
    LENGTH,
    FitTestCase,
    PolarTestCase,
    known_session,
    make_report,
    make_session,
    posterior,
    signal,
)


def medians(report):
    return fitness_metrics(report).set_index('metric')['median']


class ScoringTests(FitTestCase):
    def test_log_density_matches_likelihood(self):
        values = log_density(np.array([150., 152.]), np.array([[150., 150.]]), np.array([2.]))
        np.testing.assert_allclose(values, [student_t.logpdf([0, 1], df=4) - np.log(2)])

    def test_hidden_blocks_are_not_used_for_fitting(self):
        time = np.arange(100)
        basis = np.column_stack([np.ones(100), time])
        hr = 120. + time
        blocks = time // 20
        hr[blocks == 1] += 50
        score = _score_fold(hr, basis, blocks, 1, 5, 1000)
        self.assertEqual(len(self.fit.call_args.args[0]), 80)
        self.assertEqual(score.block.unique().tolist(), [1])
        self.assertAlmostEqual(score.abs_error.sum(), 50 * 20)
        self.assertAlmostEqual(score.elpd.sum(), 20 * student_t.logpdf(50, df=4))

    @patch('interval_runs_analysis.knot_experiment.ProcessPoolExecutor', ThreadPoolExecutor)
    def test_block_cv_scores_each_reading_once_and_shares_fits(self):
        report = make_report(make_session(signal({}, 120)))
        scores = block_cv({'a': report, 'b': report}, block_sec=20, folds=2)
        self.assertEqual(self.fit.call_count, 2)
        for variant in 'ab':
            rows = scores[scores.variant == variant]
            self.assertEqual(rows.block.tolist(), list(range(LENGTH // 20)))
            self.assertEqual(rows.seconds.tolist(), [20] * (LENGTH // 20))

    def test_loo_uses_pointwise_likelihood(self):
        hr = np.random.default_rng(0).standard_t(4, 50) + 140
        trace = posterior(np.full(50, 140.), hr=hr, spread=.1)
        result = loo(SimpleNamespace(model=SimpleNamespace(trace=trace, hr=hr)))
        self.assertAlmostEqual(result.elpd, student_t.logpdf(hr - 140, df=4).sum(), delta=1)
        self.assertNotIn('log_likelihood', trace.children)


class VariantTests(PolarTestCase):
    def test_variants_keep_caches_apart_and_only_change_knots(self):
        self.write(140 + np.arange(LENGTH) % 7)
        cache = self.root / 'cache'
        self.register(recording_offset_sec=110)
        reports = load_variants((30, 60), directory=self.root, cache=cache, metadata_path=self.metadata_path)
        cached = self.path.with_suffix('.nc').name
        self.assertEqual([p.name for p in self.root.glob('*.nc')], [cached])
        self.assertTrue((cache / '30s' / cached).exists())
        for variant, spacing in [(CURRENT, 40), ('30s', 30), ('60s', 60)]:
            session = reports[variant].sessions[0]
            self.assertEqual(session.start_sec, 110)
            self.assertEqual(np.diff(session.knots.ravel())[0], spacing)
        self.assertAlmostEqual(medians(reports[CURRENT])['Recovery BPM'], 143, delta=1)


class FitnessMetricsTests(unittest.TestCase):
    def test_punches_and_recovery(self):
        metrics = medians(make_report(known_session(first=5, last=3, hrr60=30)))
        np.testing.assert_allclose(metrics[['First punch', 'Last punch', 'Last − first punch', 'HRR60']], [5, 3, -2, 30])

    def test_average_bpm_by_intensity(self):
        mu = signal({}, 120)
        for start in (180, 420, 660, 900):
            mu[start:start + 61] = 160
        metrics = medians(make_report(make_session(mu)))
        np.testing.assert_allclose(metrics[['Sprint BPM', 'Recovery BPM']], [160, 120], atol=.5)

    def test_unavailable_metrics_are_left_out(self):
        metrics = medians(make_report(known_session(bad_phases=('S1',))))
        self.assertNotIn('First punch', metrics)
        self.assertNotIn('Last − first punch', metrics)
        self.assertIn('Last punch', metrics)
