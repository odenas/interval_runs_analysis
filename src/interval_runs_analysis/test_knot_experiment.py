import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import arviz as az
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from interval_runs_analysis.knot_experiment import CURRENT, _score_fold, fitness_metrics, load_variants, log_density, loo

FIT = 'interval_runs_analysis.bspline_model.fit_bayesian_spline'


def fake_fit(hr, basis, n_samples):
    weights = np.broadcast_to(np.linalg.lstsq(basis, hr, rcond=None)[0], (2, n_samples // 2, basis.shape[1]))
    mu = weights @ basis.T
    return az.from_dict({'posterior': {'w': weights, 'mu': mu, 'accel': np.gradient(mu, axis=-1),
                                       'sigma': np.ones((2, n_samples // 2))}, 'observed_data': {'obs': hr}})


class KnotExperimentTests(unittest.TestCase):
    def test_log_density_matches_likelihood(self):
        values = log_density(np.array([150., 152.]), np.array([[150., 150.]]), np.array([2.]))
        np.testing.assert_allclose(values, [student_t.logpdf([0, 1], df=4) - np.log(2)])

    @patch(FIT, side_effect=fake_fit)
    def test_hidden_blocks_are_not_used_for_fitting(self, fit):
        time = np.arange(100)
        basis = np.column_stack([np.ones(100), time])
        hr = 120. + time
        blocks = time // 20
        hr[blocks == 1] += 50
        score = _score_fold(hr, basis, blocks, 1, 5, 1000)
        self.assertEqual(len(fit.call_args.args[0]), 80)
        self.assertEqual(score.block.unique().tolist(), [1])
        self.assertAlmostEqual(score.abs_error.sum(), 50 * 20)
        self.assertAlmostEqual(score.elpd.sum(), 20 * student_t.logpdf(50, df=4))

    @patch(FIT, side_effect=fake_fit)
    def test_variants_keep_caches_apart_and_only_change_knots(self, fit):
        with TemporaryDirectory() as root:
            data, cache = Path(root) / 'data', Path(root) / 'cache'
            data.mkdir()
            seconds = np.arange(1100)
            frame = pd.DataFrame({'Time': pd.to_timedelta(seconds, unit='s'), 'HR (bpm)': 140 + seconds % 7})
            name = 'polar_2025-12-24_18-32-17'
            (data / f'{name}.csv').write_text('Name\nTest\n' + frame.to_csv(index=False))
            reports = load_variants({'2025-12-24_18-32-17': {'recording_offset_sec': 110}}, (30, 60), directory=data, cache=cache)
            self.assertEqual([p.name for p in data.glob('*.nc')], [f'{name}.nc'])
            self.assertTrue((cache / '30s' / f'{name}.nc').exists())
            for variant, spacing in [(CURRENT, 40), ('30s', 30), ('60s', 60)]:
                session = reports[variant].sessions[0]
                self.assertEqual(session.start_sec, 110)
                self.assertEqual(np.diff(session.knots.ravel())[0], spacing)
            metrics = fitness_metrics(reports[CURRENT]).set_index('metric')['median']
            self.assertAlmostEqual(metrics['Recovery BPM'], 143, delta=1)

    def test_loo_uses_pointwise_likelihood(self):
        rng = np.random.default_rng(0)
        hr = rng.standard_t(4, 50) + 140
        trace = az.from_dict({'posterior': {'mu': np.full((2, 500, 50), 140.) + rng.normal(0, .1, (2, 500, 1)),
                                            'sigma': np.ones((2, 500))}, 'observed_data': {'obs': hr}})
        result = loo(SimpleNamespace(model=SimpleNamespace(trace=trace, hr=hr)))
        self.assertAlmostEqual(result.elpd, student_t.logpdf(hr - 140, df=4).sum(), delta=1)
        self.assertNotIn('log_likelihood', trace.children)


if __name__ == '__main__':
    unittest.main()
