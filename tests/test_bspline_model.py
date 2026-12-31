import logging
import unittest
from functools import partial
from unittest.mock import patch

import arviz as az
import numpy as np
import pymc as pm

from interval_runs_analysis.bspline_model import (
    RANDOM_SEED,
    BsplineModel,
    MedianHdi,
    fit_bayesian_spline,
)

from .support import FitTestCase

TIME = np.arange(100)
HR = 120. + TIME / 2
KNOTS = [0, 40, 80, 99]


class MedianHdiTests(unittest.TestCase):
    """Exponential draws, whose HDI starts at 0 and differs from the equal-tailed interval."""

    DRAWS = -np.log(1 - np.arange(1000) / 1000)
    SCALES = {'1d': np.array(1.), '2d': np.array([1., 10.])}  # one value, or one per second

    def test_known_values(self):
        for name, scale in self.SCALES.items():
            with self.subTest(name):
                stat = MedianHdi.from_samples(np.multiply.outer(self.DRAWS, scale))
                for value, expected in [(stat.median, np.log(2)), (stat.hdi_lower, 0), (stat.hdi_upper, -np.log(.11))]:
                    np.testing.assert_allclose(value, expected * scale, rtol=.01, atol=.01, strict=True)

    def test_hdi_has_the_format_of_arviz(self):
        for name, scale in self.SCALES.items():
            with self.subTest(name):
                samples = np.multiply.outer(self.DRAWS, scale)
                expected = az.hdi(samples, prob=.5, axis=0)
                np.testing.assert_array_equal(MedianHdi.from_samples(samples, hdi_prob=.5).hdi, expected, strict=True)


class BsplineModelTests(FitTestCase):
    def model(self, hr=HR, load_cache=True):
        return BsplineModel(KNOTS, TIME, hr, load_cache=load_cache, cache_path=self.root / 'fit.nc')

    def test_basis(self):
        model = BsplineModel(KNOTS[::-1], TIME, HR)
        np.testing.assert_array_equal(model.knots, np.reshape(KNOTS, (-1, 1)))
        basis = model._spline_basis()
        self.assertEqual(basis.shape, (len(TIME), len(KNOTS) + 2))
        np.testing.assert_allclose(basis.sum(axis=1), 1)

    def test_cache_is_reused(self):
        first, cached = self.model(), self.model()
        self.fit.assert_called_once()
        np.testing.assert_array_equal(first.trace.posterior.mu, cached.trace.posterior.mu)

    def test_ignored_cache_is_replaced(self):
        self.model()
        self.model(hr=HR + 1, load_cache=False)
        self.assertEqual(self.fit.call_count, 2)
        self.model(hr=HR + 1)
        self.assertEqual(self.fit.call_count, 2)

    def test_stale_cache_is_rejected(self):
        self.model()
        with self.assertRaisesRegex(ValueError, 'observations differ'):
            self.model(hr=HR + 1)
        with self.assertRaisesRegex(ValueError, 'knot settings'):
            BsplineModel([0, 50, 99], TIME, HR, load_cache=True, cache_path=self.root / 'fit.nc')
        self.fit.assert_called_once()


class SamplingTests(unittest.TestCase):
    """The real model on a small problem. These are the only tests that sample."""

    @classmethod
    def setUpClass(cls):
        logger = logging.getLogger('pymc')
        cls.addClassCleanup(logger.setLevel, logger.level)
        logger.setLevel(logging.CRITICAL)
        patcher = patch('pymc.sample', partial(pm.sample, cores=1))  # starting a process per chain takes longer than sampling
        patcher.start()
        cls.addClassCleanup(patcher.stop)
        cls.hr = HR + np.random.default_rng(0).normal(0, .5, len(HR))
        cls.hr[50] += 40
        cls.posterior = BsplineModel(KNOTS, TIME, cls.hr, n_samples=200).trace.posterior

    def test_curve_is_recovered_despite_outlier(self):
        self.assertEqual(self.posterior.mu.shape, (2, 100, len(TIME)))
        np.testing.assert_allclose(self.posterior.mu.mean(('chain', 'draw')), HR, atol=1)
        self.assertLess(self.posterior.sigma.mean(), 1)

    def test_acceleration_is_slope_of_heart_rate(self):
        np.testing.assert_allclose(self.posterior.accel, np.gradient(self.posterior.mu.values, axis=-1), atol=1e-8)

    def test_sampling_is_seeded(self):
        with patch('pymc.sample') as sample:
            fit_bayesian_spline(self.hr, np.ones((len(self.hr), 1)), 200)
        self.assertEqual(sample.call_args.kwargs['random_seed'], RANDOM_SEED)
