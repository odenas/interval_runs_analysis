"""Recordings, posteriors and sessions with known answers, shared by all tests."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import arviz as az
import numpy as np
import pandas as pd

from interval_runs_analysis.bspline_model import BsplineModel
from interval_runs_analysis.metadata import SessionMetadata, save_metadata
from interval_runs_analysis.sessions import (
    KNOT_SPACING_SEC,
    ONSET,
    TreadmillAnalytic,
    TreadmillReport,
)
from interval_runs_analysis.workout import l3h1_4x4

FIT = "interval_runs_analysis.bspline_model.fit_bayesian_spline"
STAMP = "2027-01-01_12-00-00"
LENGTH = 1100  # seconds, slightly longer than l3h1_4x4


def signal(values, base=0.0, length=LENGTH):
    """A constant signal, except at the given seconds."""
    result = np.full(length, float(base))
    for second, value in values.items():
        result[second] = value
    return result


def posterior(mu, accel=None, hr=None, spread=0.0, n_samples=BsplineModel.n_samples):
    """A trace whose draws lie evenly within spread of the given curves, which are therefore their mean and median."""
    offsets = np.linspace(-spread, spread, n_samples).reshape(2, -1, 1)
    accel = np.zeros(len(mu)) if accel is None else accel
    return az.from_dict(
        {
            "posterior": {
                "mu": mu + offsets,
                "accel": accel + offsets,
                "sigma": np.ones(offsets.shape[:2]),
            },
            "observed_data": {"obs": mu if hr is None else hr},
        }
    )


def fake_fit(hr, basis, n_samples):
    """Least squares in place of sampling, with identical draws."""
    weights = np.broadcast_to(
        np.linalg.lstsq(basis, hr, rcond=None)[0], (2, n_samples // 2, basis.shape[1])
    )
    mu = weights @ basis.T
    return az.from_dict(
        {
            "posterior": {
                "w": weights,
                "mu": mu,
                "accel": np.gradient(mu, axis=-1),
                "sigma": np.ones(weights.shape[:2]),
            },
            "observed_data": {"obs": hr},
        }
    )


def make_session(
    mu,
    accel=None,
    *,
    spread=0.0,
    session_id="2027-01-01",
    workout=l3h1_4x4,
    skip_phases=ONSET,
    start_sec=0,
    bad_phases=(),
):
    """A session with the given heart rate and acceleration curves, one value per second."""
    knots = sorted({*range(0, len(mu), KNOT_SPACING_SEC), len(mu) - 1})
    with patch(FIT, return_value=posterior(mu, accel, spread=spread)):
        model = BsplineModel(knots, np.arange(len(mu)), mu)
    return TreadmillAnalytic(
        session_id, model, workout, skip_phases, start_sec, bad_phases
    )


def known_session(first=5.0, last=3.0, hrr60=30.0, recovery=-2.0, **options):
    """An l3h1_4x4 session with the given S1 and S4 punches, HRR60 and R2 recovery. Other accelerations are zero."""
    mu = 170 - np.abs(np.arange(LENGTH) - 960) * hrr60 / 60
    return make_session(mu, signal({200: first, 930: last, 300: recovery}), **options)


def make_report(*sessions):
    return TreadmillReport(sessions[0].workout, list(sessions))


def make_metadata(**options):
    """Metadata of an ordinary l3h1_4x4 session, except for the given fields."""
    fields = {
        "workout": l3h1_4x4,
        "recording_offset_sec": 0,
        "bad_phases": (),
        "exclude": False,
        "note": "",
        "polar_data_path": Path(__file__),  # any file that exists
    }
    return SessionMetadata(**fields | options)


class FitTestCase(unittest.TestCase):
    """Provides a temporary directory, and self.fit in place of sampling."""

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        patcher = patch(FIT, side_effect=fake_fit)
        self.fit = patcher.start()
        self.addCleanup(patcher.stop)


class PolarTestCase(FitTestCase):
    """Also provides a recording, self.path, with the readings self.hr."""

    def setUp(self):
        super().setUp()
        self.hr = np.abs(np.arange(LENGTH) % 40 - 20) + 110.0
        self.path = self.write(self.hr)
        self.workout = l3h1_4x4
        self.metadata_path = self.root / "metadata.json"

    def write(self, hr, stamp=STAMP, seconds=None, suffix=".csv"):
        path = self.root / f"oo_dd_{stamp}{suffix}"
        seconds = np.arange(len(hr)) if seconds is None else seconds
        rows = pd.DataFrame(
            {"Time": pd.to_timedelta(seconds, unit="s"), "HR (bpm)": hr}
        )
        path.write_text("Name\nTest\n" + rows.to_csv(index=False))
        return path

    def register(self, stamp=STAMP, **options):
        path = self.root / f"oo_dd_{stamp}.csv"
        metadata = make_metadata(polar_data_path=path, **options)
        save_metadata(metadata, self.metadata_path)

    def load(self, options=None, workout=l3h1_4x4, **kwargs):
        self.register(**options or {})
        return TreadmillReport.from_folder(
            workout, self.root, self.metadata_path, **kwargs
        )
