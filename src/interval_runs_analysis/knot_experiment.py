import logging
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
import xarray as xr
from scipy.special import logsumexp
from scipy.stats import t as student_t

from . import bspline_model
from .bspline_model import MedianHdi
from .metadata import METADATA_PATH
from .sessions import TreadmillReport
from .workout import l3h1_4x4

CURRENT = "current"


def load_variants(
    spacings=(30, 40, 60),
    workout=l3h1_4x4,
    directory="polar_data",
    cache="knots_experiment",
    metadata_path=METADATA_PATH,
):
    """Reports for the current knots and for each constant spacing, which are cached apart from directory."""
    reports = {
        CURRENT: TreadmillReport.from_folder(workout, directory, metadata_path)
    }
    for spacing in spacings:
        folder = Path(cache) / f"{spacing}s"
        folder.mkdir(parents=True, exist_ok=True)
        for path in Path(directory).glob("*.[cC][sS][vV]"):
            link = folder / path.name
            if not link.exists():
                link.symlink_to(os.path.relpath(path, folder))
        reports[f"{spacing}s"] = TreadmillReport.from_folder(
            workout, folder, metadata_path, knot_spacing=spacing
        )
    return reports


def log_density(hr, mu, sigma):
    """Log density of each reading under the likelihood in fit_bayesian_spline."""
    return student_t.logpdf(hr, df=4, loc=mu, scale=sigma[..., None])


def loo(session):
    trace = session.model.trace
    posterior = trace.posterior
    values = log_density(session.model.hr, posterior.mu.values, posterior.sigma.values)
    trace = trace.copy()
    trace["log_likelihood"] = xr.DataTree(
        xr.Dataset({"obs": (("chain", "draw", "obs_dim_0"), values)})
    )
    return az.loo(trace, pointwise=True)


def _score_fold(hr, basis, blocks, fold, folds, n_samples):
    logging.getLogger("pymc").setLevel(logging.ERROR)
    hidden = blocks % folds == fold
    posterior = bspline_model.fit_bayesian_spline(
        hr[~hidden], basis[~hidden], n_samples
    ).posterior
    weights = posterior.w.values.reshape(-1, basis.shape[1])
    mu = weights @ basis[hidden].T
    density = log_density(hr[hidden], mu, posterior.sigma.values.ravel())
    return pd.DataFrame(
        {
            "block": blocks[hidden],
            "elpd": logsumexp(density, axis=0) - np.log(len(density)),
            "abs_error": np.abs(hr[hidden] - np.median(mu, axis=0)),
            "seconds": 1,
        }
    )


def block_cv(reports, block_sec=20, folds=5, workers=4):
    """Predict hidden blocks of consecutive readings. Variants with identical knots share their fits."""
    jobs, keys = {}, {}
    with ProcessPoolExecutor(workers) as pool:
        for variant, report in reports.items():
            for session in report.sessions:
                model = session.model
                key = session.session_id, tuple(model.knots.ravel())
                keys[variant, session.session_id] = key
                if key not in jobs:
                    blocks = model.time_sec.astype(int) // block_sec
                    jobs[key] = [
                        pool.submit(
                            _score_fold,
                            model.hr,
                            model._spline_basis(),
                            blocks,
                            fold,
                            folds,
                            model.n_samples,
                        )
                        for fold in range(folds)
                    ]
        scores = {
            key: pd.concat([job.result() for job in fits])
            .groupby("block", as_index=False)
            .sum()
            for key, fits in jobs.items()
        }
    return pd.concat(
        [
            scores[key].assign(variant=variant, session_id=session_id)
            for (variant, session_id), key in keys.items()
        ],
        ignore_index=True,
    )


def fitness_metrics(report):
    """Median and 89% HDI of the headline metrics, one row per session and metric."""
    rows = []
    for session in report.sessions:
        peaks = {phase.name: values for phase, values in session.acceleration_samples()}
        sprints = [
            phase.name for phase in session.selected_phases if phase.intensity == "high"
        ]
        first, last = peaks.get(sprints[0]), peaks.get(sprints[-1])
        costs = session.get_cardiac_costs()
        durations = {phase.name: phase.duration_sec for phase in session.workout.phases}
        draws = {
            "First punch": first,
            "Last punch": last,
            "Last − first punch": None
            if first is None or last is None
            else last - first,
            "HRR60": session.hrr60_samples(),
        }
        for name, intensity in [("Sprint BPM", "high"), ("Recovery BPM", "low")]:
            phases = costs[costs.intensity == intensity]
            seconds = sum(durations[phase] for phase in phases.interval.unique())
            draws[name] = phases.groupby(level=0).cc.sum().to_numpy() * 60 / seconds
        for name, values in draws.items():
            if values is not None:
                stat = MedianHdi.from_samples(values)
                rows.append(
                    (
                        session.session_id,
                        name,
                        stat.median,
                        stat.hdi_lower,
                        stat.hdi_upper,
                    )
                )
    return pd.DataFrame(
        rows, columns=["session_id", "metric", "median", "lower", "upper"]
    )
