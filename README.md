I have a set of time series data tracking heart rate across exercise sessions of timed interval treadmill runs.
Each time-series sample corresponds to one exercise session. Exercise sessions are executed in different days.
The data is available as set of csv files each with two columns:

* Time -- The relative time in seconds,
* HR (bpm) -- The heart rate measurement.


The exercise session has 4 intervals of roughly 4 minutes followed by 2 minutes of cool down.
In each interval there are 3 minutes of low intensity run followed by 1 minute of high intensity run.
The cool down period is a slow paced walk.

The time-series sample starts roughly at the start of the exercise, but can end after the 2 minutes of cool down.
The time-series sample contains roughly four peaks, which correspond to the high intensity interval minute, and 5 valleys, which correspond to the low intensity runs and the cool down.

## Adding a new run

1. Download the CSV from Polar into `polar_data`. Keep the file name: the date and time at the end identify the session, and files with other names are skipped.
2. Check that `save_sessions_to_metadata = False` in `notebooks/register_session.py`, then run `make register_session`. Edit the `SessionMetadata` values, starting with `polar_data_path`, until the plot looks right.
3. Set `save_sessions_to_metadata = True` to save. This adds the entry to `polar_data_metadata.json`, or replaces the existing one. While it is `True`, every run of the notebook saves, including when it is opened, so set it back to `False` afterwards.
4. Run `make analyse`, which opens `notebooks/work.ipynb`, and run all cells. The new recording is fitted once and cached next to the CSV as `.nc`, which git ignores.
5. Look for a warning about heart rate jumps under the first cell. Then pick the new date in the first plot, and check that the curve follows the readings and that heart rate rises in the shaded sprints.
6. If something is wrong, correct the entry in `polar_data_metadata.json` and rerun `work.ipynb` from the top. This doesn't refit anything.
7. Commit the CSV, `polar_data_metadata.json` and `notebooks/work.ipynb`.

Every run needs an entry with all of these fields; nothing is assumed. A recording without one is left out with a warning. Entries are keyed by the file name without its extension, such as `oo_dd_2026-12-28_17-11-03`.

| Field | Value |
|---|---|
| `workout` | `"l3h1_4x4"` (the usual 3 min easy / 1 min sprint), `"l2h2_4x4"` or `"xtrainer_4x4"` |
| `recording_offset_sec` | `30` if the recording started 30 s late, so the peaks come too early; negative if it started early; `0` if on time; `null` if unknown. Only use `null` with `exclude`: this isn't checked, and loading the session fails otherwise |
| `bad_phases` | Phases with bad readings, such as `["S1"]`, or `[]` |
| `exclude` | `true` if the recording is unusable, otherwise `false` |
| `note` | Anything worth remembering, or `""` |
| `polar_data_path` | Path to the CSV from the repo root, such as `"polar_data/oo_dd_2026-12-28_17-11-03.CSV"`. The file must exist |

A jump doesn't always mean a bad phase. Only mark phases where the readings themselves look wrong.

We will take a shortcut in dealing with different types of sessions (e.g., 4 intervals of 4 minutes, but split into 2m low + 2 min high intensity. aka l2h2_4x4).
The l3h1_4x4 will be the the session used to measure progress. All other sessions will not be directly modeled -- though if adopted they should increase fitness which will in turn show up on the l3h1_4x4.
