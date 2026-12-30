I have a set of time series data tracking heart rate across exercise sessions of timed interval treadmill runs.
Each time series sample corresponds to one exercise session. Exercise sessions are executed in different days.
The data is available as set of csv files each with two columns: Time -- The relative time in seconds, HR (bpm) -- The heart rate measurement.

The exercise session has 4 intervals of rougly 4 minutes followed by 2 minutes of cool down.
In each interval there are 3 minutes of low intensity run followed by 1 minute of high intensity run.
The cool down period is a slow paced walk.

The time series sample starts roughly at the start of the exercise, but can end after the 2 minutes of cool down.
The time series sample contains roughly for peaks, which correspond to the high intensity interval minute, and 5 valleys, which correspond to the low intensity runs and the cool down.

I would like to align the data so that the peaks and the valleys are aligned.
Suggest a statistical model that I can fit to the data. The only transformation available here is time shifting of the samples.
Then, I would like to identify the peaks and the valley regions of each sample, as well as of the set as a whole.
Then, I would like to get a measure of variability of the various parameters.

## Adding a new run

1. Download the CSV from Polar into `polar_data`. Keep the file name: the date and time at the end identify the session.
2. If it wasn't the usual 3 min easy / 1 min sprint workout, add an entry to `SESSION_OPTIONS` in the first cell of `work.ipynb` first (see below).
3. Run `work.ipynb`. The new recording is fitted once and cached next to the CSV as `.nc`, which git ignores.
4. Look for a warning about heart rate jumps under the first cell. Then pick the new date in the first plot, and check that the curve follows the readings and that heart rate rises in the shaded sprints.
5. If something is wrong, add an entry to `SESSION_OPTIONS` and run the notebook again from the top. This doesn't refit anything.
6. Commit the CSV and `work.ipynb`.

A normal run needs no entry. Otherwise, use the timestamp from the file name, such as `'2026-12-28_17-11-03'`, with one or more of these:

| What happened | Entry |
|---|---|
| Bad readings during a phase | `{'bad_phases': ('S1',)}` |
| The recording started late, e.g. by 30 s, so the peaks come too early | `{'recording_offset_sec': 30}` |
| It was a different workout | `{'workout': l2h2_4x4}` |
| The recording is unusable | `None` |

A jump doesn't always mean a bad phase. Only mark phases where the readings themselves look wrong.

---

TODO:
how to deal with changing routines? E.g., once I plateau, I can start adding a new routine. Do I keep this as a standard measurement of fitness or do I just move to the new one?
* the goal is to measure progression in an interpretable way

