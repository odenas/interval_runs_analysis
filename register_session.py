import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path

    import marimo as mo

    from interval_runs_analysis import SessionMetadata, recording_chart, save_metadata
    from interval_runs_analysis.sessions import read_recording
    from interval_runs_analysis.workout import WORKOUTS, l3h1_4x4



    return (
        Path,
        SessionMetadata,
        WORKOUTS,
        read_recording,
        recording_chart,
        save_metadata,
    )


@app.cell
def _(Path, SessionMetadata, WORKOUTS, read_recording, recording_chart):
    save_sessions_to_metadata = False
    metadata = SessionMetadata(
        WORKOUTS["l3h1_4x4"], 
        recording_offset_sec=0, 
        bad_phases=(), 
        exclude=True, 
        note="Too hard to infere what happened here", 
        polar_data_path=Path("polar_data/oo_dd_2026-01-02_17-45-25.CSV")
    )
    _sec, _hr = read_recording(metadata.polar_data_path) 


    recording_chart(
        _sec, _hr, 
        workout=metadata.workout, 
        recording_offset_sec=metadata.recording_offset_sec, 
        bad_phases=metadata.bad_phases
    )
    return metadata, save_sessions_to_metadata


@app.cell
def _(metadata, save_metadata, save_sessions_to_metadata):
    if save_sessions_to_metadata:
        _p, _data = save_metadata(metadata)
        print(f"Saved {_p}: `{_data}`")


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
