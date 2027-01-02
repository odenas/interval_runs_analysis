.PHONY: test register_session analyse

test:
	MPLBACKEND=Agg uv run python -B -m unittest discover -s tests -t .

register_session:
	uv run marimo edit notebooks/register_session.py

analyse:
	uv run --with jupyterlab jupyter lab notebooks/work.ipynb
