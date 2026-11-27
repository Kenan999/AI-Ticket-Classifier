# AI Operations presentation layer

The Streamlit entry point is `backend/ui/app.py`. All Streamlit page logic
belongs here, separate from Flask API routes and core classification rules.

- `evaluation.py`, `evaluation_history.py`: evaluation views.
- `observation.py`: observation and usage views.
- `settings.py`: model configuration views.
- `llm_usage_comparison.py`, `comparison_details.py`: model results views.
- `automated_evaluation*.py`: evaluation UI controls and results.

Business logic and persistence remain in `backend/core/`, `backend/storage/`,
`backend/llms/`, `backend/evaluation/` and `backend/observation/`.
`backend/dashboards/` contains compatibility wrappers for old entrypoints.
