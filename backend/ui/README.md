# AI Operations presentation layer

The Streamlit entry point is `backend/ui/app.py`. All Streamlit page logic
belongs here, separate from Flask API routes and core classification rules.

- `evaluation.py`, `evaluation_history.py`: evaluation views.
- `observation.py`: observation and usage views.
- `settings.py`, `phase_load_dashboard.py`, `phase_load_component.html`: LLM Configuration at `/llm-configuration`, using the Desktop phase-load interactive charts and the checked-in V3 baseline snapshot. These are projections only (no live load tests or model-setting writes).
- `comparison_details.py`: retained legacy editor/chart implementation (not linked into the active LLM Configuration page).
- `llm_usage_comparison.py`: compatibility redirect to `settings.py`.
- `automated_evaluation*.py`: evaluation UI controls and results.

Business logic and persistence remain in `backend/core/`, `backend/storage/`,
`backend/llms/`, `backend/evaluation/` and `backend/observation/`.
`backend/dashboards/` contains compatibility wrappers for old entrypoints.

Die Diagramme unterscheiden **Kosten der API-Aufrufe** (Cloud) von **Energieverbrauch (Wh/Ticket, Schätzung)** für lokale Modelle. Energie beruht auf einer einstellbaren Geräteannahme (initial 30 W), nicht auf Telemetrie; Cloud-Energie wird nicht angegeben. Bei Parallelanfragen wird keine Stromleistungsänderung geschätzt.
