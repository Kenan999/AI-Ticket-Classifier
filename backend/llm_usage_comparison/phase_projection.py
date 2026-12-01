"""Ratio-based Phase 1/2/3 projection plus the 2-D embedding used by the LLM Configuration charts.

Same math as the Desktop phase-load report (build_phase_projection.py / app.py):
  r_T = (1+T)/(1+T3)      r_M = M/256      A(R) = sum p^k (k=0..R)      F = p^(R+1)
  accuracy = (1-(1-acc3)*r_T) * (1-F)/(1-F3)
  cost     = base_cost * r_T * r_M
  time     = base_time * r_T * r_M * A(R)/A(R3) * c**b      (c = concurrent requests)
Baselines (measured V3 Final 1800 values) come from phase_baselines.json next to this file.
Every Phase value is a projection from those baselines, never a new measurement.
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

BASELINES = Path(__file__).with_name("phase_baselines.json")
PHASES = ("phase1", "phase2", "phase3")
PHASE_LABEL = {"phase1": "Phase 1", "phase2": "Phase 2", "phase3": "Phase 3"}
METRICS = ("accuracy", "time", "cost", "failure_rate")


@lru_cache(maxsize=4)
def _load(path: str, mtime: float) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_baselines() -> dict:
    return _load(str(BASELINES), BASELINES.stat().st_mtime)


def attempts(p: float, retries: int) -> float:
    return sum(p ** k for k in range(int(retries) + 1))


def project_model(model: dict, cfg: dict, conc: int, ref_tokens: int, ref_retries: int,
                  energy_active_w: float = 30.0, ref_phase3_temperature: float = 0.0) -> dict:
    """Project one model for Phase 1/2/3. `cfg[phase] = {temperature, max_tokens, retries}`."""
    p, t3 = model["p"], model["T_ref"]
    a3 = attempts(p, ref_retries)
    f3 = p ** (ref_retries + 1)
    out = {}
    for ph in PHASES:
        c = cfg[ph]
        # Phase-3 slider expresses a change relative to each model's V3
        # reference temperature, not an absolute temperature override.
        # This preserves measured V3 results on reset for ALL models.
        temp = (t3 + c["temperature"] - ref_phase3_temperature
                if ph == "phase3" else c["temperature"])
        r_t = (1 + temp) / (1 + t3)
        r_m = c["max_tokens"] / ref_tokens
        r_a = attempts(p, c["retries"]) / a3
        fail = p ** (c["retries"] + 1)
        err = min(1.0, (1 - model["acc3"]) * r_t)
        acc = min(1.0, max(0.0, (1 - err) * (1 - fail) / (1 - f3))) if f3 < 1 else 0.0
        t1 = model["base_t"] * r_t * r_m * r_a
        t = t1 * (conc ** model["b"]) if model.get("b") is not None else t1
        # Only the untouched reference configuration at c=1 equals the measurement itself.
        at_ref = (r_t == 1 and r_m == 1 and r_a == 1 and conc == 1)
        # Only local models receive energy projections. Under the model's
        # assumed temperature-to-runtime relationship, higher temperature
        # increases projected local Wh; no electrical telemetry is available.
        # Single request Wh = assumed Watts × projected seconds / 3,600. Cloud energy
        # remains unknown; parallel-use energy is not inferred from latency.
        energy_wh = (energy_active_w * t1 / 3600
                     if model.get("location") == "local" else None)
        out[ph] = {"accuracy": acc, "time": t, "cost": model["base_c"] * r_t * r_m,
                   "energy_wh": energy_wh,
                   "failure_rate": fail, "temperature": temp, "max_tokens": c["max_tokens"],
                   "retries": c["retries"],
                   "tag": "gemessen" if (ph == "phase3" and at_ref) else "geschätzt"}
    return out


def project_all(cfg: dict, conc: int, energy_active_w: float = 30.0) -> list[dict]:
    """One row per model x phase, ready for plotting."""
    base = load_baselines()
    rows = []
    for m in base["models"]:
        res = project_model(m, cfg, conc, base["ref_max_tokens"], base["ref_retries"],
                            energy_active_w, base["defaults"]["phase3"]["temperature"])
        for ph in PHASES:
            rows.append({"model": m["label"], "model_id": m["id"], "phase": PHASE_LABEL[ph],
                         "phase_key": ph, **res[ph]})
    return rows


# ----------------------------------------------------------------- feature space (shared by both charts)
def feature_matrix(rows: list[dict]) -> np.ndarray:
    """accuracy, time, cost, failure on comparable scales.

    Time and cost span orders of magnitude between models, so they are put on a log scale
    (cost: log10(1 + cost / 1e-6), which keeps $0 local models at 0). Accuracy and failure stay linear.
    """
    cols = [
        [r["accuracy"] for r in rows],
        [math.log10(max(r["time"], 1e-9)) for r in rows],
        [math.log10(1 + r["cost"] / 1e-6) for r in rows],
        [r["failure_rate"] for r in rows],
    ]
    return np.array(cols, dtype=float).T


def unit_axes(rows: list[dict]) -> np.ndarray:
    """Min-max 0..1 per metric, oriented so 1 = better (higher accuracy, lower time/cost/failure)."""
    x = feature_matrix(rows)
    lo, hi = x.min(axis=0), x.max(axis=0)
    span = np.where(hi - lo > 1e-12, hi - lo, 1.0)
    u = (x - lo) / span
    u[:, 1:] = 1.0 - u[:, 1:]
    flat = (hi - lo) <= 1e-12
    u[:, flat] = 0.5  # a metric that does not vary carries no information: centre line
    return u


def standardize(x: np.ndarray) -> np.ndarray:
    sd = x.std(axis=0)
    return (x - x.mean(axis=0)) / np.where(sd > 1e-12, sd, 1.0)


def _pca(z: np.ndarray) -> np.ndarray:
    z = z - z.mean(axis=0)
    _, _, vt = np.linalg.svd(z, full_matrices=False)
    return z @ vt[:2].T


def embed_2d(rows: list[dict], n_neighbors: int = 5, seed: int = 42) -> tuple[np.ndarray, str]:
    """2-D embedding of the standardized metric profiles. Returns (coords, method name).

    Real UMAP when umap-learn is importable; otherwise (or if it fails) a numpy PCA projection,
    and the returned method name says so, so the chart can label itself honestly.
    """
    z = standardize(feature_matrix(rows))
    try:
        import warnings
        import umap
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            reducer = umap.UMAP(n_components=2, n_neighbors=min(n_neighbors, len(z) - 1),
                                min_dist=0.3, metric="euclidean", random_state=seed)
            return np.asarray(reducer.fit_transform(z), dtype=float), "UMAP"
    except Exception:  # ImportError, numba/JIT problems, degenerate input: fall back, never fail the page
        return _pca(z), "PCA"


def align(coords: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Rotate/reflect/shift `coords` onto `ref` (orthogonal Procrustes) so the layout does not flip while sliders move."""
    a, b = coords - coords.mean(axis=0), ref - ref.mean(axis=0)
    u, _, vt = np.linalg.svd(a.T @ b)
    return a @ (u @ vt) + ref.mean(axis=0)
