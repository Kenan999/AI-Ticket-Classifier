"""Local-only energy assumptions and Streamlit controls (no hardware telemetry)."""
from __future__ import annotations

import json
import re
import os
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from backend.llm_usage_comparison.phase_projection import load_baselines, project_all
from backend.ui.phase_load_dashboard import WEIGHTS


def _dashboard_data(app):
    src = app.get("iframe")[0].proto.srcdoc
    match = re.search(r'<script id="dash-data" type="application/json">(.*?)</script>', src, re.S)
    if match is None:
        raise AssertionError("Phase dashboard payload missing")
    return json.loads(match.group(1))


class PhaseEnergyProjectionTests(unittest.TestCase):
    def test_energy_estimates_only_for_local_models(self):
        base = load_baselines()
        rows = project_all(base["defaults"], 1, energy_active_w=30)
        self.assertEqual(len(rows), 24)  # 8 models × 3 phases
        local_ids = {m["id"] for m in base["models"] if m["location"] == "local"}
        self.assertEqual(local_ids, {"qwen3", "gemma3", "phi4mini", "llama32"})
        for row in rows:
            with self.subTest(model=row["model_id"], phase=row["phase_key"]):
                if row["model_id"] in local_ids:
                    self.assertAlmostEqual(row["energy_wh"], row["time"] * 30 / 3600)
                else:
                    self.assertIsNone(row["energy_wh"])

    def test_v3_reset_is_exact_for_all_eight_models_without_qwen_lock(self):
        base = load_baselines()
        rows = {r["model_id"]: r for r in project_all(base["defaults"], 1)
                if r["phase_key"] == "phase3"}
        self.assertEqual(len(rows), 8)
        for model in base["models"]:
            with self.subTest(model=model["id"]):
                actual = rows[model["id"]]
                self.assertAlmostEqual(actual["accuracy"], model["acc3"], places=10)
                self.assertAlmostEqual(actual["time"], model["base_t"], places=10)
                self.assertEqual(actual["tag"], "gemessen")
        # Recorded Qwen V3 temperature is baseline metadata, not a frozen
        # exception or a checkbox overriding the user temperature slider.
        self.assertAlmostEqual(rows["qwen3"]["temperature"], .45)

    def test_temperature_increases_energy_only_for_local_models(self):
        base = load_baselines()
        before = {r["model_id"]: r for r in project_all(base["defaults"], 1)
                  if r["phase_key"] == "phase3"}
        hotter = {k: dict(v) for k, v in base["defaults"].items()}
        hotter["phase3"]["temperature"] = 1.0
        after = {r["model_id"]: r for r in project_all(hotter, 1)
                 if r["phase_key"] == "phase3"}
        for model in base["models"]:
            key = model["id"]
            with self.subTest(model=key):
                self.assertAlmostEqual(after[key]["temperature"], before[key]["temperature"] + 1)
                if model["location"] == "local":
                    self.assertGreater(after[key]["energy_wh"], before[key]["energy_wh"])
                else:
                    self.assertIsNone(before[key]["energy_wh"])
                    self.assertIsNone(after[key]["energy_wh"])
        self.assertAlmostEqual(after["qwen3"]["temperature"], 1.45)
        self.assertGreater(after["qwen3"]["energy_wh"], before["qwen3"]["energy_wh"])

    def test_power_assumption_and_concurrency_do_not_fake_measurements(self):
        base = load_baselines()
        single = {r["model_id"]: r for r in project_all(base["defaults"], 1, energy_active_w=30)
                  if r["phase_key"] == "phase3"}
        double_power = {r["model_id"]: r for r in project_all(base["defaults"], 1, energy_active_w=60)
                        if r["phase_key"] == "phase3"}
        concurrent = {r["model_id"]: r for r in project_all(base["defaults"], 3, energy_active_w=30)
                      if r["phase_key"] == "phase3"}
        for model in ("qwen3", "gemma3", "phi4mini", "llama32"):
            self.assertAlmostEqual(double_power[model]["energy_wh"], 2 * single[model]["energy_wh"])
            # Concurrency proxy has no energy telemetry, so its adjustment is not used.
            self.assertAlmostEqual(concurrent[model]["energy_wh"], single[model]["energy_wh"])
        for model in ("gpt-4.1", "gpt-4.1-mini", "gemini-3.1-flash-lite", "gemini-3.5-flash-lite"):
            self.assertIsNone(double_power[model]["energy_wh"])
        self.assertAlmostEqual(sum(WEIGHTS.values()), 1.0)  # Cost or energy, never both.

    def test_parallel_coordinate_hover_dims_both_render_layers(self):
        # The Plotly parcoords lines are WebGL, but Cloud energy gaps also
        # have SVG bridges. Both must fade while the hovered row stays clear.
        from backend.ui.phase_load_dashboard import component_html

        html = component_html("light")
        self.assertIn("const PC_OTHER_OPACITY=0.2;", html)
        self.assertIn("function updatePCHoverFromPointer(gd,event)", html)
        self.assertIn("function lineSegments(d)", html)
        self.assertIn("canvas.gl-canvas-context, canvas.gl-canvas-focus", html)
        self.assertIn("bridge.style.opacity=active?", html)
        self.assertIn("path(focus,s.d,color,s.dashed,true,i,s.bridgeKind)", html)
        self.assertIn("gd.addEventListener('pointermove'", html)
        self.assertIn("gd.addEventListener('pointerleave'", html)
        self.assertIn("const ticks=gd.querySelector('.axis')", html)
        self.assertIn("if(event.buttons) return", html)

    def test_both_charts_have_a_reversible_browser_fullscreen_button(self):
        from backend.ui.phase_load_dashboard import component_html

        html = component_html("light")
        self.assertEqual(html.count('type="radio" name="chart"'), 2)
        self.assertEqual(html.count('id="fullscreenToggle"'), 1)
        self.assertIn('aria-label="Diagramm im Vollbild anzeigen"', html)
        self.assertIn('document.documentElement.requestFullscreen()', html)
        self.assertIn('document.exitFullscreen()', html)
        self.assertIn("document.addEventListener('fullscreenchange',syncFullscreenToggle)", html)
        self.assertIn("fullscreenToggle.setAttribute('aria-pressed',String(active))", html)
        self.assertIn('requestAnimationFrame(resizeCharts)', html)
        self.assertIn(':root:fullscreen', html)
        self.assertIn("if(v!=='pc') setPCHover(", html)

    def test_parallel_coordinates_skip_local_api_cost_with_dashed_bridge(self):
        from backend.ui.phase_load_dashboard import component_html
        html = component_html("light")
        # Never assign the synthetic zero cost to a local chart dimension.
        self.assertIn("cost:r.m.location==='local'?null:r.ph[k].cost*1e6", html)
        self.assertIn("{label:'API-Kosten (µ$/Ticket)'", html)
        self.assertNotIn("{label:'API-Kosten geschätzt", html)
        # For local models: elapsed time (axis 3) -> energy (axis 5).
        self.assertIn("{d:curve(points([3,5])),dashed:true,bridgeKind:'api-cost'}", html)
        self.assertIn("{d:curve(points([0,1,2,3])),dashed:false}", html)
        self.assertIn("{d:curve(points([5,6,7])),dashed:false}", html)
        # Cloud models still have an explicitly absent energy dimension.
        self.assertIn("bridgeKind:'energy'", html)
        self.assertIn("path(overlay,s.d,color,s.dashed,false,null,s.bridgeKind)", html)
        self.assertIn("segments.forEach(s=>path(focus,s.d,color,s.dashed,true,i,s.bridgeKind))", html)
        self.assertIn("i===4 || i===5 || !dim.constraintrange", html)
        # Local tooltips show no fake price or cost estimate.
        self.assertIn("'\x3cbr>API-Kosten: nicht anwendbar (lokales LLM; keine API-Gebühren)'", html)
        self.assertEqual(html.count('type="radio" name="chart"'), 2)

    def test_no_ticket_count_control_and_concurrency_is_one_two_three(self):
        from streamlit.testing.v1 import AppTest

        # Isolate the pre-existing reference-only reset from user test records.
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        isolated_db = str(Path(temporary.name) / "not-yet-created.sqlite3")
        env = patch.dict(os.environ, {"LLM_CONCURRENCY_BENCHMARK_DB": isolated_db})
        env.start()
        self.addCleanup(env.stop)

        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "ui" / "settings.py"),
                                default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertFalse(any(x.label == "Anzahl Tickets" for x in app.number_input))
        self.assertEqual(app.radio[0].label, "Gleichzeitige Anfragen")
        self.assertEqual(list(app.radio[0].options), ["1", "2", "3"])
        self.assertNotIn("tickets", _dashboard_data(app)["controls"])
        self.assertEqual(_dashboard_data(app)["controls"]["concurrency"], 1)
        app.radio[0].set_value("3").run()
        self.assertFalse(app.exception)
        self.assertEqual(_dashboard_data(app)["controls"]["concurrency"], 3)
        next(b for b in app.button if b.label == "Zurücksetzen").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(_dashboard_data(app)["controls"]["concurrency"], 1)

    def test_native_watt_slider_updates_payload_and_reset(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "ui" / "settings.py"), default_timeout=30).run()
        self.assertFalse(app.exception)
        watts = next(s for s in app.slider if s.label == "Angenommene Leistungsaufnahme (W)")
        self.assertEqual(watts.value, 30)
        self.assertEqual(_dashboard_data(app)["controls"]["energy_active_w"], 30)
        watts.set_value(60).run()
        self.assertFalse(app.exception)
        self.assertEqual(_dashboard_data(app)["controls"]["energy_active_w"], 60)
        self.assertEqual(_dashboard_data(app)["controls"]["phase3"],
                         {"temperature": 0.0, "max_tokens": 256, "retries": 2})
        next(b for b in app.button if b.label == "Zurücksetzen").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(_dashboard_data(app)["controls"]["energy_active_w"], 30)


if __name__ == "__main__":
    unittest.main()
