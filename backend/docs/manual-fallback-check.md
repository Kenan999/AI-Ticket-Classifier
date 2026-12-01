# Manually testing Shoply classification fallback (MacBook)

Scope: **local MacBook development checkout on branch `main`**, not production and not the Evaluation pipeline.

1. Open Shoply at `http://127.0.0.1:8015` → Customer Support Dashboard → **LLM Settings**. Put the model to test in the first priority slot, put the desired fallback next, then select **Save priority**.
2. Under **Model connectivity**, select **Stop** for the primary:
   - **Qwen3-4B:** the local MLX process is actually shut down.
   - **Gemini / GPT-4.1:** Shoply **locally blocks classification requests** to that cloud model. Google/OpenAI themselves are **not stopped**. This verifies Shoply's fallback routing under a deliberate local test block, not an external provider outage.
3. Send one **new single ticket** without explicitly selecting a provider (an explicit provider selection intentionally disables automatic fallback). The application retains the original saved priority, attempts the next available model, and returns `fallback_used: true` on success.
4. Open the **main-branch AI Operations → Observation** page at `http://127.0.0.1:8525`. One classification run should be marked as a **loop with a red fallback exclamation icon**. Expand it to see the initial stopped/failed model followed by the successful replacement request.
5. Select **Start** for the stopped model to restore normal service. Refresh Model connectivity and verify the status.

In Observation, a deliberately blocked cloud model is labeled **"Gesperrt (Test; kein API-Aufruf)"** rather than being counted as a genuine API failure. Real transport errors are recorded separately. Neither the stored fallback order nor the historical Evaluation CSV files are modified by a Stop/Start action. Test controls are restricted to the current local Shoply interface and selected active models.

Automated regression coverage: `backend.tests.test_local_runtime_control`, `backend.tests.test_observation_integration`, `backend.tests.test_classification_selection`.
