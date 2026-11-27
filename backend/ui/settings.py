"""Inspect and edit one registered model at a time in the Configuration dashboard."""
import streamlit as st
from backend.evaluation.evaluate import load_env
from backend.llms.registry import active_model_configuration
from backend.llms.local_catalog import listing, select
from backend.llms.inference import SPECS, capabilities, save

environment = load_env()
providers = active_model_configuration(environment)["llms"]
catalog = listing(active_only=True)
choices = {provider["id"] + ":" + definition["id"]: (provider, definition)
           for provider in providers for definition in provider["models"]}

st.html("<style>.stMainBlockContainer {padding-bottom:1rem;}</style>")
with st.sidebar:
    st.header("Configuration")
    choice = st.selectbox("LLM to inspect", list(choices),
                          format_func=lambda key: choices[key][1].get("label", choices[key][1]["model"]))
    st.caption("Choose a model to inspect its inference settings and provenance.")
provider, definition = choices[choice]
model = definition["model"]
prefix = provider["id"] + ":" + model

st.title("LLM Configuration")
st.subheader(definition.get("label", model))
st.caption(provider["provider"] + " · " + model)
if provider["model"] not in {item["model"] for item in provider["models"]}:
    st.warning(f"Active environment model {provider['model']} is not registered. Parameter support is unknown; these overrides do not apply to it.")
if provider["id"] == "local":
    active = next(item for item in catalog["models"] if item["id"] == catalog["selected"])
    installed = next(item["installed"] for item in catalog["models"] if item["id"] == definition["id"])
    st.info(f"Current local model: {active['label']}")
    st.caption("Only one local model is loaded at a time. Evaluation selects its own model for each run. Selecting a model here for inspection does not switch the active model.")
    if st.button("Use this local model", disabled=not installed):
        try:
            select(definition["id"])
        except ValueError as exc:
            st.error(str(exc))
        else:
            st.rerun()
    if not installed:
        st.caption("Download incomplete. Configuration can be inspected and saved before inference is available.")
    st.caption(f"Local runtime: {definition['runtime']['context_budget_tokens']} combined prompt/output tokens; {definition['runtime']['max_output_tokens']} maximum output tokens.")
else:
    configured = bool(environment.get(provider["id"].upper() + "_API_KEY", "").strip())
    st.caption("API key configured. Availability is checked when a request is sent." if configured else "API key is missing from the local configuration.")

st.subheader("Inference parameters")
st.caption("Overrides apply to new classification, routing, evaluation and chat requests for this exact model. Unchecked controls retain each request’s existing default. Sampling filters have no effect at temperature 0.")
statuses = capabilities(provider["id"], model)
st.dataframe([{"Parameter": key, "Support": value} for key, value in statuses.items()], hide_index=True, width="stretch")
current = definition.get("inference", {})
with st.form(prefix):
    values = {}
    for name, status in statuses.items():
        if status != "supported":
            continue
        kind, low, high = SPECS[name]
        if name == "max_output_tokens" and provider["id"] == "local":
            high = definition["runtime"]["max_output_tokens"]
        left, right = st.columns([1, 2])
        with left:
            enabled = st.checkbox("Override " + name, value=name in current, key=prefix+name+"enabled")
        with right:
            if name == "stop":
                import json
                raw = st.text_input(name + " (JSON string list, max 4)",
                                    value=json.dumps(current.get(name, [])),
                                    key=prefix+name)
                try:
                    value = json.loads(raw)
                except ValueError:
                    value = None
            else:
                default = current.get(name, 512 if name == "max_output_tokens"
                                      else 1.0 if name in ("top_p", "repetition_penalty") else 0)
                value = st.number_input(name, min_value=kind(low), max_value=kind(high),
                                        value=kind(default),
                                        step=kind(1) if kind is int else 0.05, key=prefix+name)
        if enabled:
            values[name] = value
    if st.form_submit_button("Save inference settings"):
        try:
            save(provider["id"], model, values)
        except (ValueError, OSError) as exc:
            st.error(str(exc))
        else:
            st.success("Inference settings saved. New requests use these overrides.")

st.subheader("Fine-tuning provenance")
st.caption("Read-only training metadata; independent of inference settings.")
st.json(definition.get("fine_tuning", {}), expanded=False)
