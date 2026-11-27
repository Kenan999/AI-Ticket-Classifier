# gemini-3.5-flash-lite

Model-specific configuration is in config.json and registered in backend/llms/models.json.
Cloud credentials stay in environment configuration. Local models share the existing MLX runtime.
Task-specific generation settings remain in the classification and chat adapters; no prompts or generation settings were changed by this restructuring.
Restart application services after editing model definitions.
