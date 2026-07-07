# Model Versions

This directory stores named versions of the research agent implementation.

In this project, "model version" means a versioned agent build around the Qwen
base model: prompts, tools, memory behavior, and CLI behavior. It does not mean
that the underlying `qwen-plus` weights are copied or modified.

When making an iterative improvement, create a new folder:

```text
model_versions/<agent-name>-vX.Y-<feature-name>/
```

Each version should include:

- source snapshot files
- `VERSION.md`
- a short name that reflects the main capability
- validation commands/results

