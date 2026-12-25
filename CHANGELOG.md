# Changelog

All notable changes to this project are documented here. Lessons are released as Git tags named `lesson-NN-vX.Y`.

## [1.0.0] · lesson-01-v1.0 (unreleased)

### Added
- Lesson 01, **How LLM inference actually works**: learning and presentation notebooks with ten experiments, a playground, checkpoints, exercises and solutions.
- `kk_inference` helper package: runtime and precision policy, Transformers-equivalent sampling (temperature → Top-K → Top-P), a manual generation loop, KV-cache inspection for Transformers 4.x and 5.x, streaming, chart components, widgets and JSON result export.
- Test suite (CPU; model tests skip when the model is not cached).
