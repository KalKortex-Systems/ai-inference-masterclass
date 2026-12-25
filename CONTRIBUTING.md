# Contributing

Thank you for helping make the course better. Reports from learners are the most valuable contribution, so you do not
need to write code to help.

## Reporting a problem

[Open an issue](https://github.com/KalKortex-Systems/ai-inference-masterclass/issues/new/choose) and include:

- the lesson and the cell (or experiment number);
- the **environment table** the notebook prints in setup (device, PyTorch and Transformers versions);
- what you expected, and what happened (the full error message, if there is one).

Numbers that differ slightly from the video are usually caused by hardware or precision. The notebook labels every
value as measured, theoretical or illustrative, so please say which kind you are comparing.

## Changing code

```bash
git clone https://github.com/KalKortex-Systems/ai-inference-masterclass.git
cd ai-inference-masterclass
python -m venv .venv && source .venv/bin/activate
pip install torch                 # https://pytorch.org/get-started/locally/
pip install -e ".[dev]"
pytest                            # -m "not model" skips the tests that load Qwen
```

Guidelines:

- **Keep lessons readable.** Lesson logic stays in the notebook cells; `kk_inference` holds plumbing (charts, export, maths helpers).
- **Never break a released lesson.** Notebooks install the helpers from their own tag (for example `lesson-01-v1.0`). Keep public functions backward compatible, or add new ones.
- **Measured means measured.** Do not hard-code results into notebooks or charts. Label estimates and illustrations.
- **Do not install or upgrade `torch`** from the package; Colab's CUDA build must stay untouched.
- Add or update a test for every behaviour change.

## Pull requests

Keep a pull request to one topic, describe what changed and why, and say how you tested it (CPU and/or GPU, and the library versions).
