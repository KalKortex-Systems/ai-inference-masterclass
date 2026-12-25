<!-- Before publishing: replace every KalKortex-Systems with the GitHub account or organisation that owns this repository. -->

<p align="center">
  <img src="assets/banner.png" alt="KalKortex AI Inference Masterclass: from one token to production serving" width="100%">
</p>

<h3 align="center">Learn how large language models really run, then how to serve them fast, reliably and affordably in production.</h3>

<p align="center">
  <b>AI Inference Masterclass</b> is a hands-on course by <b>KalKortex</b> in <b>10 modules</b>, from the first token to multi-cloud economics.<br>
  Every lesson pairs a short explainer video with a Google Colab notebook in which you run a real model, look inside it and measure what happens.
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/KalKortex-Systems/ai-inference-masterclass/blob/lesson-01-v1.0/lessons/01-how-llm-inference-works/01_how_llm_inference_works.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open lesson 01 in Colab"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-22D3EE?style=flat-square" alt="MIT licence"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-A78BFA?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.x">
  <img src="https://img.shields.io/badge/%F0%9F%A4%97%20Transformers-4.45%2B%20%7C%205.x-FBBF24?style=flat-square" alt="Transformers 4.45+ and 5.x">
  <img src="https://img.shields.io/badge/model-Qwen2.5--0.5B--Instruct-4ADE80?style=flat-square" alt="Model: Qwen2.5-0.5B-Instruct">
  <img src="https://img.shields.io/badge/modules-1%20of%2010%20available-F472B6?style=flat-square" alt="Modules available: 1 of 10">
  <a href="https://github.com/KalKortex-Systems/ai-inference-masterclass/actions/workflows/tests.yml"><img src="https://img.shields.io/github/actions/workflow/status/KalKortex-Systems/ai-inference-masterclass/tests.yml?branch=main&style=flat-square&logo=githubactions&logoColor=white&label=tests" alt="Tests"></a>
</p>

<p align="center">
  <a href="#-why-this-course">Why</a> ·
  <a href="#-course-roadmap">Roadmap</a> ·
  <a href="#-module-01--ai-inference-fundamentals">Module 01</a> ·
  <a href="#-quick-start">Quick start</a> ·
  <a href="#-how-every-lesson-works">Method</a> ·
  <a href="#-repository-layout">Layout</a> ·
  <a href="#-faq">FAQ</a> ·
  <a href="#-contributing">Contributing</a> ·
  <a href="#-license-and-credits">License</a>
</p>

---

## 💡 Why this course

Training a model happens once. **Inference happens every time someone uses it.** Inference decides how quickly the
first word appears, how many users one GPU can serve, and what each answer costs.

Most material on vLLM, FlashAttention or quantization starts at the optimization. This course starts one step earlier,
with what a model actually does when it writes one token. It ends where the hard questions are in a company:
reliability, platforms, which model to run and what it costs. Once you can **see** the token loop, every later module
becomes the answer to a question you already have:

> *Why recompute the whole prompt for every new word?* → **KV cache** (module 1)
> *Why is the GPU mostly waiting on memory?* → **GPU hardware** (module 2), **FlashAttention** (module 4)
> *Why does memory run out long before compute does?* → **PagedAttention** (module 3), **quantization** (module 4)
> *What if the model does not fit on one GPU?* → **parallelism and distributed serving** (module 5)
> *Which engine is actually fastest for my workload?* → **frameworks and benchmarking** (module 6)
> *What happens when a GPU node fails at peak traffic?* → **resiliency** (module 7), **orchestration** (module 8)
> *Should we replace a closed API with an open model, and what will it cost?* → **modules 9 and 10**

### Who it is for

| You are… | You will get… |
|---|---|
| 🧑‍💻 **A software or ML engineer** about to deploy an LLM | A mental model you can reason with, measured on a real model, not on slides |
| 🏗️ **A platform, infra or MLOps engineer** | Where memory and latency go, which knobs move them, and how to run GPUs as a platform |
| 🧭 **An architect or engineering lead** | What it takes to run inference reliably, open versus closed models, and the cost across clouds |
| 🎓 **A student or curious builder** | Every step from text to token, runnable for free in your browser |

**You need** basic Python. Knowing some PyTorch helps, but it is not required. **You do not need** a GPU of your own
for module 1: the notebooks run on Colab and also on a CPU. Each later lesson says at the top what hardware it needs.

---

## 🗺️ Course roadmap

Ten modules in five stages: how inference works, the engine that serves it, scaling it, running it in production, and
deciding which models to run where.

```mermaid
flowchart LR
    subgraph S1["Foundations"]
        direction TB
        M1["01 · AI inference<br>fundamentals"]:::done ~~~ M2["02 · GPU hardware<br>and infrastructure"]:::plan
    end
    subgraph S2["Serving engine"]
        direction TB
        M3["03 · vLLM architecture<br>and internals"]:::plan ~~~ M4["04 · Advanced inference<br>optimization"]:::plan
    end
    subgraph S3["Scale"]
        direction TB
        M5["05 · Distributed inference<br>and scaling"]:::plan ~~~ M6["06 · Inference frameworks<br>and benchmarking"]:::plan
    end
    subgraph S4["Production"]
        direction TB
        M7["07 · Enterprise resiliency<br>and reliability"]:::plan ~~~ M8["08 · GPU orchestration and<br>platform engineering"]:::plan
    end
    subgraph S5["Strategy"]
        direction TB
        M9["09 · Open-weight adoption and<br>closed-model replacement"]:::plan ~~~ M10["10 · Multi-cloud architecture<br>and inference economics"]:::plan
    end
    S1 --> S2 --> S3 --> S4 --> S5
    style S1 fill:#0D1117,stroke:#22D3EE,color:#F0F6FC
    style S2 fill:#0D1117,stroke:#30363D,color:#8B949E
    style S3 fill:#0D1117,stroke:#30363D,color:#8B949E
    style S4 fill:#0D1117,stroke:#30363D,color:#8B949E
    style S5 fill:#0D1117,stroke:#30363D,color:#8B949E
    classDef done fill:#0B2530,stroke:#22D3EE,color:#F0F6FC,stroke-width:2px
    classDef plan fill:#161B22,stroke:#8B949E,color:#8B949E,stroke-dasharray:4 3
```

| # | Module | What you will be able to answer | Status |
|:-:|---|---|:-:|
| 01 | [**AI inference fundamentals**](#-module-01--ai-inference-fundamentals) | What happens between your prompt and the next token: tokens, the forward pass, sampling, and what the KV cache saves | ✅ Available |
| 02 | **GPU hardware and infrastructure** | Why inference is limited by memory bandwidth more than by compute, and what HBM, tensor cores and interconnects mean for serving | 🗓️ Planned |
| 03 | **vLLM architecture and internals** | How a request moves through vLLM: the scheduler, PagedAttention, continuous batching and prefix caching | 🗓️ Planned |
| 04 | **Advanced inference optimization** | What FlashAttention, quantization and speculative decoding change, and what each one costs you | 🗓️ Planned |
| 05 | **Distributed inference and scaling** | When a model must be split, how tensor, pipeline and expert parallelism differ, and how serving scales past one machine | 🗓️ Planned |
| 06 | **Inference frameworks and benchmarking** | How the main inference engines compare, and how to measure latency, throughput and cost without fooling yourself | 🗓️ Planned |
| 07 | **Enterprise resiliency and reliability** | How to keep inference within its SLOs through overload, failures and deploys, and how to observe it | 🗓️ Planned |
| 08 | **GPU orchestration and platform engineering** | How to schedule, share and autoscale GPUs, and how to run inference as an internal platform | 🗓️ Planned |
| 09 | **Open-weight model adoption and closed-model replacement** | When an open-weight model can replace a closed API, how to prove it with evaluations, and how to migrate | 🗓️ Planned |
| 10 | **Multi-cloud architecture and inference economics** | What a million tokens really costs, when self-hosting beats an API, and how to place capacity across clouds | 🗓️ Planned |

<sub>The topics inside each module may change as lessons are produced. Each lesson is released with its own Git tag
(for example <code>lesson-01-v1.0</code>), so a notebook you opened never changes under you.</sub>

---

## 🔬 Module 01 · AI inference fundamentals

**Lesson 01 · How LLM inference actually works** ([lesson guide](lessons/01-how-llm-inference-works/))

<p align="center">
  <img src="assets/lesson-01-journey.png" alt="The journey of one token: text fragments, token IDs, vectors, layers, GPU, probabilities, one token" width="100%">
  <br><sub>One prompt's journey, from the lesson's explainer video. The probabilities in this picture are illustrative; the notebook measures the real ones.</sub>
</p>

You follow one prompt, **"The capital of France is"**, through a real model, Qwen2.5-0.5B-Instruct, in ten experiments:

| # | Experiment | You will see |
|:-:|---|---|
| 01 | 📦 **Load the model** | 494 M fixed, trained parameters, and what precision means for memory |
| 02 | ✂️ **Tokenization** | Text → tokens → IDs, and how English, code, numbers and other languages split differently |
| 03 | 🧮 **Embeddings** | Each ID picks one row of a learned 151,936 × 896 matrix |
| 04 | 🧱 **Forward pass** | One call, 24 layers, one score for every vocabulary entry at every position |
| 05 | 📊 **Logits → softmax** | Raw scores become a probability distribution over the whole vocabulary |
| 06 | 🎲 **Choosing a token** | Greedy, temperature, Top-K and Top-P applied to the *same* logits |
| 07 | 🔁 **Generation by hand** | Predict, choose, append, repeat, written as a plain loop |
| 08 | ⚡ **The KV cache** | Identical output with far less recomputation, and the memory it costs |
| 09 | 🌊 **Streaming** | Why text shows up in chunks rather than one token at a time |
| 10 | 🖥️ **GPU memory** | Weights, cache and overhead, measured at each stage (on a GPU runtime) |

It ends with an interactive **playground**, knowledge checks, exercises with solutions, and a one-click **export** of all
your measurements as JSON.

<details>
<summary><b>📏 A taste of the measurements</b> (reference run on a laptop CPU in FP32; your numbers may differ)</summary>

<br>

| What | Measured |
|---|---|
| Prompt → token IDs | `[785, 6722, 315, 9625, 374]`: 5 tokens |
| Logits shape | `(1, 5, 151936)`: one score per vocabulary entry, at every position |
| Most likely next token | `" Paris"` at **30.2 %**, out of 151,936 candidates |
| Greedy continuation | `" Paris. It is the largest city in …"`, identical to `model.generate` |
| 16 new tokens without a KV cache | **200** token positions pushed through the model |
| 16 new tokens with a KV cache | **20** positions, with the same output tokens |
| KV-cache size | **24 KiB per token** in FP32 (12 KiB in FP16): 2 × 24 layers × 2 KV heads × 64 dims |

Reference environment: Apple M3 Max CPU, Python 3.11, PyTorch 2.6, Transformers 4.50.2. Every chart in the notebook says
whether it shows a **measured** value, a **theoretical** estimate or an **illustration**.

</details>

| | Notebook | For |
|---|---|---|
| 📘 | [`01_how_llm_inference_works.ipynb`](lessons/01-how-llm-inference-works/01_how_llm_inference_works.ipynb) | Learning: full explanations, checkpoints, exercises |
| 🎬 | [`01_presentation.ipynb`](lessons/01-how-llm-inference-works/01_presentation.ipynb) | Demos and teaching: the same experiments with less text |

**Next:** module 02 · GPU hardware and infrastructure (planned). See the [roadmap](#-course-roadmap).

---

## 🚀 Quick start

### Option A: Google Colab (recommended, nothing to install)

1. Click **[Open in Colab](https://colab.research.google.com/github/KalKortex-Systems/ai-inference-masterclass/blob/lesson-01-v1.0/lessons/01-how-llm-inference-works/01_how_llm_inference_works.ipynb)** and sign in with a Google account.
2. *Optional:* **Runtime → Change runtime type → GPU** for experiment 10. Everything else also runs on a CPU.
3. **Runtime → Run all.** The first cell installs the course helpers from this repository; the model (about 1 GB) downloads once per session.

> [!NOTE]
> Colab is free to use, but the hardware and limits on the free tier are not guaranteed: GPU types vary, and GPU
> access may not always be available. The notebook detects what you have and skips GPU-only cells cleanly.

### Option B: on your own machine

```bash
git clone https://github.com/KalKortex-Systems/ai-inference-masterclass.git
cd ai-inference-masterclass
python -m venv .venv && source .venv/bin/activate       # Windows: .venv\Scripts\activate

# 1) PyTorch for your hardware: https://pytorch.org/get-started/locally/
pip install torch

# 2) The course helpers, with charts and widgets
pip install -e ".[interactive]"

# 3) Open the lesson
pip install jupyterlab
jupyter lab lessons/01-how-llm-inference-works/01_how_llm_inference_works.ipynb
```

### Option C: use the helper library in your own code

```python
import kk_inference as kk
from kk_inference.generation import manual_generate

s = kk.load()   # Qwen2.5-0.5B-Instruct: GPU in FP16 if there is one, otherwise CPU in FP32
trace = manual_generate(s.model, s.tokenizer, kk.PROMPT, max_new_tokens=8)   # greedy, no KV cache

print(trace.completion)                                   #  Paris. It is the largest city in
for step in trace.steps[:3]:
    print(step.step, step.context_tokens, repr(step.text))   # the context grows: 5, 6, 7 … tokens
```

---

## 🧭 How every lesson works

Each experiment follows the same eight steps, so you always know where you are:

```mermaid
flowchart LR
    A[Recall]:::c --> B[Understand]:::c --> C[Implement]:::v --> D[Execute]:::v --> E[Visualize]:::a --> F[Connect]:::a --> G[Experiment]:::g --> H[Insight]:::g
    classDef c fill:#0B2530,stroke:#22D3EE,color:#F0F6FC
    classDef v fill:#1E1638,stroke:#A78BFA,color:#F0F6FC
    classDef a fill:#2A1F05,stroke:#FBBF24,color:#F0F6FC
    classDef g fill:#0B2A17,stroke:#4ADE80,color:#F0F6FC
```

- **🎬 Watch, then do.** Each lesson has a part A explainer video and a part B notebook. The notebook reuses the video's illustrations, so the theory and the code line up.
- **📐 Measured, not claimed.** Numbers come from the run in front of you. Estimates and illustrations are labelled as such.
- **🔒 Reproducible.** The model revision, the seeds and the helper version are pinned. Comparisons switch off the model's sampling defaults so that only one thing changes at a time.
- **🧩 Small model first, real mechanics.** Module 1 uses a 0.5 B model that fits on a free GPU or a laptop and runs the same decoder-only loop as the large ones. Later modules move to the hardware and serving stacks they are about.

---

## 📁 Repository layout

```text
ai-inference-masterclass/
├── lessons/                                   # one folder per lesson; new ones are added as they are released
│   └── 01-how-llm-inference-works/            # module 01 · AI inference fundamentals
│       ├── 01_how_llm_inference_works.ipynb   # learning notebook (open in Colab)
│       ├── 01_presentation.ipynb              # presentation notebook
│       └── README.md                          # lesson guide
├── src/kk_inference/                          # helper package the notebooks install
│   ├── runtime.py      # device and precision policy, model loading, memory snapshots
│   ├── sampling.py     # temperature, Top-K, Top-P: same maths and order as 🤗 Transformers
│   ├── generation.py   # manual generation loop, KV-cache inspection, streaming
│   ├── viz.py          # KalKortex chart components (token cards, heatmaps, dashboards…)
│   ├── widgets.py      # interactive playground controls
│   ├── results.py      # JSON results with a fixed schema
│   └── export.py       # one-click ZIP of charts and results
├── tests/                                     # 100 tests; model tests skip if the model is not cached
├── assets/                                    # README images
├── .github/                                   # CI (tests on every push), issue and PR templates
├── pyproject.toml
├── CONTRIBUTING.md · CHANGELOG.md · CITATION.cff
└── LICENSE
```

Run the tests:

```bash
pip install -e ".[dev]"
pytest            # add -m "not model" to skip the tests that load Qwen
```

---

## ❓ FAQ

<details>
<summary><b>Do I need a GPU?</b></summary>

Not for module 1. Every experiment except GPU memory (experiment 10) runs on a CPU. In our reference run, lesson 01 executed in under a minute on a laptop CPU (Apple M3 Max), once the model had downloaded.
On Colab, a GPU runtime adds the real GPU memory measurements. Later modules, such as GPU hardware and distributed
inference, say at the top of each lesson what hardware they need.
</details>

<details>
<summary><b>When do the other modules come out?</b></summary>

Modules are released in order, one lesson at a time, and each lesson gets its own release tag. The
[roadmap](#-course-roadmap) shows what is available now. Watch or star the repository to hear about new lessons.
</details>

<details>
<summary><b>Why Qwen2.5-0.5B-Instruct?</b></summary>

It is small enough for a free notebook, openly licensed (Apache-2.0), and a standard decoder-only transformer with
grouped-query attention, the same design family as the large models you will serve later.
</details>

<details>
<summary><b>pip upgraded <code>transformers</code> and now something fails.</b></summary>

Use <b>Runtime → Restart session</b>, then <b>Run all</b> again. Python keeps the old version loaded until the kernel restarts.
The helpers are tested with Transformers 4.50.2 and 5.27.1.
</details>

<details>
<summary><b>Why do my numbers differ from the video?</b></summary>

Hardware, precision (FP16 on GPU, FP32 on CPU) and library versions change the low digits. The notebook records your
environment next to every result, so you can compare like with like.
</details>

<details>
<summary><b>Will the notebook change after I open it?</b></summary>

No. Each lesson installs the helpers from its own release tag, for example <code>lesson-01-v1.0</code>. Later lessons
never break earlier ones.
</details>

---

## 🤝 Contributing

Found a bug, a confusing explanation or a number that does not match? Please
[open an issue](https://github.com/KalKortex-Systems/ai-inference-masterclass/issues) and include the environment table the
notebook prints. See [CONTRIBUTING.md](CONTRIBUTING.md) for how to run the tests and propose changes.

If the course helps you, a ⭐ helps other people find it.

---

## 📜 License and credits

- **Code** (the `kk_inference` package, notebooks and tests): [MIT](LICENSE) © 2026 KalKortex.
- **Course illustrations** (`assets/` and the images embedded in the notebooks) are original KalKortex artwork from the course videos, included under the same licence.
- **Model:** [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) by the Qwen team, Apache-2.0. It is downloaded from Hugging Face at run time and not redistributed here.
- Built on [🤗 Transformers](https://github.com/huggingface/transformers), [PyTorch](https://pytorch.org), [Matplotlib](https://matplotlib.org), [Plotly](https://plotly.com/python/) and [ipywidgets](https://ipywidgets.readthedocs.io), and runs on [Google Colab](https://colab.research.google.com).

If you use this material in teaching or writing, please cite it ([CITATION.cff](CITATION.cff)).

<p align="center">
  <br>
  <b>KalKortex</b>: making AI systems visible, one token at a time.
</p>
