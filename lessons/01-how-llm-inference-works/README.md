# Lesson 01 · How LLM inference actually works

<a href="https://colab.research.google.com/github/KalKortex-Systems/ai-inference-masterclass/blob/lesson-01-v1.0/lessons/01-how-llm-inference-works/01_how_llm_inference_works.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"></a>
<img src="https://img.shields.io/badge/runtime-CPU%20or%20GPU-22D3EE?style=flat-square" alt="Runtime: CPU or GPU">
<img src="https://img.shields.io/badge/release-lesson--01--v1.0-A78BFA?style=flat-square" alt="Release lesson-01-v1.0">

<p align="center"><img src="../../assets/lesson-01-journey.png" alt="Text fragments, token IDs, vectors, layers, GPU, probabilities, one token" width="100%"></p>

**The question:** what happens between pressing Enter and seeing the next word?
**The answer you will build:** tokens → embeddings → 24 transformer layers → logits → probabilities → one chosen token,
repeated in a loop, and the KV cache that stops that loop from recomputing the past.

## 🎯 Learning objectives

By the end you can:

1. Load a causal language model and explain what its fixed weights and its precision cost in memory.
2. Turn text into token IDs and embeddings, and read the shape of every tensor along the way.
3. Explain why a forward pass returns one score per vocabulary entry *at every position*, and which one is used.
4. Convert logits into probabilities and choose a token with greedy, temperature, Top-K and Top-P sampling.
5. Write the autoregressive generation loop by hand and check that it matches `model.generate`.
6. Show what the KV cache saves (positions processed) and what it costs (bytes per token).
7. Stream output, and measure GPU memory for weights, cache and overhead.

## 🧪 What is inside

| Section | Content |
|---|---|
| 0 · Setup | Installs the pinned helpers, detects CPU or GPU, picks the precision (FP16 on GPU, FP32 on CPU) |
| Experiments 01 to 10 | Load · Tokenize · Embed · Forward pass · Softmax · Sampling · Generation by hand · KV cache · Streaming · GPU memory |
| Playground | One request end to end, with your own prompt and sampling settings |
| Checkpoints, exercises, solutions | Short questions after each idea, then hands-on exercises with worked solutions |
| Save your results | Downloads every measurement (JSON) and chart (PNG/SVG) as one ZIP |

## ⏱️ Time and requirements

- **Roughly an hour** to work through, reading included (an estimate). **Run all** takes about a minute on a CPU once the model is downloaded.
- Basic Python. No GPU needed; a GPU runtime adds experiment 10.
- Model: [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (Apache-2.0), downloaded at run time (about 1 GB).

## 📓 Two notebooks

| Notebook | Use it to |
|---|---|
| [`01_how_llm_inference_works.ipynb`](01_how_llm_inference_works.ipynb) | Learn: full explanations, checkpoints, exercises and solutions |
| [`01_presentation.ipynb`](01_presentation.ipynb) | Present or record: the same experiments and charts, with less text |

## ➡️ Next

**Attention** (planned): what each token looks at, and why its cost grows with context length.
Back to the [course overview](../../README.md).
