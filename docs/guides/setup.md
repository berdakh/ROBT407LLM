---
title: Setup
parent: Guides
nav_order: 1
---

# Setup
{: .no_toc }

Choose an environment before day 1, then run checks appropriate to the
exercises you will teach. Budget installation and model-download time separately.

1. TOC
{:toc}

---

## CPU student baseline (Linux x86_64, Python 3.12)

Use the [CPU installation guide](cpu-installation.html) for a fresh isolated
installation, exact package pins, retained logs and the validation limits.
The general quick start below uses lower bounds and is **not** the tested
teaching baseline. Python 3.10 can run the lightweight library and scripted
examples, but the current full pinned stack is not a Python 3.10 lock.

## General quick start

```bash
git clone https://github.com/berdakh/ROBT407LLM.git
cd ROBT407LLM

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
python scripts/check_env.py
```

`check_env.py` reports hardware and installed packages; it does not test
model generation, embeddings or your local server. Run the checks below
before opening `notebooks/01_llm_foundations.ipynb`.

## Requirements

- **Python 3.10 or newer.** Check with `python --version`.
- **~10 GB of free disk** for models and caches.
- **8 GB RAM minimum.** More is better; a GPU is optional.

## Choosing your path

| Situation | Do this |
|---|---|
| Laptop with 8 GB+ RAM | Local install, use Qwen3-0.6B |
| Laptop with an NVIDIA GPU | Select an appropriate Torch build and separately validate GPU exercises |
| Apple Silicon Mac | Local install; MPS is supported |
| No suitable machine | [Use Colab](#google-colab) |
| Restricted network | Local install + [a mirror](#slow-or-blocked-downloads) |

## Install the dependencies

The requirements are split so you only install what you need.

```bash
pip install -r requirements.txt          # core: days 1-3
pip install -r requirements-train.txt    # day 4 fine-tuning (GPU)
pip install -r requirements-dev.txt      # tests and notebook tooling
```

{: .note }
> `requirements.txt` deliberately does **not** pin exact versions, because the
> right `torch` build depends on your CUDA version. If you need a specific CUDA
> build, install torch first from
> [pytorch.org/get-started](https://pytorch.org/get-started/locally/), then run
> `pip install -r requirements.txt`.

## Register the Jupyter kernel

A very common failure is Jupyter running a different Python from your terminal.
Avoid it:

```bash
python -m ipykernel install --user --name qwen-workshop --display-name "Python 3 (qwen-workshop)"
```

Then in Jupyter: **Kernel → Change kernel → Python 3 (qwen-workshop)**.

To verify, run this in a notebook cell and in your terminal, and compare:

```python
import sys; print(sys.executable)
```

## Install Ollama

Needed from day 2 onwards. It is the simplest way to run a local
OpenAI-compatible server.

```bash
# macOS / Linux
curl -fsSL https://ollama.com/install.sh | sh

# Windows: download the installer from ollama.com
```

Then:

```bash
ollama pull qwen3:0.6b     # ~500 MB, required
ollama pull qwen3:4b       # ~2.5 GB, recommended if you have the RAM
ollama list                # confirm
```

## Pre-download the models

Do this on good wifi, ideally the night before:

```bash
python scripts/download_models.py --set core     # ~3 GB, required
python scripts/download_models.py --set full     # ~8 GB, everything
python scripts/download_models.py --list         # see what each set contains
```

Once downloaded you can work entirely offline:

```bash
export HF_HUB_OFFLINE=1
```

## Google Colab

Each notebook carries an **Open in Colab** badge — see [Run in Colab](colab.html)
for the GPU switch and Ollama bootstrap. Colab availability and GPU training
are outside the CPU validation described here.

1. Open [colab.research.google.com](https://colab.research.google.com)
2. **File → Open notebook → GitHub**, paste `berdakh/ROBT407LLM`
3. **Runtime → Change runtime type → T4 GPU**
4. Run this as the first cell:

```python
!git clone https://github.com/berdakh/ROBT407LLM.git
%cd ROBT407LLM
!pip install -q -r requirements.txt
import sys; sys.path.insert(0, "src")
```

{: .warning }
> Colab wipes the disk when the session ends and disconnects after inactivity.
> Save anything you want to keep to Google Drive, and expect to re-download
> models each session.

For server exercises (including notebook 09's answer-generation stage), use
the bootstrap and readiness checks in the Colab guide or configure an
instructor-provided endpoint. A running Transformers model does not start
an OpenAI-compatible server.

## Windows notes

- Use **PowerShell**, not `cmd`. Activate with `.venv\Scripts\Activate.ps1`.
- If activation is blocked:
  `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`
- `bitsandbytes` support on Windows is patchy. Use Ollama/GGUF for quantized
  models, or WSL2 for the full Linux toolchain.
- Long-path errors during download: enable long paths in Windows, or set
  `HF_HOME` to a short path such as `C:\hf`.

## Slow or blocked downloads

```bash
# Option 1: a Hugging Face mirror
export HF_ENDPOINT=https://hf-mirror.com

# Option 2: ModelScope
pip install modelscope
modelscope download --model Qwen/Qwen3-0.6B --local_dir ./models/Qwen3-0.6B

# Option 3: Ollama, which uses its own CDN
ollama pull qwen3:0.6b
```

Downloads resume, so retrying after a failure does not start from zero.

## Control where models are cached

By default: `~/.cache/huggingface/hub`. On a laptop with a small system drive,
move it:

```bash
export HF_HOME=/path/with/space/huggingface     # add to ~/.bashrc or ~/.zshrc
```

Useful commands:

```bash
hf cache ls      # what is taking up space
hf cache rm model/ORG/MODEL    # select an ID shown by hf cache ls; prompts before deletion
```

## Verify everything

```bash
python scripts/check_env.py      # hardware, packages, cache
python -m pytest -q              # the workshop's own tests (no model needed)
python scripts/smoke_test.py     # end-to-end: loads a model and generates
```

`smoke_test.py` checks model loading, a short generation and embedding
similarity. Passing it does not validate all notebook cells, live tool-calling,
GPU training or a server backend. See the [validation record](../validation/teaching-sync-pr19.html).

`model/ORG/MODEL` is a placeholder: copy the exact model ID from `hf cache ls`.
Review the deletion prompt; do not remove a cache another exercise needs.
The commands are supplied by the pinned `huggingface-hub` package; see the
[CPU installation checks](cpu-installation.html).

## Still stuck?

See [Troubleshooting](troubleshooting.html), or open an issue on the repository
with the full output of `python scripts/check_env.py`.
