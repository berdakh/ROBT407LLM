---
title: CPU installation and checks
parent: Guides
nav_order: 18
---

# CPU student installation and checks

This is the Linux x86_64, **Python 3.12** teaching baseline. The lightweight
library supports older Python versions, but these full dependency pins do not
establish Python 3.10 compatibility. In particular, do not assume Ubuntu or
Pop!_OS 22.04's system Python can install this stack. Use a separately installed
Python 3.12; never replace the system interpreter. Other platforms and Python
versions need their own validation.

## Repeatable installation test

From the repository checkout, with Python 3.12 available:

```bash
python3.12 scripts/test_student_cpu_install.py --output /tmp/robt407-student-cpu
```

Choose a new output directory for every run; the script refuses to overwrite
an existing one. It creates a virtual environment, an isolated Hugging Face
cache and logs there. It does not install a user kernel, change your shell,
modify global packages, remove model caches or contact a paid provider.
Package downloads require internet access and several GB of free space.
The source checkout must remain available while using this environment.

The script installs the CPU-only Torch wheel first from the official index,
then the reviewed direct pins, and runs:

1. `pip check` and an environment freeze before adding test tools.
2. Real dependency API checks: a tiny randomly initialized Qwen3 model saved,
   loaded and run through the workshop chat helper; a local bag-of-words
   SentenceTransformer through `Embedder`; Pydantic validation; the real
   OpenAI SDK against a loopback HTTP fixture; `hf` command parsing and an
   empty-cache listing. These do **not** measure pretrained model quality.
3. The workshop unit suite, followed by the complete Python sources of
   notebooks 17–21. Agent decisions in 17–20 are scripted; this is not a
   live-model agent evaluation. All five sources run with Hub offline mode.

Each step has a log, elapsed time and exit code in `results.json`. A failure
stops the run with a nonzero status. `freeze.log` records the student environment;
`install.json` records the resolved install. The direct pins alone are not a
transitive, hash-locked environment or a guarantee of future identical resolution.

## Equivalent interactive setup

Run in a new directory or give the environment a new name:

```bash
python3.12 -m venv .venv-cpu
source .venv-cpu/bin/activate
python -m pip install torch==2.14.1+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-lock.txt
python -m pip check
python scripts/check_env.py
```

Installing plain Linux Torch from PyPI can pull CUDA dependencies even on a
machine with no GPU. Hiding a GPU with `CUDA_VISIBLE_DEVICES` does not turn a
CUDA build into a CPU build. The acceptance check asserts `torch.version.cuda
is None` as well as CPU execution.

If you use `make install-locked`, select the Torch build first. That target
also installs development requirements with lower bounds; its success does not
establish compatibility of every optional development package.

## Checks needing models or a server

To request the real generation **and** embedding smoke after the offline checks:

```bash
python3.12 scripts/test_student_cpu_install.py --output /tmp/robt407-student-models --models
```

This downloads `Qwen/Qwen3-0.6B` and `Qwen/Qwen3-Embedding-0.6B` into that run's
cache. Budget additional disk, RAM and CPU time. Model availability and downloads
can fail independently of package installation. Once cached, set
`HF_HUB_OFFLINE=1` for an offline rerun in that same environment.

Before teaching, also execute notebooks 03, 07 and 09 in the selected Jupyter
kernel. Record actual cell failures and results. Notebook 07 and notebook 09's
answer generation require a live compatible server; a loopback fixture cannot
establish server compatibility. Notebook 08 tests the actual embedding/retrieval
path. Notebook 06 needs its own serving checks. GPU quantization, LoRA and DPO
require a separately validated training environment from `requirements-train.txt`.

The [validation record](../validation/teaching-sync-pr19.html) states what was
actually run for this change. A report from PR #19 is historical evidence, not
a rerun with this dependency set.

## Keep and remove the test environment

Keep the output directory and use its `venv/bin/python` to inspect failures.
Copy the logs and freeze before discarding it. To roll back, stop its Python
and Jupyter processes and remove only the new directory you selected. Existing
installations, projects and caches are independent of it.

The CPU-wheel source is documented by [PyTorch](https://pytorch.org/get-started/locally/).
The new `hf` syntax is documented by
[Hugging Face](https://huggingface.co/docs/huggingface_hub/guides/cli).
