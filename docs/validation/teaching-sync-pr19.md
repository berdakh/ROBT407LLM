---
title: Teaching synchronization validation
nav_exclude: true
---

# Teaching synchronization validation

Review date: **December 27, 2026**. Base commit:
`6ce627490bed574662a951fb474043ff0ec26784` (merged PR #19).
The proposed source is on review branch `fix/teaching-guide-sync-pr19`.
The user approved pushing this branch and opening a review PR on December 27,
2026. Merging remains unauthorized; no release tag or course-site deployment
is part of this review publication.

## Findings and changes

The four guides with obsolete CLI commands were `setup.md`,
`troubleshooting.md`, `cheatsheet.md` and `open-weight-models.md`.
They now use `hf` auth/download/cache commands and explain cache-ID placeholders.
The guide syntax follows the
[official Hub CLI documentation](https://huggingface.co/docs/huggingface_hub/guides/cli)
and is checked against the installed CLI without authenticating or deleting data.

The mathematics handbook now distinguishes the textbook head layout from
Qwen3-0.6B, corrects the finite-mask warning, gives the right FLOP crossing
points, and removes the second application of GQA savings. Matching guide
corrections cover human approval outside model-generated arguments, retained
versus persistent memory, planner completion checks, example team call counts,
the sample-size approximation and language-token totals. The training handbook
clarifies DPO β. Notebook 14's reference to a training version was updated
because the CPU lock does not install TRL; its notebook and site page were rebuilt.

The [companion-book errata](../companion-book-errata.html) maps these and the
other PR #19 changes to topics. Book manuscripts/pagination were unavailable;
no manuscript or printed page number was edited or invented. The errata
preserves the full source SHA for inspecting the older book edition and warns
that editing `docs/` changes Book 2 Chapter 2's corpus.

## Dependency result

The **original** `requirements-lock.txt` failed a clean Python 3.12 resolver
check with exit status 1 (`ResolutionImpossible`):

| Package | Original metadata requirement |
|---|---|
| `transformers==5.18.0` | `huggingface-hub>=1.31.0,<3.0` |
| `sentence-transformers==6.1.0` | `huggingface-hub>=1.3.0,<2.0.0` |
| File's explicit pin | `huggingface-hub==2.1.1` — incompatible with SentenceTransformers |

The corrected direct pin is **`huggingface-hub==1.33.0`**. Other core direct
pins are retained; **`matplotlib==3.10.8`** is added for the plotting track.
The plain Linux PyPI Torch resolver also requested CUDA packages. The CPU test
therefore installs **`torch==2.14.1+cpu` from the official CPU index first**;
it satisfies the file's `torch==2.14.1` requirement. No `--no-deps` or forced
incompatible resolution is used. `make lock` now writes an environment snapshot
under `outputs/` without silently overwriting reviewed teaching pins.

These are **direct pins**, not a complete transitive/hash lock. The saved
install report and freeze record the actual environment. The complete training
stack remains separate and unverified; changing just the Hub pin cannot prove
GPU/LoRA/DPO compatibility.

## Actual local validation

Environment: Debian GNU/Linux 13, Linux x86_64, Python 3.12.16, CPU Torch
2.14.1+cpu. This is not a Pop!_OS 22.04 or Python 3.10 acceptance run.
Fresh virtual environments were created outside existing installations.
The new installer isolates model caches and configuration below a new output
directory and refuses to reuse an existing output directory.

| Check | Actual result |
|---|---|
| Original dependency resolver | **Failed**, incompatible Hub/SentenceTransformers constraints; original log retained. |
| Fresh corrected student install | **Passed**, 13 stages, 181.4 seconds total in this run; CPU Torch install 55.7 s, remaining student dependencies 86.6 s. Downloads were cached from the earlier diagnostic install, so this is not a cold-network timing. |
| Dependency consistency and direct-pin assertions | **Passed** (`pip check`; all direct versions match; `torch.version.cuda is None`). |
| Offline real-package API checks | **Passed**: tiny random Qwen3 save/load/chat, local SentenceTransformer normalization/retrieval and `Embedder.dim`, real OpenAI SDK HTTP serialization, Pydantic schema/validation, new `hf` CLI parsing and isolated empty-cache listing. |
| Finite-mask supplemental checks | **Passed in the final source rerun**: float64 underflow for `-1e9`, nonzero exponential for `-10`, NumPy float16 overflow warning/cast, PyTorch float16 `masked_fill` rejection, plain-softmax behavior for fully masked rows. |
| Workshop unit suite | **298 passed in 0.70 s** in the fresh environment (2.5 s whole pytest subprocess). These tests use fakes/scripted responses. |
| Notebook sources 17–21 | **All passed** as complete Python-source runs: 17 (0.2 s), 18 (0.3 s), 19 (0.8 s), 20 (0.3 s), 21 (5.1 s). These are not interactive Jupyter executions. Agents in 17–20 use scripted decisions; 21 includes a real PyTorch cross-check (maximum difference `5.55e-17`). |
| Pretrained generation and embeddings | **Passed separately** with the same direct pins and CPU build: `scripts/smoke_test.py` loaded Qwen3-0.6B, generated 6 tokens in 2.9 s, and loaded Qwen3-Embedding-0.6B; dimension 1024; similar-pair cosine 0.723 versus unrelated 0.319. One short check does not establish general language/retrieval quality. |
| Full notebook 03 source | **Incomplete**. An additional exploratory run was stopped (exit 130) before a complete result; it is not counted as a pass or a demonstrated notebook failure. |
| Generated artifacts and documentation | **Passed**: 22 notebooks and 23 site pages in sync, 46 diagrams in sync, 22 notebooks structurally valid, all 422 relative links across 66 Markdown files resolve. Link checks cover local targets, not every external URL. |
| Lint and patch whitespace | **Passed**: repository `ruff check`; `git diff --check`. No Jekyll visual/site-build acceptance is claimed. |

Pretrained model revisions used: Qwen3-0.6B
`c1899de289a04d12100db370d81485cdf75e47ca`; Qwen3-Embedding-0.6B
`97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`.

The first exploratory pretrained smoke attempt failed because the execution
host exported a SOCKS proxy but lacked the optional `socksio` extra. Retrying
through the host's existing HTTPS proxy, with `ALL_PROXY` and `all_proxy` set
to that same HTTP proxy, succeeded without changing the package pins or
disabling TLS verification. This is an environment-specific limitation, not a
claim that every proxy configuration works.

Early development attempts of the new smoke harness also caught a greedy
sampling setup error and a missing empty-cache directory. The final harness
uses `do_sample=False` and an explicitly created temporary cache. Final-source
API checks passed after those harness corrections. The retained evidence
identifies the successful final runs separately from diagnostic logs.


The OpenAI SDK fixture check uses a loopback HTTP server and disables inherited
proxy settings for that local client. Its passing response is fixture data,
not a real model completion. No external message is sent. Tiny random Qwen and
bag-of-words embedding checks exercise real package APIs but do not establish
pretrained language quality or semantic retrieval accuracy.

## Historical PR #19 evidence, not rerun claims

PR #19 reports full runs of 07, 10 and 12 using llama.cpp; 13 and 17–22; and
CPU-capable parts of 14–16. It explicitly excludes GPU code, a real Ollama
server, notebook 11's training, parts of 06, and edited cells in 02, 04, 05,
08 and 09. Those are the PR author's reports with that earlier environment.
They must not be relabeled as validation with this proposal's dependency set.

## Unverified behavior and remaining acceptance

- Complete notebook 03 execution (the additional attempt was stopped), and
  full end-to-end notebooks 07 and 09 against a live server, and notebook 06's
  serving/streaming path. SDK serialization does not establish server behavior.
- Actual Ollama thinking suppression, llama.cpp/vLLM/LM Studio compatibility,
  or repeated live agent quality. The scripted notebooks establish code behavior.
- Full GPU quantization, T4 precision, LoRA/SFT/DPO training, or the compatibility
  of `requirements-train.txt` and optional development packages such as Gradio.
- Python 3.10, Python 3.13+, Pop!_OS/Ubuntu 22.04, Windows, macOS/MPS, Colab,
  Jupyter GUI interaction, or the real laptop's performance. The tested full
  baseline is Python 3.12 on Linux x86_64; lightweight-library support is broader.
- Authentication with a real Hugging Face account and removal of real cached
  models. Only help parsing and an isolated empty cache are tested.
- New book training/index numbers after changing the documentation corpus,
  or independent reproduction of every historical timing/token-cost claim.

## Reproduce and review

See the [CPU installation guide](../guides/cpu-installation.html). The primary
command is:

```bash
python3.12 scripts/test_student_cpu_install.py --output /tmp/robt407-student-cpu
```

Add `--models` and select another new output directory to request pretrained
generation and embedding checks too. Keep `results.json`, the install report,
freeze and individual logs with the source SHA. Installation or test failures
return a nonzero status. Logs distinguish fixture, scripted and pretrained paths.

The user approved publishing this branch and opening a review PR after
reviewing the local patch and errata. Merging requires separate explicit
approval and is not part of the authorized publication.
