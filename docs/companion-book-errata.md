---
title: Companion-book errata
nav_order: 8
---

# Companion-book errata: December 25 corrections

This errata sheet follows [PR #19](https://github.com/berdakh/ROBT407LLM/pull/19),
merged as `6ce627490bed574662a951fb474043ff0ec26784`. It also covers matching
guide/handbook corrections and the dependency conflict found during this audit.
The book manuscripts and printed pagination are not in this repository. Entries
therefore identify topics and notebook sections, not invented book page numbers.
Apply an entry wherever the corresponding older example appears in your edition.

## Choose the edition before reproducing numbers

PR #19 identifies `52cad2434ca9588205de82290f7606b238346959` as the books' source
commit. To inspect that version without changing an existing teaching checkout:

```bash
git clone https://github.com/berdakh/ROBT407LLM.git ROBT407LLM-book-edition
cd ROBT407LLM-book-edition
git switch --detach 52cad2434ca9588205de82290f7606b238346959
```

That checkout preserves the older content, including its mistakes; use this
sheet alongside it. No release tag is assumed or created. The merged repository
has the notebook corrections; this sheet and the teaching-guide synchronization
are proposed on a review branch. Opening a PR does not make them part of the
merged course materials or a released book edition.

**Book 2, Chapter 2:** PR #19 says this chapter trains on `docs/`, including
generated notebook pages. Correcting the prose changes that corpus. Chunk
counts, retrieval results and training numbers can therefore change even when
the code is unchanged. Record the exact source SHA, corpus file list/hash,
dependency freeze and random seeds. Rebuild indexes after changing the corpus;
do not compare a cached old index with a new corpus as though they were the same
experiment. No replacement printed training numbers are claimed here.

## Corrections to explanations and worked examples

| Location/topic | Correct reading | Corrected source |
|---|---|---|
| 02: model download and cache commands | Use `hf download`, `hf auth login`, `hf cache ls`, and `hf cache rm model/ORG/MODEL` (replace the placeholder with a listed ID; review the prompt). Authentication and real deletion are separate actions from CLI help checks. | [Setup](guides/setup.html), [troubleshooting](guides/troubleshooting.html), [cheat sheet](guides/cheatsheet.html), [model guide](guides/open-weight-models.html) |
| 03: sequential versus batch generation | Use the same output limit and sampling settings for both timings. A function deleting its local argument does not delete the notebook's model reference: run `del qwen` in the notebook, then clear caches. | [03](notebooks/03_first_generation.html), §3.8–3.9 |
| 04: temperature experiment | Disable both truncation filters (`top_k=0`, `top_p=1.0`) to isolate temperature; the earlier default top-k hid part of its effect. | [04](notebooks/04_decoding_and_prompting.html) |
| 05–06: Qwen's own 0.6B GGUF example | PR #19 uses `Qwen/Qwen3-0.6B-GGUF:Q8_0`; the old 0.6B Q4 example did not match the publisher's files then. The 4B Q4 example is a different repository. Do not infer that all Qwen sizes offer identical quantizations. | [05](notebooks/05_quantization_and_local_runtimes.html), [06](notebooks/06_serving_and_openai_api.html) |
| 06: disable thinking over an API | Ollama's OpenAI-compatible endpoint uses `reasoning_effort="none"`; native-API `think` is a different interface. vLLM/llama.cpp use `chat_template_kwargs`. Inspect the target server's behavior. | [06](notebooks/06_serving_and_openai_api.html), `src/qwen_workshop/client.py` |
| 07: tool-assisted score | Compute the score from the returned answers instead of printing a constant. It is a measured result only when the corresponding live calls actually run. | [07](notebooks/07_structured_output_and_tools.html) |
| 08–09: corpus size and retrieval | The expanded documentation yields more than a thousand chunks in PR #19, not a fixed 400. Recount your checkout. The NumPy/FAISS thresholds are rough workload guidance, not performance guarantees. | [08](notebooks/08_embeddings_and_search.html), [09](notebooks/09_rag_over_your_notes.html) |
| 10, 17, 19, 20: approval | A model can fill `confirmed="yes"` itself. Calling code must obtain human approval before dispatching a real irreversible action. Later scripted sends are mocks, not an approval mechanism. | [10](notebooks/10_agents_from_scratch.html), §10.9; [safety guide](guides/privacy-and-safety.html) |
| 11: fine-tuning APIs and precision | PR #19 updates trainer arguments, checks native bf16 support (T4 needs fp16), and uses `output_dir` for adapter loading. These changes do not establish a tested GPU training environment. | [11](notebooks/11_finetuning_lora.html) |
| 12: capstone expected answers | Expected values come from the data; allow the documented equivalent number formats and compute relative dates. Do not count merely calling a tool as answer correctness. | [12](notebooks/12_capstone_daily_assistant.html) |
| 13: tiny pretraining | Use the corrected data-size, scale and CPU-time descriptions. Timings and generated prose vary with machine, seed and corpus; a sample output is not a required answer. | [13](notebooks/13_pretrain_a_tiny_model.html) |
| 14: loss masking and deduplication | Completion-only is a desired choice, not a universal trainer default. PR #19 describes the behavior for TRL 1.14.1 and its dataset format. Keep Unicode words when normalizing Kazakh/Russian; inspect contradictory answers before dropping duplicates. | [14](notebooks/14_building_a_training_dataset.html) |
| 15: DPO β | Higher β weights the KL penalty more strongly and keeps the optimum closer to the reference. Lower β permits more drift. The initial margin gradient can be larger at higher β; that does not reverse the optimum's interpretation. Logged rewards already include β. | [15](notebooks/15_preference_tuning_dpo.html), §15.5; [training handbook](handbook/how-llms-are-trained.html) |
| 15: DPO results table | PR #19's table is a reported CPU run with its stated versions/settings. It is not evidence of a rerun with this proposal's pins, and it does not validate GPU precision or training dependencies. | [15](notebooks/15_preference_tuning_dpo.html) |
| 16: diagnostics | The toy network has 65 parameters. Sparse logged gradient norms need not include the actual maximum over all steps; clipping is not a general cure for an excessive learning rate. | [16](notebooks/16_training_diagnostics.html) |
| 17: memory | The full buffer retains the early constraint until overflow; the example's fact store also retains it and survives restart. Windows/summaries can lose it. “Exactly one retains it” confused retention with persistence. | [Agentic AI guide](guides/agentic-ai.html), [17](notebooks/17_tools_and_memory.html) |
| 18: planning | No ready tasks does not mean success: tasks can be failed or blocked. Check completion states and outcome postconditions. | [18](notebooks/18_planning_and_decomposition.html) |
| 19: team costs | The scripted router takes 3 calls (routing, tool call, final reply). The orchestrator takes 8 versus a 2-call specialist: about 4x in this example. These are example counts, not universal architecture costs. | [19](notebooks/19_multi_agent_systems.html), [glossary](guides/glossary.html) |
| 20: financial answers | From `data/expenses.csv`: March groceries = 18,050 KZT; January total = 154,000; biggest January category is fun = 27,350; remaining from a 180,000 budget = 26,000. Check both the answer and the trajectory. | [20](notebooks/20_evaluating_agents.html), §20.2 |
| 20: sample size | The rough pooled two-proportion approximation gives 300 runs/arm for 70% versus 80%, 80% power, two-sided 5% significance. “Non-overlapping intervals” is not the criterion used in this approximation. | [Agentic AI guide](guides/agentic-ai.html), `solutions/exercises.md`, 20-5 |
| 21: finite causal masks | In the float64 example, `-1e9` underflows to exactly zero and does not leak; `-10` leaks. Float16 cannot represent `-1e9`. Treat all-masked rows separately. | [Mathematics handbook](handbook/the-mathematics.html), §2 |
| 21: heads, FLOPs and crossing point | Distinguish textbook 16×64 heads from Qwen3-0.6B's 16 query/8 KV heads of width 128. With query width `w_q` and projection parameters `P`, `n*=P/(2w_q)`: 6,656 textbook versus 3,840 Qwen tokens. | [Mathematics handbook](handbook/the-mathematics.html), §4–6 |
| 21: KV cache | At 32,768 tokens, 28 layers, 8 KV heads of width 128 and 2 bytes/element: 3.76 GB (3.5 GiB). This already includes GQA; without sharing it is 7.52 GB. Do not halve it again. | [Mathematics handbook](handbook/the-mathematics.html), §6 |
| 21: RoPE base | The original illustrative base is 10,000; Qwen3 uses 1,000,000. At head width 128 their slowest-pair wavelengths differ substantially (~54,000 versus ~5.1 million tokens). | [21](notebooks/21_attention_from_scratch.html), exercise 3 |
| 22: language-token costs | Use corrected Kazakh text and same-content parallel passages. The reported ~1.8x Russian/~3x Kazakh are corpus/tokenizer-specific totals against English, not multipliers to apply again to the byte ratio. At illustrative 4.8/1.6 chars/token, 32,768 tokens hold ~157k/~52k characters before overhead. | [22](notebooks/22_kazakh_and_russian.html), [language guide](guides/kazakh-and-russian.html) |

## Dependency erratum

The earlier direct pins combined `huggingface-hub==2.1.1` with
`sentence-transformers==6.1.0`, whose metadata requires Hub `<2.0.0`. A fresh
resolver rejects that combination. This proposal uses Hub `1.33.0`, retains
the other core pins, adds the missing plotting dependency, and selects the
CPU Torch build explicitly. See the [CPU guide](guides/cpu-installation.html)
and [actual validation record](validation/teaching-sync-pr19.html) before using
the environment in class. No full-notebook or GPU compatibility claim follows
from successful resolution or unit tests.
