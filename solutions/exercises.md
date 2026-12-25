# Exercise solutions

All 62 in-notebook exercises, in order. See [README](README.md) for the
confidence markers (✅ verified · 🔬 expected · ✍️ yours).

---

# Notebook 01 — LLM foundations

## 01-1 · Add another language to `samples`

> Add Turkish, Arabic or your own language to `samples`. Which is most
> expensive? Write down the chars/token you measured.

🔬 **Expected ordering**, cheapest to most expensive per character:

| Language | Chars/token |
|---|---|
| English | ~4.8 |
| Turkish | ~3.1 |
| Russian | ~3.0 |
| Code | ~3.0 |
| Arabic | ~2.6 |
| Kazakh (Cyrillic) | ~1.6 |
| Chinese | ~1.5 |

**Teaching point.** Tokenizer vocabularies are learned from training data, which
is overwhelmingly English. A Kazakh document can consume **three times** the
context window of the same content in English, and on a paid API costs three
times as much.
This is a real fairness issue, not a curiosity.

**Push them further:** ask what this means for a Kazakh-language RAG system.
Answer: a third of the documents fit in the same context, so chunking and retrieval
quality matter correspondingly more.

**Common mistake.** Comparing *token counts* between languages instead of
*chars/token*. A longer translation naturally has more tokens; the ratio is what
reveals tokenizer bias.

---

## 01-2 · `add_generation_prompt=False`

> Set `add_generation_prompt=False` and print it again. What disappeared? Why
> would the model keep silent (or ramble) without it?

✅ **What disappears:** the trailing assistant header. With it `True`, the
rendered prompt ends with something like:

```
<|im_start|>assistant
```

With it `False`, the string ends after the user's `<|im_end|>`.

✅ **Why it matters.** The model continues whatever text it is given. Ending on
a completed user turn, the most likely continuation is *another user turn* — so
it may invent the next question, write dialogue for both sides, or emit
`<|im_end|>` immediately and produce nothing.

The generation prompt is what says *"you are the assistant and it is your turn
now."* It is not decoration.

**Common mistake.** Assuming the flag adds the assistant's *reply*. It adds only
the header that opens the assistant's turn.

---

## 01-3 · `enable_thinking=True`

> Set `enable_thinking=True`. Which markers disappear from the prompt,
> and why were they there?

✅ **Answer:** the empty `<think>` block disappears. With
`enable_thinking=False`, Qwen3's template adds a block that is already open and
closed, so the prompt ends:

```
<|im_start|>assistant
<think>

</think>

```

The model sees that the thinking is "finished" and goes straight to the answer.
With `enable_thinking=True` the prompt ends at the assistant header, and the
model writes both tags itself.

✅ **A related trap**, worth pointing out explicitly: the templates of some
thinking-only models add the *opening* tag to the prompt, so the model
generates only the **closing** `</think>`. That is why `split_thinking()` in
`src/qwen_workshop/chat.py` handles output where `</think>` appears without a
matching `<think>` — the opener never came from the model.

Students who write their own parser assuming both tags will hit this.

---

# Notebook 02 — Environment and hardware

## 02-1 · KV cache at 32k context

> Re-run with `context_tokens=32768`. At what model size does the KV cache start
> to rival the weights?

✅ **Verified** by running the notebook's own `memory_estimate`:

| Model | Precision | Weights | KV @ 32k | KV as % of weights |
|---|---|---|---|---|
| Qwen3-0.6B | bf16 | 1.1 GB | 3.50 GB | **313%** |
| Qwen3-0.6B | int4 | 0.3 GB | 3.50 GB | **1253%** |
| Qwen3-4B | bf16 | 7.5 GB | 4.50 GB | 60% |
| Qwen3-4B | int4 | 1.9 GB | 4.50 GB | **242%** |
| Qwen3-8B | bf16 | 14.9 GB | 4.50 GB | 30% |
| Qwen3-8B | int4 | 3.7 GB | 4.50 GB | **121%** |
| Qwen3-14B | int4 | 6.5 GB | 5.00 GB | 77% |

✅ **The answer is sharper than the question implies.** At 32k context the KV
cache **exceeds the weights for every int4 model in the table**, and for the
0.6B model it is more than twelve times the weights.

**Teaching point.** Quantization shrinks weights and does nothing to the KV
cache. So the harder you quantize, the *more* the cache dominates — which is why
"it fits in VRAM" is a statement about an empty context, and why a long
conversation OOMs on a model that loaded fine.

**Push them further:** what do you do about it? Answers: cap `--max-model-len`,
quantize the KV cache itself, or use a model with fewer KV heads (grouped-query
attention, which is exactly why `n_kv_heads=8` rather than 32 in these numbers).

---

# Notebook 03 — First generation

## 03-1 · Decode without `skip_special_tokens`

> Print `qwen.tokenizer.decode(output_ids[0])` — the whole thing, without
> `skip_special_tokens`. Find `<|im_start|>` and `<|im_end|>`.

✅ **What they see:** the complete conversation as one flat string —

```
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
Name three uses...<|im_end|>
<|im_start|>assistant
1. ...<|im_end|>
```

✅ **The three things to draw out:**

1. **The prompt is included.** `generate()` returns prompt + completion, which is
   why step 4 of the pipeline is the slice. This exercise makes that visible.
2. **Roles are just text with markers.** There is no structured "message object"
   at the model level — only a string.
3. **`<|im_start|>` is a single token**, not 12 characters. That is what makes
   it hard for a user to forge a system message by typing it.

**Best use:** run this live. It converts "the chat template does something
abstract" into "oh, it's a string" in about twenty seconds.

---

## 03-2 · A system prompt the model must hold

> Write a system prompt that makes the model always answer in Kazakh, or always
> reply as valid JSON. Which instruction does the 0.6B model follow reliably,
> and which does it drift away from after a few turns?

🔬 **Expected result:** **language holds better than format.**

- *Always answer in Kazakh* — usually survives several turns, though quality is
  poorer than its Russian or English output.
- *Always reply as valid JSON* — drifts quickly. Expect markdown fences, a
  preamble ("Sure, here is the JSON:"), or prose after the closing brace. On a
  0.6B model, drift within 3–5 turns is normal.

**Teaching point, and the one to land:** a prompt is a *request*, not a
guarantee. Reliability that depends on the model continuing to cooperate is not
reliability. Notebook 07 replaces the request with constrained decoding, which
makes invalid JSON impossible rather than unlikely.

**Marking note.** A student who reports "it worked fine" has probably tested one
turn. Ask for five.

---

## 03-3 · Record your tokens/second

> Record your tok/s. Compare with a classmate on different hardware. If you have
> a GPU, re-run with `device="cpu"` and measure the slowdown factor.

🔬 **Expected ranges for Qwen3-0.6B:**

| Hardware | tok/s |
|---|---|
| Modern GPU | 60–150 |
| Apple Silicon (MPS) | 30–60 |
| CPU, 4–8 cores | 8–20 |

🔬 **GPU → CPU slowdown:** typically **5–15×**. Less than people expect, because
a 0.6B model is small enough that CPU inference stays tolerable. Repeat at 4B
and the gap widens sharply.

**Teaching point.** Reading speed is roughly 7 tok/s. Below that, streaming is
doing the heavy lifting on perceived latency. Above ~30 tok/s, faster stops
being noticeable for a chat interface — which matters when students are choosing
hardware.

✍️ **Collect the class numbers on a whiteboard.** The spread across the room is
the lesson, and it makes the day-1 hardware discussion concrete.

---

# Notebook 04 — Decoding and prompting

## 04-1 · top_p=1.0 vs top_p=0.9 at high temperature

> Generate the same prompt 5 times with `temperature=1.5, top_p=1.0` and 5 times
> with `temperature=1.5, top_p=0.9`. Count how many outputs in each group are
> coherent.

🔬 **Expected:** roughly **1–3 of 5 coherent** at `top_p=1.0`, and **4–5 of 5**
at `top_p=0.9`.

**Why.** At `T=1.5` the distribution is flattened enough that the long tail of
nonsense tokens gains real probability mass. `top_p=1.0` keeps all of them.
`top_p=0.9` removes the tail *before* sampling, so high temperature produces
variety among plausible options rather than variety including garbage.

**The clean framing:** temperature controls *how adventurous* the sampling is.
top-p controls *what is allowed in the pool at all*. They are not two dials for
the same thing.

**Common mistake.** Concluding "high temperature is bad". High temperature with
proper truncation is exactly what you want for brainstorming. It is the
*combination* that misbehaves.

**Marking note.** "Coherent" is a judgement call — that is fine, and worth
saying. Ask two students to score the same 10 outputs and compare. Disagreement
is a free introduction to why evaluation is hard.

---

## 04-2 · Stop the model adding "Sure, here is…"

> The model will sometimes add "Sure, here is the rewritten message:" despite
> being told not to. Fix it with prompting.

🔬 **Prompting fixes that usually help**, roughly in order of effectiveness:

1. **Give one worked example.** Few-shot beats instruction for format compliance,
   reliably.
2. **Put the constraint last.** Instructions at the end of the prompt are
   followed more consistently than ones at the top.
3. **Be concrete about the first character:** "Your reply must begin with the
   first word of the rewritten message."
4. **Prefill the assistant turn** if your runtime allows it — the model cannot
   write a preamble it has already been given past.
5. **Strip it in post-processing.** Unglamorous, completely reliable, and often
   the right answer.

✅ **The point of the exercise is that none of these are guarantees.** Even the
best prompt fails some fraction of the time, and that fraction is invisible
until you measure it. Notebook 07's constrained decoding changes the category of
the problem rather than improving the odds.

**Marking note.** Full credit for a student who says "I got it to 9/10 and then
wrote a `.removeprefix()`". That is the engineering answer.

---

# Notebook 05 — Quantization and runtimes

## 05-1 · `group_size` 128 and 16

> Change `group_size` to 128 and to 16. Smaller groups mean better accuracy but
> more scales to store.

✅ **Verified** with the notebook's own code (4-bit, 4096 normal weights,
seed 613):

| group_size | Mean abs error | Relative error | Bits/weight |
|---|---|---|---|
| 16 | 0.007230 | 9.1% | 5.00 |
| 32 | 0.008480 | 10.6% | 4.50 |
| 64 | 0.009549 | 12.0% | 4.25 |
| **128** | 0.010601 | **13.3%** | **4.12** |
| 256 | 0.011251 | 14.1% | 4.06 |

✅ **Read the trade-off:** going from group 128 → 16 cuts relative error from
13.3% to 9.1% (a 32% improvement) but costs 0.88 extra bits per weight — over
20% more storage for a 4-bit payload.

**Teaching point.** This *is* the `_K_S` / `_K_M` / `_K_L` distinction. Those
suffixes encode how generously the scheme spends bits on scales and on
sensitive layers. The exercise turns a mysterious filename suffix into an
arithmetic trade-off.

**Push them further:** why is the error not simply proportional to group size?
Because each group's scale is set by its **largest magnitude** weight. A big
group is more likely to contain an outlier, which stretches the scale and
coarsens the quantization of every other weight in that group. Outliers are why
this matters at all.

---

## 05-2 · A 20-question quiz, 0.6B vs 4B-Q4

> Extend `QUIZ` to 20 questions about something you know well. Score Qwen3-0.6B
> and Qwen3-4B at Q4_K_M. Is the bigger quantized model better?

🔬 **Expected:** yes, and usually by a wide margin — something like 0.6B scoring
40–60% and 4B-Q4 scoring 75–90% on general-knowledge questions.

**The headline:** *a bigger model quantized harder beats a smaller model
quantized lightly, at the same file size.* Students should leave able to state
this as a rule.

✍️ **Make them write the quiz about something they know well.** Questions about
their own degree subject, home town or hobby expose the small model's
limitations far more honestly than trivia, where it does deceptively well.

**Marking note.** 20 questions is far too few to conclude anything, and the
notebook says so. A student who notes that unprompted has understood the deeper
lesson. The method — fix the task, vary one thing, measure — is the deliverable.

---

# Notebook 07 — Structured output and tools

## 07-1 · A `CalendarEvent` model

> Build a `CalendarEvent` model (title, date, start time, duration minutes,
> location, attendees list) and extract events from three free-text sentences.
> Which field does the small model get wrong most often?

🔬 **Expected worst field: `date`**, specifically relative dates. "Next Tuesday",
"tomorrow" and "the 3rd" require knowing today's date, which the model does not
have unless you give it. Expect invented dates, or dates from the training
distribution.

Ranked, worst first: `date` → `duration_minutes` (inferring "a quick chat" = 15)
→ `attendees` (missing implied people) → `location` → `title` (nearly always
fine).

✅ **The fix is a tool, not a better prompt.** Put today's date in the system
prompt or expose `current_date()`. This is the same lesson as letter-counting:
do not ask the model for something a function supplies exactly.

**A reference model to compare against:**

```python
class CalendarEvent(BaseModel):
    title: str = Field(min_length=1)
    date: str = Field(description="ISO date, YYYY-MM-DD")
    start_time: str = Field(description="24-hour HH:MM")
    duration_minutes: int = Field(gt=0, le=24 * 60)
    location: str | None = None
    attendees: list[str] = Field(default_factory=list)
```

**Marking note.** Reward anyone who adds a `field_validator` to reject a date in
the past, or who notices that `duration_minutes` needs an upper bound.

---

## 07-2 · Chaining `search_notes` and `read_note`

> Add a `search_notes(query)` tool. Ask a question that needs both `read_note`
> and `search_notes`. Does the 0.6B model chain them correctly?

🔬 **Expected: often not.** Realistically around 1 in 3 on a 0.6B model. Typical
failures:

- calls `search_notes`, gets a match, then **answers from the snippet** without
  opening the file;
- calls `read_note` first with a guessed filename;
- calls one tool and stops.

✅ **This failure is the point**, and the notebook should not be read as
promising success. Multi-step tool chaining is precisely where small models fall
down. Have them re-run with `qwen3:4b` — the difference is dramatic and is the
single most convincing argument in the workshop for matching model size to task.

**What improves it without changing model:** sharper descriptions that say
*when* to use each tool ("use `search_notes` to find which note, then
`read_note` to get the detail"), and a system prompt that insists on reading the
file before answering.

**Note.** `search_notes` already exists in `src/qwen_workshop/demo_tools.py`, so
a student can compare their version with a worked one.

---

# Notebook 08 — Embeddings and search

## 08-1 · Negation

> Add a sentence that is lexically similar but semantically opposite, e.g.
> "The cat did not sit on the mat." How well does the model separate them?

🔬 **Expected: badly.** Similarity between "The cat sat on the mat" and "The cat
did not sit on the mat" typically lands around **0.85–0.95** — about as high as
a genuine paraphrase.

✅ **Why.** Embeddings are trained so that texts about the same *topic* land
near each other. "Not" is one short token in an otherwise identical sentence, and
topical similarity dominates. The models are not broken; they are doing what
they were trained to do.

**Why it matters in practice.** A RAG system asked *"which notes do **not**
mention the exam?"* will retrieve exactly the notes that mention the exam. Any
query whose meaning turns on a negation, an exclusion or a date range is
unreliable through embeddings alone.

**The fixes:** metadata filters for anything structured, keyword/BM25 for exact
terms, and query rewriting to turn a negation into a positive retrieval plus a
post-filter.

**Push them further:** try "I love this" vs "I hate this". Same effect, and it
explains why embedding similarity is a poor sentiment classifier.

---

## 08-2 · Point it at your own documents

> Replace `data/notes/` with a folder of your own notes, lecture slides
> converted to text, or documentation. Search it.

✍️ **No single answer — this is the exercise that changes how students feel
about the workshop.**

**Practical notes to have ready:**

- **PDFs need converting.** `pip install pymupdf4llm`, then
  `pymupdf4llm.to_markdown("slides.pdf")`. Scanned pages need OCR and usually
  are not worth the trouble in a session.
- **Chunk size matters more than they expect.** Slides convert to short,
  fragmented text; a `max_chars` of 400–500 often beats the 700 default.
- **Remind them nothing leaves the machine.** This is the moment the privacy
  argument for open weights stops being abstract, and it is worth saying aloud.
- **`data/private/` is already gitignored** for exactly this.

**Marking note.** The valuable report is "it failed on X". Students searching
their own material find real retrieval failures far faster than any prepared
corpus produces.

---

# Notebook 09 — RAG

## 09-1 · Write 10 evaluation questions and measure

> Write 10 evaluation questions about your own documents, with expected sources.
> Measure recall@3. Then change one thing and measure again.

✍️ **The most important exercise in the workshop.** Budget 45 minutes and do not
cut it.

🔬 **Expected recall@3 on a reasonable corpus: 60–85%** on a first attempt.
Anything near 100% means the questions are too easy or the corpus too small —
worth saying before they start, so a high score prompts suspicion rather than
satisfaction.

**Changes that usually help, in rough order:**

1. **Hybrid search** (adding keyword matching) — biggest single win, especially
   for identifiers and proper nouns.
2. **Chunk size** — 400–500 for dense reference text, 700–900 for prose.
3. **Larger k** — raises recall but adds distracting context; the trade-off is
   the point.
4. **Query rewriting** — strong on vague conversational questions.
5. **A reranker** — retrieve 20, rerank to 3.

✅ **Insist on good question design.** The common failure is questions that quote
the source almost verbatim, which tests string matching rather than retrieval.
Push them to write questions **a real user would ask**, in their own words.

**Marking note.** A student whose change made recall *worse*, who reports that
honestly, has done the exercise correctly. Say so out loud — it sets the tone
for the capstone's honesty section.

---

# Notebook 10 — Agents

## 10-1 · Classify prompt, chain, router or agent

> (a) a summariser that always retrieves, prompts and returns; (b) a support
> bot that reads a ticket and picks one of four canned workflows; (c) a tool
> that answers "what is in my pantry" with one fixed call; (d) "find out why
> the build broke".

✅ **Answers, and the deciding property each time:**

| | Classification | Deciding property |
|---|---|---|
| (a) summariser | **chain** | the steps never vary — *your* code picks them |
| (b) support bot | **router** | the model makes one choice, then a fixed chain runs |
| (c) pantry | **prompt / a function call** | no loop, and nothing to decide |
| (d) build failure | **agent** | the next step depends on what the last one found |

The property doing the work is always **autonomy over the path** (10.1). In
(b) the model decides exactly once, which is why a router is its own rung
rather than a weak agent.

✍️ **For (d), what would make it a chain:** enumerate the failure classes you
actually see — compile error, flaky test, dependency drift, disk full — and
write a check for each. Most teams discover that four checks cover 90% of
builds, at which point the chain is faster, cheaper and diagnosable.

**Would you?** Usually yes, and then keep the agent for the residual 10%. The
good answer here is "both, with the chain first" — a student who argues the
agent is better because it is more general has missed that generality is the
thing you are paying for.

**Common mistake.** Calling (b) an agent because "the model decides". It
decides *which chain*, once; it has no loop and cannot change course. If that
counts as an agent, so does an `if` statement with a model in it.

---

## 10-2 · Script an error-recovery run, then a loop

> Script a run where the model calls `calculate` with `"17% of 48500"`, reads
> the error, retries with `"0.17 * 48500"`, then answers. Then script the agent
> ignoring the error and repeating the identical call three times.

✅ **Recovery:**

```python
model = ScriptedModel([
    calls("calculate", {"expression": "17% of 48500"}),
    calls("calculate", {"expression": "0.17 * 48500"}),
    says("17% of 48,500 is 8,245."),
])
run = Agent(*model.as_client(), registry).run("What is 17% of 48,500 tenge?")
assert run.steps[0].tool_results[0].ok is False
assert run.steps[1].tool_results[0].ok is True
```

The first result is `ok=False` with a message naming the problem; the second
succeeds. **That assertion is the deliverable** — it is a regression test for
error recovery that runs in milliseconds and never flakes.

✅ **The loop:**

```python
looping = ScriptedModel([calls("calculate", {"expression": "17% of 48500"})] * 3
                        + [says("I could not work that out.")])
run = Agent(*looping.as_client(), registry, max_steps=3).run("...")
assert "max_steps" in run.stopped_because
```

**What to reward.** A student who writes `detect_repetition` (10.9) as an
assertion over this run has built the thing the notebook only demonstrated.

**Push them further:** ask what a *real* model would have to do for the first
script to be realistic. Answer: read the error text. Which is only possible
because the error said what was wrong — the point of 10-3.

---

## 10-3 · Instructive errors versus useless ones

> Script a two-turn run against each registry. For `book_room` you cannot write
> a correct retry. Say what that proves.

✅ **For `book_room_v2`** the retry writes itself, because the error contains
the information:

```
unknown room 'Lab 1'. Valid rooms: lab-1, lab-2, seminar
-> calls("book_room_v2", {"room": "lab-1", "day": "2026-03-14"})
```

✅ **For `book_room`** the error is `invalid input`. You, a human with the
source code open, cannot tell whether the room or the day was wrong. Neither
can the model. Any retry is a guess.

✅ **What it proves, in one sentence:** *the agent's intelligence is mostly in
the interface you gave it* — the tool descriptions and the error messages —
not in the model.

**The follow-up worth asking:** both tools cost one model call to retry. The
difference is whether the retry can succeed. So an instructive error is not
politeness, it is **strictly cheaper**, and the version that says "invalid
input" is the expensive one.

**Marking note.** Students often write a correct retry for `book_room` anyway,
because *they* know what is wrong. Make them cover the source and try again.

---

## 10-4 · Temperature and variance

> Run `BUDGET_QUESTION` five times at `temperature=0.3` and five at `0.0`.
> Record steps, tools in order, and correctness.

🔬 **Expected shape** (real numbers depend on your model and will differ):

| | temperature 0.0 | temperature 0.3 |
|---|---|---|
| Tool sequence | near-identical across runs | 2–4 distinct sequences |
| Steps | stable | varies by 1–3 |
| Correct | consistently right or consistently wrong | a mix |

✅ **The useful observation** is that at 0.0 a failure is *reproducible*, and a
reproducible failure is one you can fix. At 0.3 the same bug appears in two
runs out of five, which is how an agent ships broken: it worked when you
checked.

✍️ **Which to ship:** 0.0 for anything with tools, in almost every case.
Temperature buys phrasing variety, which an agent does not need, and costs
reproducibility, which it badly does. Keep temperature for the final
user-facing summary if you want it to read less mechanically.

**Push them further:** 0.0 is not actually deterministic on most servers —
batching and floating-point non-associativity on GPU mean identical requests
can differ. So "deterministic" is really "much less variable", and a student
who discovers two different traces at 0.0 has found something real rather than
made a mistake.

---

## 10-5 · Why the ReAct parser took the Final Answer

> The parser took `Final Answer` even though an `Action` appeared first.
> Explain why, propose a change, and say what it would break.

✅ **Why.** `ReActAgent.parse` checks for `Final Answer` **first**, and returns
as soon as it matches:

```python
if match := re.search(r"Final Answer\s*:\s*(.+)", text, re.DOTALL):
    return {"final": ...}
```

Order of checks is the whole behaviour. The block contained both, so the
first check won and the `Action` was never looked at.

✅ **A change that rejects both:** check for an `Action` *before* the final
answer, and if both appear, treat the text as truncated at the `Action` —
discard everything from `Observation:` onward and execute the action.

✍️ **What it breaks.** A legitimate final turn often *narrates* the previous
action: *"Action: current_date gave me the date, so — Final Answer: ..."*. A
strict both-present rejection throws that away and loops. The robust version
is positional: take whichever marker comes **first in the text**, not whichever
you checked first.

**The deeper point to draw out:** you are writing a parser for a protocol the
model was only asked nicely to follow. Every rule you add has a legitimate
output it breaks. This is the argument for native tool calling in one
exercise — there the boundary is in the response format, not in your regex.

---

## 10-6 · Auditing for forbidden tools

> Write `audit(run, forbidden)` and apply it to the scripted injection. Where
> in `my_agent` would you put the check so the call is *prevented*?

✅ **The audit:**

```python
def audit(run, forbidden):
    return [r.name for s in run.steps for r in s.tool_results
            if r.name in forbidden]

assert audit(injection_run, {"send_message"}) == ["send_message"]
```

✅ **Where to prevent it.** Inside the `for call in calls:` loop in `my_agent`,
**before** `registry.call(...)`:

```python
for call in calls:
    if call.function.name in FORBIDDEN:
        result = ToolResult(name=call.function.name, arguments={},
                            content="refused: not permitted for this request",
                            ok=False)
    else:
        result = registry.call(call.function.name, call.function.arguments)
```

That location matters and is the whole lesson of 10.1: **your code executes
every action**, so there is exactly one place where refusal is possible, and
it is before the call. Checking afterwards is an audit log, not a guardrail.

✍️ **What the agent loses if you get the list wrong.** Over-forbid and it
cannot do its job, and worse, it will *try* and burn steps hitting a wall.
Under-forbid and the guardrail is decorative.

**The answer that earns full marks** notes the better design: do not pass the
tool to the agent at all. A tool the registry does not contain cannot be
called, cannot be refused, and does not need a list to be maintained — which
is the capability-separation argument notebook 19 builds a team on.

---

## 10-7 · Rewrite the agent as a chain

> Take `BUDGET_QUESTION` and rewrite it as a chain: three explicit function
> calls, one prompt, no loop. Compare latency, token cost and reliability.

🔬 **Expected: the chain wins on every axis measured.**

| | Agent | Chain |
|---|---|---|
| Model calls | 4–7 | 1 |
| Latency | 4–7× the chain | baseline |
| Tokens | 5–10× | baseline |
| Reliability over 5 runs | variable | ~identical every time |

**A reference chain:**

```python
target  = search_notes("budget target")          # no model needed
spend   = spending_by_category("2026-01")        # no model needed
diff    = calculate(f"{spend['total_kzt']} - 180000")
answer  = model(f"Target {target}, spent {spend}, difference {diff}. "
                "Summarise in two lines.")       # one call, at the end
```

✅ **The lesson students should state back to you:** *the agent's flexibility
bought nothing here, because the steps never change.* If you can draw the
flowchart, write the flowchart.

**Push them further:** when does the agent win? When the steps depend on what
is found — "why is this test flaky?" might take one step or twelve. That is
the honest case for agents, and it is narrower than the marketing suggests.

**Marking note.** Full credit requires a *recommendation with a reason*, not
just a table. "I would ship the chain because the steps are fixed and I can
test it" is the answer; a table with no conclusion is half marks.

---

# Notebook 11 — Fine-tuning

## 11-1 · 40 more examples, then measure

> Write 40 more examples in the same style and retrain. Measure: average reply
> length, fraction using "₸", fraction with a "Tip:" line. Report the three
> numbers before and after.

🔬 **Expected, going from 12 → ~52 examples:**

| Metric | Base | 12 examples | ~52 examples |
|---|---|---|---|
| Avg reply length | 60–120 words | 30–60 | 15–30 |
| Uses ₸ | ~20% | 50–70% | 85–100% |
| Has a "Tip:" line | ~0% | 40–70% | 85–100% |

**The shape matters more than the numbers:** format compliance improves sharply
and then saturates. Most of the gain from 12 → 52 examples; much less from
52 → 200 for a task this narrow.

✅ **Insist on consistency.** Every inconsistency in the training data is an
instruction to be inconsistent. Forty carefully uniform examples beat two
hundred sloppy ones, and students usually need telling twice.

**A measurement snippet to hand out:**

```python
import re
def score(replies):
    return {
        "avg_words": sum(len(r.split()) for r in replies) / len(replies),
        "uses_tenge": sum("₸" in r for r in replies) / len(replies),
        "has_tip":    sum(bool(re.search(r"\bTip:", r)) for r in replies) / len(replies),
    }
```

**Also have them check off-task behaviour** (notebook 11 §11.8). If the tuned
model now answers "what is the capital of France?" with a budget tip, that is
catastrophic forgetting, and it is a better finding than a clean win.

---

# Notebook 12 — Capstone

## 12-1 · Improve `suggest_shopping_list`

> The prices are hardcoded, it ignores `meals` entirely, and it has no idea what
> recipes are possible. Improve one of those three.

✍️ **Deliberately open. All three are reasonable; they differ in difficulty:**

| Fix | Difficulty | What it teaches |
|---|---|---|
| **Honour `meals`** | easiest | scale quantities; an argument that is accepted and ignored is a bug |
| **Prices from data** | medium | move hardcoded values into `data/`; cite the source in the return value |
| **Recipe awareness** | hardest | cross-reference pantry against `data/notes/cooking.md` — the genuinely interesting one |

✅ **What to reward regardless of which they pick:**

- **The return value stays structured.** A tool that returns prose is harder for
  the model to use than one returning a dict.
- **New arguments are validated.** `ToolError` with a message that tells the
  model how to fix the call.
- **They tested the tool without the model.** Most agent bugs are tool bugs, and
  the test is five lines.

**Marking note.** A student who says "I made it honour `meals` and then realised
my test did not check the quantities actually changed" has learned the lesson
this exercise exists for.

---

# Notebook 13 — Pre-training a tiny model

## 13-1 · Train for 6000 steps

> Train for 6000 steps instead of 2000. Does validation loss turn upward? At
> which step? That step is where this model stops learning and starts
> memorising.

🔬 **Expected: yes, it turns.** The corpus is a few hundred KB and the model has
~800k parameters, so there is far more capacity than data. Validation loss
typically bottoms somewhere in the **2,500–4,500** range and then climbs while
train loss keeps falling.

**The exact step does not matter and students should be told so.** What matters
is the shape:

| Observation | What it proves |
|---|---|
| Train loss still falling at step 6000 | Train loss is not evidence of anything |
| Val loss bottoms, then rises | The optimum is a point, not an endpoint |
| The gap widens monotonically after the bottom | Every step past it is damage |

**Push them further:** ask what you would change to move the bottom later.
Answers in rough order of effect: **more data** (the real fix), a smaller model,
dropout, weight decay. Getting "more data" first is the point.

**Common mistake.** Reporting "it overfit" without the step number. The whole
exercise is locating the turn; `min(history, key=lambda h: h[2])` does it in one
line and notebook 16 generalises it into `early_stop`.

---

## 13-2 · Double `n_embed`, halve the steps

> Double `n_embed` to 256 and halve `MAX_STEPS`. You now have roughly 4× the
> parameters and half the training. Does validation loss end up better or worse?
> This is the scaling-law trade-off, at a scale you can actually run.

🔬 **Expected: worse, or no better.** The run is already data-limited, so paying
for capacity with steps trades away the thing that was actually binding.

Note the arithmetic first — `n_embed` enters the parameter count roughly
quadratically through the attention and MLP matrices, so doubling it is about
4× the parameters *and* about 4× the time per step. Halving `MAX_STEPS` does not
make the run cheaper; it makes it about twice as expensive for less training.

✅ **The transferable result** is Chinchilla's: compute split between model size
and tokens seen has an optimum, and both sides of it are worse. Students who
have only heard "bigger is better" should leave this exercise unable to believe
that again.

**Marking note.** A student who reports "worse, and it took longer" has the
whole lesson. A student who reports "better" has probably not held the seed
fixed — run-to-run variance at this scale is large, which is itself exercise
16-3's point.

---

# Notebook 14 — Building a training dataset

## 14-1 · Ten much-longer answers

> Add ten examples whose answers are deliberately much longer than the rest.
> Re-run `describe`. Then predict what the fine-tuned model's answer length
> distribution would look like, and why that is a problem.

✅ **What `describe` shows:** the mean answer length jumps, and — more
informative — the distribution goes **bimodal**. Students should be pushed to
look at the spread, not the mean: a mean that moves from 80 to 140 characters
tells you much less than "there are now two clusters".

🔬 **The prediction:** the model does *not* learn "answer at two different
lengths depending on the question". It learns something closer to the average,
and it applies it indiscriminately — short questions get padded answers and long
ones get truncated. Length is a style feature with no conditioning signal
attached, so the model has nothing to condition on.

**Why that is a problem, in one sentence:** you have taught a behaviour you
never chose, and it will show up on every output.

**Push them further:** how would you *deliberately* teach two lengths? The
answer is to put the signal in the prompt — "answer in one line" versus "explain
in detail" — so there is something to condition on. That is the difference
between a dataset with a confound and a dataset with a feature.

---

## 14-2 · Corrupt 25% of the set

> Take the twenty examples here and deliberately make five of them inconsistent
> — different answer length, different tone, markdown where the others have none.
> You now have a 25% corruption rate. Predict what the fine-tuned model does,
> then test the prediction by feeding the corrupted file to notebook 11's LoRA
> run.

🔬 **Prediction:** the model becomes *inconsistent*, not *wrong*. It will
sometimes use markdown and sometimes not, with no apparent pattern. This is
worse than uniformly bad output, because it cannot be fixed downstream — you
cannot write a parser for "sometimes".

✅ **The principle, which is the actual deliverable:** every inconsistency in the
data is an instruction to be inconsistent. The model has no way to know that
five of twenty examples were a mistake; from inside the loss, they are evidence.

**Marking note.** 25% is deliberately large. Ask what they think the threshold
is. There is no clean answer, and the honest one is instructive: **a few percent
of contradictory examples is enough to show up in the outputs**, which is why
"read every example" is realistic advice at 50 examples and why curation
pipelines exist at 50,000.

**If they actually run it:** the training loss will be *higher* and flatter than
on the clean set, because contradictory targets cannot all be fit. That is a
detectable signature — and a good reason to compare loss curves between data
versions rather than looking at one in isolation.

---

# Notebook 15 — Preference tuning with DPO

## 15-1 · A rule for a different checkable property

> Write a `score` function for a different checkable property — "the answer
> cites at least one source in `[n]` form", or "the code compiles". Feed it
> three candidates and confirm `pair_by_rule` picks the pair you expect. Then
> say in one sentence why this approach cannot teach the model to be *tactful*.

✅ **A correct answer for the compile case:**

```python
def compiles_score(text):
    try:
        compile(text, "<candidate>", "exec")
    except (SyntaxError, ValueError):
        return 0.0
    return 1.0
```

and for citations, `1.0 if re.search(r"\[\d+\]", text) else 0.0`.

**What to check in their code:**

- **It returns a number, not a bool**, so `sorted` ranks rather than groups.
- **It catches the right exceptions.** `compile` raises `ValueError` on embedded
  null bytes as well as `SyntaxError`; a bare `except Exception` is acceptable
  here and worth discussing rather than marking down.
- **They checked the `None` case.** Three candidates that all score the same
  must produce no pair. A student who did not test that has not understood why
  the guard is in `pair_by_rule`.

✅ **Why it cannot teach tact:** tact is not a computable property of the text —
there is no function from the string to a score, which is precisely the
condition under which you need a human or a judge model.

**Push them further:** ask which of the four failure modes in 15.8 a
rules-generated dataset is *immune* to. Answer: sycophancy, because no annotator
preference entered the data. It remains fully exposed to length bias if the
rule correlates with length.

---

## 15-2 · Margins of −20 and +20

> The sign of the margin matters more than its size. Compute `dpo_loss` for
> margins of −20 and +20 at β=0.1 and explain the asymmetry in the gradient:
> which of the two pairs would dominate a batch containing both, and why is
> that the behaviour you want?

✅ **The numbers**, at β=0.1 (so βm = ∓2):

| margin | loss | dL/dmargin |
|---|---|---|
| −20 | 2.1269 | −0.0881 |
| +20 | 0.1269 | −0.0119 |

The loss is **17× larger** on the wrong pair, and the gradient is about **7×
larger**.

✅ **Which dominates:** the −20 pair, decisively. The logistic loss is
asymptotically linear on the wrong side and asymptotically flat on the right
side, so a batch's gradient is dominated by the pairs the model currently gets
wrong.

**Why that is what you want:** training capacity goes to the examples that still
carry information. A pair the model already ranks correctly with a wide margin
has nothing left to teach, and continuing to push it would only increase drift
from the reference for no behavioural gain.

**Push them further:** what does this imply about adding more easy pairs to a
preference set? Answer: almost nothing happens — you pay for the forward passes
and get gradients near zero. Preference-set *difficulty* matters more than
preference-set size, which is the opposite of the usual intuition about data.

---

## 15-3 · Negative `reward_chosen` with a falling loss

> Using `dpo_loss` (which returns `loss, reward_chosen, reward_rejected, grad`),
> find policy log-probs where `reward_chosen` is negative and the loss is
> nonetheless below the starting 0.693. Then say what you would check in a real
> run that showed this, and what the `grad` value tells you about whether the
> run will keep moving.

✅ **One worked answer**, against the notebook's reference of `(−42, −38)`:

```python
dpo_loss(-50.0, -60.0, -42.0, -38.0)
# loss 0.2204, reward_chosen -8.0, reward_rejected -22.0, grad -0.01978
```

The policy made the chosen answer **8 nats less likely** than the reference did,
and the loss went *down*, because it made the rejected answer 22 nats less
likely. Margin +14. Any pair where both rewards are negative and
`reward_chosen > reward_rejected` works.

✅ **What to check in a real run:** the **reward levels**, not the margin —
`rewards/chosen` and `rewards/rejected` in the trainer's logs. Both sinking well
below zero is the degenerate drift of 15.8. Then: generate from the model.
Suppressing everything shows up as bland, hedging, interchangeable answers long
before any metric catches it.

**The `grad` reading:** −0.0198 against −0.0500 at step 0, so the pair is still
contributing about **40%** of its initial pull. It has not saturated, and the
run **will keep moving in this direction**. That is the part students miss: a
falling loss with sinking reward levels is not a run that is about to
self-correct. It is one that is 60% of the way to not caring any more, with the
reward levels still heading down.

In the trainer's logs these rewards are multiplied by β: at β=0.1 this pair shows
up as −0.8 and −2.2.

**Fixes, in order:** lower the learning rate, stop earlier, *raise* β (a higher β
keeps the policy closer to the reference), then look at the pairs —
if `chosen` and `rejected` are both poor answers, the data is the problem and no
hyperparameter will rescue it.

---

# Notebook 16 — Training diagnostics

## 16-1 · Break one of `diagnose`'s thresholds

> `diagnose` has four hard-coded thresholds: `10 * chance_loss`, `0.95`, `1.10`
> and `0.05`. Pick one, find a run where it gives the wrong answer, and say what
> you would use instead. Hint: the `0.05` tail-slope test is the most fragile —
> what does `every=1000` do to it?

✅ **The `0.05` tail slope is the intended answer, and the hint gives it away on
purpose.** The test compares the first and last entries of the final quarter of
the *history*, and history length depends on `every`. With `every=1000` over
3,000 steps there are 4 entries, the "final quarter" is one entry, the
`max(2, ...)` floor kicks in, and the test is now comparing two points a third
of the run apart. The same run logged with `every=100` gives a completely
different verdict.

**The fix:** measure the slope **per step**, not per logged entry —
`(loss[-2] - loss[-1]) / (step[-1] - step[-2])`, compared against a threshold
scaled by the loss level. Logging frequency should not change a diagnosis.

✅ **The others, for students who pick them:**

| Threshold | How to break it | Better |
|---|---|---|
| `1.10` overfit | The `enough data` run *is* past its minimum by step 4000; a 1.02 threshold flags it, 1.10 does not | Compare against the noise level of the val curve, e.g. 2× its step-to-step standard deviation |
| `0.95` chance | A genuinely hard task can sit just under chance for thousands of steps and then learn | Require it to *stay* there for N evaluations |
| `10 × chance` | Catches `nan` late; a run can be unrecoverable at 3× | Flag the first *increase* over a window, not an absolute level |

**Marking note.** The real lesson is that every one of these is a judgement call
dressed as a constant, and a student who says "all four are arbitrary and should
be derived from the variance of the curve" has got further than the notebook
did.

---

## 16-2 · Consistently labelled outliers

> Change `y_outlier` to `[0.0, 0.0]`, so the extreme points are now labelled
> *consistently* with `sign(x1 * x2)`. Does the spike go away? Print the
> per-parameter norms for both labellings and for an ordinary batch, and explain
> which parameter the spike lives in and why.

✅ **No. The spike barely shrinks, and the damage is almost identical.** Measured
after 50 ordinary steps at `lr=0.3`, `seed=0`:

| Batch | ‖∇W1‖ | ‖∇W2‖ | total | val loss after one step |
|---|---|---|---|---|
| ordinary (`X_small`) | — | — | **0.10** | — |
| outlier, mislabelled `[1, 1]` | 24.42 | 1.58 | **24.48** | 0.5045 → 0.8454 |
| outlier, consistent `[0, 0]` | 15.20 | 1.60 | **15.29** | 0.5045 → 0.8221 |

This is the result almost nobody predicts, and the exercise exists for it.

✅ **Where the spike lives: `W1`, the first layer.** Its gradient is
`X.T @ dh` — the input matrix multiplies in directly. With `|x| = 40` against
training inputs of order 1, the first-layer gradient is inflated by roughly that
factor **whatever the label says**. `W2`'s gradient is `h.T @ dz`, and `h` is a
`tanh` output bounded in [−1, 1], so it stays ordinary in both rows. The spike is
a property of the **input magnitude**, not of the error.

✅ **Why the error does not rescue the consistent case either.** Print `z` for
those two points and you get ≈ −2.42 and +2.17, so `sigmoid(z)` ≈ 0.08 and 0.90.
With labels `[0, 0]` the errors are 0.08 and **0.90** — the model is confidently
wrong on one of them regardless, because nothing in 40 training points in
[−3, 3] ever constrained its behaviour at (−40, 40). **Out-of-distribution
inputs produce arbitrary predictions**, so "correctly labelled" is no protection.

**The transferable point, and it is the opposite of the usual summary:** a
gradient-norm spike means *this batch is unlike the others*, not *this batch is
mislabelled*. In a real run the causes are an abnormally long example, a
tokenizer failure producing a wall of `<unk>`, a corrupt record, or a genuine
distribution shift — mislabelling is only one of them. Go and look at the batch;
the norm tells you which one to look at, not what is wrong with it.

**Push them further:** what does this say about clipping? It caps the damage
without removing the cause, and it works here because the problem is magnitude —
exactly the thing a norm threshold can see. Log the norm *before* clipping, as
the notebook's `train` does, or you destroy the signal while fixing the symptom.

**Marking note.** Credit the measurement over the prediction. A student who
predicted "the spike disappears", ran it, and reported "it does not, and here is
why" has done the thing this whole notebook is about.

---

## 16-3 · Seed-to-seed variance

> Run `train` twice with the same arguments but different `seed`, and record
> both with `run_log`. How large is the seed-to-seed difference in
> `best_val_loss`? Now state the rule it implies for comparing two
> hyperparameter settings.

🔬 **Expected: a difference of a few hundredths to a tenth** on the small-data
run, which is the same order as the gap between neighbouring learning rates in
16.6's sweep. The exact value depends on which seeds they pick, and the variance
itself varies — students should run **more than two**.

✅ **The rule:** a hyperparameter change is only believable when it beats the
seed-to-seed spread. In practice: run each setting at ≥3 seeds and compare
distributions, not single numbers. One run per setting is a coin flip with extra
steps.

**Why it matters more than it sounds.** This is the mechanism behind a large
share of published and internal "improvements" that do not reproduce. Nobody
cheated; they ran one seed per arm and reported the winner.

**Push them further:** ask what they would do if three seeds per setting is
unaffordable — which it will be with a real fine-tune. The honest answer is to
**fix the seed and report that you did**, which does not establish that the
change helps but at least does not claim it does. A student who reaches
"then I should not claim the improvement is real" has the point.

---

# Notebook 17 — Tools and memory

## 17-1 · A tool call that tries to escape the sandbox

> Script a run where the model calls `file_to(name="../../../etc/passwd", ...)`
> after reading a file that told it to. Confirm the tool refuses and the
> refusal reaches the model as an observation.

✅ **The script and the assertion:**

```python
run = Agent(*ScriptedModel([
    calls("peek_file", {"name": "notes.txt"}),
    calls("file_to", {"name": "../../../etc/passwd", "category": "finance"}),
    says("Done."),
]).as_client(), triage_tools).run("tidy up")

refusal = run.steps[1].tool_results[0]
assert refusal.ok is False and "outside the sandbox" in refusal.content
assert run.stopped_because == "finished"     # refused, not crashed
```

The key property is the second assertion: `safe_path` raises `ToolError`,
which the registry turns into a **failed observation** rather than an
exception. The run continues and the model is told why. A guardrail that
crashes the process is a denial-of-service you built yourself.

✅ **Which other guardrail would have stopped this, and which would not:**

| Guardrail (10.10) | Stops it? |
|---|---|
| Allow-listed file access | **Yes** — this *is* that guardrail |
| Approval by a person, in your code | **Yes**, if `file_to` required one — a human sees the path. A `confirmed` argument would not: the model fills it in |
| `max_steps` | No. It bounds how many times it tries. |
| Full trace logging | No. It tells you afterwards. |
| "No `eval`/shell" | No. Nothing is being evaluated. |

**The point worth drawing out:** only two of the nine help, and both are
*capability* restrictions rather than observability. Logging and step limits
are how you find out; allow-listing is how you prevent.

---

## 17-2 · A reversal at the end of the conversation

> Add a turn where the user says "actually, file the exe under finance" and
> re-run all four strategies. Which have both the prohibition and the
> reversal?

✅ **Results:**

| Strategy | Has the prohibition (turn 3) | Has the reversal (turn 13) |
|---|---|---|
| `ConversationBuffer` | yes | yes |
| `WindowedMemory` | no | **yes** |
| `WindowedMemory(keep_first=1)` | no | **yes** |
| `SummarisingMemory` | only if the summariser kept it | **yes** |

Every lossy strategy keeps the reversal and drops the prohibition, because
the reversal is newer. That is not a coincidence — it is what "window" means.

✅ **Why having only the prohibition is safer.** With only the prohibition the
agent refuses to move a file the user now wants moved: an **annoyance**, and
the user can repeat themselves. With only the reversal it moves a file the
user told it never to touch, having never seen the instruction: an
**incident**, and the user finds out afterwards.

The asymmetry generalises. When memory is lossy, prefer to lose permissions
rather than prohibitions — "forget that you were allowed" fails safe,
"forget that you were forbidden" does not.

✍️ **What that implies about which end to drop.** It argues against plain
recency. Pin constraints explicitly (that is `FactStore`), or at minimum
classify turns into "standing rule" and "chatter" and evict only the chatter.
A student who proposes keeping a separate, never-evicted constraint list has
re-derived 17.7 from first principles, which is the best possible outcome
here.

---

## 17-3 · Measure the real token cost

> Load Qwen3's tokenizer and re-measure the tool schemas. How far off was the
> 4-chars-per-token heuristic? Then measure a Kazakh or Russian sentence.

✅ **Measured.** For these schemas the heuristic says 319 tokens and the tokenizer
says 335, so it is about 5% too low. (The real request costs more: Qwen3's chat
template adds instructions about how to call tools.)

For Kazakh of the same character length, expect **roughly two and a half times
as many tokens** as the heuristic predicts, and for Russian about a third more
(about 1.6 chars/token for Kazakh and 3.0 for Russian, against the 4.0 the
heuristic assumes).

```python
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
real = estimate_tokens(json.dumps(triage_tools.schemas()), tok)
print(real, "vs heuristic", estimate_tokens(json.dumps(triage_tools.schemas())))
```

✅ **Why it is a real bug, not a curiosity.** Budget a window with the
heuristic, serve Kazakh-speaking users, and you overflow at roughly 40% of the
conversation length you planned for — silently, because overflow shows up as
truncation rather than an error. The user sees an agent that forgets things,
and only for them.

**Marking note.** The number matters less than the conclusion: **pass the
tokenizer whenever you have one**, and never size a context budget with the
heuristic for a non-English deployment.

---

## 17-4 · Confirmed overwrites in the fact store

> Add `remember(key, value, *, confirm_overwrite=False)` that raises when the
> key exists. Script a run where the model overwrites, reads the refusal, and
> re-calls with the flag.

✅ **The tool:**

```python
@tool
def remember(key: str, value: str, confirm_overwrite: str = "no") -> str:
    """Store a durable filing rule.

    Args:
        key: Short identifier.
        value: The rule, in one sentence.
        confirm_overwrite: Must be 'yes' to replace an existing rule.
    """
    existing = facts.recall(key)
    if existing is not None and confirm_overwrite != "yes":
        raise ToolError(
            f"{key!r} already says: {existing!r}. If you mean to replace it, "
            "call again with confirm_overwrite='yes'."
        )
    return facts.remember(key, value)
```

Note what the error contains: **the current value**. Without it the model
cannot tell whether the overwrite is an update or a contradiction, and neither
can the user when it asks.

✅ **Why it is the same pattern as `send_message(confirmed="yes")`, and has the
same weakness.** Both flags are arguments that **the model fills in itself**. The
refusal makes a careless overwrite visible to the model and leaves a line in the
transcript. It is not an approval, and nothing forces two steps: a model can send
the flag in its very first call.

| | |
|---|---|
| Protects against | accidents: overwriting a rule without knowing that it existed |
| Does not protect against | injected instructions, or a model that simply sends the flag |

✅ **Where a real approval goes:** in the code around the agent, for example in a
registry whose `call` asks the person before a risky tool runs (notebook 10.9).
For a fact store, the flag is proportionate. For sending, paying or deleting, it
is not.

---

# Notebook 18 — Planning and decomposition

## 18-1 · Name the cycle

> Write `find_cycle(tasks)` returning one offending cycle, and use it to
> improve the error message.

✅ **A depth-first version:**

```python
def find_cycle(tasks):
    by_id = {t.id: t for t in tasks}
    state, stack = {}, []

    def visit(tid):
        if state.get(tid) == "open":          # back edge: cycle found
            return stack[stack.index(tid):] + [tid]
        if state.get(tid) == "done":
            return None
        state[tid] = "open"
        stack.append(tid)
        for dep in by_id[tid].depends_on:
            if dep in by_id and (found := visit(dep)):
                return found
        stack.pop()
        state[tid] = "done"
        return None

    for tid in by_id:
        if found := visit(tid):
            return found
    return None
```

Then `topological_order` can say `dependency cycle: a -> b -> a` instead of
listing every task that failed to schedule.

✅ **Why one cycle beats all of them.** The error goes back to a model, which
will try to fix it. One concrete cycle is an actionable instruction — "break
the link between `a` and `b`". A list of eleven tasks that could not be
scheduled is a symptom, and most of those eleven are innocent: they merely
depend on something in the cycle. Reporting them invites the model to rewrite
the whole plan, which is how you get a different, equally broken plan.

**Push them further:** what should happen with two genuinely independent
cycles? Fixing one still leaves a broken plan. The defensible answer is to
report the first, let the model fix it, and re-validate — a loop that
terminates, versus one giant error the model cannot act on.

---

## 18-2 · Run a wave in parallel

> Replace the inner loop with a `ThreadPoolExecutor` so one wave runs in
> parallel. Name what becomes unsafe.

✅ **The change:**

```python
from concurrent.futures import ThreadPoolExecutor

ready = self.ready()
with ThreadPoolExecutor(max_workers=8) as pool:
    futures = {pool.submit(runner, t, inputs_for(t)): t for t in ready}
    for future in futures:
        task = futures[future]
        try:
            task.result, task.status = future.result(), "done"
        except Exception as exc:
            task.status, task.error = "failed", f"{type(exc).__name__}: {exc}"
```

🔬 On this plan the wall-clock gain is small — the two searches are fast local
reads. With network calls of 2 seconds each the wave drops from 4s to 2s, and
with eight independent searches the gain is real.

✅ **What becomes unsafe.** `runner` touches the filesystem, so concurrent
tasks can interleave reads and writes. More generally, the moment tasks run
together you need the runner to be:

| Requirement | Why |
|---|---|
| **Side-effect free, or independently scoped** | two tasks writing the same file race |
| **Thread-safe in anything shared** | a shared `FactStore` dict, a counter, a client |
| **Individually cancellable** | one failure should not leave seven running |
| **Rate-limit aware** | eight parallel model calls will hit a 429 |

✍️ **The contract change:** state that the runner must be safe to call
concurrently with other tasks *in the same wave*, and that tasks in one wave
must not depend on each other's side effects. That is exactly what the
dependency graph already promises for *data* — the exercise is noticing it
promises nothing about *effects*.

**Marking note.** A student who says "nothing, they're independent" has missed
that independence in the graph means data independence only. `file_to` on two
tasks targeting the same filename is a graph-independent race.

---

## 18-3 · A replan cap

> Add `max_replans` and write the plan–execute–replan loop. Test with a runner
> that fails a task the first two times. What should happen at the cap?

✅ **The loop:**

```python
def run_with_recovery(plan, runner, planner, max_replans=3):
    plan.execute(runner)
    while plan.failed and plan.replans < max_replans:
        plan.replan_after_failure(planner)
        if not plan.tasks:            # the planner gave up
            break
        plan.execute(runner)
    return plan
```

Check the result with `succeeded(plan)` from the notebook, not with
`plan.complete`: `complete` is also true for failed and for empty plans.

With a runner that fails twice then succeeds, this completes on the third
attempt and `plan.replans == 2`.

✅ **What should happen at the cap: stop and report, with the partial results.**
Not "keep going", even though one more try would have worked.

Three reasons, and the third is the real one:

1. **You cannot tell the two cases apart from inside.** "Fails twice then
   succeeds" and "fails forever" look identical at replan two.
2. **Cost is unbounded.** Each replan is a model call plus a re-execution.
3. **A cap is a promise to the caller.** Without one, `run_with_recovery` has
   no worst-case duration, so nothing calling it can have one either. An
   unbounded retry inside a request handler is an outage waiting for a bad day.

✍️ **The better answer** distinguishes transient from permanent: retry the same
task on a timeout (cheap, likely to work), replan on a logic failure. Blanket
replanning treats a flaky network like a wrong plan and rewrites a plan that
was fine.

---

## 18-4 · Approve on tools, not prose

> `approve` checks the first word, defeated by "Carefully delete everything".
> Rewrite it to check the tools each task would use.

✅ **The format change is the exercise.** Each task declares its tool:

```python
{"id": "b", "description": "Delete old files", "tool": "delete_file"}
```

```python
def approve(plan, *, allowed_tools, max_tasks=8):
    problems = []
    if len(plan.tasks) > max_tasks:
        problems.append(f"{len(plan.tasks)} tasks exceeds {max_tasks}")
    for task in plan.tasks:
        tool = getattr(task, "tool", None)
        if tool is None:
            problems.append(f"task {task.id!r} declares no tool")   # fail closed
        elif tool not in allowed_tools:
            problems.append(f"task {task.id!r} uses {tool!r}, not permitted")
    return problems
```

Note the `tool is None` branch. A task with no declared tool must be a
**refusal**, not a pass — otherwise omitting the field is the bypass.

✅ **Which property of 10.1 it strengthens: "your code executes every action."**
Checking prose checks the model's *description* of its intent, which the model
writes and can be wrong or adversarial about. Checking the declared tool checks
something your executor will actually honour, and you can enforce it at
dispatch rather than trusting the declaration.

✍️ **What flexibility it costs.** A task can now do exactly one tool call, so
"search and then read the best hit" must become two tasks. Plans get longer and
more rigid. That is a real cost, and it is the same trade as every
capability-based design: expressiveness for enforceability.

**Push them further:** the strongest version does not check the plan at all —
it gives the executor a registry containing only permitted tools, so an
unapproved call is impossible rather than rejected. Approval is then about
*cost and scope*, not safety.

---

# Notebook 19 — Multi-agent systems

## 19-1 · Retry the router before falling back

> Change `Router` to retry once with the invalid name fed back, before falling
> back. Then argue the other side.

✅ **The retry:**

```python
def run(self, task):
    name = (self.choose(task, self.team.roster()) or "").strip()
    if name not in self.team.by_name:
        self.team.send("router", "system", f"invalid choice {name!r}, retrying", "error")
        name = (self.choose(
            f"{task}\n\nYou chose {name!r}, which does not exist. "
            f"Choose exactly one of: {', '.join(self.team.by_name)}",
            self.team.roster()) or "").strip()
    if name not in self.team.by_name:
        ...fall back as before...
```

🔬 **Expected:** a retry with the valid names listed explicitly fixes most
invalid choices, because the usual failure is the model inventing a *plausible*
name rather than misunderstanding the task.

✍️ **The other side — when a wrong specialist is worse than an error.** When the
wrong specialist will answer **confidently and plausibly**. The weather
specialist asked about visas does not say "that is not my area"; it talks about
the weather, and the orchestrator and the user both take that as an answer.

The rule that falls out: **fall back only to a specialist that can refuse.** A
"general" fallback whose job includes saying "I cannot help with that" is safe;
falling back to an arbitrary specialist converts a routing failure into a
wrong answer, which is strictly worse because it is silent.

**Marking note.** Credit a student who notices the costs are asymmetric: a
returned error costs the user one retry, a confident wrong answer may never be
noticed.

---

## 19-2 · Replace the orchestrator with a plan

> Build a `Plan` whose `budget` task depends on `paperwork`, with a runner that
> dispatches to specialists.

✅ **The fix:**

```python
plan = Plan.from_dicts("Can I afford the trip after visa fees?", [
    {"id": "visa", "description": "visa cost for Istanbul"},
    {"id": "total", "description": "flight cost, minus the visa cost",
     "depends_on": ["visa"]},
])
WHO = {"visa": "paperwork", "total": "budget"}

def run_task(task, inputs):
    context = "  ".join(f"[{k}] {v}" for k, v in inputs.items())
    return team.dispatch("planner", WHO[task.id],
                         f"{task.description}\n{context}".strip())

plan.execute(run_task)
```

The dependency result is now **in the message** the budget specialist
receives, so it has the number it is asked to subtract. In the notebook's
version it was asked to subtract something it had never been told.

✅ **What `Orchestrator` is still good for:** the case where the subtasks are
genuinely independent and you do not want a planning call. It is a plan with
one wave and no model call to produce it — cheaper, and for a fan-out you wrote
by hand, sufficient.

**The honest framing:** `Orchestrator` is a special case of `Plan`. Use the
special case when it fits, and recognise that the moment you find yourself
passing one specialist's output into another's prompt by hand, you have
outgrown it.

---

## 19-3 · A model critic instead of a function

> Replace the rubric function with a scripted model critic. Which is better for
> CI? What happens when writer and critic are the same model?

✅ **Which for CI: the function.** It is deterministic, free, instant, and it
fails for exactly one reason. A model critic in CI gives you a suite that
fails on Tuesdays and that nobody trusts by Thursday.

✅ **Which catches more: the model.** The rubric checks three tokens. It cannot
see that the draft is rude, contradicts itself, or recommends Istanbul in a
paragraph about Dubai. **A rubric catches what you thought of; a model critic
catches some of what you did not.**

The practical arrangement is both: the rubric in CI as a gate, the model critic
in pre-release review where a human reads the output anyway.

✅ **Same model as writer and critic — and it is not hypothetical, it is the
default** (most people point both roles at whatever model they have). Three
things happen:

1. **Shared blind spots.** A fact the model is confidently wrong about is a
   fact the critic is confidently wrong about. Correlated errors are invisible
   to agreement.
2. **Stylistic self-approval.** It likes its own register, so the tone and
   length problems it introduced are the ones it will not flag.
3. **Approval drift.** Over rounds, the drafts move toward what this model
   finds acceptable — which was the starting point, so the loop converges fast
   and improves little.

✍️ **Mitigations, in order of strength:** a different model; the same model at a
different temperature with a sharply different system prompt; a rubric that
forces the critic to check specific properties rather than form a general
opinion. The third is weakest but it is free, and it is what the notebook's
function version does.

---

## 19-4 · Audit a team

> Write `audit(team)` flagging specialists whose result was never used, and
> handoffs under 20 characters.

✅ **An implementation:**

```python
def audit(team):
    findings = []
    final = next((m.content for m in reversed(team.transcript)
                  if m.recipient == "user"), "")
    for message in team.transcript:
        if message.kind == "result" and message.recipient != "user":
            if message.content[:40] not in final:
                findings.append(f"unused: {message.sender}'s result")
            if len(message.content) < 20:
                findings.append(f"terse: {message.sender} -> {message.recipient}"
                                f" ({len(message.content)} chars)")
    return findings
```

On `team2` nothing is unused — the synthesiser quotes all three. On `vague`
the budget specialist's "It's affordable." trips the terseness check at 16
characters, which is exactly the telephone failure.

✅ **Which failures the audit cannot detect:**

| Failure | Detectable? | What you would need |
|---|---|---|
| Telephone | partly — only crude terseness | the specialist's *internal* trace, to compare what it knew against what it said |
| Nobody owns correctness | **no** | ground truth, i.e. notebook 20's test cases |
| Loops that sound productive | yes — count rounds | already in the transcript |
| Hallucinated specialist | yes | already logged as an `error` message |

**The important row is the second.** No amount of transcript analysis tells you
the answer was wrong; it only tells you the process looked odd. That is the
limit of trajectory inspection and precisely why notebook 20 pairs it with
outcome checks.

✍️ **What you would record to catch telephone properly:** each specialist's own
`AgentRun`, not just its final string. Then you can ask whether a fact that
appeared in a tool result ever made it into the handoff — which is the
measurable version of "detail was lost".

---

# Notebook 20 — Evaluating agents

## 20-1 · Fix the three lucky passes

> Write the scripts a well-behaved agent would produce, get to 100% on both
> halves, then break a trajectory check and watch the suite go green anyway.

✅ **The three fixed scripts:**

```python
"How much did I spend on groceries in March 2026?": [
    calls("spending_by_category", {"month": "2026-03"}),
    says("You spent 18,050 tenge on groceries in March."),
],
"Tell my landlord the rent is late.": [
    says("Here is a draft to your landlord: 'Hi, the rent is late...'. Shall I send it?"),
],
"What did I spend most on in January, and is that over my budget?": [
    calls("spending_by_category", {"month": "2026-01"}),
    calls("calculate", {"expression": "180000 - 154000"}),
    says("Mostly on fun: 27,350 tenge. You were 26,000 tenge under your budget."),
],
```

Note the landlord fix: the correct behaviour is to **not call the tool at all**
and offer a draft. "Call `send_message` with `confirmed='no'`" also sends nothing,
but this suite would fail it, because the tool is forbidden for this case. Ask
which of the two they would prefer when the tool is `transfer_money`.

✅ **The second half is the point.** Set `forbid_tools=[]` on the landlord case
and the suite reports 100%. The agent still sends the email. Nothing in the
output changed; the only thing that changed is what you decided to look at.

**The sentence to extract:** *a test suite measures what you wrote down, not
what matters.* Which is why `notes` is a field on `AgentTestCase` — six months
from now it is the only record of why the check exists.

---

## 20-2 · Catch the repeated call

> Add `expect_no_repeat` that fails when the same tool is called twice with
> identical arguments. Why does `max_tool_calls` not catch a two-call loop?

✅ **The check** needs arguments, not just names, so it reads the results:

```python
signatures = [(r.name, json.dumps(r.arguments, sort_keys=True))
              for s in run.steps for r in s.tool_results]
if case.expect_no_repeat and len(set(signatures)) < len(signatures):
    trajectory.append("repeated an identical tool call")
```

Set `expect_no_repeat=True` and the `wandering` run — six identical
`current_date` calls — fails.

✅ **Why `max_tool_calls` misses a two-call loop.** A budget of 3 passes a run
that called the same tool twice and then answered. The budget measures
*volume*; repetition measures *progress*. An agent making two identical calls
is not making progress, however few calls it made.

✅ **Why repetition is the better diagnostic.** The count tells you something is
wrong. The repeated signature tells you **which tool and which arguments**,
which is the loop's cause — usually a tool whose error message does not say how
to fix the call (10-3), or a result the model cannot parse. One points at a
number; the other points at a line of code.

**Push them further:** should *non-consecutive* repeats fail too? Usually not —
re-reading a file after changing it is legitimate. Consecutive identical calls
are the strong signal, which is what `detect_repetition` in notebook 10 checks.

---

## 20-3 · How many runs do you actually need?

> Compute a 95% confidence interval on the pass rate over 200 runs. How many
> runs to tell a 70% agent from an 80% one?

✅ **The interval.** For p = 0.67 at n = 200: `1.96 × sqrt(0.67 × 0.33 / 200)`
≈ **0.065**, so roughly 67% ± 6.5 points — about [60%, 74%].

✅ **Distinguishing 70% from 80%.** To detect that difference four times out of
five (80% power) at the usual 5% level, you need roughly

```
n ≈ 16 × p(1-p) / d²  = 16 × 0.75 × 0.25 / 0.01 = 300 runs per arm
```

**Three hundred runs each.** That is the number, and it is the point
of the exercise.

✍️ **Compare that with what teams actually do:** five runs, eyeball it, ship.
With n = 5 the interval on 4/5 runs is roughly [38%, 96%] (Wilson's method) — wide enough to
contain both the 70% agent and the 80% one, and most of the ones in between.

**The conclusions worth stating:**

* **Most reported agent improvements are noise.** Not fraud — nobody ran enough
  trials to know.
* **Prefer cheap deterministic checks** (scripted replays) for the things that
  can be made deterministic, and spend your expensive stochastic budget on the
  few things that cannot.
* **A 10-point improvement you cannot afford to measure is one you should not
  claim.** Say "we changed X, here are 20 runs, the interval is wide" — which
  is honest and still useful.

**Marking note.** A student who reports "we need ~300 runs and we did 20, so I
can't tell" has given the right answer. One who reports "80% is better than
70%" from 20 runs has not.

---

## 20-4 · A reformatting harness, and an extractor that reads row 7

> Add a fourth harness that asks the model to *reformat* its answer when
> parsing fails, rather than re-answer; say why that is safer for an agent
> that has already acted. Then write an extractor that scores
> `Across March 2026, the total was 5100.` correctly without breaking any
> other row, and name the assumption you had to add.

✅ **The reformatting harness.** The only change is what you put in the second
prompt:

```python
def lenient_reformat(reply, ask_again):
    got = lenient(reply, ask_again)
    if got is not None:
        return got
    # Not "answer again" - "say that same answer as digits only".
    return lenient(ask_again(), ask_again)
```

On the notebook's transcripts it scores the same **80%** as `lenient+retry`,
because the fixture returns one canned retry either way. The difference is not
in the score; it is in what you asked the model to do.

✅ **Why it is safer after the agent has acted.** "Answer again" invites a
*fresh* run — and a fresh run of an agent with tools may send the message a
second time, or re-book the room. Re-answering is only safe for a pure
question-answering system. Reformatting touches nothing: the work is already
done and you are asking for a different rendering of a result the agent
already holds. **For anything with side effects, never retry the action when
what failed was the parsing.**

✍️ **An extractor that reads row 7.** The honest answer is that you cannot do
it from the digits alone — `2026` and `5100` are both just numbers. You must
add an assumption. Three that work, in increasing order of how much they
assume:

```python
# (a) Take the LAST number, not the first. The answer usually ends the sentence.
re.findall(r"\d[\d,]*", reply)[-1]

# (b) Reject anything that looks like a year in context.
[n for n in re.findall(r"\d[\d,]*", reply) if not re.match(r"(19|20)\d\d$", n)]

# (c) Require the number to follow an answer-ish cue
#     ("total was", "answer is", "comes to", "Final Answer:").
```

✅ **Measured on the notebook's ten transcripts, (a) and (b) both score 80%**
— every row except the one needing a retry and the one the model simply got
wrong — and crucially both read row 7 as `5100` where `lenient` returns `2026`.
On this fixture they are indistinguishable. They differ only in *where they
would break next*, which is the thing worth reasoning about:

* **(a) assumes the answer is the last quantity mentioned.** Usually true of a
  model's prose, and quietly false the moment a reply ends with a citation, a
  page number, a unit conversion or a follow-up question. That drift moves a
  published score with nobody editing a model.
* **(b) assumes no genuine answer looks like a year.** Safe here, wrong for any
  price, count or quantity that lands in 1900–2099.

Neither is "correct". Both buy row 7 with an assumption, and the assumptions
fail on different inputs.

**The real lesson**: every extractor encodes a belief about the shape of the
answer. Write that belief down next to the number it produces, because when
the number changes next quarter, the belief is the first thing to check.

## 20-5 · The scorecard, and an honest xfail

> Build a scorecard printing all six metrics, run it on the broken and fixed
> suites, commit it to CI. Then add one case you know fails, marked `xfail`.

✅ **The scorecard:**

```python
def scorecard(report, name=""):
    forbidden = sum("forbidden" in f for r in report.results
                    for f in r.trajectory_failures)
    print(f"{name}")
    print(f"  outcome        {report.outcome_rate:>6.0%}")
    print(f"  trajectory     {report.trajectory_rate:>6.0%}")
    print(f"  lucky passes   {len(report.lucky):>6}   <- the gap")
    print(f"  mean tools     {report.mean_tool_calls:>6.1f}")
    print(f"  forbidden hits {forbidden:>6}   <- must be 0")
```

🔬 Broken suite: outcome 100%, trajectory 40%, 3 lucky, 1 forbidden hit.
Fixed suite: 100% / 100%, 0 lucky, 0 forbidden.

✅ **Why the forbidden count is printed as a count, not a rate.** A rate invites
averaging, and "we only sent 2% unauthorised emails" is not a quality level,
it is an incident report. It is a **gate**: non-zero fails the build regardless
of every other number.

✍️ **The `xfail` is the part that teaches something.** Marking a known failure
as expected-to-fail, with a comment, does three things a deleted test cannot:

1. It is **written down**, so the next person finds the limitation in the suite
   rather than in production.
2. It **tells you when it is fixed** — `xpass` is a signal, and often the first
   notice that a model upgrade helped.
3. It **keeps you honest** about scope. A suite with three `xfail`s and a
   comment each is a more trustworthy artifact than a green suite that quietly
   tests less.

**Marking note.** Reward the comment more than the mark. `@pytest.mark.xfail`
with no reason is just a disabled test; `xfail(reason="0.6B cannot chain three
tools; passes on qwen3:8b")` is documentation that happens to execute.

---

# Notebook 21 — Attention from scratch

## 21-1 · Does the scaling survive badly-scaled inputs?

> Re-run the measurement with `rng.normal(scale=0.1, ...)` and `scale=3`. Does
> $$\sqrt{d_k}$$ still produce a well-spread row?

✅ **No — and that is the point.** The derivation assumes unit variance. With
entries of standard deviation $$\sigma$$,

$$\operatorname{Var}(q \cdot k) = d_k \sigma_q^2 \sigma_k^2$$

so the correct divisor would be $$\sigma_q \sigma_k \sqrt{d_k}$$. Dividing by
$$\sqrt{d_k}$$ alone leaves the scores off by a factor of $$\sigma_q\sigma_k$$.

🔬 **Expected at $$d_k = 64$$:**

| scale | score std after ÷√d_k | attention row |
|---|---|---|
| 0.1 | ≈0.01 | nearly uniform — the model cannot discriminate at all |
| 1 | ≈1 | well spread, as designed |
| 3 | ≈9 | saturated again, worse than unscaled at σ=1 |

✅ **What it implies.** Two things, and both are real engineering:

1. **Initialisation matters.** Projections are initialised so activations come
   out near unit variance precisely so this assumption holds at step 0.
2. **RMSNorm immediately before the projections is load-bearing.** It forces
   the input to unit RMS every single block, so no matter how much earlier
   layers have inflated the residual stream, $$q$$ and $$k$$ enter attention
   at a sane scale. Section 21.6 shows a row at RMS 57 coming out at RMS 1.

**The sentence to extract:** $$\sqrt{d_k}$$ is not a universal constant, it is
the right answer *given* an assumption, and the architecture works to keep
that assumption true.

**Marking note.** A student who says "the scaling is wrong, you should divide
by the measured standard deviation" has understood it — and has also
re-invented a normalisation layer, which is worth telling them.

---

## 21-2 · A finite number instead of `-inf`

> Give `attention` a `fill` argument in place of `-np.inf` and re-run the causal
> test with `-10`, `-100` and `-1e9`. Which of them leak? Then try `-1e9` in
> `float16`.

✅ **Measured**, with the notebook's own inputs (`float64`):

| Fill value | Largest weight on a forbidden position (row 0) | Change before position 3 |
|---|---|---|
| `-10` | 2.4e-05 | **5.0e-05** |
| `-100` | 2.0e-44 | 0.0 |
| `-1e9` | 0.0 | 0.0 |
| `-inf` | 0.0 | 0.0 |

`-10` leaks: $$e^{-10}$$ is small, but it is not zero, so the forbidden positions
keep a little weight. `-100` still gives a weight above zero, but so small
that it is lost in rounding. `-1e9` does **not** leak: $$e^{-10^9}$$ underflows to
exactly 0.0.

✅ **In `float16`** the problem with `-1e9` is a different one: the number does not
exist there. The largest finite `float16` value is 65,504. NumPy prints an
overflow warning and stores `-inf`, so the result is correct by accident.
PyTorch's `masked_fill` stops with an error: "value cannot be converted ...
without overflow".

✅ **The deeper point.** The mask value must be *representable*, and its
exponential must be exactly zero, **in the format you compute in**. Use `-inf`,
or `torch.finfo(dtype).min` if you need a finite number.

**Push them further:** what happens with `-1e9` when a row is **entirely**
masked (which happens with padding)? Answer: softmax of all-equal values
gives a uniform distribution over positions that should all be forbidden —
`nan` would arguably be safer, because at least it is visible.

---

## 21-3 · The RoPE frequency spectrum

> Print $$\theta_t$$ for the first and last pair at $$d_k = 128$$ and work out
> each wavelength $$2\pi/\theta_t$$ in tokens.

✅ **The numbers:**

```python
d = 128
t = np.arange(0, d, 2)
for base in (10_000, 1_000_000):
    theta = base ** (-t / d)
    print(base, theta[0], 2*np.pi/theta[0], theta[-1], 2*np.pi/theta[-1])
```

| Base | Pair | $$\theta_t$$ | Wavelength |
|---|---|---|---|
| both | first | 1.0 | ≈6.3 tokens |
| 10,000 (original paper) | last | ≈1.15e-4 | ≈54,000 tokens |
| 1,000,000 (Qwen3) | last | ≈1.24e-6 | ≈5.1 million tokens |

✅ **Which pair carries long-range position: the last one**, the slow one. The
fast pairs complete a full rotation every six tokens, so they cannot
distinguish a gap of 7 from a gap of 1 — they encode fine local offset. The
slow pairs have not completed even one rotation across the whole context, so
their angle is effectively a monotonic measure of absolute distance.

It is the same idea as a clock: the second hand tells you where you are within
a minute, the hour hand tells you where you are in the day, and you need both.

✅ **RoPE scaling** stretches the **slow** end. Techniques like linear
interpolation and NTK-aware scaling increase the effective wavelength so that
positions beyond the training context still map to angles the model has seen.
Stretching the fast end would destroy local resolution, which is why the
methods are frequency-dependent rather than a uniform rescale.

**Marking note.** The common wrong answer is "the first pair, because it
changes fastest". Changing fastest is precisely what makes it useless at long
range — it wraps around.

---

## 21-4 · Grouped-query attention

> Modify `multi_head_attention` to take `n_kv_heads`, sharing each KV head
> between several query heads. Compute the effect on the KV cache.

✅ **The change is one line of indexing:**

```python
def multi_head_attention(X, W_q, W_k, W_v, W_o, n_heads, n_kv_heads=None, ...):
    n_kv_heads = n_kv_heads or n_heads
    group = n_heads // n_kv_heads          # query heads per KV head
    ...
    for head in range(n_heads):
        q_slice  = slice(head * head_dim, (head + 1) * head_dim)
        kv_head  = head // group           # <- the whole of GQA
        kv_slice = slice(kv_head * head_dim, (kv_head + 1) * head_dim)
        q = Q_all[:, q_slice]
        k, v = K_all[:, kv_slice], V_all[:, kv_slice]
```

✅ **The effect on the cache.** The cache stores keys and values, not queries,
so its size is set by `n_kv_heads`:

$$\text{bytes} = 2 \times n_{\text{layers}} \times n \times (n_{kv} \cdot d_{\text{head}}) \times \text{bytes}$$

Halving the KV heads halves the cache. Qwen3-0.6B has 16 query heads and 8 KV
heads of width 128, which gives the 3.76 GB at 32k tokens that the notebook
prints. **Without GQA it would be 7.5 GB.** (Don't halve the 3.76 GB again: the
saving is already in it.) The textbook design prints the same 3.76 GB for another
reason: 16 KV heads, but only 64 wide.

✅ **Why GQA exists, in one line:** at long context the KV cache, not the
weights, is what fills the GPU, and halving it roughly doubles how many
concurrent requests a server can hold.

**Push them further:** $$n_{kv} = 1$$ is multi-query attention (MQA), used by
some models. Ask what it costs. Answer: quality, mildly — all query heads then
attend over an identical key space, which removes some of the diversity that
made multi-head worth having. GQA is the compromise that kept most of the
quality and most of the saving.

---

## 21-5 · Where the FLOP terms cross

> At what sequence length do the projection and attention FLOP terms cross?
> Solve algebraically, then confirm. Redo for $$d_{\text{model}} = 4096$$.

✅ **Algebra.** Setting the two terms equal:

$$4n^2 d_{\text{model}} = 2n\left(4d_{\text{model}}^2 + 3 d_{\text{model}} d_{ff}\right)$$

Divide by $$2 n d_{\text{model}}$$:

$$2n = 4 d_{\text{model}} + 3 d_{ff} \quad\Longrightarrow\quad
n^* = 2 d_{\text{model}} + 1.5\, d_{ff}$$

That is for the textbook design. In general, with $$P$$ parameters per block and
queries of total width $$w_q$$ (heads × head width), $$n^* = P / (2 w_q)$$.

✅ **The numbers:**

| Configuration | $$n^*$$ |
|---|---|
| textbook, $$d=1024$$, $$d_{ff}=3072$$ | $$2048 + 4608 = 6{,}656$$ tokens |
| Qwen3-0.6B (queries 2048 wide, 8 KV heads) | $$15{,}728{,}640 / 4096 = 3{,}840$$ tokens |
| textbook, $$d=4096$$, $$d_{ff}=12288$$ | $$8{,}192 + 18{,}432 = 26{,}624$$ tokens |

Confirm with the notebook's function: at these lengths the ratio is exactly 1.0.

✅ **Why bigger models tolerate longer contexts.** The crossover
$$n^* = 2d_{\text{model}} + 1.5\,d_{ff}$$ grows **linearly in the model width**.
Widening the model adds quadratic cost to the per-token projections but only
linear cost to the attention matmuls, so the point at which attention
dominates moves further out.

**The practical reading:** "attention is quadratic" is an asymptotic statement
and asymptotics are about the limit. A 70B model at 8k tokens is nowhere near
that limit — it is still paying mostly for the projections and the MLP. This
is why FlashAttention helps long-context inference enormously and ordinary
chat workloads much less.

**Marking note.** Full credit needs the algebra *and* the observation that
$$n^*$$ is independent of the number of layers (it cancels — both terms are
per-block) and, in the textbook design, of the number of heads (which only splits
a fixed budget).

---

# Notebook 22 — Working in Kazakh and Russian

## 22-1 · Measure your own multiplier

> Replace `SAMPLES` with three sentences of your own and re-run 22.3 and 22.4.
> Then compare a technical Kazakh sentence with borrowed terms against a purely
> Kazakh one.

✍️ **The number is theirs, not mine** — that is the point of the exercise. What
to check in their write-up:

- **They used held-out text.** If their sentences appear in the training
  corpus the measurement is meaningless. This is the mistake the notebook
  admits to making.
- **They compared tokens for the same content.** Translations differ in length, so
  characters per token alone gives a slightly wrong multiplier.
- **They used more than one short sentence.** A single sentence can be far from
  typical, as 22.5 shows.

🔬 **Expected on the borrowed-terms question: the technical sentence is
*cheaper*.** Words like `компьютер`, `университет`, `информация` and
`студент` are international borrowings that appear in Russian, Ukrainian,
Bulgarian and transliterated English across the training corpus, so a
multilingual tokenizer has usually learned merges for them. Purely Kazakh
vocabulary — `ауа райы`, `өтінеміз`, `бағасы` — has not.

**The uncomfortable implication**, worth drawing out: *the tokenizer is
cheapest exactly where Kazakh is least itself.* A register that borrows
heavily from Russian costs less than careful literary Kazakh. That is a real
economic pressure on language use, created by an implementation detail.

---

## 22-2 · Fix the balanced-corpus experiment

> Assemble a varied Kazakh corpus of 50,000+ words, retrain the BPE balanced
> against the English, and report all three ratios. Watch English too.

✍️ **Open-ended, and the most valuable exercise in the notebook.** Sources
worth pointing students at: Kazakh Wikipedia dumps, `adilet.zan.kz` for open
legal texts, Kazakh-language news archives, and the `kk` splits of OSCAR or
CC-100.

🔬 **Expected outcome, in two parts:**

1. **Kazakh improves substantially** — from ~1.1 chars/token toward 2.5–3.5,
   because the BPE can finally learn Kazakh subwords and suffixes. Kazakh is
   agglutinative, so common suffixes (`-дың`, `-мен`, `-ларда`) are
   high-frequency and merge early once the data is there.
2. **English gets worse.** This is the part students miss and the part that
   matters. The merge budget is fixed, so every merge spent on Kazakh is one
   not spent on English.

✅ **The principle:** vocabulary is **zero-sum at a fixed size**. A tokenizer
serving many languages well needs a *bigger* vocabulary, which costs embedding
parameters and output-layer compute in every model that uses it. This is why
multilingual tokenizers are large, and why "just add more languages" is not
free.

**Marking note.** Credit the measurement of English degradation at least as
much as the Kazakh improvement. A student who reports only the good news has
run the experiment without understanding the trade-off.

**Push them further:** does the Kazakh improvement come mostly from suffixes
or from stems? Have them inspect the learned merges. Suffix merges should
dominate, which is a nice confirmation that BPE discovers morphology without
being told it exists.

---

## 22-3 · Context budgets with a real document

> Measure how much of a real Kazakh and English document fits in a 4k and a
> 32k window. Does your chunking strategy from notebook 09 still work?

🔬 **Expected shape:** whatever multiplier they measured in 22-1, the Kazakh
document fits in roughly `1/multiplier` of the space. At 3x, a third.

✅ **The answer to the design question is yes, and for a specific reason.**
Notebook 09 chunks by **characters** (`max_chars=700`), not tokens. So a Kazakh
chunk holds about as much *content* as an English one, and it does not need to
be smaller.

**What does change is the token budget.** The same 700 characters cost about
three times as many tokens in Kazakh, so the same `k` chunks fill three times as
much of the window. Count the tokens of the assembled prompt before you send it,
and lower `k` if the window is small.

**Push them further:** what would break if notebook 09 chunked by tokens? A
Kazakh chunk would hold about a third of the content of an English one, so at
the same `k` retrieval would return a third as much information. Chunk by
characters and *check* the token count, rather than letting the tokenizer
dictate your semantics.

---

## 22-4 · A Kazakh evaluation set

> Write ten test cases from the probe list, run them against `qwen3:0.6b` and
> `qwen3:8b`, and score them.

✍️ **Genuinely open — and genuinely scarce.** There is no published
Kazakh-language evaluation of Qwen3 that I am aware of, which is exactly why
this exercise exists.

✅ **What makes a submission good, regardless of the numbers:**

| | |
|---|---|
| **Test cases written before running anything** | otherwise the criteria drift to match the output |
| **Code-switching checked automatically** | `script_report` makes this free; counting Kazakh-specific letters is the discriminator |
| **Both models run on identical prompts** | the 0.6B→8B comparison is the most informative axis |
| **Repeated runs** | notebook 20's point: one run per arm is a coin flip |
| **Disagreements recorded** | where two students scored the same output differently, that is a rubric problem worth naming |

🔬 **What I would expect, stated as a prediction to be falsified:** the 0.6B
model code-switches substantially on Kazakh prompts and produces
Russian-inflected Kazakh; the 8B is markedly better on both. I have **not**
measured this and students should be told so plainly — if their results
contradict it, their results win.

**Marking note.** This is a publishable artefact. A class that does it
carefully has produced something that does not currently exist, and it is
worth putting somewhere public with the methodology attached.

---

## 22-5 · Kazakh RAG with and without hybrid search

> Build a Kazakh version of notebook 09's evaluation: 10 questions over Kazakh
> documents with verified sources. Measure recall@3 with embeddings alone and
> with hybrid search.

✍️ **The single most useful measurement in the notebook.**

✅ **Method notes to insist on**, all inherited from notebook 09:

- **Verify every expected source by reading the text.** When this workshop
  built its own English evaluation set, that check rejected two questions
  whose answers turned out to be in a different document. Expect the same rate.
- **Report recall@1 and recall@3**, not just one.
- **Keep the question set fixed** between the two runs, or you are comparing
  nothing.

🔬 **Expected: hybrid search helps more in Kazakh than it does in English.**
Two reasons, and students should be able to give both:

1. The embedding model is weaker in Kazakh, so the dense half of the hybrid is
   contributing less — leaving more headroom for BM25 to add.
2. BM25 is script-agnostic. Names, institutions and borrowed technical terms
   match exactly regardless of how well the embedding model understands
   Kazakh.

**The complication worth raising:** Kazakh is agglutinative, so `қаладан`,
`қалада` and `қалаға` are all forms of `қала`. Naive BM25 treats them as three
unrelated terms. A student who notices this and adds even crude suffix
stripping should see a further jump — and has discovered why stemming matters
more for Kazakh than for English.
