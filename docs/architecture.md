# Architecture

- [The offline/online split](#the-offlineonline-split)
- [Verdict decision tree](#verdict-decision-tree)
- [Design decisions](#design-decisions)
- [Tests](#tests)
- [Not implemented](#not-implemented)

## The offline/online split

![EvidenceAI architecture](diagrams/architecture.png)

The division down the middle of that diagram is the most important thing about
this system's shape.

**Offline** — scraping, merging, OpenAlex enrichment, validation, chunking and
embedding — runs once, by hand, and produces two files: `data/corpus.json` and
`data/index/`. It calls the network heavily and takes a long time. None of it
happens while a user waits.

**Online** — retrieval, the coverage gate, stance classification, aggregation
and explanation — runs on every `POST /verify` and makes **no network calls at
all**. Both models and the index are loaded once into a process-level singleton
by `main.py`'s lifespan handler, so a request is pure local computation.

That split is why a verification takes 2–4 seconds rather than minutes, and why
the system works with no internet connection once built.

```
claim ──▶ retrieval ──▶ coverage gate ──▶ stance ──▶ aggregation ──▶ explanation
          BM25+dense      raw cosine       NLI per     counts,        assembled
          over FAISS      floors           passage     thresholds     from values
```

One structural detail worth noting: when the coverage gate rejects a claim, the
pipeline skips classification **entirely** rather than classifying and then
discarding. That is 20–40 NLI forward passes not run, which is why an off-corpus
claim returns in about 10 ms against 2–4 s for a covered one.

## Verdict decision tree

![Verdict decision tree](diagrams/verdict-decision-tree.png)

This is a transcription of `pipeline/verdict.py`, and it exists to make one
claim checkable: **abstention here is principled, not ad hoc.** There are
exactly three routes to `INSUFFICIENT_EVIDENCE`, each with a different cause:

| Route | Reason returned | What it means |
|---|---|---|
| Coverage gate fails | `NOT_COVERED_BY_CORPUS` | Nothing in the corpus is about this claim. Evidence list is returned **empty** and classification never runs. |
| Fewer than 3 qualifying **papers** | `EVIDENCE_INCONCLUSIVE` | The corpus covers the topic, but too few independent studies cleared the relevance threshold to aggregate. |
| Zero directional passages | `EVIDENCE_INCONCLUSIVE` | Material was retrieved and classified, but every passage came back neutral. |

The first is a statement about the corpus. The other two are statements about
the evidence. Collapsing them — which is what the system did before the
coverage gate existed — is what let "eating chocolate cake improves stock
market forecasting" come back as a confident `CONTRADICTED`.

The explanation names **which** of the two conditions failed rather than
reporting "and/or". Both can fail at once, but "too little was retrieved" and
"plenty was retrieved and none of it took a side" call for different next steps,
and only one of them is about the size of the corpus.

### The source floor counts papers, not passages

`MIN_RELEVANT_SOURCES` is compared against the number of **distinct
`paper_id`s** among the qualifying evidence. Three passages chunked out of one
abstract are one study reported three times, and a floor they could satisfy
would not be measuring what its name says.

Deduplication applies to the floor only. All qualifying passages still appear in
the evidence list and still count toward the stance tally, because they are
genuinely separate pieces of text the classifier ran on. That does mean a paper
split across several passages carries more weight in the support/contradict
shares than a paper that fits in one — a real limitation, surfaced in the
per-verdict limitations whenever passages outnumber papers rather than left for
the reader to infer.

## Design decisions

### Explanations are derived, never generated

`explanation` is a string assembled from counts, thresholds, and sentences
quoted verbatim out of the retrieved passages. No language model writes any
part of it.

This is the central design commitment of the project, and it is a deliberate
trade of fluency for verifiability. An LLM could write a much better-reading
paragraph. It could also write a well-reading paragraph that does not describe
what the system actually computed, and nothing in the output would show the
difference. A generated explanation is a *plausible* account of a decision; it
is not evidence about that decision.

Everything in an EvidenceAI explanation traces to one of two things a reader
can check on the same page: a number that appears in the counts, or a quotation
that appears in a passage. Rationale sentences are the load-bearing part —
`EvidenceItem.rationale_sentences` is produced by re-running the stance model
on each sentence of the passage and keeping whichever scores highest for the
label that passage already received. It is a readout of the classifier that
made the call, not a separate similarity heuristic run afterwards to justify
it. The mechanism is model-agnostic, so it would apply unchanged to a
fine-tuned checkpoint.

The frontend and the .docx report both surface this to the user rather than
keeping it as an internal note, because "this explanation was derived, not
written" is exactly the property that should inform how much the reader trusts
it.

### Ranking and gating use different signals

Two different questions get asked of retrieval and they cannot share a score.

**Ranking — "which passages are most relevant?"** Hybrid BM25 + dense fusion,
min-max normalised per query, weighted 0.4 / 0.6. Normalisation is correct
here: it puts two incomparable scales on a common footing so they can be summed.

**Gating — "is this claim about anything in the corpus at all?"** The same
normalised score structurally cannot answer this. Because normalisation is
relative to the current query, the top-ranked passage of *every* query is
stretched toward 1.0 — including a query about nothing in the corpus. A
threshold on it asks "is this the best of what we found?" and can never ask "is
any of this actually relevant?".

So the gate uses absolute signals captured **before** normalisation and carried
through `CoverageSignals` untouched:

- `max_cosine` — highest raw claim-passage cosine. Bounded, so comparable across queries.
- `mean_topk_cosine` — mean raw cosine over the top `COVERAGE_TOP_K`. Steadier than the max, where one incidentally-similar passage can carry an unrelated claim over the line.
- `top_bm25` — measured and returned but deliberately **not** gated on. It is unbounded and corpus-frequency-dependent, so there is no stable cross-query scale to put a fixed floor on. Kept as a diagnostic.

Thresholds are measured, not guessed — the useful range of raw cosine is a
property of the embedding model and this corpus. See
[`eval/results/similarity_calibration.md`](../eval/results/similarity_calibration.md)
and the [final report](final-report.md#the-coverage-gate) for the calibration
and its honest failure modes.

### Zero-shot was retained over the fine-tuned model

`STANCE_MODEL_MODE` defaults to `zeroshot` (`facebook/bart-large-mnli`). A
fine-tuned DeBERTa-v3 checkpoint exists as a supported path and measured
**worse** on the metric that mattered.

Two training runs, one on leaked data and one on corrected data, both landed
below the zero-shot baseline on CONTRADICT recall — 52.9% baseline against
29.4% and then 17.6%. The clean run only tied on macro F1 (0.518 vs 0.521)
while buying 7 points of accuracy. Since the entire purpose of fine-tuning was
to improve CONTRADICT detection, and a claim-verification system that cannot
recognise contradicting evidence is failing at its core task, the accuracy gain
does not buy anything worth having.

The full experimental narrative — hypothesis, the label leak, its diagnosis and
fix, the retrain, and the refutation — is in the
[final report](final-report.md#the-fine-tuning-experiment). It is the most
substantial piece of empirical work in the project.

### BLAS threading is pinned to one thread

`faiss-cpu` and `torch` each bundle their own OpenMP runtime — `vcomp140.dll` +
`libopenblas.dll` for faiss, MKL-backed `libiomp5md.dll` for torch — and each
sizes its internal thread pool to the CPU core count **at native-library-load
time**. Running both multithreaded in one process reliably segfaults on Windows
(SIGSEGV, exit 139, no Python traceback) on first concurrent use.

`app/_thread_limits.py` sets `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and
`OPENBLAS_NUM_THREADS` to 1 and **must be imported before torch or faiss
anywhere in the process**. Three things were confirmed experimentally rather
than assumed:

- RSS at crash was ~480 MB on a 16 GB machine, so this was a threading bug despite superficially resembling memory pressure.
- Calling `torch.set_num_threads(1)` / `faiss.omp_set_num_threads(1)` *after* import does **not** prevent it. The variables are read at DLL-load time.
- `KMP_DUPLICATE_LIB_OK=TRUE` alone does not fix it — this is a concurrent-thread-pool crash, not a duplicate-symbol abort.

Single-threaded BLAS costs nothing here: passages are scored one at a time over
a few hundred passages, so intra-op parallelism was never buying throughput.

### Models run on GPU

`stance_model_device` is the single largest factor in responsiveness. A
`/verify` call runs 20–40 `bart-large-mnli` forward passes — one per retrieved
passage, plus one per sentence for rationale extraction — which takes roughly
**140 s on CPU and 2–4 s on an RTX 3050**. That is not a tuning difference; it
is the difference between a demo and an unusable system.

`/health` reports the device it actually landed on, because the failure is
silent: install torch from the CPU wheel index and everything still works, just
seventy times slower.

### Retrieval scores every passage

Both BM25 and dense similarity score the whole corpus rather than each
retriever returning its own top-N for fusion. At a few hundred passages this
costs nothing, and it avoids the common hybrid-search failure where a passage
that ranks well on one signal is dropped for falling outside the other
retriever's cutoff.

### Stance labels are matched by name

The model's own `id2label` is mapped onto SUPPORT / CONTRADICT / NEUTRAL by
label *name*. A fine-tuned checkpoint is not guaranteed to preserve
`bart-large-mnli`'s label ordering, and matching by index would silently invert
verdicts if it did not.

### Verdict shares exclude neutral evidence

Support and contradict shares are computed over directional evidence only.
Including neutral passages in the denominator would let the volume of
background material retrieved shift a verdict across `TIE_MARGIN`, which is
unrelated to whether the literature actually disagrees.

`grade_certainty` is GRADE-*inspired*, not GRADE: a deterministic set of
adjustments over publication tier, preprint share, and evidence volume. Roughly
a third of the corpus carries no tier classification, so the rules treat a weak
tier signal as the normal case. No reviewer assesses risk of bias, imprecision
or publication bias, as real GRADE requires.

### Retracted papers are excluded at index time

`build_index.py` drops any paper flagged `is_retracted` before chunking, so a
retracted paper cannot be retrieved as evidence at all. `is_retracted` is always
a definite boolean and is paired with `openalex_checked`, so "not retracted" and
"never checked" stay distinguishable. The UI and report still carry a retraction
warning for defence in depth, since enrichment can run after an index build.

### Chunking is sentence-aligned

Passages are packed to a token budget on sentence boundaries rather than sliced
by a token window, because rationale extraction re-splits passages into
sentences downstream and a truncated sentence would corrupt that. Token counts
come from the embedding model's own tokenizer, so they match the model that
embeds the result.

### Verdicts persist to SQLite

`POST /verify` writes the full `VerdictResponse` as JSON into
`data/verifications.db` so `GET /verify/{id}` and the .docx report work on a
later request. One file next to the corpus, no service to run.

The write is best-effort by design: the verdict has already been computed and
is about to be returned, so a storage failure logs to stderr and is swallowed
rather than turning a successful verification into a 500.

### PICO is extracted by patterns, and declines rather than guesses

`pipeline/pico.py` pulls Population / Intervention / Comparison / Outcome out of
a claim with a fixed vocabulary and a handful of regular expressions. No model
is involved — which is a limit worth stating plainly rather than hiding behind
the acronym: it handles the shapes claims are usually written in and nothing
else.

Every extractor returns `None` when it is not confident. That asymmetry is
deliberate, because `population` is not only displayed — it drives
`population_match` on every piece of evidence, which is how **indirectness** is
detected: a study measuring a different group from the one the claim is about.
Telling a reader that a trial in adults cannot speak to their claim about
adolescents when it can is a worse failure than telling them nothing.

Two rules keep that honest:

- **Only comparable facets are compared.** Age bands are mutually exclusive, so children vs adults is a real mismatch. "Veterans" and "children" describe different axes and say nothing about each other, so they never produce one.
- **`None` is not `False`.** A passage that names no population at all is *indeterminate*, not mismatched. An abstract that omits its sample is silent, not contradictory.

The parse never filters evidence. Retrieval and the verdict use the claim
exactly as written; the elements are reported so the reader can check how their
claim was read. Both the UI and the report say so at the point of display, and
the report states the indirect count as a floor rather than a census, since
detection only fires where a passage names its sample in covered vocabulary.

## Tests

`pytest` from `backend/`. The suite stubs the models and the index, so it needs
no GPU, no corpus and no network, and runs in about 25 seconds — cheap enough
to run on every edit, which is the only kind of suite that actually gets run.

What it covers: every terminal in the verdict decision tree including all three
routes to `INSUFFICIENT_EVIDENCE`, the coverage gate at and around its floors,
the fusion arithmetic and the raw signals reaching `CoverageSignals`
un-normalised, chunk/offset alignment, storage round-tripping and failure
handling, PICO extraction and indirectness, report structure and the ordering of
the disclaimer, and the API's status codes and `Content-Disposition` forms.

What it does not cover: the models themselves. Whether `bart-large-mnli` labels
a passage correctly is an evaluation question, measured by
[`eval/run_evaluation.py`](../eval/run_evaluation.py) and
[`compare_classifiers.py`](../backend/app/pipeline/compare_classifiers.py)
against labelled data — not something a unit test can assert.

## Not implemented

- **A labelled evaluation set.** The harness and the 50 candidate claims exist; the labels do not yet. See [`eval/README.md`](../eval/README.md).
- **PICO beyond pattern matching.** The vocabulary is fixed, so an intervention or population phrased outside it is reported as not found. Comparison is the weakest element: it relies on explicit comparator phrasing ("compared to", "better than") and finds nothing without it.
