# Roadmap

Written 17 August 2026, against the first end-to-end measurement of the system
(`eval/results/evaluation_report.md`). Every item below is ordered by what the
measurement actually shows, not by how interesting it would be to build.

## Contents

1. [The measured baseline](#the-measured-baseline)
2. [A caveat that governs everything here](#a-caveat-that-governs-everything-here)
3. [P0 — CONFLICTING never fires](#p0--conflicting-never-fires)
4. [P1 — Replace the provisional labels](#p1--replace-the-provisional-labels)
5. [P2 — CONTRADICT recall drops verdicts into abstention](#p2--contradict-recall-drops-verdicts-into-abstention)
6. [P3 — Reported certainty runs ahead of the evidence](#p3--reported-certainty-runs-ahead-of-the-evidence)
7. [P4 — The coverage gate rejects a covered claim, and misnames why](#p4--the-coverage-gate-rejects-a-covered-claim-and-misnames-why)
8. [P5 — The corpus lacks the papers its own documentation cites](#p5--the-corpus-lacks-the-papers-its-own-documentation-cites)
9. [P6 — Two of three metric families are still unmeasured](#p6--two-of-three-metric-families-are-still-unmeasured)
10. [P7 — Documented latency is wrong](#p7--documented-latency-is-wrong)
11. [Deliberately not on this roadmap](#deliberately-not-on-this-roadmap)

---

## The measured baseline

50 claims, shipped thresholds, in-process pipeline.

| Metric | Value |
|---|---|
| **Verdict accuracy** | **64.0%** (32/50) |
| SUPPORTED | 73.3% (11/15) |
| CONTRADICTED | 46.7% (7/15) |
| CONFLICTING | **0.0% (0/6)** |
| INSUFFICIENT_EVIDENCE | 100% (14/14) |
| Contested claims only | 30.0% (3/10) |
| GRADE exact agreement | 33.3% (12/36) |
| High-confidence errors | 9 (3 polarity inversions, 5 contested-resolved, 1 other) |
| Off-corpus suppression | 100% (10/10), reason correct 10/10 |
| Inconclusive reason correct | 100% (4/4) |
| Median latency | 5271 ms (p95 6486 ms) |

Confusion matrix:

| Expected \ Predicted | SUPP | CONTRA | CONFL | INSUFF |
|---|---|---|---|---|
| **SUPPORTED** | 11 | 0 | 1 | 3 |
| **CONTRADICTED** | 3 | 7 | 0 | 5 |
| **CONFLICTING** | 4 | 1 | 0 | 1 |
| **INSUFFICIENT** | 0 | 0 | 0 | 14 |

The shape matters more than the headline. Abstention is perfect; direction is
mediocre; disagreement is never detected. The system is good at knowing when to
say nothing and bad at saying what the evidence means.

## A caveat that governs everything here

`eval/claims.csv` carries `labeller = "assistant (provisional, not independent)"`.
The labels were produced by the same agent that worked on the pipeline, so
**64.0% is a self-consistency check, not a validation.** It is genuinely useful —
it located 9 high-confidence errors and a dead verdict class, none of which were
visible before — but it cannot be quoted as measured accuracy without that
qualifier, and it must not appear on a CV as a bare number.

One part of the result is not contaminated: the 10 off-corpus claims reuse
nothing from the threshold calibration set, and their labels are unambiguous
(no mental-health corpus can speak to tranexamic acid or to tritium half-lives).
**Off-corpus suppression at 10/10 is a real, independent result.**

P1 exists to remove this caveat.

## P0 — CONFLICTING never fires

**0 of 6.** The system produced CONFLICTING exactly once across all 50 claims —
on EV-16, where SUPPORTED was expected. Every one of the six claims labelled
CONFLICTING resolved to something else: SUPPORTED (4), CONTRADICTED (1),
INSUFFICIENT (1).

This is the highest-value fix for three reasons: it is a whole verdict class at
zero, it drives 5 of the 9 high-confidence errors (`CONTESTED_RESOLVED`), and it
is the capability the demo script spends a full shot on. A system that presents
genuinely disputed questions as settled is failing at its stated purpose.

**Root cause is already visible in the counts.** `conflicting_pairs` requires at
least one SUPPORT *and* one CONTRADICT passage. Across the six CONFLICTING claims
the contradict counts were EV-01 `0`, EV-04 `0`, EV-05 `0`, EV-08 `0`, EV-17 `0`,
EV-19 `2` — five of six had nothing to pair. With CONTRADICT recall at
52.9% and typically one or two genuinely contradicting passages retrieved per
claim, the probability of surfacing one approaches a coin flip — and CONFLICTING
needs it to land every time. The verdict class is gated behind the classifier's
weakest capability.

Work, in order:

1. Reproduce on the 6 claims and confirm the contradicting passages were
   retrieved but misclassified, rather than never retrieved. This distinguishes
   a classifier bug from a retrieval bug and decides everything downstream.
   Cheap: the passages are already in the report.
2. If misclassification, try an asymmetric decision rule — accept CONTRADICT at
   a lower probability than SUPPORT. The classes are not equally costly here and
   there is no reason to hold them to one threshold. Measure on this set.
3. Consider a directional signal independent of the NLI head for the conflict
   test specifically: negation and null-result cues ("no significant", "did not
   differ", "no association") are lexically distinctive and already carry the
   contested-topic queries. A cheap lexical prior feeding the conflict check
   only, never the verdict text, keeps explanations faithful.

## P1 — Replace the provisional labels

Two independent sources are already reachable, and `app/ingestion/cochrane_scraper.py`
exists for the first:

- **Cochrane conclusions as ground truth.** A Cochrane review's authors' conclusion
  is an expert verdict on a claim, produced by people with no stake in this
  pipeline. Extract claim/verdict pairs, run them, score. This is the strongest
  available answer to "who labelled your eval set".
- **SciFact end-to-end.** The dataset is already in `data/scifact/` with
  expert annotations and is currently used only for the stance classifier. Indexing
  its abstracts and running the whole pipeline gives a verdict-level number on
  labels this project did not create.

Neither replaces a domain expert reading these 50 claims, and both change the
corpus under test, which must be stated. But either produces a number that
survives the question the current one cannot.

## P2 — CONTRADICT recall drops verdicts into abstention

**5 of 15** CONTRADICTED claims returned INSUFFICIENT_EVIDENCE with `0/0/10`
counts — ten passages retrieved, nothing classified as directional:
EV-07, EV-24, EV-25, EV-27, EV-39. All five are null-result findings ("no
significant difference", "little evidence", "does not significantly improve"),
which is precisely the linguistic pattern the 52.9% CONTRADICT recall predicts
being missed.

This is the same root cause as P0 and should be attacked with it, but it is
listed separately because the failure mode differs: P0 loses a verdict class,
P2 converts a correct negative finding into silence. Silence is the safer
failure and the reason this is P2 rather than P0.

Note what has already been ruled out: fine-tuning was run twice and **made this
worse** (CONTRADICT recall 52.9% → 17.6%). Do not re-run it as-is. The
documented experiment stands; the next attempt needs a different premise.

## P3 — Reported certainty runs ahead of the evidence

GRADE agreement is **33.3% (12/36)**, and the disagreements are one-directional.
The system reported HIGH on seven claims — EV-11, EV-12, EV-13, EV-14, EV-28,
EV-30, EV-32 — where the underlying papers self-describe as low-certainty,
carry I² up to 99%, or rest on a single preliminary trial. EV-14's own
meta-analysis says "low-certainty evidence"; the system said HIGH.

Over-certainty is worse than a wrong verdict in a triage tool, because it
suppresses the reader's own scepticism. The certainty ladder currently keys
mostly on study-design tier and passage counts; it should also read the
heterogeneity and hedging already present in the retrieved text. `LOW` is the
correct default for a corpus that is 88% published within the last two years and
weighted toward secondary literature.

## P4 — The coverage gate rejects a covered claim, and misnames why

**EV-40** (`Irregular social rhythms increase all-cause mortality`) returned
`NOT_COVERED_BY_CORPUS` with **0 passages in 37 ms** — despite `max_cosine
0.958`, far above the 0.911 floor. It failed on `mean_topk 0.894 < 0.905`.

Two distinct defects:

1. The two conditions are ANDed, so one strong hit surrounded by weak ones is
   rejected. The corpus holds a 19-year cohort study answering this claim directly.
2. The reason is wrong even granting the rejection. `NOT_COVERED_BY_CORPUS`
   asserts the corpus cannot speak to the claim; a 0.958 top hit is evidence
   that it can. The honest reason is `EVIDENCE_INCONCLUSIVE`, and the report's
   own false-insufficient list flags it as the only such case out of nine.

Fix (2) first — it is a correctness bug in a user-facing explanation and cheap.
Fix (1) with care: relaxing the AND will let near-miss off-corpus claims through,
and EV-43/EV-44 already sit at 0.910 against a 0.911 threshold. Do not retune
thresholds on n=20 per side; prefer a rule change that is defensible without
new fitting, such as requiring the mean condition only when `max_cosine` is
itself marginal.

## P5 — The corpus lacks the papers its own documentation cites

`app/ingestion/contested_topics.py` justifies each contested topic by naming the
literature that makes it contested — Kirsch 2008, Fournier 2010, Turner 2008,
Cipriani 2018, Orben & Przybylski 2019, the Rose/Bisson Cochrane reviews.
**None are in the corpus.** 161 of 183 papers (88%) are from 2025–2026;
`ssri_mild_depression_efficacy` is 13 of 14 from 2026 alone.

The measurement made the consequence concrete: **EV-09** ("SSRIs are more
effective than placebo for mild-to-moderate depression") had to be labelled
INSUFFICIENT_EVIDENCE because the corpus holds no paper affirming the claim.
A seeded contested topic contains only one side. The system answered
INSUFFICIENT correctly, so this costs no accuracy — it costs the ability to
demonstrate CONFLICTING on the flagship example, which is P0's problem too.

Fetch the named papers by PMID. Roughly 6–8 records, additive, no query changes.
Then re-index and recalibrate, which is unavoidable and is why this sits below
the fixes that need no corpus change.

**Sampling constraint, standing:** any corpus work targets a uniform number of
papers per topic, never duplicates a record to pad a thin topic, never discards
one to trim a rich topic, and records the shortfall where PubMed cannot supply
the target.

## P6 — Two of three metric families are still unmeasured

`eval/relevance.csv` and `eval/stance_labels.csv` hold headers and nothing else,
so retrieval precision/recall/MRR and per-class stance metrics on *this* corpus
report "not measured" — correctly, rather than as zeros.

Stance labels are the more valuable of the two, because P0/P2 both hinge on
classifier behaviour on this corpus and the only per-class numbers available
today come from SciFact. The passages are already listed in the report; labelling
the ones behind the 9 high-confidence errors is a bounded task that directly
tests the P0 hypothesis.

## P7 — Documented latency is wrong

`docs/demo-script.md` and the README describe ~2–4 s per verification and use
"~2.5 s" in shot 1. Measured: **median 5271 ms, p95 6486 ms, max 7636 ms**.
The mean of 4239 ms is misleading — off-corpus claims resolve in under 50 ms and
drag it down.

One-line documentation fix. Listed because the demo checklist treats the figure
as a health signal, so a stale number reads as a regression during recording.

## Deliberately not on this roadmap

- **Re-running fine-tuning unchanged.** Refuted twice, documented.
- **Retuning coverage thresholds on the current claim set.** n=20 per side; the
  split-half test already shows the honest generalization cost (9/9 off-corpus
  caught, 4/10 in-domain wrongly rejected). More tuning at this sample size
  fits noise.
- **Generating explanations with an LLM.** The project's central constraint.
  Every explanation stays assembled from computed counts and quoted sentences.
- **Expanding the corpus for its own sake.** 183 papers is not the bottleneck;
  CONFLICTING at 0/6 is.
