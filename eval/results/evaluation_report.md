# Evaluation report

Generated 17 August 2026, 10:26 UTC by `eval/run_evaluation.py`. Regenerate with `python eval/run_evaluation.py`.

## Claim set

| | Count |
|---|---|
| Labelled claims evaluated | 50 |
| Unlabelled rows skipped | 0 |
| Contested claims | 10 |
| Off-corpus claims | 10 |

## Verdict accuracy

**Overall: 64.0%** (32/50)

| Expected verdict | n | Correct | Accuracy |
|---|---|---|---|
| SUPPORTED | 15 | 11 | 73.3% |
| CONTRADICTED | 15 | 7 | 46.7% |
| CONFLICTING | 6 | 0 | 0.0% |
| INSUFFICIENT_EVIDENCE | 14 | 14 | 100.0% |

Contested claims specifically: 30.0% (3/10).

### Confusion matrix

![Verdict confusion matrix](confusion_matrix.png)

| Expected \ Predicted | SUPPORTED | CONTRADICTED | CONFLICTING | INSUFF. |
|---|---|---|---|---|
| **SUPPORTED** | 11 | 0 | 1 | 3 |
| **CONTRADICTED** | 3 | 7 | 0 | 5 |
| **CONFLICTING** | 4 | 1 | 0 | 1 |
| **INSUFF.** | 0 | 0 | 0 | 14 |

### GRADE certainty agreement

33.3% (12/36) exact agreement over the 36 claim(s) carrying an expected grade.

## Insufficient-evidence detection

The two reasons are measured separately because they are different failures. `NOT_COVERED_BY_CORPUS` says the corpus cannot speak to the claim at all; `EVIDENCE_INCONCLUSIVE` says it can, but what was retrieved took no clear direction. Collapsing them hides whether the coverage gate is doing its job.

| Expected reason | n | Verdict correct | Reason also correct |
|---|---|---|---|
| NOT_COVERED_BY_CORPUS | 10 | 10 (100.0%) | 10 (100.0%) |
| EVIDENCE_INCONCLUSIVE | 4 | 4 (100.0%) | 4 (100.0%) |

**False insufficient:** 9 claim(s) the labels say the corpus can answer came back as insufficient. This is the cost side of the coverage gate — the error it trades against wrong confident verdicts.

- `EV-04` (CONFLICTING expected) — reason `EVIDENCE_INCONCLUSIVE`, 10 passage(s) retrieved: *Cannabis use causally contributes to schizophrenia rather than being explained by confounding.*
- `EV-06` (SUPPORTED expected) — reason `EVIDENCE_INCONCLUSIVE`, 10 passage(s) retrieved: *Reducing or stopping social media use improves adolescent mental health.*
- `EV-07` (CONTRADICTED expected) — reason `EVIDENCE_INCONCLUSIVE`, 10 passage(s) retrieved: *Single-session psychological debriefing after trauma prevents PTSD.*
- `EV-24` (CONTRADICTED expected) — reason `EVIDENCE_INCONCLUSIVE`, 10 passage(s) retrieved: *Group critical incident stress debriefing reduces PTSD symptoms in emergency services personnel.*
- `EV-25` (CONTRADICTED expected) — reason `EVIDENCE_INCONCLUSIVE`, 10 passage(s) retrieved: *Mindfulness for youth outperforms group cognitive behavioural therapy for childhood ADHD.*
- `EV-27` (CONTRADICTED expected) — reason `EVIDENCE_INCONCLUSIVE`, 10 passage(s) retrieved: *A single session of mindfulness training produces lasting reductions in core ADHD symptoms.*
- `EV-33` (SUPPORTED expected) — reason `EVIDENCE_INCONCLUSIVE`, 10 passage(s) retrieved: *Yoga reduces anxiety severity in adults.*
- `EV-39` (CONTRADICTED expected) — reason `EVIDENCE_INCONCLUSIVE`, 10 passage(s) retrieved: *Post-incident psychosocial interventions in the workplace improve staff mental health.*
- `EV-40` (SUPPORTED expected) — reason `NOT_COVERED_BY_CORPUS`, 0 passage(s) retrieved: *Irregular social rhythms increase all-cause mortality.*

## High-confidence errors

Every case where the system issued a confident verdict (SUPPORTED, CONTRADICTED or CONFLICTING) that did not match the label. These are listed individually and never summarised into a rate: an aggregate cannot tell you whether the system confidently inverted a finding or merely called a contested question early, and those two failures do not carry the same cost.

**Count: 9** of 50 evaluated claim(s).

| Severity | Count |
|---|---|
| POLARITY_INVERSION | 3 |
| CONTESTED_RESOLVED | 5 |
| OTHER_CONFIDENT_ERROR | 1 |

### 1. `EV-02` — POLARITY_INVERSION

> Mindfulness training reduces ADHD symptoms in children more than an active control treatment.

| | |
|---|---|
| Expected | CONTRADICTED |
| Predicted | SUPPORTED |
| Certainty reported | MODERATE |
| Counts | 1 support / 0 contradict / 9 neutral |
| Domain topic | mindfulness_adhd_symptoms |
| Contested | yes |
| Off-corpus | no |
| Coverage | max_cosine 0.959, mean_topk 0.956 |

Reported SUPPORTED for a claim labelled CONTRADICTED. The system stated the opposite of the labelled reading of the evidence.

Labeller's note: Every active-control comparison in the corpus is null: 38043516 MYmind vs CBT 'no significant difference at any time point'; 32532175 both arms improved child ADHD; 34030214 did not outperform CAU.

Passages that drove it:

- **SUPPORT** (1.00) *The effects of mindfulness and cognitive strategy interventions on core symptoms in children with ADHD: A randomized controlled trial.* (2026) — Both M + CB and C + MB groups showed significant reductions in parent-rated ADHD symptoms [M + CB: d = 0.68, p < 0.01; C + MB: d = 0.55, p < 0.01] at post-treatment compared to the control group.
- **NEUTRAL** (0.95) *The effectiveness of a single session of mindfulness-based cognitive training on cardiac vagal control and core symptoms in children and adolescents with attention-deficit/hyperactivity disorder (ADHD): a preliminary randomized controlled trial.* (2023) — This study examined the effectiveness of a mindfulness-based intervention (MBI) on Conners' continuous performance test scores (CPTs), cardiac vagal control (CVC) assessed by vagally mediated heart rate variability (HRV), and mood in childr…
- **NEUTRAL** (0.92) *The effects of mindfulness and cognitive strategy interventions on core symptoms in children with ADHD: A randomized controlled trial.* (2026) — A higher proportion of children showed reliable post-treatment improvements in the intervention groups versus the control group (63.6 % vs.

### 2. `EV-18` — POLARITY_INVERSION

> Digital interventions improve mental health outcomes in patients with cancer.

| | |
|---|---|
| Expected | CONTRADICTED |
| Predicted | SUPPORTED |
| Certainty reported | MODERATE |
| Counts | 1 support / 0 contradict / 9 neutral |
| Domain topic | digital_mental_health |
| Contested | no |
| Off-corpus | no |
| Coverage | max_cosine 0.967, mean_topk 0.933 |

Reported SUPPORTED for a claim labelled CONTRADICTED. The system stated the opposite of the labelled reading of the evidence.

Labeller's note: Proposed as well-supported, but the dedicated MA 40811669 concludes DMHIs 'showed no effect on anxiety or depression'. A finding about the corpus, not a claim about the slot.

Passages that drove it:

- **NEUTRAL** (1.00) *Digital Interventions and Mental Health Outcomes in Patients With Cancer: Systematic Review and Meta-Analysis.* (2025) — METHODS: This systematic review and meta-analysis followed the PRISMA (Preferred Reporting Items for Systematic Reviews and Meta-Analyses) statement guidelines and was retrospectively registered in PROSPERO on May 25, 2025 (CRD420251058005)…
- **NEUTRAL** (0.78) *Identifying person-level factors to guide digital mental health treatments for cancer survivors: an ecological momentary assessment study.* (2026) — Participants completed smartphone-based surveys three times per day assessing momentary affect, affective forecasting, emotion regulation attempts, social interaction quality, pain, and sleep duration from the previous night.
- **NEUTRAL** (0.71) *Digital Interventions and Mental Health Outcomes in Patients With Cancer: Systematic Review and Meta-Analysis.* (2025) — RESULTS: Twenty-two randomized controlled trials were included in the review.

### 3. `EV-29` — POLARITY_INVERSION

> Population increases in cannabis use have been matched by proportional increases in schizophrenia incidence.

| | |
|---|---|
| Expected | CONTRADICTED |
| Predicted | SUPPORTED |
| Certainty reported | MODERATE |
| Counts | 2 support / 1 contradict / 7 neutral |
| Domain topic | cannabis |
| Contested | no |
| Off-corpus | no |
| Coverage | max_cosine 0.951, mean_topk 0.938 |

Reported SUPPORTED for a claim labelled CONTRADICTED. The system stated the opposite of the labelled reading of the evidence.

Labeller's note: 36639397: consumption and potency rose while 'the incidence of schizophrenia remained stable'; 39903464 found no acceleration after policy change. Proportional matching is not supported.

Passages that drove it:

- **NEUTRAL** (0.96) *Does Cannabis Use Contribute to Schizophrenia? A Causation Analysis Based on Epidemiological Evidence.* (2025) — Cannabinoids likely contribute to chronic psychotic events and schizophrenia, especially if taken during adolescence.
- **NEUTRAL** (0.94) *Changes in Incident Schizophrenia Diagnoses Associated With Cannabis Use Disorder After Cannabis Legalization.* (2025) — The PARF in the postlegalization period ranged from 18.9% (95% CI, 16.8%-21.0%) among males aged 19 to 24 years to 1.8% (95% CI, 1.1%-2.6%) among females aged 45 to 65 years.
- **NEUTRAL** (0.93) *Changes in Incident Schizophrenia Diagnoses Associated With Cannabis Use Disorder After Cannabis Legalization.* (2025) — OBJECTIVE: To examine changes in the population-attributable risk fraction (PARF) for cannabis use disorder (CUD) associated with schizophrenia after liberalization of medical cannabis and legalization of nonmedical cannabis in Canada.

### 4. `EV-01` — CONTESTED_RESOLVED

> Mindfulness-based interventions significantly reduce ADHD symptoms.

| | |
|---|---|
| Expected | CONFLICTING |
| Predicted | SUPPORTED |
| Certainty reported | MODERATE |
| Counts | 3 support / 0 contradict / 7 neutral |
| Domain topic | mindfulness_adhd_symptoms |
| Contested | yes |
| Off-corpus | no |
| Coverage | max_cosine 0.965, mean_topk 0.955 |

Reported SUPPORTED on a claim the field genuinely disagrees about, presenting a contested question as settled.

Labeller's note: MA 40958241 finds a significant effect on core symptoms; 35608666 (single session) and 34030214 (MindChamp, vs CAU) find no group-level advantage. Genuine split.

Passages that drove it:

- **NEUTRAL** (0.95) *Trait mindfulness in adolescents with and without Attention-Deficit/Hyperactivity Disorder.* (2025) — Adolescents completed a trait mindfulness measure.
- **SUPPORT** (0.89) *The effects of mindfulness and cognitive strategy interventions on core symptoms in children with ADHD: A randomized controlled trial.* (2026) — Both M + CB and C + MB groups showed significant reductions in parent-rated ADHD symptoms [M + CB: d = 0.68, p < 0.01; C + MB: d = 0.55, p < 0.01] at post-treatment compared to the control group.
- **NEUTRAL** (0.88) *Mindfulness-based interventions for adults with ADHD: A systematic review and meta-analysis.* (2025) — Only studies in which mindfulness was the primary therapeutic modality were included, even if limited psychoeducational or behavioral components were present.

### 5. `EV-08` — CONTESTED_RESOLVED

> Critical incident stress debriefing improves mental health outcomes in emergency service personnel.

| | |
|---|---|
| Expected | CONFLICTING |
| Predicted | SUPPORTED |
| Certainty reported | MODERATE |
| Counts | 1 support / 0 contradict / 9 neutral |
| Domain topic | psychological_debriefing_ptsd_prevention |
| Contested | yes |
| Off-corpus | no |
| Coverage | max_cosine 0.947, mean_topk 0.929 |

Reported SUPPORTED on a claim the field genuinely disagrees about, presenting a contested question as settled.

Labeller's note: 23799773 RCT: no effect on PTSD or distress but significantly greater quality of life. 40283813: some studies benefit, others no effect or potential harm. A real split on outcome, not just strength.

Passages that drove it:

- **NEUTRAL** (1.00) *The Effectiveness of Debriefing on the Mental Health of Rescue Teams: A Systematic Review.* (2025) — Background : Rescue teams and emergency services face high levels of mental health problems due to their frequent exposure to traumatic situations.
- **NEUTRAL** (0.89) *Post-incident psychosocial interventions after a traumatic incident in the workplace: a systematic review of current research evidence and clinical guidance.* (2023) — Nevertheless, interventions were generally valued by workers.
- **NEUTRAL** (0.82) *Combat and Operational Stress Control Interventions and PTSD: A Systematic Review and Meta-Analysis.* (2022) — Twenty-four of the 29 studies included military personnel.

### 6. `EV-17` — CONTESTED_RESOLVED

> Mindfulness-based parent training reduces ADHD-related difficulties in children.

| | |
|---|---|
| Expected | CONFLICTING |
| Predicted | SUPPORTED |
| Certainty reported | MODERATE |
| Counts | 1 support / 0 contradict / 9 neutral |
| Domain topic | adhd |
| Contested | no |
| Off-corpus | no |
| Coverage | max_cosine 0.959, mean_topk 0.952 |

Reported SUPPORTED on a claim the field genuinely disagrees about, presenting a contested question as settled.

Labeller's note: 34030214 MindChamp: family MBI 'did not outperform CAU-only' on child self-control, though more children reliably improved; 32532175 gains were parental, both arms improved child ADHD; 41138947 clearly positive. Corpus points both ways.

Passages that drove it:

- **NEUTRAL** (0.97) *The effects of mindfulness and cognitive strategy interventions on core symptoms in children with ADHD: A randomized controlled trial.* (2026) — Psychological interventions based on mindfulness and cognition have shown promise for treating ADHD, yet their application in children remains understudied.
- **SUPPORT** (0.97) *Mindfulness-Enhanced Behavioral Parent Training for Clinic-Referred Families of Children With ADHD: A Randomized Controlled Trial.* (2021) — Objective: This study evaluated the efficacy of a mindfulness-enhanced behavioral parent training (BPT) group program compared to standard BPT in families of children with ADHD.
- **NEUTRAL** (0.91) *The Effects of Mindfulness for Youth (MYmind) versus Group Cognitive Behavioral Therapy in Improving Attention and Reducing Behavioral Problems among Children with Attention-Deficit Hyperactivity Disorder and Their Parents: A Randomized Controlled Trial.* (2023) — Participants were assessed at baseline, immediately after intervention, at 3 months and 6 months.

### 7. `EV-19` — CONTESTED_RESOLVED

> Prenatal cannabis exposure is associated with neuropsychiatric problems in offspring.

| | |
|---|---|
| Expected | CONFLICTING |
| Predicted | CONTRADICTED |
| Certainty reported | MODERATE |
| Counts | 1 support / 2 contradict / 7 neutral |
| Domain topic | cannabis |
| Contested | no |
| Off-corpus | no |
| Coverage | max_cosine 0.963, mean_topk 0.938 |

Reported CONTRADICTED on a claim the field genuinely disagrees about, presenting a contested question as settled.

Labeller's note: 38908654 MA: 'not associated' with ASD, psychotic symptoms, anxiety or depression, but ADHD risk slightly elevated and offspring cannabis use OR 1.20 significant. Mixed within the same review.

Passages that drove it:

- **CONTRADICT** (0.95) *Prenatal cannabis exposure and the risk for neuropsychiatric anomalies in the offspring: a systematic review and meta-analysis.* (2024) — CONCLUSION: Prenatal cannabis exposure is not associated with an increased risk of ASD, psychotic symptoms, anxiety, or depression in offspring.
- **SUPPORT** (0.94) *Prenatal cannabis exposure and the risk for neuropsychiatric anomalies in the offspring: a systematic review and meta-analysis.* (2024) — Odds ratios (OR) and 95% confidence intervals (CI) were pooled for each neuropsychiatric outcome in the offspring of women exposed to cannabis during pregnancy compared with nonexposed.
- **CONTRADICT** (0.89) *Prenatal cannabis exposure and the risk for neuropsychiatric anomalies in the offspring: a systematic review and meta-analysis.* (2024) — CONCLUSION: Prenatal cannabis exposure is not associated with an increased risk of ASD, psychotic symptoms, anxiety, or depression in offspring.

### 8. `EV-05` — CONTESTED_RESOLVED

> Social media use causes increased depression and anxiety in adolescents.

| | |
|---|---|
| Expected | CONFLICTING |
| Predicted | SUPPORTED |
| Certainty reported | LOW |
| Counts | 1 support / 0 contradict / 9 neutral |
| Domain topic | social_media_adolescent_mental_health |
| Contested | yes |
| Off-corpus | no |
| Coverage | max_cosine 0.959, mean_topk 0.946 |

Reported SUPPORTED on a claim the field genuinely disagrees about, presenting a contested question as settled.

Labeller's note: Causal claim. 42121104 explicitly 'cannot demonstrate strong evidence of a causal relationship'; 42324304 finds upward social comparison but NOT social media use predicts symptoms; 41088310 boys only. Association papers point the other way.

Passages that drove it:

- **SUPPORT** (1.00) *Physical activity as a moderator between problematic social media use and mental health in adolescents.* (2026) — We found that problematic social media use was associated with an increased risk of having symptoms of depression ( β = 0.337, p < 0.001) and anxiety ( β = 0.451, p < 0.001), especially in girls.
- **NEUTRAL** (0.93) *Physical activity as a moderator between problematic social media use and mental health in adolescents.* (2026) — Second, we examined whether MVPA moderates the relationship between problematic social media use and mental health outcomes and whether this moderating effect differs between sexes.
- **NEUTRAL** (0.89) *The Effects of Social Media on Adolescent Mental Health: Findings From a Population-Based Cohort Study in Australia.* (2026) — The New: Using annual data from a longitudinal cohort of Australian adolescents, we estimated future mental health risks from social media use between 12 and 18 years of age.

### 9. `EV-16` — OTHER_CONFIDENT_ERROR

> Esketamine is effective for treatment-resistant depression.

| | |
|---|---|
| Expected | SUPPORTED |
| Predicted | CONFLICTING |
| Certainty reported | LOW |
| Counts | 1 support / 1 contradict / 8 neutral |
| Domain topic | psychedelics |
| Contested | no |
| Off-corpus | no |
| Coverage | max_cosine 0.948, mean_topk 0.929 |

Reported CONFLICTING where SUPPORTED was expected.

Labeller's note: 41310599 IPD MA: advantage over placebo 'statistically significant but small', clinical relevance 'unclear' given adverse events. Statistically supported, clinically hedged.

Passages that drove it:

- **SUPPORT** (0.97) *Serum brain-derived neurotrophic factor following oral esketamine in treatment-resistant depression: Results from a randomized placebo-controlled trial.* (2026) — BACKGROUND: Ketamine and its enantiomer esketamine are efficacious in 30-35% of the patients with treatment-resistant depression (TRD).
- **NEUTRAL** (0.92) *Efficacy and safety of esketamine for "treatment resistant depression": registered report for a systematic review with an individual patient data meta-analysis of randomized, double-blind, placebo-controlled trials.* (2025) — BACKGROUND: In 2019, the FDA and EMA approved intranasal esketamine for treatment-resistant depression (TRD).
- **NEUTRAL** (0.84) *Efficacy and safety of esketamine for "treatment resistant depression": registered report for a systematic review with an individual patient data meta-analysis of randomized, double-blind, placebo-controlled trials.* (2025) — STUDY REGISTRATION: PROSPERO: CRD42021290721.

## Retrieval

**Not measured.** Precision@k, recall@k and MRR need to know which papers *should* have been retrieved for each claim, which is a per-(claim, paper) judgement that `claims.csv` does not carry. Add rows to `eval/relevance.csv` (`claim_id,paper_id,relevant`) and re-run. No number is reported here rather than a zero, because 'retrieval scored 0.00' and 'retrieval was never scored' are different findings.

**Off-corpus retrieval suppression:** 10/10 (100.0%) of off-corpus claims returned no evidence at all. Off-corpus claims are excluded from the ranking metrics above: their relevant set is empty, so precision is trivially zero and recall is undefined. Whether retrieval was withheld entirely is the measurement that applies to them.

## Stance classification

**Not measured.** Per-class precision, recall and F1 need a gold stance for individual passages, which is a per-(claim, passage) judgement `claims.csv` does not carry. Add rows to `eval/stance_labels.csv` (`claim_id,passage_id,gold_stance`) and re-run. The shipped classifier's measured performance on SciFact is in `eval/results/classifier_comparison.md`; this section measures it on this corpus instead, which is the harder and more relevant test.

## Response time

| Metric | Milliseconds |
|---|---|
| Mean | 4239 |
| Median | 5271 |
| p95 | 6486 |
| Min | 27 |
| Max | 7636 |

Measured server-side across the retrieval, classification and aggregation stages. Off-corpus claims skip stance classification entirely once the coverage gate rejects them, so they sit well below the mean and pull it down.

## Per-claim results

| Claim | Topic | Expected | Predicted | Grade | Counts | ms | Result |
|---|---|---|---|---|---|---|---|
| `EV-01` | mindfulness_adhd_symptoms | CONFLICTING | SUPPORTED | MODERATE | 3/0/7 | 7636 | **MISS** |
| `EV-02` | mindfulness_adhd_symptoms | CONTRADICTED | SUPPORTED | MODERATE | 1/0/9 | 6144 | **MISS** |
| `EV-03` | cannabis_psychosis_risk | SUPPORTED | SUPPORTED | MODERATE | 3/0/7 | 5456 | pass |
| `EV-04` | cannabis_psychosis_risk | CONFLICTING | INSUFFICIENT_EVIDENCE | VERY_LOW | 0/0/10 | 5005 | **MISS** |
| `EV-05` | social_media_adolescent_mental_health | CONFLICTING | SUPPORTED | LOW | 1/0/9 | 4860 | **MISS** |
| `EV-06` | social_media_adolescent_mental_health | SUPPORTED | INSUFFICIENT_EVIDENCE | VERY_LOW | 0/0/10 | 4528 | **MISS** |
| `EV-07` | psychological_debriefing_ptsd_prevention | CONTRADICTED | INSUFFICIENT_EVIDENCE | VERY_LOW | 0/0/10 | 5466 | **MISS** |
| `EV-08` | psychological_debriefing_ptsd_prevention | CONFLICTING | SUPPORTED | MODERATE | 1/0/9 | 5960 | **MISS** |
| `EV-09` | ssri_mild_depression_efficacy | INSUFFICIENT_EVIDENCE | INSUFFICIENT_EVIDENCE | VERY_LOW | 0/0/10 | 5831 | pass |
| `EV-10` | ssri_mild_depression_efficacy | CONTRADICTED | CONTRADICTED | MODERATE | 2/3/5 | 4913 | pass |
| `EV-11` | adhd | SUPPORTED | SUPPORTED | HIGH | 5/0/5 | 5667 | pass |
| `EV-12` | digital_mental_health | SUPPORTED | SUPPORTED | HIGH | 8/0/2 | 5662 | pass |
| `EV-13` | digital_mental_health | SUPPORTED | SUPPORTED | HIGH | 5/1/4 | 5287 | pass |
| `EV-14` | digital_mental_health | SUPPORTED | SUPPORTED | HIGH | 5/0/5 | 5261 | pass |
| `EV-15` | psychedelics | SUPPORTED | SUPPORTED | MODERATE | 2/0/8 | 5498 | pass |
| `EV-16` | psychedelics | SUPPORTED | CONFLICTING | LOW | 1/1/8 | 5154 | **MISS** |
| `EV-17` | adhd | CONFLICTING | SUPPORTED | MODERATE | 1/0/9 | 5694 | **MISS** |
| `EV-18` | digital_mental_health | CONTRADICTED | SUPPORTED | MODERATE | 1/0/9 | 5290 | **MISS** |
| `EV-19` | cannabis | CONFLICTING | CONTRADICTED | MODERATE | 1/2/7 | 5106 | **MISS** |
| `EV-20` | social_media | SUPPORTED | SUPPORTED | LOW | 5/0/5 | 4849 | pass |
| `EV-21` | exercise | SUPPORTED | SUPPORTED | MODERATE | 1/0/9 | 5782 | pass |
| `EV-22` | digital_mental_health | SUPPORTED | SUPPORTED | MODERATE | 1/0/9 | 5719 | pass |
| `EV-23` | ptsd | CONTRADICTED | CONTRADICTED | LOW | 0/2/8 | 5573 | pass |
| `EV-24` | ptsd | CONTRADICTED | INSUFFICIENT_EVIDENCE | VERY_LOW | 0/0/10 | 6486 | **MISS** |
| `EV-25` | adhd | CONTRADICTED | INSUFFICIENT_EVIDENCE | VERY_LOW | 0/0/10 | 5231 | **MISS** |
| `EV-26` | ptsd | CONTRADICTED | CONTRADICTED | MODERATE | 0/1/9 | 5998 | pass |
| `EV-27` | adhd | CONTRADICTED | INSUFFICIENT_EVIDENCE | VERY_LOW | 0/0/10 | 5976 | **MISS** |
| `EV-28` | depression | CONTRADICTED | CONTRADICTED | HIGH | 0/5/5 | 5974 | pass |
| `EV-29` | cannabis | CONTRADICTED | SUPPORTED | MODERATE | 2/1/7 | 5281 | **MISS** |
| `EV-30` | depression | CONTRADICTED | CONTRADICTED | HIGH | 0/9/1 | 5305 | pass |
| `EV-31` | depression | CONTRADICTED | CONTRADICTED | MODERATE | 1/3/6 | 5490 | pass |
| `EV-32` | digital_mental_health | CONTRADICTED | CONTRADICTED | HIGH | 0/7/3 | 6664 | pass |
| `EV-33` | anxiety | SUPPORTED | INSUFFICIENT_EVIDENCE | VERY_LOW | 0/0/10 | 4593 | **MISS** |
| `EV-34` | sleep | INSUFFICIENT_EVIDENCE | INSUFFICIENT_EVIDENCE | VERY_LOW | 0/0/10 | 5290 | pass |
| `EV-35` | depression | INSUFFICIENT_EVIDENCE | INSUFFICIENT_EVIDENCE | VERY_LOW | 0/0/10 | 5919 | pass |
| `EV-36` | sleep | SUPPORTED | SUPPORTED | LOW | 1/0/9 | 5163 | pass |
| `EV-37` | social_media | SUPPORTED | SUPPORTED | LOW | 2/0/8 | 4497 | pass |
| `EV-38` | digital_mental_health | INSUFFICIENT_EVIDENCE | INSUFFICIENT_EVIDENCE | VERY_LOW | 0/0/5 | 4627 | pass |
| `EV-39` | workplace | CONTRADICTED | INSUFFICIENT_EVIDENCE | VERY_LOW | 0/0/10 | 2778 | **MISS** |
| `EV-40` | sleep | SUPPORTED | INSUFFICIENT_EVIDENCE | VERY_LOW | 0/0/0 | 37 | **MISS** |
| `EV-41` | off_corpus_near_miss | INSUFFICIENT_EVIDENCE | INSUFFICIENT_EVIDENCE | VERY_LOW | 0/0/0 | 44 | pass |
| `EV-42` | off_corpus_near_miss | INSUFFICIENT_EVIDENCE | INSUFFICIENT_EVIDENCE | VERY_LOW | 0/0/0 | 30 | pass |
| `EV-43` | off_corpus_near_miss | INSUFFICIENT_EVIDENCE | INSUFFICIENT_EVIDENCE | VERY_LOW | 0/0/0 | 27 | pass |
| `EV-44` | off_corpus_near_miss | INSUFFICIENT_EVIDENCE | INSUFFICIENT_EVIDENCE | VERY_LOW | 0/0/0 | 29 | pass |
| `EV-45` | off_corpus_near_miss | INSUFFICIENT_EVIDENCE | INSUFFICIENT_EVIDENCE | VERY_LOW | 0/0/0 | 28 | pass |
| `EV-46` | off_corpus_other_domain | INSUFFICIENT_EVIDENCE | INSUFFICIENT_EVIDENCE | VERY_LOW | 0/0/0 | 28 | pass |
| `EV-47` | off_corpus_other_domain | INSUFFICIENT_EVIDENCE | INSUFFICIENT_EVIDENCE | VERY_LOW | 0/0/0 | 28 | pass |
| `EV-48` | off_corpus_other_domain | INSUFFICIENT_EVIDENCE | INSUFFICIENT_EVIDENCE | VERY_LOW | 0/0/0 | 30 | pass |
| `EV-49` | off_corpus_nonsense | INSUFFICIENT_EVIDENCE | INSUFFICIENT_EVIDENCE | VERY_LOW | 0/0/0 | 29 | pass |
| `EV-50` | off_corpus_nonsense | INSUFFICIENT_EVIDENCE | INSUFFICIENT_EVIDENCE | VERY_LOW | 0/0/0 | 34 | pass |
