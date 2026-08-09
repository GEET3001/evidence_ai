"""Pattern-based PICO extraction and population-indirectness detection.

Population / Intervention / Comparison / Outcome are pulled out of a claim with
vocabularies and regular expressions. No model is involved, which is a limit
worth being explicit about: this handles the shapes claims are usually written
in and nothing else.

The design rule throughout is **decline rather than guess**. Every extractor
returns `None` when it is not confident, because these values are shown to the
reader as the system's reading of their claim, and `population` in particular
drives `population_match` on every piece of evidence. Telling someone that a
trial in adults cannot speak to their claim about adolescents when it can is a
worse failure than telling them nothing, so a facet is only ever reported when
a term for it is actually present in the text.
"""

from __future__ import annotations

import re

from app.models import PICOClaim

# --- Population vocabulary --------------------------------------------------
#
# Grouped into "facets". Two populations only conflict when they disagree
# *within* a facet: age bands are mutually exclusive, so children vs adults is
# a real mismatch, whereas "veterans" and "children" describe different axes
# and say nothing about each other.

_AGE_BANDS: dict[str, tuple[str, ...]] = {
    "children": (
        "child", "children", "childhood", "paediatric", "pediatric",
        "infant", "infants", "toddler", "toddlers", "boys", "girls",
        "school-aged", "school aged", "schoolchildren", "preschool",
    ),
    "adolescents": (
        "adolescent", "adolescents", "adolescence", "teen", "teens",
        "teenage", "teenager", "teenagers", "youth", "youths", "young people",
    ),
    "adults": ("adult", "adults", "adulthood", "working-age", "middle-aged"),
    "older adults": (
        "older adult", "older adults", "elderly", "geriatric", "seniors",
        "late-life", "late life", "older people", "aged 65",
    ),
}

_SEX_GROUPS: dict[str, tuple[str, ...]] = {
    "women": ("women", "woman", "female", "females", "mothers", "maternal"),
    "men": ("men", "man", "male", "males", "fathers", "paternal"),
}

# Facets with a single value carry no contradiction of their own — naming one
# never makes a passage mismatch — but they are worth surfacing in the panel.
_OTHER_GROUPS: dict[str, tuple[str, ...]] = {
    "pregnant women": ("pregnant", "pregnancy", "perinatal", "postpartum", "antenatal"),
    "veterans": ("veteran", "veterans", "military personnel", "service members"),
    "students": ("student", "students", "undergraduate", "undergraduates", "college students"),
    "clinical populations": ("inpatient", "inpatients", "outpatient", "outpatients"),
}

# "older adults" must be tested before "adults" so the longer phrase wins, and
# "men" must not match inside "women" — both are handled by word-boundary
# matching plus this ordering.
_FACETS: tuple[tuple[str, dict[str, tuple[str, ...]], bool], ...] = (
    ("age", _AGE_BANDS, True),
    ("sex", _SEX_GROUPS, True),
    ("group", _OTHER_GROUPS, False),
)

# --- Intervention vocabulary ------------------------------------------------

_INTERVENTIONS: tuple[str, ...] = (
    "cognitive behavioural therapy", "cognitive behavioral therapy",
    "mindfulness-based stress reduction", "mindfulness-based cognitive therapy",
    "mindfulness-based interventions", "mindfulness-based intervention",
    "acceptance and commitment therapy", "dialectical behaviour therapy",
    "dialectical behavior therapy", "interpersonal therapy",
    "psychological debriefing", "behavioural activation", "behavioral activation",
    "exposure therapy", "eye movement desensitisation", "art therapy",
    "family therapy", "group therapy", "psychotherapy", "psychoeducation",
    "mindfulness meditation", "mindfulness", "meditation", "yoga",
    "physical activity", "aerobic exercise", "exercise",
    "antidepressants", "antidepressant", "ssris", "ssri", "snris", "snri",
    "fluoxetine", "sertraline", "citalopram", "escitalopram", "venlafaxine",
    "antipsychotics", "lithium", "ketamine", "psilocybin", "cannabis",
    "methylphenidate", "stimulant medication", "melatonin",
    "sleep hygiene", "light therapy", "social media use", "screen time",
    "digital interventions", "internet-based therapy", "teletherapy",
    "cbt", "act", "dbt", "emdr", "tms", "ect",
)

_EFFECT_VERBS = (
    "reduce", "reduces", "reduced", "reducing",
    "increase", "increases", "increased", "increasing",
    "improve", "improves", "improved", "improving",
    "worsen", "worsens", "worsened", "worsening",
    "lower", "lowers", "lowered", "lowering",
    "raise", "raises", "raised", "raising",
    "prevent", "prevents", "prevented", "preventing",
    "alleviate", "alleviates", "alleviated",
    "cause", "causes", "caused", "causing",
    "treat", "treats", "treated", "treating",
    "exacerbate", "exacerbates", "exacerbated",
)

# A comparator runs until the clause turns to something else: a new
# prepositional phrase ("for depression", "in children"), a verb resuming the
# sentence ("show no advantage"), or punctuation.
_CLAUSE_END = (
    r"(?=[,.;]|\s+(?:in|for|among|on|at|with|during|when|because|while)\b"
    r"|\s+(?:show|shows|showed|has|have|had|is|are|was|were|do|does|did)\b|$)"
)

_COMPARISON_PATTERNS = (
    re.compile(r"\bcompared (?:to|with)\s+(?P<value>.+?)" + _CLAUSE_END, re.I),
    re.compile(r"\brelative to\s+(?P<value>.+?)" + _CLAUSE_END, re.I),
    re.compile(r"\bversus\s+(?P<value>.+?)" + _CLAUSE_END, re.I),
    re.compile(r"\bvs\.?\s+(?P<value>.+?)" + _CLAUSE_END, re.I),
    re.compile(
        r"\b(?:better|worse|more effective|less effective|superior|inferior|beats?)\s+"
        r"(?:than\s+)?(?P<value>.+?)" + _CLAUSE_END,
        re.I,
    ),
)

_OUTCOME_PATTERN = re.compile(
    r"\b(?:" + "|".join(_EFFECT_VERBS) + r")\b\s+(?P<value>.+?)(?=[,.;]|\s+in\b|"
    r"\s+among\b|\s+compared\b|\s+than\b|\s+versus\b|$)",
    re.I,
)

# Words that qualify an outcome without being part of it.
_OUTCOME_STOPWORDS = ("the ", "a ", "an ", "significantly ", "substantially ", "greatly ")


def _find_terms(text: str, vocabulary: dict[str, tuple[str, ...]]) -> list[str]:
    """Labels from `vocabulary` whose terms appear in `text`.

    A label is dropped when its match sits inside a longer label's match, so
    "older adults" is not also reported as "adults" and "young people" is not
    also reported as "people". Overlap is resolved by span rather than by
    ordering the vocabulary, since which term is longer depends on the text.
    """
    lowered = text.lower()
    spans: list[tuple[int, int, str]] = []
    for label, terms in vocabulary.items():
        best: tuple[int, int] | None = None
        for term in terms:
            match = re.search(rf"\b{re.escape(term)}\b", lowered)
            if match and (best is None or match.end() - match.start() > best[1] - best[0]):
                best = (match.start(), match.end())
        if best is not None:
            spans.append((best[0], best[1], label))

    found = []
    for start, end, label in spans:
        covered_by_longer = any(
            other_start <= start and end <= other_end and (other_end - other_start) > (end - start)
            for other_start, other_end, _ in spans
        )
        if not covered_by_longer:
            found.append(label)
    return found


def _extract_population(claim: str) -> str | None:
    labels: list[str] = []
    for _, vocabulary, _ in _FACETS:
        labels.extend(_find_terms(claim, vocabulary))
    if not labels:
        return None
    # Deduplicate while keeping the order the facets are declared in, so
    # "children and adolescents" reads in the order a person would write it.
    seen: list[str] = []
    for label in labels:
        if label not in seen:
            seen.append(label)
    return " and ".join(seen)


def _extract_intervention(claim: str) -> str | None:
    lowered = claim.lower()
    # Longest first, so "cognitive behavioural therapy" is not reported as "cbt"
    # when both would match, and "mindfulness-based interventions" beats
    # "mindfulness".
    for term in sorted(_INTERVENTIONS, key=len, reverse=True):
        if re.search(rf"\b{re.escape(term)}\b", lowered):
            return term
    return None


def _extract_comparison(claim: str) -> str | None:
    for pattern in _COMPARISON_PATTERNS:
        match = pattern.search(claim)
        if match:
            value = match.group("value").strip().rstrip(".")
            # "better than placebo" yields "placebo"; "higher doses" yields a
            # fragment that is not a comparator at all, so require real content.
            if value and len(value.split()) <= 8:
                return value.lower()
    return None


def _extract_outcome(claim: str) -> str | None:
    match = _OUTCOME_PATTERN.search(claim)
    if not match:
        return None
    value = match.group("value").strip().rstrip(".").lower()
    for stopword in _OUTCOME_STOPWORDS:
        if value.startswith(stopword):
            value = value[len(stopword) :]
    return value or None


def extract_pico(claim: str) -> PICOClaim:
    """Decompose a claim into PICO elements, leaving unfound elements as None."""
    return PICOClaim(
        raw_claim=claim,
        population=_extract_population(claim),
        intervention=_extract_intervention(claim),
        comparison=_extract_comparison(claim),
        outcome=_extract_outcome(claim),
    )


def population_match(claim_population: str | None, passage_text: str) -> bool | None:
    """Whether `passage_text` describes a population compatible with the claim's.

    Returns None — not False — whenever the question cannot be answered: no
    population in the claim, none in the passage, or no facet the two have in
    common. Only a genuine disagreement *within* a facet returns False, since
    that is the case that means what indirectness means: the study measured
    someone other than who the claim is about.
    """
    if not claim_population:
        return None

    # Split on the separator _extract_population joins with, and compare whole
    # labels. Substring matching would read "men" out of "women" and invert the
    # answer on every sex-specific claim.
    stated = {part.strip() for part in claim_population.split(" and ")}

    verdict: bool | None = None
    for _, vocabulary, comparable in _FACETS:
        if not comparable:
            continue
        claim_labels = stated & set(vocabulary)
        if not claim_labels:
            continue
        passage_labels = set(_find_terms(passage_text, vocabulary))
        if not passage_labels:
            continue
        if claim_labels & passage_labels:
            verdict = True
        else:
            # A disagreement on any comparable facet is decisive; a match on
            # another facet cannot make an adults-vs-children study direct.
            return False
    return verdict
