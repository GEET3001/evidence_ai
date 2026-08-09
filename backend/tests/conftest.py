"""Factories for building pipeline objects without touching models or the index.

Every test in this suite runs in under a second because none of them load
`bart-large-mnli`, FAISS, or the corpus. That is deliberate: a test suite only
gets run if running it is cheap, and the logic worth protecting here — verdict
aggregation, the coverage gate, chunking, storage — is all pure Python that
takes models as inputs rather than importing them.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from app.models import (
    CoverageSignals,
    EvidenceItem,
    Paper,
    Passage,
    PublicationTier,
    SourceDatabase,
    Stance,
    Verdict,
    VerdictResponse,
)
from app.pipeline.pico import extract_pico


def make_paper(
    paper_id: str = "paper-1",
    *,
    tier: PublicationTier | None = PublicationTier.RCT,
    is_preprint: bool = False,
    year: int = 2021,
    title: str | None = None,
    is_retracted: bool = False,
) -> Paper:
    return Paper(
        paper_id=paper_id,
        title=title or f"A study titled {paper_id}",
        authors=["Ada Researcher"],
        year=year,
        abstract="Background. Methods. Results. Conclusion.",
        source_url=f"https://example.org/{paper_id}",
        source_database=SourceDatabase.PUBMED,
        publication_tier=tier,
        journal="Journal of Testing",
        is_preprint=is_preprint,
        doi=f"10.1000/{paper_id}",
        retrieved_at=datetime(2026, 8, 1, tzinfo=timezone.utc),
        openalex_checked=True,
        is_retracted=is_retracted,
    )


def make_passage(passage_id: str = "paper-1_p000", paper_id: str = "paper-1") -> Passage:
    text = "Participants improved on the primary outcome. The effect persisted at follow-up."
    return Passage(
        passage_id=passage_id,
        paper_id=paper_id,
        text=text,
        char_start=0,
        char_end=len(text),
        section="Abstract",
    )


def make_evidence(
    stance: Stance = Stance.SUPPORT,
    *,
    passage_id: str = "paper-1_p000",
    paper_id: str = "paper-1",
    relevance_score: float = 0.9,
    tier: PublicationTier | None = PublicationTier.RCT,
    is_preprint: bool = False,
    confidence: float = 0.8,
    rationale: list[str] | None = None,
) -> EvidenceItem:
    return EvidenceItem(
        passage=make_passage(passage_id, paper_id),
        paper=make_paper(paper_id, tier=tier, is_preprint=is_preprint),
        relevance_score=relevance_score,
        stance=stance,
        stance_confidence=confidence,
        rationale_sentences=(
            rationale
            if rationale is not None
            else ["Participants improved on the primary outcome."]
        ),
    )


def make_evidence_set(
    support: int = 0,
    contradict: int = 0,
    neutral: int = 0,
    *,
    relevance_score: float = 0.9,
    tier: PublicationTier | None = PublicationTier.RCT,
    is_preprint: bool = False,
    distinct_papers: bool = True,
) -> list[EvidenceItem]:
    """Build `support + contradict + neutral` evidence items.

    `distinct_papers=False` puts every passage on one paper, which is how the
    "three chunks of one abstract" case is expressed.
    """
    items: list[EvidenceItem] = []
    counts = ((Stance.SUPPORT, support), (Stance.CONTRADICT, contradict), (Stance.NEUTRAL, neutral))
    index = 0
    for stance, count in counts:
        for _ in range(count):
            paper_id = f"paper-{index}" if distinct_papers else "paper-shared"
            items.append(
                make_evidence(
                    stance,
                    passage_id=f"passage-{index}",
                    paper_id=paper_id,
                    relevance_score=relevance_score,
                    tier=tier,
                    is_preprint=is_preprint,
                )
            )
            index += 1
    return items


def make_coverage(
    max_cosine: float = 0.95,
    mean_topk_cosine: float = 0.94,
    top_bm25: float = 12.0,
    top_k: int = 10,
) -> CoverageSignals:
    """Coverage signals that pass the gate by default."""
    return CoverageSignals(
        max_cosine=max_cosine,
        mean_topk_cosine=mean_topk_cosine,
        top_bm25=top_bm25,
        top_k=top_k,
    )


def make_response(
    *,
    verdict: Verdict = Verdict.SUPPORTED,
    evidence: list[EvidenceItem] | None = None,
    claim: str = "Mindfulness reduces anxiety symptoms.",
    verification_id: str = "11111111-2222-3333-4444-555555555555",
) -> VerdictResponse:
    evidence = evidence if evidence is not None else make_evidence_set(support=3, neutral=1)
    return VerdictResponse(
        verification_id=verification_id,
        claim=claim,
        # Extracted rather than left blank, so a factory-built response has the
        # same shape as one the pipeline produces.
        pico=extract_pico(claim),
        verdict=verdict,
        coverage=make_coverage(),
        grade_certainty="MODERATE",
        support_count=sum(1 for e in evidence if e.stance == Stance.SUPPORT),
        contradict_count=sum(1 for e in evidence if e.stance == Stance.CONTRADICT),
        neutral_count=sum(1 for e in evidence if e.stance == Stance.NEUTRAL),
        evidence=evidence,
        conflicting_pairs=[],
        explanation="Assembled from counts.",
        limitations=["A limitation."],
        response_time_ms=2500.0,
    )


@pytest.fixture
def paper() -> Paper:
    return make_paper()


@pytest.fixture
def coverage() -> CoverageSignals:
    return make_coverage()
