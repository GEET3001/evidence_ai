"""The .docx analysis report.

The report is what leaves the building, so the properties worth protecting are
about what it must always say — the scope disclaimer above the verdict, the
classifier's real recall in the limitations — rather than how it looks.
"""

from __future__ import annotations

import io
from datetime import datetime, timezone

import pytest
from docx import Document

from app.models import InsufficientReason, Stance, Verdict
from app.reporting.corpus_profile import CorpusProfile
from app.reporting.docx_report import build_report, report_filename
from tests.conftest import make_evidence_set, make_response


@pytest.fixture
def corpus() -> CorpusProfile:
    return CorpusProfile(
        paper_count=183,
        passage_count=446,
        preprint_count=7,
        earliest_year=1998,
        latest_year=2025,
        tier_counts={"RCT": 37, "META_ANALYSIS": 21},
        unclassified_tier_count=65,
        retraction_checked_count=178,
        retracted_count=0,
    )


def render(response, corpus) -> Document:
    payload = build_report(
        response=response,
        corpus=corpus,
        verified_at=datetime(2026, 8, 8, 14, 30, tzinfo=timezone.utc),
        stance_model_source="facebook/bart-large-mnli",
    )
    return Document(io.BytesIO(payload))


def all_text(document: Document) -> str:
    parts = [p.text for p in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            parts.extend(cell.text for cell in row.cells)
    return "\n".join(parts)


def text_in_document_order(document: Document) -> str:
    """Body text in the order it is laid out, paragraphs and tables interleaved.

    `document.paragraphs` skips anything inside a table, and `document.tables`
    loses where each table sat. The disclaimer is a shaded one-cell table, so
    checking that it precedes the verdict needs the real body order.
    """
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    chunks = []
    for child in document.element.body.iterchildren():
        if child.tag.endswith("}p"):
            chunks.append(Paragraph(child, document).text)
        elif child.tag.endswith("}tbl"):
            table = Table(child, document)
            for row in table.rows:
                chunks.extend(cell.text for cell in row.cells)
    return "\n".join(chunks)


class TestDocumentIsValid:
    def test_produces_a_readable_docx(self, corpus):
        assert len(render(make_response(), corpus).paragraphs) > 10

    def test_returns_bytes_not_a_path(self, corpus):
        payload = build_report(
            response=make_response(),
            corpus=corpus,
            verified_at=datetime.now(timezone.utc),
            stance_model_source="facebook/bart-large-mnli",
        )
        assert isinstance(payload, bytes)
        assert payload[:2] == b"PK", "a .docx is a zip archive"


class TestRequiredSections:
    @pytest.fixture
    def text(self, corpus):
        return all_text(render(make_response(), corpus))

    @pytest.mark.parametrize(
        "fragment",
        [
            "triage",  # scope disclaimer
            "Verdict",
            "GRADE",
            "Evidence",
            "Limitations",
            "Methodology",
        ],
    )
    def test_section_is_present(self, text, fragment):
        assert fragment.lower() in text.lower()

    def test_the_claim_is_quoted_verbatim(self, corpus):
        claim = "Mindfulness reduces anxiety symptoms."
        assert claim in all_text(render(make_response(claim=claim), corpus))

    def test_the_verification_id_is_recorded(self, corpus):
        response = make_response()
        assert response.verification_id in all_text(render(response, corpus))


class TestDisclaimerPlacement:
    def test_the_disclaimer_appears_before_the_verdict(self, corpus):
        """A caveat that arrives after the conclusion is not doing its job."""
        body = text_in_document_order(render(make_response(), corpus)).lower()
        assert body.index("triage") < body.index("supported")

    def test_the_disclaimer_appears_before_the_evidence_table(self, corpus):
        body = text_in_document_order(render(make_response(), corpus)).lower()
        assert body.index("triage") < body.index("participants improved")

    def test_the_disclaimer_refuses_clinical_framing(self, corpus):
        text = all_text(render(make_response(), corpus)).lower()
        assert "not" in text and ("diagnos" in text or "treatment" in text)


class TestLimitationsAreHonest:
    @pytest.fixture
    def text(self, corpus):
        return all_text(render(make_response(), corpus))

    def test_states_the_corpus_size_from_the_measured_profile(self, text):
        assert "183" in text and "446" in text

    def test_states_the_classifiers_measured_support_recall(self, text):
        """The support counts above it are a floor, not a census, and it says so."""
        assert "29" in text

    def test_states_the_coverage_gates_residual_gap(self, text):
        assert "0.006" in text or "near-miss" in text.lower()

    def test_corpus_numbers_track_the_profile_rather_than_being_hardcoded(self):
        smaller = CorpusProfile(
            paper_count=12,
            passage_count=30,
            preprint_count=0,
            earliest_year=2020,
            latest_year=2021,
        )
        text = all_text(render(make_response(), smaller))
        assert "12" in text and "183" not in text


class TestPICOSection:
    def test_reports_the_elements_that_were_identified(self, corpus):
        response = make_response(claim="Mindfulness reduces anxiety in children.")
        text = all_text(render(response, corpus))
        assert "population = children" in text
        assert "intervention = mindfulness" in text

    def test_says_pattern_matching_not_a_language_model(self, corpus):
        text = all_text(render(make_response(), corpus)).lower()
        assert "pattern matching" in text

    def test_a_blank_element_is_explained_rather_than_left_ambiguous(self, corpus):
        text = all_text(render(make_response(claim="Depression is common."), corpus))
        assert "No elements were identified" in text
        assert "not that the claim lacks one" in text

    def test_indirectness_is_not_claimed_without_a_population(self, corpus):
        text = all_text(render(make_response(claim="Depression is common."), corpus))
        assert "indirectness" in text.lower()
        assert "was not assessed" in text

    def test_indirect_passage_counts_are_reported_when_there_is_a_population(self, corpus):
        response = make_response(claim="CBT reduces anxiety in children.")
        for index, item in enumerate(response.evidence):
            item.population_match = index == 0
        text = all_text(render(response, corpus))
        assert "children" in text
        assert "is a floor" in text


class TestEvidenceTable:
    def test_every_qualifying_passage_gets_a_row(self, corpus):
        response = make_response(evidence=make_evidence_set(support=3, contradict=2, neutral=1))
        document = render(response, corpus)
        rows = sum(len(table.rows) for table in document.tables)
        assert rows >= 6

    def test_stance_labels_appear_in_the_table(self, corpus):
        response = make_response(evidence=make_evidence_set(support=2, contradict=2))
        text = all_text(render(response, corpus))
        assert Stance.SUPPORT.value in text and Stance.CONTRADICT.value in text

    def test_passage_text_is_reproduced(self, corpus):
        response = make_response(evidence=make_evidence_set(support=3))
        text = all_text(render(response, corpus))
        assert "Participants improved on the primary outcome." in text


class TestAbstentionReports:
    """A report for a claim with no verdict must not read like one with a verdict."""

    @pytest.fixture
    def not_covered(self):
        response = make_response(verdict=Verdict.INSUFFICIENT_EVIDENCE, evidence=[])
        response.insufficient_reason = InsufficientReason.NOT_COVERED_BY_CORPUS
        response.explanation = "No assessment was made: closest passage scored 0.211."
        response.limitations = ["It is not evidence the claim is false."]
        return response

    def test_renders_without_evidence(self, not_covered, corpus):
        assert len(render(not_covered, corpus).paragraphs) > 5

    def test_says_no_verdict_was_issued(self, not_covered, corpus):
        text = all_text(render(not_covered, corpus)).lower()
        assert "insufficient" in text or "no verdict" in text

    def test_does_not_claim_evidence_it_does_not_have(self, not_covered, corpus):
        assert "not evidence the claim is false" in all_text(render(not_covered, corpus))


class TestFilename:
    def test_is_a_docx(self):
        assert report_filename(make_response()).endswith(".docx")

    def test_carries_something_traceable_to_the_verification(self):
        response = make_response()
        name = report_filename(response)
        assert response.verification_id[:8] in name or "evidenceai" in name.lower()

    def test_survives_a_claim_with_filesystem_hostile_characters(self):
        response = make_response(claim='Does "CBT/DBT" work? <yes\\no>: 50%*')
        name = report_filename(response)
        assert not set(name) & set('<>:"/\\|?*')
