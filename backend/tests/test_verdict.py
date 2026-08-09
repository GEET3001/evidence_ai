"""Verdict aggregation — every branch, including all three routes to abstention.

`docs/diagrams/verdict-decision-tree.png` claims this logic is a decision tree
you can read rather than a fallback. These tests are what make that claim
checkable: there is one test per terminal in that diagram.
"""

from __future__ import annotations

import pytest

from app.config import settings
from app.models import GradeCertainty, InsufficientReason, PublicationTier, Stance, Verdict
from app.pipeline.verdict import aggregate, is_covered_by_corpus
from tests.conftest import make_coverage, make_evidence, make_evidence_set


def run(evidence, coverage=None):
    return aggregate(
        verification_id="test-id",
        claim="Mindfulness reduces anxiety symptoms.",
        evidence=evidence,
        coverage=coverage or make_coverage(),
        response_time_ms=1234.5,
    )


# --------------------------------------------------------------------------
# The coverage gate
# --------------------------------------------------------------------------


class TestCoverageGate:
    def test_both_signals_above_floor_passes(self):
        assert is_covered_by_corpus(make_coverage(max_cosine=0.95, mean_topk_cosine=0.94))

    def test_max_cosine_below_floor_fails(self):
        assert not is_covered_by_corpus(make_coverage(max_cosine=0.21, mean_topk_cosine=0.94))

    def test_mean_topk_below_floor_fails_even_with_a_strong_single_hit(self):
        """One incidentally-similar passage must not carry an unrelated claim.

        This is the whole reason the gate needs two signals rather than one.
        """
        assert not is_covered_by_corpus(make_coverage(max_cosine=0.99, mean_topk_cosine=0.80))

    def test_exactly_at_both_floors_passes(self):
        assert is_covered_by_corpus(
            make_coverage(
                max_cosine=settings.MIN_MAX_COSINE,
                mean_topk_cosine=settings.MIN_MEAN_TOPK_COSINE,
            )
        )


class TestNotCoveredByCorpus:
    """Route 1 to INSUFFICIENT_EVIDENCE: the corpus is not about this claim."""

    @pytest.fixture
    def result(self):
        return run(make_evidence_set(support=5), make_coverage(0.21, 0.19))

    def test_returns_insufficient_with_the_corpus_reason(self, result):
        assert result.verdict is Verdict.INSUFFICIENT_EVIDENCE
        assert result.insufficient_reason is InsufficientReason.NOT_COVERED_BY_CORPUS

    def test_evidence_list_is_empty_even_though_passages_were_retrieved(self, result):
        """The best of a bad set must not be presented as evidence."""
        assert result.evidence == []
        assert (result.support_count, result.contradict_count, result.neutral_count) == (0, 0, 0)

    def test_reports_no_conflicting_pairs(self, result):
        assert result.conflicting_pairs == []

    def test_explanation_quotes_the_measured_signals_and_their_floors(self, result):
        assert "0.210" in result.explanation
        assert f"{settings.MIN_MAX_COSINE:.3f}" in result.explanation

    def test_says_this_is_not_evidence_the_claim_is_false(self, result):
        assert any("not evidence the claim is false" in line for line in result.limitations)

    def test_certainty_is_very_low(self, result):
        assert result.grade_certainty is GradeCertainty.VERY_LOW


# --------------------------------------------------------------------------
# Inconclusive evidence
# --------------------------------------------------------------------------


class TestTooFewQualifyingPassages:
    """Route 2: the corpus covers it, but too little cleared the threshold."""

    @pytest.fixture
    def result(self):
        return run(make_evidence_set(support=2))

    def test_returns_insufficient_with_the_evidence_reason(self, result):
        assert result.verdict is Verdict.INSUFFICIENT_EVIDENCE
        assert result.insufficient_reason is InsufficientReason.EVIDENCE_INCONCLUSIVE

    def test_passages_below_min_similarity_do_not_count(self):
        result = run(make_evidence_set(support=5, relevance_score=0.2))
        assert result.verdict is Verdict.INSUFFICIENT_EVIDENCE
        assert result.evidence == []

    def test_a_passage_exactly_at_min_similarity_counts(self):
        result = run(make_evidence_set(support=3, relevance_score=settings.MIN_SIMILARITY))
        assert result.verdict is Verdict.SUPPORTED

    def test_no_conflicting_pairs_are_reported_without_a_verdict(self):
        """A no-verdict result must not carry a conflicting-findings section.

        One support and one contradict is enough to form a pair, but two
        passages is below the source floor, so no verdict was issued. Reporting
        a conflict here would render a 'these papers disagree' panel underneath
        a banner that says nothing was decided.
        """
        evidence = [
            make_evidence(Stance.SUPPORT, passage_id="s1", paper_id="p1"),
            make_evidence(Stance.CONTRADICT, passage_id="c1", paper_id="p2"),
        ]
        result = run(evidence)
        assert result.verdict is Verdict.INSUFFICIENT_EVIDENCE
        assert result.conflicting_pairs == []


class TestNothingDirectional:
    """Route 3: material was retrieved and classified, but all of it is neutral."""

    @pytest.fixture
    def result(self):
        return run(make_evidence_set(neutral=6))

    def test_returns_insufficient_with_the_evidence_reason(self, result):
        assert result.verdict is Verdict.INSUFFICIENT_EVIDENCE
        assert result.insufficient_reason is InsufficientReason.EVIDENCE_INCONCLUSIVE

    def test_keeps_the_neutral_evidence_visible(self, result):
        """Unlike the coverage route, these passages really are about the claim."""
        assert len(result.evidence) == 6
        assert result.neutral_count == 6

    def test_explanation_states_which_condition_failed(self, result):
        """The reader must be able to tell 'too few' from 'nothing directional'."""
        assert "directional" in result.explanation
        assert "6" in result.explanation

    def test_explanation_does_not_misstate_the_source_requirement(self, result):
        """The floor is on qualifying passages, not on directional ones.

        Saying "at least 3 directional sources are required" describes a rule
        the code does not implement: three neutral passages plus one supporting
        one is enough. An explanation that misstates the threshold it is
        explaining is the exact failure mode this project exists to avoid.
        """
        assert "directional sources are required" not in result.explanation


# --------------------------------------------------------------------------
# Directional verdicts
# --------------------------------------------------------------------------


class TestSupported:
    def test_clear_majority_support(self):
        result = run(make_evidence_set(support=4, contradict=1))
        assert result.verdict is Verdict.SUPPORTED
        assert result.insufficient_reason is None

    def test_counts_are_reported_per_stance(self):
        result = run(make_evidence_set(support=4, contradict=1, neutral=2))
        assert (result.support_count, result.contradict_count, result.neutral_count) == (4, 1, 2)

    def test_neutral_volume_cannot_flip_a_verdict(self):
        """Shares are over directional evidence only.

        Twenty neutral passages alongside 4-1 support must not drag the two
        shares close enough together to read as a genuine disagreement.
        """
        without = run(make_evidence_set(support=4, contradict=1))
        with_neutral = run(make_evidence_set(support=4, contradict=1, neutral=20))
        assert without.verdict is with_neutral.verdict is Verdict.SUPPORTED

    def test_explanation_reports_passage_and_paper_counts_separately(self):
        result = run(make_evidence_set(support=4, contradict=1))
        assert "5 relevant passage(s) from 5 paper(s)" in result.explanation


class TestContradicted:
    def test_clear_majority_contradict(self):
        result = run(make_evidence_set(support=1, contradict=4))
        assert result.verdict is Verdict.CONTRADICTED

    def test_explanation_names_the_direction(self):
        result = run(make_evidence_set(support=1, contradict=4))
        assert "Contradicting evidence outweighs" in result.explanation


class TestConflicting:
    def test_an_even_split_is_conflicting(self):
        result = run(make_evidence_set(support=3, contradict=3))
        assert result.verdict is Verdict.CONFLICTING

    def test_a_gap_inside_the_tie_margin_is_conflicting(self):
        """10 vs 9 is a 0.053 share gap, inside the 0.10 margin."""
        result = run(make_evidence_set(support=10, contradict=9))
        assert result.verdict is Verdict.CONFLICTING

    def test_a_gap_outside_the_tie_margin_is_not(self):
        """8 vs 5 is a 0.23 share gap."""
        result = run(make_evidence_set(support=8, contradict=5))
        assert result.verdict is Verdict.SUPPORTED

    def test_conflicting_starts_lower_than_a_decided_verdict(self):
        conflicting = run(make_evidence_set(support=3, contradict=3))
        supported = run(make_evidence_set(support=5, contradict=1))
        assert conflicting.grade_certainty is GradeCertainty.LOW
        assert supported.grade_certainty is GradeCertainty.MODERATE

    def test_high_tier_disagreement_still_raises_certainty(self):
        """Certainty here is certainty *in the verdict*, and the verdict is "mixed".

        Six meta-analyses that disagree with each other are strong evidence
        that the field really is divided, so the tier upgrade applies to a
        CONFLICTING verdict for the same reason it applies to a decided one.
        It starts a rung lower, which is where "we are less sure when the
        evidence is split" is encoded.
        """
        result = run(make_evidence_set(support=3, contradict=3, tier=PublicationTier.META_ANALYSIS))
        assert result.grade_certainty is GradeCertainty.MODERATE

    def test_a_majority_is_not_a_consensus(self):
        """A minority of contradicting papers still gets reported as a conflict."""
        result = run(make_evidence_set(support=8, contradict=2))
        assert result.verdict is Verdict.SUPPORTED
        assert result.conflicting_pairs, "the disagreement must survive the majority verdict"


class TestConflictingPairs:
    def test_pairs_link_supporting_to_contradicting_passages(self):
        result = run(make_evidence_set(support=2, contradict=1))
        support_ids = {e.passage.passage_id for e in result.evidence if e.stance == Stance.SUPPORT}
        contradict_ids = {
            e.passage.passage_id for e in result.evidence if e.stance == Stance.CONTRADICT
        }
        assert result.conflicting_pairs
        for left, right in result.conflicting_pairs:
            assert left in support_ids and right in contradict_ids

    def test_no_pairs_when_one_side_is_absent(self):
        assert run(make_evidence_set(support=5)).conflicting_pairs == []

    def test_pair_count_stays_bounded_on_a_large_disagreement(self):
        """The cartesian product is quadratic; the response must not be.

        Ten supporting and ten contradicting passages is an ordinary result for
        a contested claim, and 100 pairs is already more than any reader will
        use. The report truncates at 25; the API should not be shipping an
        unbounded list for the client to truncate again.
        """
        result = run(make_evidence_set(support=10, contradict=10))
        assert len(result.conflicting_pairs) <= 25


# --------------------------------------------------------------------------
# Distinct sources
# --------------------------------------------------------------------------


class TestSourceCounting:
    def test_three_chunks_of_one_paper_are_not_three_sources(self):
        """MIN_RELEVANT_SOURCES is a floor on papers, not on passages.

        Three passages chunked out of a single abstract are one study reported
        three times. Treating that as a three-source evidence base is what the
        constant's name promises it does not do.
        """
        result = run(make_evidence_set(support=3, distinct_papers=False))
        assert result.verdict is Verdict.INSUFFICIENT_EVIDENCE
        assert result.insufficient_reason is InsufficientReason.EVIDENCE_INCONCLUSIVE

    def test_three_passages_from_three_papers_are_three_sources(self):
        result = run(make_evidence_set(support=3, distinct_papers=True))
        assert result.verdict is Verdict.SUPPORTED

    def test_extra_chunks_still_count_toward_the_stance_tally(self):
        """Deduplication is for the source floor, not for the evidence shown."""
        result = run(make_evidence_set(support=3, distinct_papers=False))
        assert result.support_count == 3
        assert len(result.evidence) == 3


# --------------------------------------------------------------------------
# GRADE-inspired certainty
# --------------------------------------------------------------------------


class TestGradeCertainty:
    def test_high_tier_volume_upgrades(self):
        result = run(make_evidence_set(support=6, tier=PublicationTier.META_ANALYSIS))
        assert result.grade_certainty is GradeCertainty.HIGH

    def test_unclassified_tiers_downgrade(self):
        result = run(make_evidence_set(support=6, tier=None))
        assert result.grade_certainty is GradeCertainty.LOW

    def test_preprint_majority_downgrades(self):
        result = run(make_evidence_set(support=6, is_preprint=True))
        assert result.grade_certainty is GradeCertainty.LOW

    def test_sitting_at_the_source_floor_downgrades(self):
        at_floor = run(make_evidence_set(support=3))
        above_floor = run(make_evidence_set(support=8))
        assert at_floor.grade_certainty is GradeCertainty.LOW
        assert above_floor.grade_certainty is GradeCertainty.MODERATE

    def test_certainty_never_leaves_the_ladder(self):
        """Two downgrades from LOW must clamp at VERY_LOW, not index off the end."""
        result = run(make_evidence_set(support=3, tier=None, is_preprint=True))
        assert result.grade_certainty is GradeCertainty.VERY_LOW


# --------------------------------------------------------------------------
# Limitations
# --------------------------------------------------------------------------


class TestLimitations:
    def test_preprints_are_declared(self):
        result = run(make_evidence_set(support=4, is_preprint=True))
        assert any("preprint" in line for line in result.limitations)

    def test_unclassified_tiers_are_declared(self):
        result = run(make_evidence_set(support=4, tier=None))
        assert any("study-design tier" in line for line in result.limitations)

    def test_a_clean_evidence_set_says_so_rather_than_returning_nothing(self):
        result = run(make_evidence_set(support=8))
        assert result.limitations

    def test_limitation_counts_match_the_evidence_actually_used(self):
        """Counts are over qualifying passages, not everything retrieved."""
        evidence = make_evidence_set(support=4, is_preprint=True) + make_evidence_set(
            support=3, relevance_score=0.1, is_preprint=True
        )
        result = run(evidence)
        assert any("4 of 4 sources are preprints" in line for line in result.limitations)


# --------------------------------------------------------------------------
# Response shape
# --------------------------------------------------------------------------


class TestPICOIsCarried:
    def test_pico_is_extracted_when_the_caller_does_not_supply_it(self):
        result = aggregate(
            verification_id="test-id",
            claim="Mindfulness reduces anxiety in children.",
            evidence=make_evidence_set(support=4),
            coverage=make_coverage(),
            response_time_ms=1.0,
        )
        assert result.pico.population == "children"
        assert result.pico.intervention == "mindfulness"

    def test_a_supplied_pico_is_used_rather_than_re_extracted(self):
        """The service extracts once and reuses it; re-running would just cost time."""
        from app.models import PICOClaim

        supplied = PICOClaim(raw_claim="anything", population="veterans")
        result = aggregate(
            verification_id="test-id",
            claim="Mindfulness reduces anxiety in children.",
            evidence=make_evidence_set(support=4),
            coverage=make_coverage(),
            response_time_ms=1.0,
            pico=supplied,
        )
        assert result.pico is supplied

    def test_an_abstention_still_reports_the_parsed_claim(self):
        """The reader should see how their claim was read even with no verdict."""
        result = aggregate(
            verification_id="test-id",
            claim="Mindfulness reduces anxiety in children.",
            evidence=[],
            coverage=make_coverage(0.21, 0.19),
            response_time_ms=1.0,
        )
        assert result.pico.population == "children"


class TestResponseShape:
    def test_coverage_signals_are_carried_through(self):
        signals = make_coverage(0.93, 0.92, 8.5, 10)
        assert run(make_evidence_set(support=4), signals).coverage == signals

    def test_response_time_is_passed_through_untouched(self):
        assert run(make_evidence_set(support=4)).response_time_ms == 1234.5

    def test_insufficient_reason_is_only_set_when_abstaining(self):
        assert run(make_evidence_set(support=4)).insufficient_reason is None

    def test_evidence_returned_is_the_qualifying_subset(self):
        evidence = make_evidence_set(support=4) + make_evidence_set(
            contradict=2, relevance_score=0.1
        )
        result = run(evidence)
        assert len(result.evidence) == 4
        assert all(e.relevance_score >= settings.MIN_SIMILARITY for e in result.evidence)
