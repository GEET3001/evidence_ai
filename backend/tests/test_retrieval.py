"""Retrieval scoring, fusion, and the raw signals the coverage gate depends on.

`RetrievalIndex.__init__` loads a 400MB embedding model and a FAISS index, so
these tests build one with `__new__` and populate exactly the attributes the
methods under test read. What is being checked is the arithmetic — the fusion,
the normalisation, and the fact that raw scores reach `CoverageSignals`
untouched — none of which needs a real model to be wrong.
"""

from __future__ import annotations

import numpy as np
import pytest

from app.config import settings
from app.models import Paper, Passage
from app.pipeline.retrieval import RetrievalIndex, _min_max_normalize, _tokenize
from tests.conftest import make_paper


class TestTokenize:
    def test_lowercases_and_splits_on_word_boundaries(self):
        assert _tokenize("Mindfulness REDUCES anxiety!") == ["mindfulness", "reduces", "anxiety"]

    def test_keeps_digits(self):
        assert _tokenize("SSRI 20mg trial") == ["ssri", "20mg", "trial"]

    def test_empty_text_gives_no_tokens(self):
        assert _tokenize("") == []


class TestMinMaxNormalize:
    def test_maps_the_range_onto_zero_to_one(self):
        result = _min_max_normalize(np.array([2.0, 4.0, 6.0]))
        assert result.min() == pytest.approx(0.0)
        assert result.max() == pytest.approx(1.0)

    def test_preserves_ordering(self):
        scores = np.array([0.3, 0.9, 0.1, 0.5])
        assert list(np.argsort(_min_max_normalize(scores))) == list(np.argsort(scores))

    def test_identical_scores_collapse_to_zero_rather_than_dividing_by_zero(self):
        assert list(_min_max_normalize(np.array([0.5, 0.5, 0.5]))) == [0.0, 0.0, 0.0]

    def test_the_top_hit_is_pushed_to_one_however_bad_it_is(self):
        """This is the property that makes the fused score useless for gating.

        A query about nothing in the corpus still produces a best hit, and
        normalising per query stretches it to 1.0. The coverage gate exists
        because of exactly this, so it is worth pinning down as a fact.
        """
        irrelevant = np.array([0.02, 0.05, 0.11])
        assert _min_max_normalize(irrelevant).max() == pytest.approx(1.0)


def build_index(passages: list[Passage], papers: list[Paper]) -> RetrievalIndex:
    index = RetrievalIndex.__new__(RetrievalIndex)
    index.passages = passages
    index.papers_by_id = {p.paper_id: p for p in papers}
    index.bm25 = None
    index.faiss_index = None
    index.embedding_model = None
    return index


def passage(passage_id: str, paper_id: str) -> Passage:
    return Passage(
        passage_id=passage_id, paper_id=paper_id, text="Some text.", char_start=0, char_end=10
    )


class TestCoverageSignals:
    @pytest.fixture
    def index(self):
        return build_index([], [])

    def test_max_cosine_is_the_highest_raw_score(self, index):
        cosines = np.array([0.2, 0.9, 0.5, 0.3], dtype="float32")
        signals = index.coverage_signals(cosines, np.array([1.0, 2.0], dtype="float32"))
        assert signals.max_cosine == pytest.approx(0.9)

    def test_mean_topk_averages_the_highest_scores_not_the_first_ones(self):
        """Order in the array is passage order; the mean must be over the top-k."""
        index = build_index([], [])
        ascending = np.array([0.1, 0.2, 0.9, 0.8], dtype="float32")
        signals = index.coverage_signals(ascending, np.array([1.0], dtype="float32"))
        assert signals.mean_topk_cosine == pytest.approx(float(ascending.mean()))
        assert signals.top_k == min(settings.COVERAGE_TOP_K, 4)

    def test_k_is_capped_at_the_corpus_size(self):
        index = build_index([], [])
        signals = index.coverage_signals(
            np.array([0.9, 0.8], dtype="float32"), np.array([1.0], dtype="float32")
        )
        assert signals.top_k == 2
        assert signals.mean_topk_cosine == pytest.approx(0.85, abs=1e-6)

    def test_the_mean_is_dragged_down_by_a_lone_strong_hit(self, index):
        """Which is why the gate requires both signals rather than the max alone."""
        lone_spike = np.array([0.95] + [0.10] * 9, dtype="float32")
        broadly_relevant = np.array([0.95] + [0.90] * 9, dtype="float32")
        bm25 = np.array([1.0], dtype="float32")

        spike = index.coverage_signals(lone_spike, bm25)
        broad = index.coverage_signals(broadly_relevant, bm25)
        assert spike.max_cosine == pytest.approx(broad.max_cosine)
        assert spike.mean_topk_cosine < broad.mean_topk_cosine

    def test_top_bm25_is_carried_as_a_diagnostic(self, index):
        signals = index.coverage_signals(
            np.array([0.5], dtype="float32"), np.array([3.0, 11.5, 2.0], dtype="float32")
        )
        assert signals.top_bm25 == pytest.approx(11.5)

    def test_an_empty_corpus_reports_zeros_rather_than_raising(self, index):
        signals = index.coverage_signals(
            np.array([], dtype="float32"), np.array([], dtype="float32")
        )
        assert (signals.max_cosine, signals.mean_topk_cosine, signals.top_k) == (0.0, 0.0, 0)


class TestSearchOnAnEmptyIndex:
    def test_returns_no_passages_and_zeroed_coverage(self):
        result = build_index([], []).search("any claim")
        assert result.passages == []
        assert result.coverage.max_cosine == 0.0

    def test_a_zeroed_coverage_signal_fails_the_gate(self):
        """An empty index must abstain, never fall through to a verdict."""
        from app.pipeline.verdict import is_covered_by_corpus

        assert not is_covered_by_corpus(build_index([], []).search("any claim").coverage)


class TestOrphanedPassages:
    def test_a_passage_whose_paper_is_missing_is_dropped_and_reported(self, capsys):
        """A stale index silently shrinking the evidence base is worth a warning."""
        index = build_index(
            [passage("p1_p000", "paper-1"), passage("p2_p000", "paper-gone")],
            [make_paper("paper-1")],
        )
        index.bm25 = _ConstantBM25()
        index.raw_scores = lambda claim: (
            np.array([0.9, 0.8], dtype="float32"),
            np.array([2.0, 1.0], dtype="float32"),
        )

        result = index.search("a claim")
        assert [r.passage.passage_id for r in result.passages] == ["p1_p000"]
        assert "paper-gone" in capsys.readouterr().err

    def test_no_warning_when_every_paper_resolves(self, capsys):
        index = build_index([passage("p1_p000", "paper-1")], [make_paper("paper-1")])
        index.bm25 = _ConstantBM25()
        index.raw_scores = lambda claim: (
            np.array([0.9], dtype="float32"),
            np.array([2.0], dtype="float32"),
        )
        index.search("a claim")
        assert capsys.readouterr().err == ""


class TestFusion:
    def test_the_fused_score_uses_the_configured_weights(self):
        """Ordering must follow 0.4 BM25 + 0.6 dense, not either signal alone."""
        index = build_index(
            [passage("a", "paper-a"), passage("b", "paper-b")],
            [make_paper("paper-a"), make_paper("paper-b")],
        )
        index.bm25 = _ConstantBM25()
        # 'a' wins on BM25, 'b' wins on cosine. With dense weighted 0.6, b wins.
        index.raw_scores = lambda claim: (
            np.array([0.10, 0.90], dtype="float32"),
            np.array([9.00, 1.00], dtype="float32"),
        )
        result = index.search("a claim")
        assert [r.passage.passage_id for r in result.passages] == ["b", "a"]

    def test_raw_scores_reach_the_result_unnormalised(self):
        """The gate's inputs must not inherit the ranking's normalisation."""
        index = build_index([passage("a", "paper-a")], [make_paper("paper-a")])
        index.bm25 = _ConstantBM25()
        index.raw_scores = lambda claim: (
            np.array([0.42], dtype="float32"),
            np.array([7.5], dtype="float32"),
        )
        hit = index.search("a claim").passages[0]
        assert hit.raw_cosine == pytest.approx(0.42)
        assert hit.raw_bm25 == pytest.approx(7.5)
        assert hit.fused_score != pytest.approx(0.42)

    def test_top_k_limits_how_many_passages_come_back(self):
        papers = [make_paper(f"paper-{i}") for i in range(20)]
        passages = [passage(f"p{i}", f"paper-{i}") for i in range(20)]
        index = build_index(passages, papers)
        index.bm25 = _ConstantBM25()
        index.raw_scores = lambda claim: (
            np.linspace(0.1, 0.9, 20).astype("float32"),
            np.linspace(1.0, 9.0, 20).astype("float32"),
        )
        assert len(index.search("a claim", top_k=5).passages) == 5


class _ConstantBM25:
    """Stands in for BM25Okapi; `search` only checks it is not None."""

    def get_scores(self, tokens):  # pragma: no cover - never reached in these tests
        raise AssertionError("raw_scores is stubbed in these tests")
