"""Chunking and sentence splitting.

These two share `split_sentences` on purpose: passage boundaries and the
sentences reported as a stance rationale have to agree, or a rationale can name
a sentence that does not appear in the passage it came from. The tests below
check that agreement directly rather than trusting the shared import.
"""

from __future__ import annotations

import pytest

from app.indexing.chunking import chunk_paper
from app.indexing.text_utils import split_sentences
from tests.conftest import make_paper


class WordTokenizer:
    """Stands in for the embedding model's tokenizer: one token per word."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [1] * len(text.split())


@pytest.fixture
def tokenizer() -> WordTokenizer:
    return WordTokenizer()


def sentences(count: int, words: int = 10) -> str:
    return " ".join(f"Sentence {i} " + " ".join(["word"] * words) + "." for i in range(count))


class TestSplitSentences:
    def test_splits_on_terminal_punctuation(self):
        assert split_sentences("First one. Second one! Third one?") == [
            "First one.",
            "Second one!",
            "Third one?",
        ]

    def test_empty_text_gives_no_sentences(self):
        assert split_sentences("") == []

    def test_whitespace_only_gives_no_sentences(self):
        assert split_sentences("   \n  ") == []

    def test_a_decimal_does_not_split_a_sentence(self):
        assert len(split_sentences("The effect was 0.35 standard deviations.")) == 1

    def test_a_single_sentence_with_no_terminator_is_still_returned(self):
        assert split_sentences("No terminator here") == ["No terminator here"]


class TestChunkPaper:
    def test_an_empty_abstract_produces_no_passages(self, tokenizer):
        paper = make_paper()
        paper.abstract = ""
        assert chunk_paper(paper, tokenizer) == []

    def test_a_whitespace_only_abstract_produces_no_passages(self, tokenizer):
        paper = make_paper()
        paper.abstract = "   \n\t  "
        assert chunk_paper(paper, tokenizer) == []

    def test_a_short_abstract_becomes_one_passage(self, tokenizer):
        paper = make_paper()
        paper.abstract = sentences(3)
        passages = chunk_paper(paper, tokenizer, chunk_size=100, overlap=10)
        assert len(passages) == 1
        assert passages[0].text == paper.abstract

    def test_a_long_abstract_is_split(self, tokenizer):
        paper = make_paper()
        paper.abstract = sentences(20)
        assert len(chunk_paper(paper, tokenizer, chunk_size=40, overlap=10)) > 1

    def test_passage_text_matches_its_own_offsets(self, tokenizer):
        """char_start/char_end must index back into the source abstract exactly.

        The report and the UI both highlight rationale sentences by position;
        an offset that is off by one silently marks the wrong text.
        """
        paper = make_paper()
        paper.abstract = sentences(20)
        for passage in chunk_paper(paper, tokenizer, chunk_size=40, overlap=10):
            assert passage.text == paper.abstract[passage.char_start : passage.char_end]

    def test_chunks_never_break_mid_sentence(self, tokenizer):
        """Rationale extraction re-splits passages, so a half sentence corrupts it."""
        paper = make_paper()
        paper.abstract = sentences(20)
        whole = set(split_sentences(paper.abstract))
        for passage in chunk_paper(paper, tokenizer, chunk_size=40, overlap=10):
            assert set(split_sentences(passage.text)) <= whole

    def test_every_sentence_appears_in_at_least_one_chunk(self, tokenizer):
        paper = make_paper()
        paper.abstract = sentences(20)
        covered = " ".join(p.text for p in chunk_paper(paper, tokenizer, chunk_size=40, overlap=10))
        for sentence in split_sentences(paper.abstract):
            assert sentence in covered

    def test_passage_ids_are_unique_and_ordered(self, tokenizer):
        paper = make_paper()
        paper.abstract = sentences(20)
        ids = [p.passage_id for p in chunk_paper(paper, tokenizer, chunk_size=40, overlap=10)]
        assert ids == sorted(ids)
        assert len(set(ids)) == len(ids)

    def test_passages_carry_their_parent_paper_id(self, tokenizer):
        paper = make_paper("paper-42")
        paper.abstract = sentences(6)
        assert all(p.paper_id == "paper-42" for p in chunk_paper(paper, tokenizer, chunk_size=30))

    def test_a_sentence_longer_than_the_budget_is_kept_whole(self, tokenizer):
        """Truncating it would break the guarantee above; emitting it oversized is honest."""
        paper = make_paper()
        paper.abstract = "Short one. " + " ".join(["word"] * 200) + "."
        passages = chunk_paper(paper, tokenizer, chunk_size=20, overlap=5)
        assert any(len(p.text.split()) > 20 for p in passages)

    def test_an_oversized_sentence_does_not_cause_runaway_duplicate_chunks(self, tokenizer):
        """The overlap rewind can otherwise re-pack the same tail forever."""
        paper = make_paper()
        paper.abstract = " ".join(["word"] * 300) + ". Short tail. Another short one."
        passages = chunk_paper(paper, tokenizer, chunk_size=20, overlap=15)
        assert len(passages) < 10
        assert len({p.text for p in passages}) == len(passages)
