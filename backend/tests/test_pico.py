"""PICO extraction and population-indirectness detection.

Extraction is pattern-based, so the property that matters most is not how much
it finds — it is that it declines rather than guesses. A wrong population label
produces a wrong `population_match`, and telling a reader that a trial in adults
does not apply to their claim about adolescents when it does is worse than
telling them nothing.
"""

from __future__ import annotations

import pytest

from app.pipeline.pico import extract_pico, population_match


class TestPopulation:
    @pytest.mark.parametrize(
        "claim,expected",
        [
            ("Mindfulness reduces ADHD symptoms in children.", "children"),
            ("CBT is effective for adolescents with depression.", "adolescents"),
            ("SSRIs improve outcomes in adults with anxiety.", "adults"),
            ("Exercise reduces depression in older adults.", "older adults"),
            ("Screen time harms teenagers' sleep.", "adolescents"),
            ("Antidepressants help elderly patients.", "older adults"),
        ],
    )
    def test_extracts_the_age_band(self, claim, expected):
        assert extract_pico(claim).population == expected

    def test_extracts_a_combined_population(self):
        pico = extract_pico("Mindfulness helps children and adolescents with anxiety.")
        assert pico.population is not None
        assert "children" in pico.population and "adolescents" in pico.population

    def test_extracts_a_non_age_group(self):
        assert "women" in extract_pico("Yoga reduces anxiety in pregnant women.").population

    def test_returns_none_when_no_population_is_stated(self):
        """Most claims name no population, and inventing one is not an improvement."""
        assert extract_pico("Mindfulness reduces anxiety.").population is None

    def test_does_not_read_a_population_out_of_an_unrelated_word(self):
        assert extract_pico("Adult education funding rose.").population != "children"


class TestIntervention:
    @pytest.mark.parametrize(
        "claim,expected",
        [
            ("Mindfulness reduces anxiety.", "mindfulness"),
            ("Cognitive behavioural therapy reduces depression.", "cognitive behavioural therapy"),
            ("SSRIs are effective for mild depression.", "ssris"),
            ("Exercise improves mood in adults.", "exercise"),
        ],
    )
    def test_extracts_a_known_intervention(self, claim, expected):
        assert extract_pico(claim).intervention == expected

    def test_returns_none_for_an_unrecognised_intervention(self):
        assert extract_pico("Xylophone therapy cures everything.").intervention is None


class TestComparison:
    @pytest.mark.parametrize(
        "claim,expected",
        [
            ("CBT works better than placebo for depression.", "placebo"),
            ("Mindfulness beats an active control in ADHD.", "an active control"),
            ("Exercise is more effective than medication.", "medication"),
            ("SSRIs compared to psychotherapy show no advantage.", "psychotherapy"),
        ],
    )
    def test_extracts_the_comparator(self, claim, expected):
        assert extract_pico(claim).comparison == expected

    def test_returns_none_when_no_comparator_is_named(self):
        assert extract_pico("Mindfulness reduces anxiety.").comparison is None

    def test_a_comparative_adjective_alone_is_not_a_comparator(self):
        assert extract_pico("Higher doses are common.").comparison is None


class TestOutcome:
    @pytest.mark.parametrize(
        "claim,expected",
        [
            ("Mindfulness reduces anxiety.", "anxiety"),
            ("Social media use increases depression in adolescents.", "depression"),
            ("Exercise improves sleep quality.", "sleep quality"),
        ],
    )
    def test_extracts_the_measured_outcome(self, claim, expected):
        assert extract_pico(claim).outcome == expected

    def test_strips_the_population_clause_out_of_the_outcome(self):
        assert "children" not in (extract_pico("CBT reduces anxiety in children.").outcome or "")

    def test_returns_none_when_there_is_no_effect_verb(self):
        assert extract_pico("Depression is common.").outcome is None


class TestRawClaimIsAlwaysKept:
    def test_the_claim_survives_extraction_verbatim(self):
        claim = "Mindfulness-based interventions significantly reduce ADHD symptoms."
        assert extract_pico(claim).raw_claim == claim

    def test_an_empty_claim_does_not_raise(self):
        assert extract_pico("").raw_claim == ""


class TestPopulationMatch:
    """Indirectness: does this passage's population match the claim's?"""

    def test_same_age_band_matches(self):
        assert population_match("children", "A randomised trial in children aged 8-12.") is True

    def test_a_disjoint_age_band_does_not_match(self):
        """A trial in adults cited for a claim about adolescents is indirect."""
        assert population_match("adolescents", "A trial in adults aged 25-60.") is False

    def test_overlapping_bands_match(self):
        assert population_match("children", "Children and adolescents were enrolled.") is True

    def test_a_passage_naming_no_population_is_indeterminate(self):
        """Not a mismatch — an abstract that omits its sample says nothing."""
        assert population_match("children", "Anxiety scores fell over 8 weeks.") is None

    def test_no_claim_population_means_nothing_to_compare(self):
        assert population_match(None, "A trial in adults.") is None

    def test_sex_specific_claims_are_compared_too(self):
        assert population_match("women", "Male participants were recruited.") is False
        assert population_match("women", "Female participants were recruited.") is True

    def test_an_unrelated_group_does_not_force_a_mismatch(self):
        """Only comparable facets are compared; veterans vs children is not a clash."""
        assert population_match("veterans", "Anxiety scores fell.") is None
