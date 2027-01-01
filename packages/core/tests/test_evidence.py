"""Locating a quote a model returned in the chapter text it was shown (ADR 0006).

Offsets are asserted by slicing the original text and comparing with a literal,
because that is the promise a caller relies on: whatever was folded to find the
quote, the span indexes the text as it was given. All text here is synthetic.
"""

from booksmart_core.evidence import LocatedSpan, Refusal, locate_quote


def located_text(text: str, quote: str) -> str:
    """The stretch of ``text`` the quote was located at; fails on a refusal."""
    span = locate_quote(text, quote)
    assert isinstance(span, LocatedSpan), span
    return text[span.start_char : span.end_char]


class TestVerbatim:
    def test_a_quote_that_appears_once_is_located(self) -> None:
        text = "Caches lie. Measure first. Then cut."
        assert locate_quote(text, "Measure first.") == LocatedSpan(start_char=12, end_char=26)

    def test_offsets_count_code_points(self) -> None:
        assert locate_quote("\U0001f600 Measure first.", "Measure") == LocatedSpan(2, 9)


class TestRefusals:
    def test_a_quote_that_appears_nowhere_is_not_found(self) -> None:
        assert locate_quote("Caches lie.", "Queues grow.") is Refusal.NOT_FOUND

    def test_a_quote_that_appears_twice_is_ambiguous(self) -> None:
        text = "Measure first. Then cut. Measure first."
        assert locate_quote(text, "Measure first.") is Refusal.AMBIGUOUS

    def test_overlapping_occurrences_are_two_places(self) -> None:
        assert locate_quote("tick tick tick", "tick tick") is Refusal.AMBIGUOUS

    def test_an_empty_or_blank_quote_is_refused(self) -> None:
        for quote in ("", " ", " \n\t"):
            assert locate_quote("Caches lie.", quote) is Refusal.NOT_FOUND

    def test_padding_does_not_choose_between_two_places(self) -> None:
        text = "Measure first. Then cut. Measure first."
        assert locate_quote(text, "Measure first. ") is Refusal.AMBIGUOUS


class TestWhitespace:
    def test_line_breaks_and_runs_of_space_are_folded(self) -> None:
        text = "Caches lie.  Measure\nfirst,\n\nthen   cut. Done."
        assert located_text(text, "Measure first, then cut.") == "Measure\nfirst,\n\nthen   cut."

    def test_whitespace_around_the_quote_is_not_part_of_the_span(self) -> None:
        assert located_text("Caches lie.\tMeasure\tfirst.", "\n Measure first. \n") == "Measure\tfirst."

    def test_a_missing_space_is_not_folded(self) -> None:
        assert locate_quote("Measure first.", "Measurefirst.") is Refusal.NOT_FOUND


class TestTypography:
    def test_typographic_quotes_match_straight_ones(self) -> None:
        text = "They said \u201cdon\u2019t cache\u201d twice."
        assert located_text(text, 'said "don\'t cache" twice') == (
            "said \u201cdon\u2019t cache\u201d twice"
        )

    def test_dashes_match_a_hyphen(self) -> None:
        for dash in "\u2010\u2011\u2012\u2013\u2014\u2212":
            text = f"Measure {dash} then cut."
            assert located_text(text, "Measure - then") == f"Measure {dash} then"

    def test_an_ellipsis_character_matches_three_dots_either_way(self) -> None:
        assert located_text("Wait\u2026 then retry.", "Wait... then") == "Wait\u2026 then"
        assert located_text("Wait... then retry.", "Wait\u2026 then") == "Wait... then"

    def test_a_compatibility_character_matches_its_plain_form(self) -> None:
        """A PDF sets "fi" as one glyph; a model types two letters. What follows
        the glyph is still addressed in the original text."""
        text = "Keep the \ufb01le small. Then cut."
        assert located_text(text, "the file small.") == "the \ufb01le small."

    def test_a_composed_character_matches_its_decomposed_form(self) -> None:
        assert located_text("The cafe\u0301 rule.", "caf\u00e9 rule") == "cafe\u0301 rule"
        assert located_text("The caf\u00e9 rule.", "cafe\u0301 rule") == "caf\u00e9 rule"

    def test_part_of_one_character_is_not_a_match(self) -> None:
        """One character can fold to several. A quote that matches only some of
        them names no stretch of the original: a sentence that stops is not one
        that trails off, and a letter is not its accented form."""
        assert locate_quote("It will wait\u2026 Then retry.", "It will wait.") is Refusal.NOT_FOUND
        assert locate_quote("The caf\u00e9 rule.", "The cafe") is Refusal.NOT_FOUND
        assert locate_quote("The cafe\u0301 rule.", "The cafe") is Refusal.NOT_FOUND

    def test_a_mark_that_only_decomposes_to_marks_belongs_to_its_letter(self) -> None:
        """U+0F73 is not a combining character to Unicode and is two of them once
        decomposed. Cut from its letter, it would keep its marks out of the order
        the same text has when it is encoded the other way."""
        text = "Call it \u0f40\u0f74\u0f73 now."
        assert located_text(text, "it \u0f40\u0f71\u0f72\u0f74 now") == (
            "it \u0f40\u0f74\u0f73 now"
        )


class TestMarkdownMarkers:
    def test_emphasis_in_the_text_and_not_in_the_quote(self) -> None:
        text = "Always **measure** the _slow_ `path` first. Then cut."
        assert located_text(text, "measure the slow path first.") == (
            "measure** the _slow_ `path` first."
        )

    def test_emphasis_in_the_quote_and_not_in_the_text(self) -> None:
        assert located_text("Always measure first.", "*measure* first") == "measure first"

    def test_an_escaped_character_matches_the_plain_one(self) -> None:
        assert located_text(r"Call max\_size twice.", "Call max_size") == r"Call max\_size"

    def test_a_heading_marker_is_dropped(self) -> None:
        text = "Then cut.\n\n## Caches\n\nThey lie."
        assert located_text(text, "Then cut. Caches They") == "Then cut.\n\n## Caches\n\nThey"

    def test_a_hash_that_marks_no_heading_is_kept(self) -> None:
        """Dropping it would find a quote about one language in a sentence about
        another."""
        assert locate_quote("Write it in C# today.", "Write it in C today.") is Refusal.NOT_FOUND

    def test_a_quote_of_markers_alone_is_refused(self) -> None:
        assert locate_quote("Caches lie.", "***") is Refusal.NOT_FOUND


    def test_an_operator_is_not_a_marker(self) -> None:
        """Between two words, or standing alone, these characters are what the
        text says. Dropping them would find a quote that says something else."""
        for text, quote in (
            ("It is 2**8 bytes.", "It is 28 bytes."),
            ("Compute a * b now.", "Compute a b now."),
            ("Set foo_bar now.", "Set foobar now."),
            (r"Open C:\new now.", "Open C:new now."),
        ):
            assert locate_quote(text, quote) is Refusal.NOT_FOUND

    def test_a_letter_keeps_its_underscore_however_its_accent_is_encoded(self) -> None:
        for text in ("Set caf\u00e9_name now.", "Set cafe\u0301_name now."):
            assert locate_quote(text, "Set caf\u00e9name now.") is Refusal.NOT_FOUND

    def test_a_heading_marker_is_dropped_when_the_quote_lost_its_line_breaks(self) -> None:
        text = "Then cut.\n\n## **Caches**\n\nThey lie."
        assert located_text(text, "Then cut. ## Caches They lie.") == text


class TestCase:
    def test_case_is_folded(self) -> None:
        assert located_text("MEASURE FIRST. Then cut.", "Measure first.") == "MEASURE FIRST."

    def test_every_earlier_fold_still_applies(self) -> None:
        text = "So: **DON\u2019T**\ncache."
        assert located_text(text, "don't cache") == "DON\u2019T**\ncache"


class TestTheFirstTierThatMatchesWins:
    def test_one_exact_match_beats_two_looser_ones(self) -> None:
        text = "MEASURE FIRST. Then measure  first. Then measure first."
        assert locate_quote(text, "measure first") == LocatedSpan(41, 54)

    def test_two_matches_at_a_folded_tier_are_ambiguous(self) -> None:
        text = "Measure  first. Then cut. Measure\nfirst."
        assert locate_quote(text, "Measure first.") is Refusal.AMBIGUOUS


class TestANearMatchIsRefused:
    TEXT = "Measure the slow path first. Caches hide the cost. Then cut what the numbers name."

    def test_one_word_changed(self) -> None:
        assert locate_quote(self.TEXT, "Measure the fast path first.") is Refusal.NOT_FOUND

    def test_two_sentences_from_separate_places_joined(self) -> None:
        quote = "Measure the slow path first. Then cut what the numbers name."
        assert locate_quote(self.TEXT, quote) is Refusal.NOT_FOUND

    def test_an_ellipsis_standing_for_omitted_text(self) -> None:
        for ellipsis in ("...", "\u2026", "[...]"):
            quote = f"Measure the slow path {ellipsis} Then cut what the numbers name."
            assert locate_quote(self.TEXT, quote) is Refusal.NOT_FOUND
