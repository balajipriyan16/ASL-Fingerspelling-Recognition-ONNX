"""Unit tests for TextManager and Bigram-Viterbi OfflineNLPAligner."""

from __future__ import annotations

from pathlib import Path

from app.text_builder.nlp_aligner import OfflineNLPAligner
from app.text_builder.online_nlp import OnlineNLPAdvisor, OnlineWordCheck
from app.text_builder.text_manager import TextManager


def test_offline_nlp_validation_and_asl_confusion_ranking(tmp_path: Path) -> None:
    nlp = OfflineNLPAligner(
        mode="validate_and_suggest",
        max_edit_distance=2,
        asl_confusion_aware=True,
        load_bigrams_async=False,
        vocab_path=tmp_path / "vocab.txt",
    )
    assert nlp.is_known_word("HELLO") is True
    assert nlp.is_known_word("WORLD") is True

    res_ok = nlp.inspect_word("HELLO")
    assert res_ok.status == "aligned"
    assert res_ok.best_word == "HELLO"

    res_dup = nlp.inspect_word("HEELLO")
    assert res_dup.status == "suggestion"
    assert "HELLO" in res_dup.suggestions

    res_asl = nlp.inspect_word("HEMLO")
    assert res_asl.status == "suggestion"
    assert "HELLO" in res_asl.suggestions


def test_offline_nlp_contextual_alignment_and_name_protection(tmp_path: Path) -> None:
    nlp_suggest = OfflineNLPAligner(
        mode="validate_and_suggest",
        load_bigrams_async=False,
        vocab_path=tmp_path / "vocab1.txt",
    )
    raw_out, _ = nlp_suggest.align_sentence("BALAJI HEMLO")
    # validate_and_suggest never mutates raw text
    assert raw_out == "BALAJI HEMLO"

    nlp_auto = OfflineNLPAligner(
        mode="auto_align",
        load_bigrams_async=False,
        vocab_path=tmp_path / "vocab2.txt",
    )
    aligned_greet, _ = nlp_auto.align_sentence("helo hw ar u")
    assert aligned_greet == "HELLO, HOW ARE YOU?"

    aligned_morning, _ = nlp_auto.align_sentence("gd mrng")
    assert aligned_morning == "GOOD MORNING"

    # Unique names preserved without hardcoding (both after name cues and standalone/sentence-start)
    for phrase, expected in [
        ("my name is balaji", "MY NAME IS BALAJI"),
        ("my friend rahul", "MY FRIEND RAHUL"),
        ("priya is here", "PRIYA IS HERE"),
        ("kiran how are you", "KIRAN HOW ARE YOU?"),
        ("hello sneha and meena", "HELLO SNEHA AND MEENA"),
    ]:
        aligned_name, _ = nlp_auto.align_sentence(phrase)
        assert aligned_name == expected

    # Normal valid words untouched
    aligned_normal, _ = nlp_auto.align_sentence("hello book apple computer water")
    assert aligned_normal == "HELLO BOOK APPLE COMPUTER WATER"


def test_text_manager_operations_and_deduplication(tmp_path: Path) -> None:
    nlp = OfflineNLPAligner(
        mode="validate_and_suggest",
        load_bigrams_async=False,
        vocab_path=tmp_path / "vocab.txt",
    )
    tm = TextManager(nlp_aligner=nlp)

    assert tm.append_letter("H", commit_token=1) is True
    assert tm.append_letter("H", commit_token=1) is False  # deduplicated
    assert tm.append_letter("I", commit_token=2) is True
    assert tm.insert_space() is True
    assert tm.insert_space() is False  # no double spaces
    assert tm.append_letter("B", commit_token=3) is True
    assert tm.append_letter("O", commit_token=4) is True
    assert tm.append_letter("K", commit_token=5) is True

    snap = tm.snapshot()
    assert snap.raw_text == "HI BOK"
    assert snap.last_word_alignment is not None
    assert "BOOK" in snap.last_word_alignment.suggestions

    assert tm.apply_suggestion_to_last_word("BOOK") is True
    assert tm.snapshot().raw_text == "HI BOOK"

    assert tm.undo() is True
    assert tm.snapshot().raw_text == "HI BOK"

    assert tm.backspace() is True
    assert tm.snapshot().raw_text == "HI BO"

    tm.clear()
    assert tm.snapshot().raw_text == ""


def test_online_nlp_advisor_name_verification_and_fallback(tmp_path: Path, monkeypatch) -> None:
    advisor = OnlineNLPAdvisor(enabled=True, cache_path=tmp_path / "online_cache.json")

    def _fake_post(url: str, params: dict, timeout: float = 2.5):
        text = params.get("text", "")
        if "Today" in text or "today" in text:
            # Simulates LanguageTool accepting Title-cased proper noun "Priya" with 0 matches
            return {"matches": []}
        return {"matches": []}

    monkeypatch.setattr("app.text_builder.online_nlp._http_post_form_json", _fake_post)
    chk = advisor.verify_word_sync("PRIYA")
    assert isinstance(chk, OnlineWordCheck)
    assert chk.is_proper_noun is True

    nlp = OfflineNLPAligner(
        mode="auto_align",
        load_bigrams_async=False,
        vocab_path=tmp_path / "vocab.txt",
        online_advisor=advisor,
    )
    res = nlp.inspect_word("PRIYA")
    assert res.status == "aligned"
    assert res.best_word == "PRIYA"
