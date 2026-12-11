"""Text builder managing fingerspelled letters, editing controls, and NLP alignment."""

from __future__ import annotations

import threading
from dataclasses import dataclass

from app.text_builder.nlp_aligner import OfflineNLPAligner, WordAlignmentResult


@dataclass(frozen=True)
class TextSnapshot:
    """Immutable view of committed text, active word, and NLP alignment metadata."""

    raw_text: str
    display_text: str
    current_word: str
    last_committed_letter: str | None
    last_word_alignment: WordAlignmentResult | None
    word_alignments: tuple[WordAlignmentResult, ...]


class TextManager:
    """Thread-safe fingerspelling text buffer with undo, delete, space, clear, and NLP alignment."""

    def __init__(self, nlp_aligner: OfflineNLPAligner | None = None) -> None:
        self._lock = threading.Lock()
        self._nlp = nlp_aligner
        self._chars: list[str] = []
        self._history: list[list[str]] = []
        self._last_committed_letter: str | None = None
        self._last_commit_token: int | None = None
        self._cached_snap_key: tuple[str, str, int, int, str | None] | None = None
        self._cached_snap: TextSnapshot | None = None

    def set_nlp_aligner(self, nlp_aligner: OfflineNLPAligner | None) -> None:
        with self._lock:
            self._nlp = nlp_aligner
            self._cached_snap_key = None

    def _push_history(self) -> None:
        self._history.append(self._chars.copy())
        if len(self._history) > 100:
            self._history.pop(0)

    def append_letter(self, letter: str, commit_token: int | None = None) -> bool:
        """Append one recognized letter; deduplicates repeated calls with the same commit_token."""
        clean = letter.strip().upper()
        if len(clean) != 1 or not clean.isalpha():
            raise ValueError(f"Expected single A-Z letter, got {letter!r}.")

        with self._lock:
            if commit_token is not None and commit_token == self._last_commit_token:
                return False
            self._push_history()
            self._chars.append(clean)
            self._last_committed_letter = clean
            if commit_token is not None:
                self._last_commit_token = commit_token
            return True

    def insert_space(self) -> bool:
        """Insert a single word separator if text does not already end with a space."""
        with self._lock:
            if not self._chars or self._chars[-1] == " ":
                return False
            self._push_history()
            if self._nlp is not None and self._nlp.mode == "auto_align":
                self._auto_align_trailing_word_locked()
            self._chars.append(" ")
            return True

    def finish_word(self) -> WordAlignmentResult | None:
        """Finalize the current word and append a trailing space to trigger alignment."""
        with self._lock:
            if not self._chars:
                return None
            if self._chars[-1] != " ":
                self._push_history()
                self._chars.append(" ")
            self._cached_snap_key = None
            return self._inspect_trailing_word_locked()

    def backspace(self) -> bool:
        with self._lock:
            if not self._chars:
                return False
            self._push_history()
            self._chars.pop()
            return True

    def undo(self) -> bool:
        with self._lock:
            if not self._history:
                return False
            self._chars = self._history.pop()
            return True

    def clear(self) -> None:
        with self._lock:
            if not self._chars:
                return
            self._push_history()
            self._chars.clear()
            self._last_committed_letter = None
            self._last_commit_token = None

    def apply_suggestion_to_last_word(self, replacement: str) -> bool:
        """Replace the most recent word (completed or active) with an NLP suggestion."""
        rep = replacement.strip().upper()
        if not rep:
            return False
        with self._lock:
            raw = "".join(self._chars)
            stripped = raw.rstrip(" ")
            if not stripped:
                return False
            trailing_spaces = len(raw) - len(stripped)
            idx = stripped.rfind(" ")
            prefix = stripped[: idx + 1] if idx >= 0 else ""
            self._push_history()
            new_str = prefix + rep + (" " * trailing_spaces)
            self._chars = list(new_str)
            return True

    def _inspect_trailing_word_locked(self) -> WordAlignmentResult | None:
        if self._nlp is None:
            return None
        raw = "".join(self._chars).rstrip(" ")
        if not raw:
            return None
        parts = raw.split(" ")
        last_word = parts[-1]
        prev_word = parts[-2] if len(parts) >= 2 else ""
        return self._nlp.inspect_word(last_word, prev_word=prev_word)

    def _auto_align_trailing_word_locked(self) -> None:
        # Sentence-level Viterbi alignment happens non-destructively in snapshot()
        # once a word boundary (space) is reached, preserving raw_text for Undo.
        if self._nlp is not None:
            raw = "".join(self._chars).rstrip(" ")
            parts = raw.split(" ") if raw else []
            if parts and parts[-1]:
                self._nlp.request_online_check(parts[-1], context_sentence=raw)
        return

    def snapshot(self) -> TextSnapshot:
        with self._lock:
            raw = "".join(self._chars)
            nlp_mode = self._nlp.mode if self._nlp is not None else "none"
            custom_cnt = len(self._nlp.custom_words) if self._nlp is not None else 0
            online_rev = self._nlp.online_revision if self._nlp is not None else 0
            key = (raw, nlp_mode, custom_cnt, online_rev, self._last_committed_letter)
            if self._cached_snap is not None and self._cached_snap_key == key:
                return self._cached_snap

            current_word = "" if raw.endswith(" ") or not raw else raw.split(" ")[-1]
            if self._nlp is not None and raw.strip():
                if self._nlp.mode == "auto_align" and not raw.endswith(" "):
                    # Keep active partial word raw while signing mid-word; align completed prefix
                    last_sp = raw.rfind(" ")
                    if last_sp >= 0:
                        completed_prefix = raw[:last_sp]
                        aligned_prefix, alignments = self._nlp.align_sentence(completed_prefix)
                        last_align = self._nlp.inspect_word(
                            current_word,
                            prev_word=completed_prefix.split(" ")[-1] if completed_prefix.strip() else "",
                        )
                        alignments = list(alignments) + [last_align]
                        display = (aligned_prefix + " " + current_word).strip()
                    else:
                        display = raw
                        last_align = self._nlp.inspect_word(current_word)
                        alignments = [last_align]
                else:
                    display, alignments = self._nlp.align_sentence(raw)
                    if raw.endswith(" ") and not display.endswith(" "):
                        display = display + " "
                    last_align = alignments[-1] if alignments else None
            else:
                display = raw
                alignments = []
                last_align = None
            snap = TextSnapshot(
                raw_text=raw,
                display_text=display,
                current_word=current_word,
                last_committed_letter=self._last_committed_letter,
                last_word_alignment=last_align,
                word_alignments=tuple(alignments),
            )
            self._cached_snap_key = key
            self._cached_snap = snap
            return snap
