"""Non-hardcoded offline Bigram-Viterbi + Consonant-Skeleton NLP word aligner with name protection."""

from __future__ import annotations

import importlib.resources as ir
import math
import pickle
import threading
from dataclasses import dataclass
from pathlib import Path

import symspellpy
from symspellpy import SymSpell, Verbosity

from app.services.config_manager import get_user_data_dir
from app.text_builder.online_nlp import OnlineNLPAdvisor

VOWELS = frozenset("aeiouy")

# Standard 1-2 letter English function words (never overwritten as typos)
COMMON_SHORT_WORDS: frozenset[str] = frozenset(
    {
        "i", "a", "an", "am", "as", "at", "be", "by", "do", "go", "he", "hi",
        "if", "in", "is", "it", "me", "my", "no", "of", "oh", "ok", "on", "or",
        "so", "to", "up", "us", "we",
    }
)

# Deliberate ultra-short conversational fingerspelling shorthands
SHORTHAND_MAP: dict[str, str] = {
    "u": "you",
    "r": "are",
    "ur": "your",
    "y": "why",
    "n": "and",
    "k": "ok",
    "thx": "thanks",
    "pls": "please",
    "plz": "please",
    "msg": "message",
    "txt": "text",
    "hw": "how",
    "ar": "are",
    "gd": "good",
    "gud": "good",
    "mrng": "morning",
}

# General grammatical cues that frequently precede a person's name or proper noun
NAME_CONTEXT_CUES: frozenset[str] = frozenset(
    {
        "is", "am", "im", "name", "call", "called", "meet", "met",
        "hi", "hello", "hey", "dear", "from", "mr", "ms", "mrs", "dr",
        "friend", "brother", "sister", "mom", "dad", "sir", "madam",
        "professor", "teacher", "boss", "uncle", "aunt",
    }
)

GREETING_WORDS: frozenset[str] = frozenset({"hello", "hi", "hey"})
WH_WORDS: frozenset[str] = frozenset({"how", "what", "who", "whom", "whose", "where", "when", "why", "which"})
QUESTION_STARTERS: frozenset[str] = WH_WORDS | frozenset(
    {"are", "is", "am", "do", "does", "did", "can", "could", "will", "would", "should", "have", "has"}
)

# Visually similar ASL handshape pairs get a softer substitution penalty
ASL_CONFUSION_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"A", "E", "M", "N", "S", "T"}),
    frozenset({"U", "V", "R", "W"}),
    frozenset({"K", "P"}),
    frozenset({"G", "Q"}),
    frozenset({"C", "O"}),
    frozenset({"I", "J"}),
    frozenset({"D", "Z"}),
    frozenset({"B", "F"}),
)


def _are_asl_similar(ch1: str, ch2: str) -> bool:
    if ch1 == ch2:
        return True
    c1, c2 = ch1.upper(), ch2.upper()
    return any(c1 in grp and c2 in grp for grp in ASL_CONFUSION_GROUPS)


def consonant_skeleton(word: str) -> str:
    """Extract consonant skeleton (keeping leading vowel + deduplicating repeats)."""
    w = word.lower()
    out: list[str] = []
    for i, ch in enumerate(w):
        if i == 0 or ch not in VOWELS:
            if not out or out[-1] != ch:
                out.append(ch)
    return "".join(out)


def dedup_repeats(word: str) -> str:
    w = word.lower()
    return "".join(ch for i, ch in enumerate(w) if i == 0 or ch != w[i - 1])


def _is_plausible_name_or_pronounceable(word: str) -> bool:
    """Detect well-formed multi-syllable unknown tokens (typical of person/place names) vs mangled fingerspelling."""
    w = word.lower()
    if len(w) < 3 or not w.isalpha():
        return False
    v_count = sum(1 for ch in w if ch in VOWELS)
    ratio = v_count / len(w)
    # Needs real vowel balance (rules out vowel-dropped shorthand like 'hw', 'mrng', 'gd', 'thnk')
    if ratio < 0.28 or ratio > 0.72:
        return False
    # Reject 3+ identical characters or 4+ consonants in a row (rare in real names, common in hand glitches)
    for i in range(len(w) - 2):
        if w[i] == w[i + 1] == w[i + 2]:
            return False
    con_run = 0
    for ch in w:
        con_run = 0 if ch in VOWELS else (con_run + 1)
        if con_run >= 4:
            return False
    return True


def asl_weighted_edit_cost(raw_word: str, candidate: str, asl_confusion_aware: bool = True) -> float:
    """Weighted DP edit distance rewarding dropped vowels, double-letter collapses, and ASL confusions."""
    raw = raw_word.lower()
    cand = candidate.lower()
    if raw == cand:
        return 0.0

    n, m = len(raw), len(cand)
    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i * 1.1
    for j in range(1, m + 1):
        dp[0][j] = dp[0][j - 1] + (0.25 if cand[j - 1] in VOWELS else 1.1)

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            ins = dp[i][j - 1] + (
                0.25 if (cand[j - 1] in VOWELS or (j >= 2 and cand[j - 1] == cand[j - 2])) else 1.1
            )
            dele = dp[i - 1][j] + (0.50 if raw[i - 1] in VOWELS else 1.1)
            sub_cost = 0.65 if (asl_confusion_aware and _are_asl_similar(raw[i - 1], cand[j - 1])) else 1.1
            sub = dp[i - 1][j - 1] + (0.0 if raw[i - 1] == cand[j - 1] else sub_cost)
            dp[i][j] = min(ins, dele, sub)

    cost = dp[n][m]
    if dedup_repeats(raw) == dedup_repeats(cand):
        cost *= 0.30
    elif consonant_skeleton(raw) == consonant_skeleton(cand):
        cost *= 0.45
    return float(cost)


@dataclass(frozen=True)
class WordAlignmentResult:
    """Alignment status and candidate suggestions for a single fingerspelled word."""

    raw_word: str
    status: str  # 'aligned', 'suggestion', 'unknown', 'empty'
    best_word: str
    suggestions: tuple[str, ...]
    confidence: float


class OfflineNLPAligner:
    """Hybrid Bigram-Viterbi + Consonant-Skeleton + Online LanguageTool/Datamuse aligner with name protection."""

    def __init__(
        self,
        mode: str = "auto_align",
        max_edit_distance: int = 2,
        asl_confusion_aware: bool = True,
        preserve_proper_nouns: bool = True,
        format_punctuation: bool = True,
        custom_words: set[str] | None = None,
        load_bigrams_async: bool = True,
        vocab_path: Path | None = None,
        use_online_nlp: bool = False,
        online_advisor: OnlineNLPAdvisor | None = None,
    ) -> None:
        self.mode = mode
        self.max_edit_distance = int(max_edit_distance)
        self.asl_confusion_aware = bool(asl_confusion_aware)
        self.preserve_proper_nouns = bool(preserve_proper_nouns)
        self.format_punctuation = bool(format_punctuation)
        self.custom_words: set[str] = {w.upper() for w in (custom_words or set())}
        self._vocab_path = vocab_path or self._default_vocab_path()
        self._load_persisted_vocab()
        self._online: OnlineNLPAdvisor | None = (
            online_advisor
            if online_advisor is not None
            else (OnlineNLPAdvisor(enabled=True) if use_online_nlp else None)
        )

        self._bigrams_ready = False
        cache_path = self._symspell_cache_path()
        loaded_from_cache = False
        if cache_path is not None and cache_path.is_file():
            try:
                with cache_path.open("rb") as f:
                    cached_sym, cached_skel, cached_bg = pickle.load(f)
                if isinstance(cached_sym, SymSpell) and isinstance(cached_skel, dict):
                    self._symspell = cached_sym
                    self._skeleton_index = cached_skel
                    self._bigrams_ready = bool(cached_bg)
                    loaded_from_cache = True
            except Exception:
                loaded_from_cache = False

        if not loaded_from_cache:
            self._symspell = SymSpell(max_dictionary_edit_distance=self.max_edit_distance, prefix_length=7)
            res_dir = ir.files(symspellpy)
            dict_path = res_dir / "frequency_dictionary_en_82_765.txt"
            bigram_path = res_dir / "frequency_bigramdictionary_en_243_342.txt"

            with ir.as_file(dict_path) as p:
                self._symspell.load_dictionary(str(p), term_index=0, count_index=1)

            # Build fast consonant-skeleton index over the top 15,000 common English words
            self._skeleton_index = {}
            for idx, (word, count) in enumerate(self._symspell.words.items()):
                if idx >= 15000:
                    break
                self._skeleton_index.setdefault(consonant_skeleton(word), []).append((word, count))

            if bigram_path.is_file():
                if load_bigrams_async:
                    t = threading.Thread(
                        target=self._load_bigrams_worker,
                        args=(bigram_path, cache_path),
                        name="asl-nlp-bigram-loader",
                        daemon=True,
                    )
                    t.start()
                else:
                    self._load_bigrams_worker(bigram_path, cache_path)

    def _symspell_cache_path(self) -> Path | None:
        try:
            ver = getattr(symspellpy, "__version__", "unknown")
            return get_user_data_dir() / f"symspell_cache_ed{self.max_edit_distance}_{ver}.pkl"
        except Exception:
            return None

    @staticmethod
    def _default_vocab_path() -> Path | None:
        try:
            return get_user_data_dir() / "custom_vocab.txt"
        except Exception:
            return None

    def _load_persisted_vocab(self) -> None:
        if self._vocab_path and self._vocab_path.is_file():
            try:
                for line in self._vocab_path.read_text(encoding="utf-8").splitlines():
                    clean = line.strip().upper()
                    if clean and clean.isalpha():
                        self.custom_words.add(clean)
            except OSError:
                pass

    def _load_bigrams_worker(self, bigram_path, cache_path: Path | None = None) -> None:
        try:
            with ir.as_file(bigram_path) as bp:
                self._symspell.load_bigram_dictionary(str(bp), term_index=0, count_index=2)
            self._bigrams_ready = True
            if cache_path is not None:
                try:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    tmp_path = cache_path.with_suffix(".pkl.tmp")
                    with tmp_path.open("wb") as f:
                        pickle.dump(
                            (self._symspell, self._skeleton_index, True),
                            f,
                            protocol=pickle.HIGHEST_PROTOCOL,
                        )
                    tmp_path.replace(cache_path)
                except Exception:
                    pass
        except Exception:
            self._bigrams_ready = False

    def is_known_word(self, word: str) -> bool:
        clean = word.strip()
        if not clean or not clean.isalpha():
            return False
        if clean.upper() in self.custom_words:
            return True
        return clean.lower() in self._symspell.words

    @property
    def online_revision(self) -> int:
        return self._online.revision if self._online is not None else 0

    def request_online_check(self, word: str, context_sentence: str = "") -> None:
        """Trigger non-blocking online verification for completed unknown tokens."""
        if self._online is None:
            return
        clean = word.strip()
        if not clean or not clean.isalpha():
            return
        if clean.upper() in self.custom_words:
            return
        # Known high-frequency English words do not need an HTTP call
        if int(self._symspell.words.get(clean.lower(), 0)) >= 5_000_000:
            return
        self._online.request_async(clean, context_sentence=context_sentence)

    def add_custom_word(self, word: str, persist: bool = True) -> None:
        clean = word.strip().upper()
        if not clean or not clean.isalpha():
            return
        self.custom_words.add(clean)
        if self._online is not None:
            self._online.mark_proper_noun(clean)
        if persist and self._vocab_path:
            try:
                self._vocab_path.parent.mkdir(parents=True, exist_ok=True)
                existing = set()
                if self._vocab_path.is_file():
                    existing = {x.strip().upper() for x in self._vocab_path.read_text(encoding="utf-8").splitlines()}
                if clean not in existing:
                    with self._vocab_path.open("a", encoding="utf-8") as f:
                        f.write(clean + "\n")
            except OSError:
                pass

    def _generate_candidates(
        self,
        raw_lower: str,
        prev_lower: str = "",
        max_candidates: int = 20,
        for_auto_align: bool = False,
    ) -> tuple[list[tuple[str, float, float]], bool]:
        """Return ([(word, weighted_cost, unigram_count), ...], is_protected_exact_or_name)."""
        upper = raw_lower.upper()
        if upper in self.custom_words:
            return [(raw_lower, 0.0, 1e8)], True

        # Online LanguageTool / Datamuse cached verdict takes precedence for unknown names & valid words
        online_rec = self._online.get_cached(upper) if self._online is not None else None
        if online_rec is not None:
            if online_rec.is_proper_noun or online_rec.is_valid_english:
                return [(raw_lower, 0.0, 1e8)], True

        # Explicit conversational shorthands (e.g. 'hw' -> 'how', 'u' -> 'you', 'gd' -> 'good')
        if raw_lower in SHORTHAND_MAP:
            target = SHORTHAND_MAP[raw_lower]
            t_cnt = float(max(int(self._symspell.words.get(target, 1e8)), 10_000_000))
            if for_auto_align:
                return [(target, 0.15, t_cnt)], False

        exact_cnt = int(self._symspell.words.get(raw_lower, 0))
        # Preserve valid common English words (never corrupt normal words that are already right!)
        if exact_cnt > 0 and (len(raw_lower) > 2 or raw_lower in COMMON_SHORT_WORDS or exact_cnt > 5e7):
            return [(raw_lower, 0.0, float(exact_cnt))], True

        # Name-context protection (only protects unknown words from auto_align mutation,
        # while still letting inspect_word() offer helpful suggestions when e.g. 'HI BOK' -> 'BOOK')
        if for_auto_align and self.preserve_proper_nouns and len(raw_lower) >= 3 and prev_lower in NAME_CONTEXT_CUES and exact_cnt == 0:
            return [(raw_lower, 0.0, 1e8)], True

        seen: dict[str, int] = {}
        for item in self._symspell.lookup(raw_lower, Verbosity.ALL, max_edit_distance=self.max_edit_distance):
            seen[item.term] = max(seen.get(item.term, 0), int(item.count))

        if len(raw_lower) >= 2:
            for w, cnt in self._skeleton_index.get(consonant_skeleton(raw_lower), []):
                seen[w] = max(seen.get(w, 0), int(cnt))

        if online_rec is not None and online_rec.suggestions:
            for s in online_rec.suggestions:
                sl = s.lower()
                if sl.isalpha() and sl != raw_lower:
                    seen[sl] = max(seen.get(sl, 0), int(self._symspell.words.get(sl, 25_000_000)))

        if raw_lower in SHORTHAND_MAP:
            t = SHORTHAND_MAP[raw_lower]
            seen[t] = max(seen.get(t, 0), int(self._symspell.words.get(t, 100_000_000)))

        raw_dedup = dedup_repeats(raw_lower)
        raw_skel = consonant_skeleton(raw_lower)
        raw_vowels = sum(1 for ch in raw_lower if ch in VOWELS) / max(len(raw_lower), 1)
        looks_like_name = self.preserve_proper_nouns and _is_plausible_name_or_pronounceable(raw_lower)

        scored: list[tuple[str, float, float]] = []
        for cand_w, cnt in seen.items():
            if len(cand_w) <= 2 and cand_w not in COMMON_SHORT_WORDS and cnt < 5e7:
                continue
            if len(cand_w) == 3 and cand_w not in COMMON_SHORT_WORDS and cnt < 5e6:
                continue
            cost = asl_weighted_edit_cost(raw_lower, cand_w, asl_confusion_aware=self.asl_confusion_aware)

            is_repeat_fix = dedup_repeats(cand_w) == raw_dedup
            is_vowel_drop_fix = consonant_skeleton(cand_w) == raw_skel and (raw_vowels < 0.28 or len(raw_lower) <= 2)

            if for_auto_align and self.preserve_proper_nouns:
                # Never overwrite a plausible pronounceable name (e.g. BALAJI, PRIYA, RAHUL, KIRAN, MEENA)
                # unless it is a clear repeat-letter fix ('helo'->'hello') or same-length high-freq ASL swap
                if looks_like_name and not is_repeat_fix and not is_vowel_drop_fix:
                    if not (cost <= 0.70 and len(cand_w) == len(raw_lower) and cnt >= 4e7):
                        continue
                elif len(raw_lower) >= 5 and cost >= 1.5 and cnt < 5e7 and not is_repeat_fix:
                    continue

            scored.append((cand_w, cost, float(cnt)))

        if not scored:
            return [(raw_lower, 0.0, 1e6)], True

        scored.sort(key=lambda t: -(0.22 * math.log10(max(t[2], 1.0)) - 4.6 * t[1]))
        return scored[:max_candidates], False

    def inspect_word(self, word: str, prev_word: str = "", max_suggestions: int = 3) -> WordAlignmentResult:
        """Inspect a single word and rank top suggestions."""
        clean = word.strip().upper()
        if not clean:
            return WordAlignmentResult("", "empty", "", (), 1.0)
        if self.mode == "off" or not clean.isalpha():
            return WordAlignmentResult(clean, "aligned", clean, (), 1.0)

        cands, is_protected = self._generate_candidates(
            clean.lower(),
            prev_lower=prev_word.strip().lower(),
            for_auto_align=False,
        )
        if is_protected:
            online_rec = self._online.get_cached(clean) if self._online is not None else None
            if clean in self.custom_words or self.is_known_word(clean) or (online_rec and (online_rec.is_proper_noun or online_rec.is_valid_english)):
                return WordAlignmentResult(clean, "aligned", clean, (clean,), 1.0)
            return WordAlignmentResult(clean, "unknown", clean, (), 0.5)

        suggestions = tuple(w.upper() for w, _, _ in cands[:max_suggestions])
        best_w, best_cost, _ = cands[0]
        conf = max(0.15, min(0.99, 1.0 - (best_cost / (max(len(clean), 2) + 1.0))))
        return WordAlignmentResult(
            raw_word=clean,
            status="suggestion",
            best_word=best_w.upper(),
            suggestions=suggestions,
            confidence=conf,
        )

    def _decode_viterbi(self, raw_words: list[str]) -> list[str]:
        if not raw_words:
            return []

        low_words = [w.lower() for w in raw_words]
        cands_per_pos: list[list[tuple[str, float, float]]] = []
        for idx, tok in enumerate(low_words):
            prev_tok = low_words[idx - 1] if idx > 0 else ""
            cands, _ = self._generate_candidates(tok, prev_lower=prev_tok, for_auto_align=True)
            cands_per_pos.append(cands)

        dp: list[dict[str, tuple[float, list[str]]]] = [
            {
                w: (0.22 * math.log10(max(cnt, 1.0)) - 4.6 * cost, [w])
                for w, cost, cnt in cands_per_pos[0]
            }
        ]

        for i in range(1, len(low_words)):
            cur: dict[str, tuple[float, list[str]]] = {}
            for w, cost, cnt in cands_per_pos[i]:
                uni = 0.22 * math.log10(max(cnt, 1.0)) - 4.6 * cost
                best_sc = -1e18
                best_path: list[str] = []
                for pw, (psc, ppath) in dp[i - 1].items():
                    bg = self._symspell.bigrams.get(f"{pw} {w}", 0) if self._bigrams_ready else 0
                    bg_bonus = 0.85 * math.log10(bg) if bg > 0 else 0.0
                    sc = psc + uni + bg_bonus
                    if sc > best_sc:
                        best_sc = sc
                        best_path = ppath + [w]
                cur[w] = (best_sc, best_path)
            dp.append(cur)

        best_end = max(dp[-1].values(), key=lambda x: x[0])
        return [w.upper() for w in best_end[1]]

    def _apply_punctuation(self, words: list[str]) -> str:
        if not words:
            return ""
        if not self.format_punctuation:
            return " ".join(words)

        low = [w.lower() for w in words]
        out = [w.upper() for w in words]
        is_question = False

        if low[0] in QUESTION_STARTERS and len(low) >= 2:
            is_question = True
        elif len(low) >= 3 and low[0] in GREETING_WORDS:
            # e.g. "HELLO HOW ARE YOU" -> "HELLO, HOW ARE YOU?"
            # or "HI KIRAN HOW ARE YOU" -> "HI KIRAN, HOW ARE YOU?"
            if low[1] in QUESTION_STARTERS:
                out[0] = out[0] + ","
                is_question = True
            elif len(low) >= 4 and low[2] in QUESTION_STARTERS:
                out[1] = out[1] + ","
                is_question = True
        elif len(low) >= 3 and low[1] in WH_WORDS and not self.is_known_word(low[0]):
            # e.g. "KIRAN HOW ARE YOU" -> "KIRAN HOW ARE YOU?" (keep "<Name> IS HERE" without '?')
            is_question = True

        sentence = " ".join(out)
        if is_question:
            sentence += "?"
        return sentence

    def align_sentence(self, text: str) -> tuple[str, list[WordAlignmentResult]]:
        """Inspect words and (in auto_align mode) decode full contextual sentence."""
        words = [w for w in text.strip().split(" ") if w]
        if not words:
            return "", []

        results = [
            self.inspect_word(w, prev_word=words[i - 1] if i > 0 else "")
            for i, w in enumerate(words)
        ]

        if self.mode == "auto_align":
            # Only align completed words or full phrases; keep active partial word safe if trailing without space?
            # Here align_sentence aligns all tokens cleanly via Viterbi while preserving raw_text in TextManager.
            aligned_words = self._decode_viterbi(words)
            formatted = self._apply_punctuation(aligned_words)
            return formatted, results

        return " ".join(r.raw_word for r in results), results
