"""Non-blocking online NLP advisor using LanguageTool and Datamuse APIs with persistent local cache."""

from __future__ import annotations

import json
import threading
import time
import urllib.parse
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from app.services.config_manager import get_user_data_dir

LANGUAGETOOL_URL = "https://api.languagetool.org/v2/check"
DATAMUSE_URL = "https://api.datamuse.com/words"


@dataclass(frozen=True)
class OnlineWordCheck:
    """Cached result of checking a completed fingerspelled token online."""

    word_upper: str
    is_proper_noun: bool
    is_valid_english: bool
    suggestions: tuple[str, ...]
    source: str  # 'languagetool', 'datamuse', or 'offline'
    checked_at_epoch: float


def _http_get_json(url: str, timeout: float = 2.5) -> object:
    req = urllib.request.Request(url, headers={"User-Agent": "ASLFingerspelling/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_post_form_json(url: str, params: dict[str, str], timeout: float = 2.5) -> dict:
    body = urllib.parse.urlencode(params).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"User-Agent": "ASLFingerspelling/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class OnlineNLPAdvisor:
    """Queries free online NLP APIs asynchronously so camera FPS is never blocked.

    Uses LanguageTool API for contextual proper-noun / spelling verification and Datamuse
    for ranked lexical completions, caching every verdict to disk for instant reuse.
    """

    def __init__(
        self,
        enabled: bool = True,
        cache_path: Path | None = None,
        timeout_sec: float = 2.5,
        on_update: Callable[[], None] | None = None,
    ) -> None:
        self.enabled = bool(enabled)
        self.timeout_sec = float(timeout_sec)
        self._on_update = on_update
        self._lock = threading.Lock()
        self._cache: dict[str, OnlineWordCheck] = {}
        self._in_flight: set[str] = set()
        self._last_error_ts: float = 0.0
        self._revision: int = 0
        self._cache_path = cache_path if cache_path is not None else self._default_cache_path()
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="asl-online-nlp")
        self._load_cache()

    @staticmethod
    def _default_cache_path() -> Path | None:
        try:
            return get_user_data_dir() / "online_nlp_cache.json"
        except Exception:
            return None

    @property
    def revision(self) -> int:
        with self._lock:
            return self._revision

    def _load_cache(self) -> None:
        if not self._cache_path or not self._cache_path.is_file():
            return
        try:
            raw = json.loads(self._cache_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for key, item in raw.items():
                    if isinstance(item, dict):
                        self._cache[key.upper()] = OnlineWordCheck(
                            word_upper=str(item.get("word_upper", key)).upper(),
                            is_proper_noun=bool(item.get("is_proper_noun", False)),
                            is_valid_english=bool(item.get("is_valid_english", False)),
                            suggestions=tuple(str(s).upper() for s in item.get("suggestions", ())),
                            source=str(item.get("source", "languagetool")),
                            checked_at_epoch=float(item.get("checked_at_epoch", 0.0)),
                        )
        except Exception:
            pass

    def _save_cache_locked(self) -> None:
        if not self._cache_path:
            return
        try:
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {k: asdict(v) for k, v in self._cache.items()}
            self._cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except OSError:
            pass

    def get_cached(self, word: str) -> OnlineWordCheck | None:
        key = word.strip().upper()
        if not key:
            return None
        with self._lock:
            return self._cache.get(key)

    def mark_proper_noun(self, word: str) -> None:
        """Persistently lock a user-confirmed name so neither offline nor online rules rewrite it."""
        key = word.strip().upper()
        if not key or not key.isalpha():
            return
        with self._lock:
            self._cache[key] = OnlineWordCheck(
                word_upper=key,
                is_proper_noun=True,
                is_valid_english=False,
                suggestions=(key,),
                source="user_confirmed",
                checked_at_epoch=time.time(),
            )
            self._revision += 1
            self._save_cache_locked()
        if self._on_update is not None:
            self._on_update()

    def request_async(self, word: str, context_sentence: str = "") -> None:
        """Schedule a non-blocking online verification if not cached or recently failed."""
        if not self.enabled:
            return
        clean = word.strip().upper()
        if len(clean) < 2 or not clean.isalpha():
            return
        with self._lock:
            if clean in self._cache or clean in self._in_flight:
                return
            # Back off briefly (8s) if network is unreachable so offline laptops stay fast
            if time.monotonic() - self._last_error_ts < 8.0:
                return
            self._in_flight.add(clean)

        self._executor.submit(self._worker, clean, context_sentence)

    def verify_word_sync(self, word: str, context_sentence: str = "") -> OnlineWordCheck | None:
        """Synchronously verify a word using LanguageTool + Datamuse (used in tests or manual check)."""
        clean = word.strip().upper()
        if len(clean) < 2 or not clean.isalpha():
            return None
        cached = self.get_cached(clean)
        if cached is not None:
            return cached
        res = self._query_apis(clean, context_sentence)
        if res is not None:
            with self._lock:
                self._cache[clean] = res
                self._revision += 1
                self._save_cache_locked()
        return res

    def _worker(self, clean_upper: str, context_sentence: str) -> None:
        try:
            res = self._query_apis(clean_upper, context_sentence)
            if res is not None:
                with self._lock:
                    self._cache[clean_upper] = res
                    self._revision += 1
                    self._save_cache_locked()
                if self._on_update is not None:
                    self._on_update()
            else:
                with self._lock:
                    self._last_error_ts = time.monotonic()
        finally:
            with self._lock:
                self._in_flight.discard(clean_upper)

    def _query_apis(self, clean_upper: str, context_sentence: str) -> OnlineWordCheck | None:
        low = clean_upper.lower()
        title = clean_upper.capitalize()

        # 1. Check LanguageTool in a natural sentence frame with Title-Case so real names are recognized
        lt_failed = False
        suggestions: list[str] = []
        try:
            probe_sentence = f"I met {title} today."
            lt_res = _http_post_form_json(
                LANGUAGETOOL_URL,
                {"text": probe_sentence, "language": "en-US"},
                timeout=self.timeout_sec,
            )
            matches = lt_res.get("matches", [])
            name_offset = len("I met ")
            name_end = name_offset + len(title)
            title_flagged = any(
                int(m.get("offset", -1)) < name_end and (int(m.get("offset", -1)) + int(m.get("length", 0))) > name_offset
                for m in matches
            )
            if not title_flagged:
                return OnlineWordCheck(
                    word_upper=clean_upper,
                    is_proper_noun=True,
                    is_valid_english=True,
                    suggestions=(clean_upper,),
                    source="languagetool",
                    checked_at_epoch=time.time(),
                )

            # Collect spelling replacements if flagged (also inspect lowercase prompt to see if Titlecase is #1!)
            lt_lower = _http_post_form_json(
                LANGUAGETOOL_URL,
                {"text": context_sentence.lower() if context_sentence else low, "language": "en-US"},
                timeout=self.timeout_sec,
            )
            for m in lt_lower.get("matches", []):
                tok = (context_sentence.lower() if context_sentence else low)[
                    int(m.get("offset", 0)) : int(m.get("offset", 0)) + int(m.get("length", 0))
                ]
                if tok.lower() == low:
                    reps = [str(r.get("value", "")).strip() for r in m.get("replacements", [])[:5]]
                    if reps and reps[0] == title:
                        return OnlineWordCheck(
                            word_upper=clean_upper,
                            is_proper_noun=True,
                            is_valid_english=False,
                            suggestions=(clean_upper,),
                            source="languagetool",
                            checked_at_epoch=time.time(),
                        )
                    suggestions.extend(r.upper() for r in reps if r.isalpha())
        except Exception:
            lt_failed = True

        # 2. Query Datamuse for fast English spelling / lexical verification
        dm_suggestions: list[str] = []
        exact_valid = False
        try:
            url = f"{DATAMUSE_URL}?{urllib.parse.urlencode({'sp': low, 'max': 5})}"
            dm_res = _http_get_json(url, timeout=self.timeout_sec)
            if isinstance(dm_res, list):
                for entry in dm_res:
                    w = str(entry.get("word", "")).strip()
                    if not w or not w.isalpha():
                        continue
                    score = int(entry.get("score", 0))
                    if w.lower() == low and score >= 100:
                        exact_valid = True
                    dm_suggestions.append(w.upper())
        except Exception:
            if lt_failed:
                return None

        merged: list[str] = []
        for s in dm_suggestions + suggestions:
            if s not in merged:
                merged.append(s)

        return OnlineWordCheck(
            word_upper=clean_upper,
            is_proper_noun=False,
            is_valid_english=exact_valid,
            suggestions=tuple(merged[:4]),
            source="datamuse" if lt_failed else "languagetool",
            checked_at_epoch=time.time(),
        )
