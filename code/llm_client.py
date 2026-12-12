"""Bounded Gemini LLM client with 3D rate limiting (RPM, TPM, RPD), token/cost tracking, and offline fallback."""

from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

from config import (
    FALLBACK_STRONG_MODEL,
    MEDIA_USAGE_STATS_PATH,
    MODEL_PRICING_PER_1M,
    MODEL_RATE_LIMITS,
    PRIMARY_FAST_MODEL,
    REPO_ROOT,
)

try:
    from dotenv import load_dotenv  # type: ignore

    load_dotenv(REPO_ROOT / ".env")
except Exception:
    pass


class RateLimiter:
    """Thread-safe sliding-window rate limiter enforcing RPM, input TPM, and RPD per model."""

    def __init__(
        self,
        limits_by_model: dict[str, dict[str, int]] | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.limits = limits_by_model or MODEL_RATE_LIMITS
        self._clock = clock
        self._sleep = sleeper
        self._lock = threading.Lock()
        self._req_times: dict[str, deque[float]] = {}
        self._tok_events: dict[str, deque[tuple[float, int]]] = {}
        self._daily_counts: dict[str, int] = {}

    def _prune(self, model: str, now: float) -> None:
        cutoff = now - 60.0
        rq = self._req_times.setdefault(model, deque())
        while rq and rq[0] <= cutoff:
            rq.popleft()
        tq = self._tok_events.setdefault(model, deque())
        while tq and tq[0][0] <= cutoff:
            tq.popleft()

    def can_use_today(self, model: str) -> bool:
        lim = self.limits.get(model)
        if not lim:
            return True
        with self._lock:
            return self._daily_counts.get(model, 0) < lim["rpd"]

    def mark_rpd_exhausted(self, model: str) -> None:
        lim = self.limits.get(model)
        if not lim:
            return
        with self._lock:
            self._daily_counts[model] = lim["rpd"]

    def acquire(self, model: str, est_input_tokens: int) -> bool:
        """
        Wait if needed to stay within RPM and input TPM for `model`.
        Returns False immediately if RPD is exhausted.
        """
        lim = self.limits.get(model)
        if not lim:
            return True

        rpm = lim["rpm"]
        tpm = lim["tpm"]
        rpd = lim["rpd"]
        min_interval = 60.0 / rpm if rpm > 0 else 0.0

        while True:
            wait_sec = 0.0
            with self._lock:
                now = self._clock()
                self._prune(model, now)

                if self._daily_counts.get(model, 0) >= rpd:
                    return False

                rq = self._req_times[model]
                tq = self._tok_events[model]

                # 1. Smooth burst spacing
                if rq and min_interval > 0:
                    since_last = now - rq[-1]
                    if since_last < min_interval:
                        wait_sec = max(wait_sec, min_interval - since_last)

                # 2. Sliding 60s RPM cap
                if len(rq) >= rpm:
                    wait_sec = max(wait_sec, (rq[0] + 60.05) - now)

                # 3. Sliding 60s input TPM cap
                used_tokens = sum(tok for _, tok in tq)
                if used_tokens + est_input_tokens > tpm and tq:
                    needed = (used_tokens + est_input_tokens) - tpm
                    freed = 0
                    for ts, tok in tq:
                        freed += tok
                        if freed >= needed:
                            wait_sec = max(wait_sec, (ts + 60.05) - now)
                            break

                if wait_sec <= 0.0:
                    rq.append(now)
                    tq.append((now, est_input_tokens))
                    self._daily_counts[model] = self._daily_counts.get(model, 0) + 1
                    return True

            self._sleep(wait_sec)

    def record_actual_tokens(self, model: str, actual_input_tokens: int) -> None:
        """Adjust the latest token entry with actual API-reported prompt tokens."""
        with self._lock:
            tq = self._tok_events.get(model)
            if tq:
                ts, _ = tq.pop()
                tq.append((ts, actual_input_tokens))


@dataclass
class ModelStats:
    provider: str = "google"
    model: str = ""
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def estimated_cost_usd(self) -> float:
        rates = MODEL_PRICING_PER_1M.get(self.model, {"input": 0.10, "output": 0.40})
        return (self.input_tokens / 1_000_000) * rates["input"] + (
            self.output_tokens / 1_000_000
        ) * rates["output"]


@dataclass
class UsageTracker:
    by_model: dict[str, ModelStats] = field(default_factory=dict)

    def record(self, model: str, input_tokens: int, output_tokens: int) -> None:
        if model not in self.by_model:
            self.by_model[model] = ModelStats(model=model)
        st = self.by_model[model]
        st.calls += 1
        st.input_tokens += int(input_tokens)
        st.output_tokens += int(output_tokens)

    def to_dict(self) -> dict[str, dict[str, Any]]:
        return {
            m: {
                "provider": st.provider,
                "model": st.model,
                "calls": st.calls,
                "input_tokens": st.input_tokens,
                "output_tokens": st.output_tokens,
                "total_tokens": st.total_tokens,
                "estimated_cost_usd": round(st.estimated_cost_usd, 6),
            }
            for m, st in sorted(self.by_model.items())
        }

    def merge(self, other: "UsageTracker") -> None:
        for m, st in other.by_model.items():
            if m not in self.by_model:
                self.by_model[m] = ModelStats(provider=st.provider, model=st.model)
            dst = self.by_model[m]
            dst.calls += st.calls
            dst.input_tokens += st.input_tokens
            dst.output_tokens += st.output_tokens

    def render_markdown(self, num_requests: int) -> str:
        lines = [
            "# Token Usage and Cost Analysis",
            "",
            f"- **Requests processed:** {num_requests}",
            "",
            "| Provider | Model | Calls | Input Tokens | Output Tokens | Total Tokens | Est. Cost (USD) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        tot_calls = 0
        tot_in = 0
        tot_out = 0
        tot_cost = 0.0

        if not self.by_model:
            lines.append(
                f"| google | {PRIMARY_FAST_MODEL} (offline deterministic fallback) | 0 | 0 | 0 | 0 | $0.000000 |"
            )
        else:
            for m, st in sorted(self.by_model.items()):
                tot_calls += st.calls
                tot_in += st.input_tokens
                tot_out += st.output_tokens
                tot_cost += st.estimated_cost_usd
                lines.append(
                    f"| {st.provider} | {st.model} | {st.calls} | {st.input_tokens} | {st.output_tokens} | {st.total_tokens} | ${st.estimated_cost_usd:.6f} |"
                )

        tot_tokens = tot_in + tot_out
        avg_tokens = (tot_tokens / num_requests) if num_requests > 0 else 0.0
        avg_cost = (tot_cost / num_requests) if num_requests > 0 else 0.0
        lines.extend(
            [
                "",
                "## Totals & Per-Request Averages",
                "",
                f"- **Total model calls:** {tot_calls}",
                f"- **Total input tokens:** {tot_in}",
                f"- **Total output tokens:** {tot_out}",
                f"- **Total tokens:** {tot_tokens}",
                f"- **Average tokens per request:** {avg_tokens:.2f}",
                f"- **Estimated total cost (USD):** ${tot_cost:.6f}",
                f"- **Estimated cost per request (USD):** ${avg_cost:.6f}",
            ]
        )
        if MEDIA_USAGE_STATS_PATH.exists():
            try:
                m_stats = json.loads(MEDIA_USAGE_STATS_PATH.read_text(encoding="utf-8"))
                m_calls = sum(int(v.get("calls", 0)) for v in m_stats.values())
                m_in = sum(int(v.get("input_tokens", 0)) for v in m_stats.values())
                m_out = sum(int(v.get("output_tokens", 0)) for v in m_stats.values())
                m_tok = sum(int(v.get("total_tokens", 0)) for v in m_stats.values())
                m_cost = sum(float(v.get("estimated_cost_usd", 0.0)) for v in m_stats.values())
                lines.append(
                    f"- **Pre-cached media indexing (`cache/media_usage_stats.json`):** "
                    f"{m_calls} pre-cached media indexing calls ({m_in} input + {m_out} output = "
                    f"{m_tok} total tokens, ${m_cost:.6f} est. cost)."
                )
            except Exception:
                pass
        lines.append("")
        return "\n".join(lines)


class BoundedLLMClient:
    """Wrapper around google-genai with 3D rate limiting, retries, and graceful offline fallback."""

    def __init__(
        self,
        tracker: UsageTracker | None = None,
        rate_limiter: RateLimiter | None = None,
    ) -> None:
        self.tracker = tracker or UsageTracker()
        self.rate_limiter = rate_limiter or RateLimiter()
        self.api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        self._client = None
        if self.api_key:
            try:
                from google import genai  # type: ignore

                self._client = genai.Client(api_key=self.api_key)
            except Exception:
                self._client = None

    @property
    def enabled(self) -> bool:
        return self._client is not None

    @staticmethod
    def _estimate_input_tokens(prompt: str, media_bytes: bytes | None) -> int:
        tok = max(1, len(prompt) // 4)
        if media_bytes:
            tok += max(258, len(media_bytes) // 1024)
        return tok

    def generate_text(
        self,
        prompt: str,
        *,
        use_strong: bool = False,
        media_bytes: bytes | None = None,
        mime_type: str | None = None,
        response_mime_type: str | None = None,
    ) -> str | None:
        if not self._client:
            return None

        est_tokens = self._estimate_input_tokens(prompt, media_bytes)
        models_to_try = (
            [FALLBACK_STRONG_MODEL] if use_strong else [PRIMARY_FAST_MODEL, FALLBACK_STRONG_MODEL]
        )

        for model_name in models_to_try:
            if not self.rate_limiter.can_use_today(model_name):
                continue

            for attempt in range(3):
                if not self.rate_limiter.acquire(model_name, est_tokens):
                    break
                try:
                    contents: Any = prompt
                    from google.genai import types  # type: ignore

                    if media_bytes and mime_type:
                        contents = [
                            types.Part.from_bytes(data=media_bytes, mime_type=mime_type),
                            prompt,
                        ]
                    config = (
                        types.GenerateContentConfig(response_mime_type=response_mime_type)
                        if response_mime_type
                        else None
                    )
                    resp = self._client.models.generate_content(
                        model=model_name, contents=contents, config=config
                    )
                    usage = getattr(resp, "usage_metadata", None)
                    in_tok = getattr(usage, "prompt_token_count", 0) or 0
                    out_tok = getattr(usage, "candidates_token_count", 0) or 0
                    if in_tok:
                        self.rate_limiter.record_actual_tokens(model_name, in_tok)
                    self.tracker.record(model_name, in_tok, out_tok)
                    text = getattr(resp, "text", None)
                    if text:
                        return text.strip()
                    break
                except Exception as exc:
                    err_str = str(exc).lower()
                    if "429" in err_str or "resource_exhausted" in err_str or "rate" in err_str:
                        if "per day" in err_str or "rpd" in err_str:
                            self.rate_limiter.mark_rpd_exhausted(model_name)
                            break
                        time.sleep(5.0 * (2**attempt))
                        continue
                    break
        return None
