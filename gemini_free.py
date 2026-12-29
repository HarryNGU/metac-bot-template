import asyncio
import logging
import os
import re
import time
import weakref
from typing import Any

import litellm
from forecasting_tools import GeneralLlm
from forecasting_tools.ai_models.resource_managers.hard_limit_manager import (
    HardLimitExceededError,
)

logger = logging.getLogger(__name__)

FREE_GEMINI_MODEL = "gemini/gemini-3.5-flash-lite"
REQUEST_INTERVAL_SECONDS = 6.0  # At most 10 requests/minute, shared by every role.
MAX_REQUESTS_PER_RUN = 450


class FreeQuotaError(HardLimitExceededError):
    pass


class RequestBudget:
    def __init__(self) -> None:
        self.requests = 0
        self.next_request = 0.0
        self.stopped: str | None = None
        self.locks: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()

    def lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if loop not in self.locks:
            self.locks[loop] = asyncio.Lock()
        return self.locks[loop]


budget = RequestBudget()


class FreeGeminiLlm(GeneralLlm):
    """Gemini model restricted to the free-tier model, with shared pacing."""

    def __init__(self) -> None:
        kwargs: dict[str, Any] = {}
        key = os.getenv("GEMINI_API_KEY", "").strip()
        if key:
            # Explicitly use the requested key, even if GOOGLE_API_KEY also exists.
            kwargs["api_key"] = key
        super().__init__(
            model=FREE_GEMINI_MODEL,
            temperature=None,
            timeout=160,
            allowed_tries=2,
            num_retries=0,
            **kwargs,
        )

    async def _call_litellm(self, prompt):
        if budget.stopped:
            raise FreeQuotaError(budget.stopped)
        async with budget.lock():
            while True:
                if budget.stopped:
                    raise FreeQuotaError(budget.stopped)
                if budget.requests >= MAX_REQUESTS_PER_RUN:
                    budget.stopped = (
                        f"Free Gemini request limit for this run reached "
                        f"({MAX_REQUESTS_PER_RUN}). Remaining questions will be "
                        "left for a later scheduled run."
                    )
                    raise FreeQuotaError(budget.stopped)
                delay = budget.next_request - time.monotonic()
                if delay > 0:
                    await asyncio.sleep(delay)
                    continue
                budget.requests += 1
                budget.next_request = time.monotonic() + REQUEST_INTERVAL_SECONDS
                break

        # Another in-flight request may have exhausted the quota.
        if budget.stopped:
            raise FreeQuotaError(budget.stopped)
        try:
            return await super()._call_litellm(prompt)
        except (litellm.AuthenticationError, litellm.PermissionDeniedError) as e:
            budget.stopped = (
                f"Gemini rejected the API key or permissions ({type(e).__name__}). "
                "Check the GEMINI_API_KEY secret."
            )
            raise FreeQuotaError(budget.stopped) from e
        except litellm.RateLimitError as e:
            message = str(e).lower()
            if re.search(r"per.?day|daily|requests per day|\brpd\b", message):
                budget.stopped = (
                    "Gemini free-tier daily quota reached. Remaining unforecasted "
                    "questions will be retried by a later scheduled run after the "
                    "quota resets at midnight Pacific time."
                )
                raise FreeQuotaError(budget.stopped) from e
            budget.next_request = max(budget.next_request, time.monotonic() + 60.0)
            raise
