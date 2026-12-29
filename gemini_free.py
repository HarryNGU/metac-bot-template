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

# High-volume free-tier utility model (~500 RPD free on Google AI Studio).
UTILITY_GEMINI_MODEL = "gemini/gemini-3.5-flash-lite"
# Kept for backwards compatibility with any external imports.
FREE_GEMINI_MODEL = UTILITY_GEMINI_MODEL

# Distinct free-tier frontier/flagship Flash models. Each has its own separate
# free-tier RPD quota (~20 RPD/model on Google AI Studio), giving ~60-80 free
# frontier forecast calls per day across the pool while automatically falling
# back on daily RPD exhaustion, 503 high-demand spikes, or timeouts.
FORECASTER_MODEL_CHAINS: tuple[tuple[str, ...], ...] = (
    (
        "gemini/gemini-helium",
        "gemini/gemini-3.6-flash",
        "gemini/gemini-3.8-flash",
        UTILITY_GEMINI_MODEL,
    ),
    (
        "gemini/gemini-4-hydrogen",
        "gemini/gemini-3.6-flash",
        "gemini/gemini-3.8-flash",
        UTILITY_GEMINI_MODEL,
    ),
    (
        "gemini/gemini-3.6-flash",
        "gemini/gemini-3.8-flash",
        UTILITY_GEMINI_MODEL,
    ),
)

REQUEST_INTERVAL_SECONDS = 5.0  # At most 12 requests/minute across all roles.
MAX_REQUESTS_PER_RUN = 420
FRONTIER_SOFT_CAP_PER_RUN = 18  # Stay safely inside ~20 RPD per frontier model.


class FreeQuotaError(HardLimitExceededError):
    pass


class RequestBudget:
    def __init__(self) -> None:
        self.requests = 0
        self.requests_by_model: dict[str, int] = {}
        self.disabled_models: dict[str, str] = {}
        self.next_request = 0.0
        self.stopped: str | None = None
        self.locks: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()

    def lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if loop not in self.locks:
            self.locks[loop] = asyncio.Lock()
        return self.locks[loop]

    def disable_model(self, model: str, reason: str) -> None:
        if model not in self.disabled_models:
            self.disabled_models[model] = reason
            logger.warning("Disabling model %s for rest of run: %s", model, reason)

    def pick_available_model(
        self,
        chain: tuple[str, ...],
        exclude: set[str] | None = None,
    ) -> str | None:
        excluded = exclude or set()
        for model in chain:
            if model in self.disabled_models or model in excluded:
                continue
            if (
                model != UTILITY_GEMINI_MODEL
                and self.requests_by_model.get(model, 0) >= FRONTIER_SOFT_CAP_PER_RUN
            ):
                self.disable_model(
                    model,
                    f"Reached per-run soft cap ({FRONTIER_SOFT_CAP_PER_RUN}) to preserve free RPD.",
                )
                continue
            return model
        return None

    def summary(self) -> str:
        parts = [f"{m}={c}" for m, c in sorted(self.requests_by_model.items())]
        disabled = (
            f" | disabled: {list(self.disabled_models.keys())}"
            if self.disabled_models
            else ""
        )
        return f"total={self.requests} ({', '.join(parts) or 'none'}){disabled}"


budget = RequestBudget()


def _is_daily_rate_limit(exc: Exception) -> bool:
    message = str(exc).lower()
    return bool(
        re.search(
            r"per.?day|daily|requests per day|\brpd\b|generaterequestsperday",
            message,
        )
    )


class FreeGeminiLlm(GeneralLlm):
    """Quota-aware free-tier Gemini client with per-model & transient fallback chains."""

    def __init__(self, role: str = "utility", slot: int = 0) -> None:
        self.role = role
        self.slot = slot
        if role == "forecaster":
            self.model_chain = FORECASTER_MODEL_CHAINS[
                slot % len(FORECASTER_MODEL_CHAINS)
            ]
        else:
            self.model_chain = (UTILITY_GEMINI_MODEL,)

        kwargs: dict[str, Any] = {}
        key = os.getenv("GEMINI_API_KEY", "").strip()
        if key:
            # Explicitly use GEMINI_API_KEY even if GOOGLE_API_KEY is also set.
            kwargs["api_key"] = key

        super().__init__(
            model=self.model_chain[0],
            temperature=None,
            timeout=90,
            allowed_tries=2,
            num_retries=0,
            **kwargs,
        )

    async def _call_litellm(self, prompt: Any) -> Any:
        skipped_for_call: set[str] = set()
        while True:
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

                    chosen = budget.pick_available_model(
                        self.model_chain, exclude=skipped_for_call
                    )
                    if chosen is None:
                        if budget.pick_available_model(self.model_chain) is None:
                            budget.stopped = (
                                "All configured free Gemini models are exhausted or "
                                "unavailable for this run. Remaining questions will be "
                                "retried after daily quota resets at midnight Pacific."
                            )
                            raise FreeQuotaError(budget.stopped)
                        raise litellm.ServiceUnavailableError(
                            message="All fallback models failed transiently for this request.",
                            llm_provider="gemini",
                            model=self.model_chain[0],
                        )

                    delay = budget.next_request - time.monotonic()
                    if delay > 0:
                        await asyncio.sleep(delay)
                        continue

                    self.model = chosen
                    budget.requests += 1
                    budget.requests_by_model[chosen] = (
                        budget.requests_by_model.get(chosen, 0) + 1
                    )
                    budget.next_request = time.monotonic() + REQUEST_INTERVAL_SECONDS
                    break

            if budget.stopped:
                raise FreeQuotaError(budget.stopped)

            try:
                return await super()._call_litellm(prompt)
            except litellm.AuthenticationError as e:
                budget.stopped = (
                    f"Gemini rejected the API key ({type(e).__name__}). "
                    "Check the GEMINI_API_KEY secret."
                )
                raise FreeQuotaError(budget.stopped) from e
            except (
                litellm.NotFoundError,
                litellm.PermissionDeniedError,
                litellm.BadRequestError,
            ) as e:
                # Model may not exist on this key/tier; disable it and fall back.
                budget.disable_model(chosen, f"{type(e).__name__}: {str(e)[:160]}")
                if budget.pick_available_model(self.model_chain, exclude=skipped_for_call) is not None:
                    continue
                if isinstance(e, litellm.PermissionDeniedError):
                    budget.stopped = (
                        f"Gemini denied access on all models ({type(e).__name__}). "
                        "Check the GEMINI_API_KEY secret."
                    )
                    raise FreeQuotaError(budget.stopped) from e
                raise
            except (
                litellm.ServiceUnavailableError,
                litellm.Timeout,
                litellm.InternalServerError,
                litellm.APIConnectionError,
            ) as e:
                # Transient high-demand 503 or timeout: fail over to the next
                # model in the chain for this request without disabling permanently.
                skipped_for_call.add(chosen)
                next_model = budget.pick_available_model(
                    self.model_chain, exclude=skipped_for_call
                )
                if next_model is not None:
                    logger.warning(
                        "Transient %s on %s; falling back to %s for this request.",
                        type(e).__name__,
                        chosen,
                        next_model,
                    )
                    continue
                raise
            except litellm.RateLimitError as e:
                if _is_daily_rate_limit(e):
                    budget.disable_model(chosen, "Daily RPD quota reached")
                    if budget.pick_available_model(self.model_chain, exclude=skipped_for_call) is not None:
                        continue
                    budget.stopped = (
                        "Gemini free-tier daily quota reached across all models. "
                        "Remaining questions will be retried after midnight Pacific."
                    )
                    raise FreeQuotaError(budget.stopped) from e
                # Per-minute RPM limit: back off and let GeneralLlm retry.
                budget.next_request = max(
                    budget.next_request, time.monotonic() + 60.0
                )
                raise
