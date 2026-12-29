import argparse
import re
import asyncio
import logging
import weakref
from datetime import datetime, timezone
from typing import Any, Literal

import dotenv

# Runtime helpers (env validation, banners, dependency-warning suppression).
from bot_helpers import (
    check_environment,
    print_run_summary_banner,
    print_startup_banner,
    silence_noisy_dependencies,
)

silence_noisy_dependencies()

from forecasting_tools import (
    BinaryPrediction,
    BinaryQuestion,
    ConditionalPrediction,
    ConditionalQuestion,
    DatePercentile,
    DateQuestion,
    ForecastBot,
    GeneralLlm,
    MetaculusClient,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    Percentile,
    PredictedOptionList,
    PredictionAffirmed,
    PredictionTypes,
    ReasonedPrediction,
    clean_indents,
    structure_output,
)

from calibration import (
    aggregate_and_calibrate_binary,
    aggregate_and_calibrate_multiple_choice,
    aggregate_and_calibrate_numeric,
    try_parse_binary_fast,
    try_parse_multiple_choice_fast,
    try_parse_numeric_fast,
)
from free_research import run_free_multi_source_research, sanitize_markdown_headings
from gemini_free import FreeGeminiLlm, FreeQuotaError, budget

dotenv.load_dotenv()
logger = logging.getLogger(__name__)

# Three complementary analytical lenses for the 3-model ensemble.
FORECASTER_PERSONAS: tuple[tuple[str, str], ...] = (
    (
        "Outside-View & Base-Rate Anchor",
        "Anchor first on historical base rates and reference classes BEFORE looking at "
        "recent headlines. Ask: 'How often does an event in this class happen over this "
        "exact time horizon?' Only adjust from the base rate when evidence is strong, "
        "specific, and verifiable.",
    ),
    (
        "Market & Catalyst Synthesizer",
        "Focus on live prediction market odds (Polymarket, Manifold, related Metaculus "
        "questions if relevant), concrete upcoming catalysts before the resolution date, "
        "and exact resolution criteria wording. Treat liquid real-money market prices as "
        "informative priors unless you find concrete, newer evidence they have not priced in.",
    ),
    (
        "Devil's Advocate & Tail-Risk Analyst",
        "Explicitly challenge the consensus narrative and run a pre-mortem: 'If the "
        "obvious forecast turns out dead wrong, what happened?' Guard ruthlessly against "
        "overconfidence, narrow numeric intervals, and hidden resolution-criteria traps.",
    ),
)


class SpringTemplateBot2027(ForecastBot):
    """
    Upgraded zero-cost FutureEval Spring 2027 & MiniBench forecasting bot (serginbot).

    Key upgrades over the stock template (all $0 / free-tier):
    1. 6-source keyless parallel research (Keenable web, Bing News RSS, Polymarket,
       Manifold, Related public Metaculus questions, Wikipedia) synthesized into a
       date-stamped superforecaster dossier.
    2. 3-model free-tier frontier ensemble (gemini-helium, gemini-4-hydrogen,
       gemini-3.8-flash with automatic quota-aware fallback to gemini-3.6-flash and
       gemini-3.5-flash-lite), using flash-lite (~500 RPD) for utility roles.
    3. Distinct analytical personas per ensemble run (Base Rate, Market/Catalyst,
       Devil's Advocate) with structured superforecaster prompting.
    4. Empirically grounded calibration: logit-mean + shrinkage + [2%, 98%] clamping
       for binary, floor + shrinkage for multiple choice, and linear-pool mean CDF +
       8% uniform tail protection for numeric/discrete/date questions.
    5. Markdown heading sanitization so ForecastReport.first_rationale always parses cleanly.
    """

    _max_concurrent_questions = 1
    _concurrency_limiter: asyncio.Semaphore | None = None
    _concurrency_limiter_loops: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
    _structure_output_validation_samples = 1

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        self._prediction_slot_counters: dict[str, int] = {}

    def _next_forecaster_slot(self, question: MetaculusQuestion) -> int:
        key = question.page_url or question.question_text
        slot = self._prediction_slot_counters.get(key, 0)
        self._prediction_slot_counters[key] = slot + 1
        return slot % len(FORECASTER_PERSONAS)

    def _get_forecaster_llm(self, slot: int) -> GeneralLlm:
        role_name = f"forecaster_{slot % 3}"
        try:
            return self.get_llm(role_name, "llm")
        except Exception:
            return self.get_llm("default", "llm")

    @classmethod
    def _llm_config_defaults(cls) -> dict[str, str | GeneralLlm | None]:
        return {
            "default": FreeGeminiLlm(role="forecaster", slot=0),
            "forecaster_0": FreeGeminiLlm(role="forecaster", slot=0),
            "forecaster_1": FreeGeminiLlm(role="forecaster", slot=1),
            "forecaster_2": FreeGeminiLlm(role="forecaster", slot=2),
            "utility": FreeGeminiLlm(role="utility"),
            "parser": FreeGeminiLlm(role="utility"),
            "summarizer": FreeGeminiLlm(role="utility"),
            "researcher": None,
        }

    async def _run_individual_question_with_error_propagation(
        self, question: MetaculusQuestion
    ):
        # Match forecasting-tools's semaphore pattern, but keep one per event loop.
        loop = asyncio.get_running_loop()
        limiter = self._concurrency_limiter_loops.get(loop)
        if limiter is None:
            limiter = asyncio.Semaphore(self._max_concurrent_questions)
            self._concurrency_limiter_loops[loop] = limiter
        self._concurrency_limiter = limiter
        return await super()._run_individual_question_with_error_propagation(question)

    async def run_research(self, question: MetaculusQuestion) -> str:
        async with self._concurrency_limiter:
            utility_llm = self.get_llm("utility", "llm")
            research = await run_free_multi_source_research(question, utility_llm)
            logger.info(
                "Found multi-source research for URL %s (%d chars)",
                question.page_url,
                len(research),
            )
            return sanitize_markdown_headings(research)

    async def summarize_research(
        self,
        question: MetaculusQuestion,
        research: str,
    ) -> str:
        # Zero-LLM deterministic summary: our research dossier already opens with
        # '### Executive Summary', so we save 1 Gemini call per question while
        # keeping full research for forecasting (use_research_summary_to_forecast=False).
        clean = sanitize_markdown_headings(research)
        if len(clean) <= 1400:
            return clean
        return clean[:1400].rstrip() + "\n\n*(Full multi-source dossier in RESEARCH section below.)*"

    async def _aggregate_predictions(
        self,
        predictions: list[PredictionTypes],
        question: MetaculusQuestion,
    ) -> PredictionTypes:
        if not predictions:
            raise ValueError("Cannot aggregate empty list of predictions")
        try:
            if isinstance(question, BinaryQuestion):
                agg = aggregate_and_calibrate_binary(predictions)  # type: ignore[arg-type]
                logger.info(
                    "Calibrated binary ensemble for %s: raw=%s -> final=%.4f",
                    question.page_url,
                    [round(float(p), 4) for p in predictions],  # type: ignore[arg-type]
                    agg,
                )
                return agg
            if isinstance(question, MultipleChoiceQuestion):
                agg = aggregate_and_calibrate_multiple_choice(
                    predictions, question  # type: ignore[arg-type]
                )
                logger.info(
                    "Calibrated MC ensemble for %s: %s",
                    question.page_url,
                    agg,
                )
                return agg
            if isinstance(question, (NumericQuestion, DateQuestion)):
                agg = aggregate_and_calibrate_numeric(
                    predictions, question  # type: ignore[arg-type]
                )
                logger.info(
                    "Calibrated numeric/date linear-pool ensemble for %s (%d runs)",
                    question.page_url,
                    len(predictions),
                )
                return agg
        except Exception as exc:
            logger.warning(
                "Custom calibration failed for %s (%s); falling back to default aggregation.",
                question.page_url,
                exc,
            )
        return await super()._aggregate_predictions(predictions, question)

    ##################################### BINARY QUESTIONS #####################################

    async def _run_forecast_on_binary(
        self, question: BinaryQuestion, research: str
    ) -> ReasonedPrediction[float]:
        slot = self._next_forecaster_slot(question)
        persona_name, persona_guidance = FORECASTER_PERSONAS[slot]
        prompt = clean_indents(
            f"""
            You are a disciplined superforecaster competing in Metaculus FutureEval.
            Your analytical lens for this run is: **{persona_name}**.
            {persona_guidance}

            Question:
            {question.question_text}

            Question background:
            {question.background_info}

            Resolution criteria (these have NOT yet been satisfied unless explicitly stated):
            {question.resolution_criteria}

            {question.fine_print}

            Multi-source research dossier:
            {research}

            Today is {datetime.now(timezone.utc).strftime("%Y-%m-%d")} (UTC).

            Work through these steps concisely (use ONLY '###' headings, never '#' or '##'):
            (a) **Time horizon & resolution check**: Exact time remaining until resolution and any fine-print edge cases.
            (b) **Outside view (Base rate)**: Reference class and historical base-rate probability BEFORE considering today's news.
            (c) **Inside view & Market signals**: Key updates from latest news and live prediction markets (if relevant). How far should we move from the base rate?
            (d) **Pre-mortem**: Best scenario for No AND best scenario for Yes (status quo inertia vs. catalyst for change).
            (e) **Calibration check**: Avoid extreme 0-2% or 98-100% probabilities unless outcome is nearly physically/legally locked in.

            {self._get_conditional_disclaimer_if_necessary(question)}

            The last line you write MUST be: "Probability: ZZ%" (0-100, decimals allowed).
            """
        )
        return await self._binary_prompt_to_forecast(question, prompt, slot)

    async def _binary_prompt_to_forecast(
        self,
        question: BinaryQuestion,
        prompt: str,
        slot: int = 0,
    ) -> ReasonedPrediction[float]:
        llm = self._get_forecaster_llm(slot)
        reasoning = await llm.invoke(prompt)
        reasoning = sanitize_markdown_headings(
            f"### Forecaster Lens: {FORECASTER_PERSONAS[slot][0]} ({llm.model})\n\n{reasoning}"
        )
        logger.info("Reasoning for URL %s (slot=%d, model=%s)", question.page_url, slot, llm.model)
        # Fast deterministic local parse first (saves 1 LLM call per binary forecast).
        fast_pred = try_parse_binary_fast(reasoning)
        if fast_pred is not None:
            decimal_pred = fast_pred
        else:
            parsing_instructions = clean_indents(
                f"""
                The text given to you is trying to give a probability forecast for a binary question.
                {self._create_resolved_question_parsing_message()}
                """
            )
            binary_prediction: BinaryPrediction = await structure_output(
                reasoning,
                BinaryPrediction,
                model=self.get_llm("parser", "llm"),
                num_validation_samples=self._structure_output_validation_samples,
                additional_instructions=parsing_instructions,
            )
            decimal_pred = max(0.01, min(0.99, binary_prediction.prediction_in_decimal))
        logger.info(
            "Forecasted URL %s (slot=%d) with prediction: %.4f.",
            question.page_url,
            slot,
            decimal_pred,
        )
        return ReasonedPrediction(prediction_value=decimal_pred, reasoning=reasoning)

    ##################################### MULTIPLE CHOICE QUESTIONS #####################################

    async def _run_forecast_on_multiple_choice(
        self, question: MultipleChoiceQuestion, research: str
    ) -> ReasonedPrediction[PredictedOptionList]:
        slot = self._next_forecaster_slot(question)
        persona_name, persona_guidance = FORECASTER_PERSONAS[slot]
        prompt = clean_indents(
            f"""
            You are a disciplined superforecaster competing in Metaculus FutureEval.
            Your analytical lens for this run is: **{persona_name}**.
            {persona_guidance}

            Question:
            {question.question_text}

            The options are: {question.options}

            Background:
            {question.background_info}

            Resolution criteria:
            {question.resolution_criteria}

            {question.fine_print}

            Multi-source research dossier:
            {research}

            Today is {datetime.now(timezone.utc).strftime("%Y-%m-%d")} (UTC).

            Work through these steps concisely (use ONLY '###' headings, never '#' or '##'):
            (a) **Time horizon & resolution check**: Time remaining and exact resolution rules.
            (b) **Outside view (Base rate)**: Prior distribution across these options before specific news.
            (c) **Inside view & Market signals**: Evidence and market odds favoring each option.
            (d) **Surprise check**: Reserve meaningful tail probability for non-favorite options so no plausible option is near 0%.

            {self._get_conditional_disclaimer_if_necessary(question)}

            The last thing you write MUST be your final probabilities (summing to 100%) for the N options in this exact order {question.options} as:
            Option_A: Probability_A%
            Option_B: Probability_B%
            ...
            Option_N: Probability_N%
            """
        )
        return await self._multiple_choice_prompt_to_forecast(question, prompt, slot)

    async def _multiple_choice_prompt_to_forecast(
        self,
        question: MultipleChoiceQuestion,
        prompt: str,
        slot: int = 0,
    ) -> ReasonedPrediction[PredictedOptionList]:
        parsing_instructions = clean_indents(
            f"""
            Make sure that all option names are one of the following:
            {question.options}

            The text you are parsing may prepend these options with some variation of "Option" which you should remove if not part of the option names I just gave you.
            Additionally, you may sometimes need to parse a 0% probability. Please do not skip options with 0% but rather make it an entry in your final list with 0% probability.
            {self._create_resolved_question_parsing_message()}
            """
        )
        llm = self._get_forecaster_llm(slot)
        reasoning = await llm.invoke(prompt)
        reasoning = sanitize_markdown_headings(
            f"### Forecaster Lens: {FORECASTER_PERSONAS[slot][0]} ({llm.model})\n\n{reasoning}"
        )
        predicted_option_list = try_parse_multiple_choice_fast(reasoning, question)
        if predicted_option_list is None:
            predicted_option_list = await structure_output(
                text_to_structure=reasoning,
                output_type=PredictedOptionList,
                model=self.get_llm("parser", "llm"),
                num_validation_samples=self._structure_output_validation_samples,
                additional_instructions=parsing_instructions,
            )
        logger.info(
            "Forecasted URL %s (slot=%d) with MC prediction: %s.",
            question.page_url,
            slot,
            predicted_option_list,
        )
        return ReasonedPrediction(
            prediction_value=predicted_option_list, reasoning=reasoning
        )

    ##################################### NUMERIC QUESTIONS #####################################

    async def _run_forecast_on_numeric(
        self, question: NumericQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        slot = self._next_forecaster_slot(question)
        persona_name, persona_guidance = FORECASTER_PERSONAS[slot]
        upper_bound_message, lower_bound_message = (
            self._create_upper_and_lower_bound_messages(question)
        )
        prompt = clean_indents(
            f"""
            You are a disciplined superforecaster competing in Metaculus FutureEval.
            Your analytical lens for this run is: **{persona_name}**.
            {persona_guidance}

            Question:
            {question.question_text}

            Background:
            {question.background_info}

            Resolution criteria:
            {question.resolution_criteria}

            {question.fine_print}

            Units for answer: {question.unit_of_measure if question.unit_of_measure else "Not stated (please infer this)"}

            Multi-source research dossier:
            {research}

            Today is {datetime.now(timezone.utc).strftime("%Y-%m-%d")} (UTC).

            {lower_bound_message}
            {upper_bound_message}

            Formatting Instructions:
            - Notice the exact units requested and give your answer in those units (never scientific notation).
            - Values MUST strictly increase from Percentile 10 (lowest) to Percentile 90 (highest).
            - CRITICAL CALIBRATION RULE: LLM forecasters lose the most points on numeric and discrete questions by making their 10th-90th percentile interval too narrow. Deliberately widen your 10th and 90th percentiles to account for historical volatility, regime shifts, and unknown unknowns!

            Work through these steps concisely (use ONLY '###' headings, never '#' or '##'):
            (a) **Time horizon & units check**: Time remaining and exact resolution metric/units.
            (b) **Outside view (Historical range & volatility)**: Recent actual values, status quo, and typical historical variation over this horizon.
            (c) **Inside view & Market/Expert consensus**: Current trend and market expectations.
            (d) **Tail scenarios**: Concrete low-tail scenario (below P10) and high-tail scenario (above P90).

            {self._get_conditional_disclaimer_if_necessary(question)}

            The last thing you write MUST be:
            "
            Percentile 10: XX (lowest number value)
            Percentile 20: XX
            Percentile 40: XX
            Percentile 60: XX
            Percentile 80: XX
            Percentile 90: XX (highest number value)
            "
            """
        )
        return await self._numeric_prompt_to_forecast(question, prompt, slot)

    async def _numeric_prompt_to_forecast(
        self,
        question: NumericQuestion,
        prompt: str,
        slot: int = 0,
    ) -> ReasonedPrediction[NumericDistribution]:
        llm = self._get_forecaster_llm(slot)
        reasoning = await llm.invoke(prompt)
        reasoning = sanitize_markdown_headings(
            f"### Forecaster Lens: {FORECASTER_PERSONAS[slot][0]} ({llm.model})\n\n{reasoning}"
        )
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a forecast distribution for a numeric question.
            - This text is trying to answer the numeric question: "{question.question_text}".
            {self._create_single_distribution_parsing_message(question)}
            {self._create_resolved_question_parsing_message()}
            - When parsing the text, please make sure to give the values (the ones assigned to percentiles) in terms of the correct units.
            - The units for the forecast are: {question.unit_of_measure}
            - Your work will be shown publicly with these units stated verbatim after the numbers you parse.
            - As an example, someone else guessed that the answer will be between {question.lower_bound} {question.unit_of_measure} and {question.upper_bound} {question.unit_of_measure}, so the numbers parsed from an answer like this would be verbatim "{question.lower_bound}" and "{question.upper_bound}".
            - If the answer doesn't give the answer in the correct units, you should parse it in the right units. For instance if the answer gives numbers as $500,000,000 and units are "B $" then you should parse the answer as 0.5 (since $500,000,000 is $0.5 billion).
            - If percentiles are not explicitly given (e.g. only a single value is given) please don't return a parsed output, but rather indicate that the answer is not explicitly given in the text.
            - Turn any values that are in scientific notation into regular numbers.
            """
        )
        prediction = try_parse_numeric_fast(reasoning, question)
        if prediction is None:
            percentile_list: list[Percentile] = await structure_output(
                reasoning,
                list[Percentile],
                model=self.get_llm("parser", "llm"),
                additional_instructions=parsing_instructions,
                num_validation_samples=self._structure_output_validation_samples,
            )
            prediction = NumericDistribution.from_question(percentile_list, question)
        logger.info(
            "Forecasted URL %s (slot=%d) with numeric percentiles: %s.",
            question.page_url,
            slot,
            prediction.declared_percentiles,
        )
        return ReasonedPrediction(prediction_value=prediction, reasoning=reasoning)

    ##################################### DATE QUESTIONS #####################################

    async def _run_forecast_on_date(
        self, question: DateQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        slot = self._next_forecaster_slot(question)
        persona_name, persona_guidance = FORECASTER_PERSONAS[slot]
        upper_bound_message, lower_bound_message = (
            self._create_upper_and_lower_bound_messages(question)
        )
        prompt = clean_indents(
            f"""
            You are a disciplined superforecaster competing in Metaculus FutureEval.
            Your analytical lens for this run is: **{persona_name}**.
            {persona_guidance}

            Question:
            {question.question_text}

            Background:
            {question.background_info}

            Resolution criteria:
            {question.resolution_criteria}

            {question.fine_print}

            Multi-source research dossier:
            {research}

            Today is {datetime.now(timezone.utc).strftime("%Y-%m-%d")} (UTC).

            {lower_bound_message}
            {upper_bound_message}

            Formatting Instructions:
            - Express all percentiles as dates in YYYY-MM-DD format (append THH:MM:SSZ only if hours matter).
            - Dates MUST strictly increase chronologically from Percentile 10 (earliest) to Percentile 90 (latest).
            - CRITICAL CALIBRATION RULE: Deliberately account for planning fallacy and delays—set wide P10-P90 intervals!

            Work through these steps concisely (use ONLY '###' headings, never '#' or '##'):
            (a) **Outside view (Base rate of timelines)**: How long similar milestones/events historically take, including typical delays.
            (b) **Inside view & Market/Expert consensus**: Announced schedules vs. real execution momentum.
            (c) **Tail scenarios**: Early surprise (P10) and major delay / slippage (P90).

            {self._get_conditional_disclaimer_if_necessary(question)}

            The last thing you write MUST be:
            "
            Percentile 10: YYYY-MM-DD (oldest date)
            Percentile 20: YYYY-MM-DD
            Percentile 40: YYYY-MM-DD
            Percentile 60: YYYY-MM-DD
            Percentile 80: YYYY-MM-DD
            Percentile 90: YYYY-MM-DD (newest date)
            "
            """
        )
        return await self._date_prompt_to_forecast(question, prompt, slot)

    async def _date_prompt_to_forecast(
        self,
        question: DateQuestion,
        prompt: str,
        slot: int = 0,
    ) -> ReasonedPrediction[NumericDistribution]:
        llm = self._get_forecaster_llm(slot)
        reasoning = await llm.invoke(prompt)
        reasoning = sanitize_markdown_headings(
            f"### Forecaster Lens: {FORECASTER_PERSONAS[slot][0]} ({llm.model})\n\n{reasoning}"
        )
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a forecast distribution for a date question.
            - This text is trying to answer the question: "{question.question_text}".
            {self._create_single_distribution_parsing_message(question)}
            {self._create_resolved_question_parsing_message()}
            - As an example, someone else guessed that the answer will be between {question.lower_bound} and {question.upper_bound}, so the numbers parsed from an answer like this would be verbatim "{question.lower_bound}" and "{question.upper_bound}".
            - Format dates/times into valid datetime parsable strings. Assume midnight UTC if no hour is given.
            - If percentiles are not explicitly given (e.g. only a single value is given) please don't return a parsed output, but rather indicate that the answer is not explicitly given in the text.
            """
        )
        date_percentile_list: list[DatePercentile] = await structure_output(
            reasoning,
            list[DatePercentile],
            model=self.get_llm("parser", "llm"),
            additional_instructions=parsing_instructions,
            num_validation_samples=self._structure_output_validation_samples,
        )
        percentile_list = [
            Percentile(
                percentile=percentile.percentile,
                value=percentile.value.timestamp(),
            )
            for percentile in date_percentile_list
        ]
        prediction = NumericDistribution.from_question(percentile_list, question)
        logger.info(
            "Forecasted URL %s (slot=%d) with date percentiles: %s.",
            question.page_url,
            slot,
            prediction.declared_percentiles,
        )
        return ReasonedPrediction(prediction_value=prediction, reasoning=reasoning)

    def _create_resolved_question_parsing_message(self) -> str:
        return "- If the text concludes that the question has already resolved *in the past* (i.e. it treats the question as decided rather than something to forecast), please DO NOT return a parsed output, even if a final forecast is also given. Instead indicate that the answer is not explicitly given in the text.\n"

    def _create_single_distribution_parsing_message(
        self, question: NumericQuestion | DateQuestion
    ) -> str:
        message = (
            "- The text may contain multiple percentile distributions (e.g. forecasts for several related questions/entities, or intermediate drafts before a final answer). You must return exactly ONE distribution: the single final distribution that answers the question stated above.\n"
            "- Never merge or concatenate percentile lists that refer to different entities, options, or scenarios. Each percentile should appear at most once in your output.\n"
            "- If there are multiple final distributions and you cannot tell which one answers the question stated above, do not guess or combine them. Instead indicate that the answer is not explicitly given in the text."
        )
        if question.group_question_option is not None:
            message += (
                f'\n- This question is specifically about "{question.group_question_option}" (one subquestion within a group of related questions). '
                f'If the text gives distributions for multiple subjects, return only the distribution for "{question.group_question_option}".'
            )
        return message

    def _create_upper_and_lower_bound_messages(
        self, question: NumericQuestion | DateQuestion
    ) -> tuple[str, str]:
        if isinstance(question, NumericQuestion):
            upper_bound_number = (
                question.nominal_upper_bound
                if question.nominal_upper_bound is not None
                else question.upper_bound
            )
            lower_bound_number = (
                question.nominal_lower_bound
                if question.nominal_lower_bound is not None
                else question.lower_bound
            )
            unit_of_measure = question.unit_of_measure
        elif isinstance(question, DateQuestion):
            upper_bound_number = question.upper_bound.date().isoformat()
            lower_bound_number = question.lower_bound.date().isoformat()
            unit_of_measure = ""
        else:
            raise ValueError()

        if question.open_upper_bound:
            upper_bound_message = f"The question creator thinks the number is likely not higher than {upper_bound_number} {unit_of_measure}."
        else:
            upper_bound_message = f"The outcome can not be higher than {upper_bound_number} {unit_of_measure}."

        if question.open_lower_bound:
            lower_bound_message = f"The question creator thinks the number is likely not lower than {lower_bound_number} {unit_of_measure}."
        else:
            lower_bound_message = f"The outcome can not be lower than {lower_bound_number} {unit_of_measure}."
        return upper_bound_message, lower_bound_message

    ##################################### CONDITIONAL QUESTIONS #####################################

    async def _run_forecast_on_conditional(
        self, question: ConditionalQuestion, research: str
    ) -> ReasonedPrediction[ConditionalPrediction]:
        parent_info, full_research = await self._get_question_prediction_info(
            question.parent, research, "parent"
        )
        child_info, full_research = await self._get_question_prediction_info(
            question.child, research, "child"
        )
        yes_info, full_research = await self._get_question_prediction_info(
            question.question_yes, full_research, "yes"
        )
        no_info, full_research = await self._get_question_prediction_info(
            question.question_no, full_research, "no"
        )
        full_reasoning = sanitize_markdown_headings(
            clean_indents(
                f"""
                ### Parent Question Reasoning
                {parent_info.reasoning}
                ### Child Question Reasoning
                {child_info.reasoning}
                ### Yes Question Reasoning
                {yes_info.reasoning}
                ### No Question Reasoning
                {no_info.reasoning}
                """
            )
        )
        full_prediction = ConditionalPrediction(
            parent=parent_info.prediction_value,  # type: ignore
            child=child_info.prediction_value,  # type: ignore
            prediction_yes=yes_info.prediction_value,  # type: ignore
            prediction_no=no_info.prediction_value,  # type: ignore
        )
        return ReasonedPrediction(
            reasoning=full_reasoning, prediction_value=full_prediction
        )

    async def _get_question_prediction_info(
        self, question: MetaculusQuestion, research: str, question_type: str
    ) -> tuple[ReasonedPrediction[PredictionTypes | PredictionAffirmed], str]:
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        previous_forecasts = question.previous_forecasts
        if (
            question_type in ["parent", "child"]
            and previous_forecasts
            and question_type not in self.force_reforecast_in_conditional
        ):
            previous_forecast = previous_forecasts[-1]
            current_utc_time = datetime.now(timezone.utc)
            if (
                previous_forecast.timestamp_end is None
                or previous_forecast.timestamp_end > current_utc_time
            ):
                pretty_value = DataOrganizer.get_readable_prediction(previous_forecast)  # type: ignore
                prediction = ReasonedPrediction(
                    prediction_value=PredictionAffirmed(),
                    reasoning=f"Already existing forecast reaffirmed at {pretty_value}.",
                )
                return (prediction, research)  # type: ignore
        info = await self._make_prediction(question, research)
        full_research = self._add_reasoning_to_research(research, info, question_type)
        return info, full_research  # type: ignore

    def _add_reasoning_to_research(
        self,
        research: str,
        reasoning: ReasonedPrediction[PredictionTypes],
        question_type: str,
    ) -> str:
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        question_type = question_type.title()
        return clean_indents(
            f"""
            {research}
            ---
            ### {question_type} Question Information
            You have previously forecasted the {question_type} Question to the value: {DataOrganizer.get_readable_prediction(reasoning.prediction_value)}
            This is relevant information for your current forecast, but it is NOT your current forecast, but previous forecasting information that is relevant to your current forecast.
            The reasoning for the {question_type} Question was as such:
            ```
            {reasoning.reasoning}
            ```
            This is absolutely essential: do NOT use this reasoning to re-forecast the {question_type} question.
            """
        )

    def _get_conditional_disclaimer_if_necessary(
        self, question: MetaculusQuestion
    ) -> str:
        if question.conditional_type not in ["yes", "no"]:
            return ""
        return clean_indents(
            """
            As you are given a conditional question with a parent and child, you are to only forecast the **CHILD** question, given the parent question's resolution.
            You never re-forecast the parent question under any circumstances, but you use probabilistic reasoning, strongly considering the parent question's resolution, to forecast the child question.
            """
        )


def select_test_questions(
    questions: list[MetaculusQuestion],
) -> list[MetaculusQuestion]:
    selected: list[MetaculusQuestion] = []
    seen: set[str] = set()
    for question in questions:
        kind = type(question).__name__
        if kind not in seen:
            seen.add(kind)
            selected.append(question)
    return selected


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    litellm_logger = logging.getLogger("LiteLLM")
    litellm_logger.setLevel(logging.WARNING)
    litellm_logger.propagate = False

    parser = argparse.ArgumentParser(
        description="Run the serginbot FutureEval Spring 2027 forecasting bot"
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["tournament", "metaculus_cup", "test_questions"],
        default="tournament",
        help="Specify the run mode (default: tournament)",
    )
    args = parser.parse_args()
    run_mode: Literal["tournament", "metaculus_cup", "test_questions"] = args.mode

    check_environment(run_mode)
    publish_to_metaculus = True
    print_startup_banner(run_mode, publish_to_metaculus)

    TOURNAMENT_URLS = {
        "tournament": "https://www.metaculus.com/tournament/spring-futureeval-2027/",
        "metaculus_cup": "https://www.metaculus.com/tournament/metaculus-cup/",
        "test_questions": "https://www.metaculus.com/tournament/bot-testing-area/",
    }

    template_bot = SpringTemplateBot2027(
        research_reports_per_question=1,
        predictions_per_research_report=3,
        use_research_summary_to_forecast=False,
        publish_reports_to_metaculus=publish_to_metaculus,
        folder_to_save_reports_to=None,
        skip_previously_forecasted_questions=True,
        extra_metadata_in_explanation=True,
        llms=SpringTemplateBot2027._llm_config_defaults(),
    )

    client = MetaculusClient()
    if run_mode == "tournament":
        # Forecast on MiniBench first, then the Spring 2027 seasonal tournament.
        minibench_reports = asyncio.run(
            template_bot.forecast_on_tournament(
                client.CURRENT_MINIBENCH_ID, return_exceptions=True
            )
        )
        seasonal_tournament_reports = asyncio.run(
            template_bot.forecast_on_tournament(
                client.FE_SPRING_2027_ID, return_exceptions=True
            )
        )
        forecast_reports = minibench_reports + seasonal_tournament_reports
    elif run_mode == "metaculus_cup":
        template_bot.skip_previously_forecasted_questions = True
        forecast_reports = asyncio.run(
            template_bot.forecast_on_tournament(
                client.CURRENT_METACULUS_CUP_ID, return_exceptions=True
            )
        )
    elif run_mode == "test_questions":
        template_bot.skip_previously_forecasted_questions = False
        available = client.get_all_open_questions_from_tournament("bot-testing-area")
        test_questions = select_test_questions(available)
        forecast_reports = asyncio.run(
            template_bot.forecast_questions(test_questions, return_exceptions=True)
        )

    logger.info("Gemini request breakdown: %s", budget.summary())
    template_bot.log_report_summary(forecast_reports)
    print_run_summary_banner(
        forecast_reports,
        will_publish=publish_to_metaculus,
        tournament_url=TOURNAMENT_URLS.get(run_mode),
    )
