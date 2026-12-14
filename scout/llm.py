"""Chat model setup and a reliable structured-output call.

`structured_call` asks the model for an instance of a Pydantic schema. If the model
returns something that does not validate (or the API errors), we retry a few times,
then switch to the fallback model if one is configured. Callers either get a valid
object or a StructuredOutputError they can handle.
"""
from __future__ import annotations

import logging
import time
from functools import lru_cache
from typing import TypeVar

from langchain.chat_models import init_chat_model
from langchain_core.messages import BaseMessage, HumanMessage
from pydantic import BaseModel, ValidationError

from .config import get_settings

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class StructuredOutputError(RuntimeError):
    pass


@lru_cache(maxsize=4)
def _load_model(name: str):
    # temperature=0 keeps extraction and analysis as repeatable as possible
    return init_chat_model(name, temperature=0, timeout=90, max_retries=2)


def get_chat_model(name: str | None = None):
    """The primary chat model (or a named one). Tests replace this function with a fake."""
    return _load_model(name or get_settings().llm_model)


def get_fallback_model():
    name = get_settings().fallback_llm_model
    return get_chat_model(name) if name else None


def structured_call(schema: type[T], messages: list[BaseMessage], *, attempts: int = 3) -> T:
    models = [get_chat_model()]
    fallback = get_fallback_model()
    if fallback is not None:
        models.append(fallback)

    last_error: Exception | None = None
    for model in models:
        runnable = model.with_structured_output(schema)
        convo = list(messages)
        for attempt in range(1, attempts + 1):
            try:
                result = runnable.invoke(convo)
                if result is None:
                    raise ValueError("model returned no structured output")
                if isinstance(result, dict):
                    result = schema.model_validate(result)
                return result
            except (ValidationError, ValueError) as exc:
                # Malformed output: tell the model what was wrong and ask again.
                last_error = exc
                log.warning("Malformed %s (attempt %d): %s", schema.__name__, attempt, exc)
                convo = list(messages) + [
                    HumanMessage(
                        content=f"Your last answer did not match the required schema: {exc}. "
                        "Answer again, following the schema exactly."
                    )
                ]
            except Exception as exc:  # network errors, rate limits, provider errors
                last_error = exc
                log.warning("LLM call failed for %s (attempt %d): %s", schema.__name__, attempt, exc)
                time.sleep(min(2**attempt, 10))
    raise StructuredOutputError(f"Could not get a valid {schema.__name__}: {last_error}")
