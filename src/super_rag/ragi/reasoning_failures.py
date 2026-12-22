"""Safe explanations shared by chat workers and saved-topic planning."""

from super_rag.semantic.providers import PROVIDER_FAILURE_MESSAGES, SemanticProviderUnavailableError
from super_rag.semantic.runtime import SemanticBudgetExceededError, SemanticInvalidOutputError

REASONING_FAILURE_MESSAGES = {
    **PROVIDER_FAILURE_MESSAGES,
    "semantic_budget_exhausted": "RAGI reached a processing limit before it could verify the answer. It stopped without restarting the question.",
    "semantic_invalid_output": "The model's response did not meet RAGI's validation requirements after the allowed correction attempts. No invalid response was published.",
}


def reasoning_failure(exc: Exception) -> tuple[str, str] | None:
    code = (
        "semantic_budget_exhausted" if isinstance(exc, SemanticBudgetExceededError)
        else "semantic_invalid_output" if isinstance(exc, SemanticInvalidOutputError)
        else str(exc) if isinstance(exc, SemanticProviderUnavailableError) else None
    )
    if code is not None and code in REASONING_FAILURE_MESSAGES:
        return code, REASONING_FAILURE_MESSAGES[code]
    return None
