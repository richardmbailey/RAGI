"""Keep a stopped model reply distinct from missing sources without exposing provider text."""

import pytest

from super_rag.ragi.reasoning_failures import REASONING_FAILURE_MESSAGES
from super_rag.semantic.providers import SemanticProviderUnavailableError
from tests.unit import test_super_rag_evidence_warning_retention as writing
from tests.unit import test_super_rag_runner_execution as runner


def assess(error, *, initial):
    class Interrupted:
        calls = 0

        def assess(self, **kwargs):
            self.calls += 1
            raise error

    reader = Interrupted()
    result = runner.DeterministicRequestRunner(
        providers=(runner._Provider("corpus"),),
        semantic_sufficiency_assessor=reader,
    ).run(runner._request(semantic_authoritative=initial))
    assert reader.calls == 1
    return result


@pytest.mark.parametrize("stage", ["initial", "final", "writing"])
@pytest.mark.parametrize("code", [
    "ollama_output_limit_reached", "ollama_context_capacity_exceeded",
    "ollama_json_invalid", "ollama_response_missing", "private failure",
    "ollama_output_limit_reached: private detail",
])
def test_only_recognised_provider_codes_change_the_explanation(stage, code):
    failure = SemanticProviderUnavailableError(code)
    if stage == "writing":
        result = writing._run(complete=True, admitted=False, failure=failure)
    else:
        result = assess(failure, initial=stage == "initial")
    terminal = result.terminal_outcome
    assert terminal.kind.value == ("internal_error" if stage == "initial" else "provider_unavailable")
    assert terminal.retryable is (stage != "initial")
    assert terminal.answer_text is None and result.semantic_answer is None
    message = terminal.user_message
    assert message and "private" not in message and code not in message
    if code in REASONING_FAILURE_MESSAGES:
        assert message == REASONING_FAILURE_MESSAGES[code]
    else:
        assert message == {
            "initial": "Semantic evidence assessment could not be processed safely.",
            "final": ("The semantic evidence provider was unavailable before the answer "
                      "could be safely released. You can retry this question."),
            "writing": "The selected semantic provider became unavailable.",
        }[stage]


@pytest.mark.parametrize("initial", [True, False])
def test_same_words_on_a_different_exception_never_identify_a_model_limit(initial):
    code = "ollama_output_limit_reached"
    terminal = assess(ValueError(code), initial=initial).terminal_outcome
    assert terminal.kind.value == "internal_error"
    assert not terminal.retryable and terminal.answer_text is None
    assert code not in terminal.user_message
    assert terminal.user_message != REASONING_FAILURE_MESSAGES[code]
