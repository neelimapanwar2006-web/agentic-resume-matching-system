"""
Automated conversation tests for the
Agentic Resume Matching System.
"""

import json
import pytest

from copy import deepcopy
from unittest.mock import MagicMock

from pydantic import ValidationError

from langchain_core.messages import (
    SystemMessage,
    HumanMessage
)

import conversation_manager

from conversation_manager import (
    ConversationIntent,
    RequirementRefinement,
    detect_intent,
    refine_requirements
)

from tools.matching_tools import JobRequirements


# ==================================================
# 1. SHARED TEST FIXTURES
# ==================================================

@pytest.fixture
def existing_requirements():

    return JobRequirements(
        job_title="Frontend Developer",
        mandatory_skills=[
            "React",
            "JavaScript",
            "REST API"
        ],
        preferred_skills=[
            "TypeScript",
            "Docker"
        ],
        min_experience_years=3
    ).model_dump()


@pytest.fixture
def mock_conversation_llm(monkeypatch):

    llm = MagicMock()

    structured_llm = MagicMock()

    llm.with_structured_output.return_value = (
        structured_llm
    )

    monkeypatch.setattr(
        conversation_manager,
        "get_llm",
        lambda: llm
    )

    return llm, structured_llm


# ==================================================
# 2. CONVERSATION INTENT SCHEMA
# ==================================================

@pytest.mark.parametrize(
    "intent",
    [
        "new_search",
        "refine_requirements",
        "compare_candidates",
        "explain_ranking",
        "interview_questions",
        "approve",
        "general_query"
    ]
)
def test_intent_schema_supported_intents(intent):

    result = ConversationIntent(
        intent=intent
    )

    assert result.intent == intent


def test_intent_schema_default_values():

    result = ConversationIntent(
        intent="new_search"
    )

    assert result.candidate_ids == []

    assert result.top_n is None

    assert result.explanation == ""


def test_intent_schema_invalid_intent():

    with pytest.raises(ValidationError):

        ConversationIntent(
            intent="unknown_intent"
        )


@pytest.mark.parametrize(
    "top_n",
    [0, -1, 11, 100]
)
def test_intent_schema_invalid_top_n(top_n):

    with pytest.raises(ValidationError):

        ConversationIntent(
            intent="compare_candidates",
            top_n=top_n
        )


@pytest.mark.parametrize(
    "top_n",
    [1, 3, 5, 10]
)
def test_intent_schema_valid_top_n(top_n):

    result = ConversationIntent(
        intent="compare_candidates",
        top_n=top_n
    )

    assert result.top_n == top_n


def test_intent_schema_independent_candidate_lists():

    first = ConversationIntent(
        intent="compare_candidates"
    )

    second = ConversationIntent(
        intent="compare_candidates"
    )

    first.candidate_ids.append(
        "CAND_001"
    )

    assert second.candidate_ids == []


# ==================================================
# 3. INTENT CLASSIFICATION
# ==================================================

@pytest.mark.parametrize(
    "user_input, expected_intent",
    [
        (
            "Find React developers",
            "new_search"
        ),
        (
            "Make Docker mandatory",
            "refine_requirements"
        ),
        (
            "Compare the top 3 matches",
            "compare_candidates"
        ),
        (
            "Why did CAND_001 rank higher?",
            "explain_ranking"
        ),
        (
            "Generate interview questions for CAND_001",
            "interview_questions"
        ),
        (
            "Approve the shortlist",
            "approve"
        ),
        (
            "What can you do?",
            "general_query"
        )
    ]
)
def test_detect_intent_supported_requests(
    mock_conversation_llm,
    existing_requirements,
    user_input,
    expected_intent
):

    llm, structured_llm = (
        mock_conversation_llm
    )

    structured_llm.invoke.return_value = (
        ConversationIntent(
            intent=expected_intent
        )
    )

    result = detect_intent(
        user_input,
        existing_requirements
    )

    assert result["success"] is True

    assert result["intent"] == expected_intent


@pytest.mark.parametrize(
    "user_input",
    ["", "   ", "\n\t"]
)
def test_detect_intent_rejects_empty_input(
    mock_conversation_llm,
    user_input
):

    llm, structured_llm = (
        mock_conversation_llm
    )

    result = detect_intent(user_input)

    assert result["success"] is False

    assert result["error"] == (
        "User input cannot be empty."
    )

    structured_llm.invoke.assert_not_called()


def test_detect_intent_uses_correct_schema(
    mock_conversation_llm
):

    llm, structured_llm = (
        mock_conversation_llm
    )

    structured_llm.invoke.return_value = (
        ConversationIntent(
            intent="new_search"
        )
    )

    detect_intent(
        "Find Python developers"
    )

    llm.with_structured_output.assert_called_once_with(
        ConversationIntent,
        method="json_schema"
    )


def test_detect_intent_message_structure(
    mock_conversation_llm
):

    llm, structured_llm = (
        mock_conversation_llm
    )

    structured_llm.invoke.return_value = (
        ConversationIntent(
            intent="new_search"
        )
    )

    detect_intent(
        "Find React developers"
    )

    messages = (
        structured_llm.invoke.call_args.args[0]
    )

    assert len(messages) == 2

    assert isinstance(
        messages[0],
        SystemMessage
    )

    assert isinstance(
        messages[1],
        HumanMessage
    )


def test_detect_intent_passes_context(
    mock_conversation_llm,
    existing_requirements
):

    llm, structured_llm = (
        mock_conversation_llm
    )

    structured_llm.invoke.return_value = (
        ConversationIntent(
            intent="refine_requirements"
        )
    )

    detect_intent(
        "Make Docker mandatory",
        existing_requirements
    )

    messages = (
        structured_llm.invoke.call_args.args[0]
    )

    payload = json.loads(
        messages[1].content
    )

    assert payload["user_input"] == (
        "Make Docker mandatory"
    )

    assert payload["current_requirements"] == (
        existing_requirements
    )


def test_detect_intent_without_context(
    mock_conversation_llm
):

    llm, structured_llm = (
        mock_conversation_llm
    )

    structured_llm.invoke.return_value = (
        ConversationIntent(
            intent="new_search"
        )
    )

    detect_intent(
        "Find React developers"
    )

    messages = (
        structured_llm.invoke.call_args.args[0]
    )

    payload = json.loads(
        messages[1].content
    )

    assert payload["current_requirements"] == {}


# ==================================================
# 4. INITIAL SEARCH SAFEGUARDS
# ==================================================

@pytest.mark.parametrize(
    "requirements",
    [None, {}]
)
def test_detect_intent_prevents_initial_refinement(
    mock_conversation_llm,
    requirements
):

    llm, structured_llm = (
        mock_conversation_llm
    )

    structured_llm.invoke.return_value = (
        ConversationIntent(
            intent="refine_requirements"
        )
    )

    result = detect_intent(
        "Find developers with React",
        requirements
    )

    assert result["success"] is True

    assert result["intent"] == "new_search"


def test_detect_intent_allows_existing_refinement(
    mock_conversation_llm,
    existing_requirements
):

    llm, structured_llm = (
        mock_conversation_llm
    )

    structured_llm.invoke.return_value = (
        ConversationIntent(
            intent="refine_requirements"
        )
    )

    result = detect_intent(
        "Increase minimum experience to 5 years",
        existing_requirements
    )

    assert result["intent"] == (
        "refine_requirements"
    )


# ==================================================
# 5. CANDIDATE ID EXTRACTION
# ==================================================

@pytest.mark.parametrize(
    "user_input, expected_ids",
    [
        (
            "Compare CAND_001 and CAND_002",
            ["CAND_001", "CAND_002"]
        ),
        (
            "Compare cand_003 and cand_004",
            ["CAND_003", "CAND_004"]
        ),
        (
            "Compare CAND_001 and CAND_001",
            ["CAND_001"]
        ),
        (
            "Compare CAND_005, CAND_002, CAND_003",
            ["CAND_005", "CAND_002", "CAND_003"]
        ),
        (
            "Compare Mira and Rohan",
            []
        ),
        (
            "Compare CAND_ABC",
            []
        ),
        (
            "Compare XCAND_001",
            []
        ),
        (
            "Compare CAND_001ABC",
            []
        )
    ]
)
def test_detect_intent_extracts_explicit_ids(
    mock_conversation_llm,
    user_input,
    expected_ids
):

    llm, structured_llm = (
        mock_conversation_llm
    )

    structured_llm.invoke.return_value = (
        ConversationIntent(
            intent="compare_candidates"
        )
    )

    result = detect_intent(user_input)

    assert result["candidate_ids"] == (
        expected_ids
    )


def test_detect_intent_discards_invented_ids(
    mock_conversation_llm
):

    llm, structured_llm = (
        mock_conversation_llm
    )

    structured_llm.invoke.return_value = (
        ConversationIntent(
            intent="compare_candidates",
            candidate_ids=["CAND_999"]
        )
    )

    result = detect_intent(
        "Compare the top candidates"
    )

    assert result["candidate_ids"] == []


def test_detect_intent_overrides_incorrect_ids(
    mock_conversation_llm
):

    llm, structured_llm = (
        mock_conversation_llm
    )

    structured_llm.invoke.return_value = (
        ConversationIntent(
            intent="compare_candidates",
            candidate_ids=["CAND_999"]
        )
    )

    result = detect_intent(
        "Compare CAND_001 and CAND_002"
    )

    assert result["candidate_ids"] == [
        "CAND_001",
        "CAND_002"
    ]


def test_detect_intent_preserves_top_n(
    mock_conversation_llm
):

    llm, structured_llm = (
        mock_conversation_llm
    )

    structured_llm.invoke.return_value = (
        ConversationIntent(
            intent="compare_candidates",
            top_n=3
        )
    )

    result = detect_intent(
        "Compare the top 3 matches"
    )

    assert result["top_n"] == 3


def test_detect_intent_preserves_explanation(
    mock_conversation_llm
):

    llm, structured_llm = (
        mock_conversation_llm
    )

    structured_llm.invoke.return_value = (
        ConversationIntent(
            intent="new_search",
            explanation="User requested a new search"
        )
    )

    result = detect_intent(
        "Find Python developers"
    )

    assert result["explanation"] == (
        "User requested a new search"
    )


# ==================================================
# 6. INTENT CLASSIFICATION ERROR HANDLING
# ==================================================

def test_detect_intent_handles_none_response(
    mock_conversation_llm
):

    llm, structured_llm = (
        mock_conversation_llm
    )

    structured_llm.invoke.return_value = None

    result = detect_intent(
        "Find React developers"
    )

    assert result["success"] is False

    assert result["error"] == (
        "Intent classification failed."
    )


def test_detect_intent_handles_model_failure(
    mock_conversation_llm
):

    llm, structured_llm = (
        mock_conversation_llm
    )

    structured_llm.invoke.side_effect = (
        RuntimeError("Ollama unavailable")
    )

    result = detect_intent(
        "Find React developers"
    )

    assert result["success"] is False

    assert result["error"] == (
        "Ollama unavailable"
    )


def test_detect_intent_handles_provider_failure(
    monkeypatch
):

    def unavailable_provider():

        raise RuntimeError(
            "Model provider unavailable"
        )

    monkeypatch.setattr(
        conversation_manager,
        "get_llm",
        unavailable_provider
    )

    result = detect_intent(
        "Find React developers"
    )

    assert result["success"] is False

    assert result["error"] == (
        "Model provider unavailable"
    )