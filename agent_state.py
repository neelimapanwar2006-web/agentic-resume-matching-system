
"""
Shared state for the LangGraph Resume Matching Agent.

Tracks conversation history, job requirements,
candidate screening, reports and human feedback.
"""

from typing import Annotated, TypedDict, Literal

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):
    """Shared state across all LangGraph nodes."""

    # ----------------------------------------------
    # 1. Conversation management
    # ----------------------------------------------

    messages: Annotated[
        list[BaseMessage],
        add_messages
    ]

    user_input: str

    intent: Literal[
        "new_search",
        "refine_requirements",
        "compare_candidates",
        "explain_ranking",
        "interview_questions",
        "approve",
        "general_query"
    ]

    response: str

    # ----------------------------------------------
    # 2. Job description and requirements
    # ----------------------------------------------

    job_description: str

    parsed_jd: str

    requirements: dict

    previous_requirements: dict

    requirement_changes: list[dict]

    search_query: str

    # ----------------------------------------------
    # 3. Resume retrieval
    # ----------------------------------------------

    retrieved_candidates: list[dict]

    total_candidates_retrieved: int

    # ----------------------------------------------
    # 4. Multi-round screening
    # ----------------------------------------------

    initial_screening: list[dict]

    ranked_candidates: list[dict]

    shortlisted_candidates: list[dict]

    deep_analysis: list[dict]

    recommendations: list[dict]

    ranking_explanations: list[dict]

    # ----------------------------------------------
    # 5. Additional matching tools
    # ----------------------------------------------

    selected_candidate_ids: list[str]
    requested_top_n: int | None

    clarification_required: bool

    comparison_result: dict

    interview_questions: dict

    # ----------------------------------------------
    # 6. Report generation
    # ----------------------------------------------

    report_content: str

    report_path: str

    # ----------------------------------------------
    # 7. Human feedback
    # ----------------------------------------------

    human_feedback: str

    feedback_status: Literal[
        "pending",
        "approved",
        "refinement_requested"
    ]

    human_review_required: bool

    iteration_count: int

    # ----------------------------------------------
    # 8. Workflow execution
    # ----------------------------------------------

    current_step: str

    status: Literal[
        "initialized",
        "processing",
        "awaiting_feedback",
        "completed",
        "error"
    ]

    error: str

    execution_log: list[str]


def create_initial_state(
    user_input: str = ""
) -> AgentState:
    """Create a fresh agent state for a new session."""

    return AgentState(

        # Conversation
        messages=[],
        user_input=user_input,
        intent="new_search",
        response="",

        # Job requirements
        job_description="",
        parsed_jd="",
        requirements={},
        previous_requirements={},
        requirement_changes=[],
        search_query="",

        # Retrieval
        retrieved_candidates=[],
        total_candidates_retrieved=0,

        # Screening
        initial_screening=[],
        ranked_candidates=[],
        shortlisted_candidates=[],
        deep_analysis=[],
        recommendations=[],
        ranking_explanations=[],

        # Additional tools
        selected_candidate_ids=[],
        requested_top_n=None,
        clarification_required=False,
        comparison_result={},
        interview_questions={},

        # Report
        report_content="",
        report_path="",

        # Human feedback
        human_feedback="",
        feedback_status="pending",
        human_review_required=True,
        iteration_count=0,

        # Execution
        current_step="START",
        status="initialized",
        error="",
        execution_log=[]
    )


if __name__ == "__main__":

    import json

    state = create_initial_state(
        user_input=(
            "Find candidates with React "
            "and 3+ years of experience"
        )
    )

    print("\nLANGGRAPH AGENT STATE")
    print("=" * 60)

    print(json.dumps(
        state,
        indent=4
    ))

    print("\nTotal state fields:", len(state))
