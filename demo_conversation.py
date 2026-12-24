
from matching_agent import (
    run_agent,
    create_session_id,
    get_session_state
)


def execute_turn(session_id, title, user_input):

    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)

    print("\nUSER:", user_input)

    result = run_agent(user_input, session_id)

    print("\nASSISTANT:")
    print(result.get("response", ""))

    print("\nSTATUS:", result.get("status"))
    print("INTENT:", result.get("intent"))

    if result.get("status") == "error":
        raise RuntimeError(
            result.get("error", "Agent execution failed.")
        )

    return result


def main():

    session_id = create_session_id()

    print("SESSION ID:", session_id)

    # FLOW 1: Initial candidate screening

    result = execute_turn(
        session_id,
        "FLOW 1: INITIAL CANDIDATE SEARCH",
        "Find Frontend Developers with React, JavaScript "
        "and REST API as mandatory skills, TypeScript "
        "and Docker as preferred skills, and at least "
        "3 years of professional experience."
    )

    assert result["status"] == "awaiting_feedback"
    assert result["total_candidates_retrieved"] == 100
    assert len(result["initial_screening"]) == 10
    assert len(result["shortlisted_candidates"]) <= 3

    original_requirements = result["requirements"]

    original_rankings = [
        candidate["candidate_id"]
        for candidate in result["ranked_candidates"]
    ]

    input("\nPress Enter to continue to Flow 2...")

    # FLOW 2: Compare top 3 candidates

    result = execute_turn(
        session_id,
        "FLOW 2: CANDIDATE COMPARISON",
        "Compare the top 3 matches side by side."
    )

    assert result["comparison_result"]["success"]
    assert len(result["comparison_result"]["candidates"]) == 3

    input("\nPress Enter to continue to Flow 3...")

    # FLOW 3: Explain ranking

    first = original_rankings[0]
    second = original_rankings[1]

    result = execute_turn(
        session_id,
        "FLOW 3: RANKING EXPLANATION",
        f"Why did {first} rank higher than {second}?"
    )

    assert result["current_step"] == "explain_ranking"

    input("\nPress Enter to continue to Flow 4...")

    # FLOW 4: Modify requirements and rerank

    result = execute_turn(
        session_id,
        "FLOW 4: REQUIREMENT REFINEMENT",
        "Make Docker mandatory and increase "
        "minimum experience to 5 years."
    )

    updated_requirements = result["requirements"]

    print("\nPREVIOUS REQUIREMENTS:")
    print(original_requirements)

    print("\nUPDATED REQUIREMENTS:")
    print(updated_requirements)

    print("\nREQUIREMENT CHANGES:")
    print(result.get("requirement_changes"))

    assert updated_requirements["min_experience_years"] == 5

    assert "docker" in [
        skill.lower()
        for skill in updated_requirements["mandatory_skills"]
    ]

    assert "docker" not in [
        skill.lower()
        for skill in updated_requirements["preferred_skills"]
    ]

    assert result["status"] == "awaiting_feedback"

    for skill in original_requirements["mandatory_skills"]:
        assert skill.lower() in [
            item.lower()
            for item in updated_requirements["mandatory_skills"]
        ]

    updated_rankings = [
        candidate["candidate_id"]
        for candidate in result["ranked_candidates"]
    ]

    print("\nORIGINAL TOP 3:", original_rankings[:3])
    print("UPDATED TOP 3:", updated_rankings[:3])

    input("\nPress Enter to continue to Flow 5...")

    # FLOW 5: Interview question generation

    candidate_id = updated_rankings[0]

    result = execute_turn(
        session_id,
        "FLOW 5: INTERVIEW QUESTIONS",
        f"Generate interview questions for {candidate_id}."
    )

    assert result["interview_questions"]["success"]
    assert len(result["interview_questions"]["questions"]) == 8

    input("\nPress Enter to continue to Flow 6...")

    # FLOW 6: Human approval

    state = get_session_state(session_id)

    if state.get("shortlisted_candidates"):

        result = execute_turn(
            session_id,
            "FLOW 6: HUMAN APPROVAL",
            "Approve the shortlist"
        )

        assert result["feedback_status"] == "approved"
        assert result["status"] == "completed"

    else:

        print("\nFLOW 6 SKIPPED:")
        print("No eligible shortlisted candidates to approve.")

    # Verify final conversation state

    final_state = get_session_state(session_id)

    print("\n" + "=" * 80)
    print("FINAL CONVERSATION STATE")
    print("=" * 80)

    print("Session ID:", session_id)
    print("Final status:", final_state.get("status"))
    print("Feedback status:", final_state.get("feedback_status"))
    print("Refinement rounds:", final_state.get("iteration_count"))
    print("Conversation messages:", len(final_state.get("messages", [])))
    print("Latest report:", final_state.get("report_path"))

    print("\nCONVERSATION TEST COMPLETED.")


if __name__ == "__main__":
    main()
