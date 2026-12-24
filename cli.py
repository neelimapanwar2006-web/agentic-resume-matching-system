
from matching_agent import (
    run_agent,
    create_session_id,
    get_session_state
)


def print_banner():
    print("=" * 75)
    print("       AGENTIC RESUME MATCHING SYSTEM")
    print("=" * 75)
    print("Powered by LangGraph, Ollama and Hybrid RAG")
    print("Model: Qwen2.5:7b")
    print("=" * 75)

    print("\nAvailable commands:")
    print("  /help   - Show example queries")
    print("  /state  - View current conversation state")
    print("  /report - View latest report location")
    print("  /new    - Start a new conversation")
    print("  /exit   - Exit the assistant")


def print_help():
    print("\nExample queries:\n")

    examples = [
        "Find Frontend Developers with React and JavaScript.",
        "Find Python developers with at least 3 years of experience.",
        "Compare the top 3 matches side by side.",
        "Why did CAND_041 rank higher than CAND_001?",
        "Make Docker mandatory.",
        "Increase minimum experience to 5 years.",
        "Generate interview questions for CAND_041.",
        "Approve the shortlist"
    ]

    for index, example in enumerate(examples, start=1):
        print(f"{index}. {example}")


def print_state(session_id):
    state = get_session_state(session_id)

    if not state:
        print("\nNo conversation has started.")
        return

    print("\n" + "-" * 60)
    print("CURRENT CONVERSATION STATE")
    print("-" * 60)

    print("Session ID:", session_id)
    print("Status:", state.get("status"))
    print("Current step:", state.get("current_step"))
    print("Feedback:", state.get("feedback_status"))
    print("Refinement rounds:", state.get("iteration_count", 0))

    print(
        "Candidates retrieved:",
        state.get("total_candidates_retrieved", 0)
    )

    print(
        "Shortlisted candidates:",
        len(state.get("shortlisted_candidates", []))
    )

    print(
        "Conversation messages:",
        len(state.get("messages", []))
    )

    print("\nCurrent requirements:")

    requirements = state.get("requirements", {})

    for key, value in requirements.items():
        print(f"  {key}: {value}")

    print("-" * 60)


def print_report(session_id):
    state = get_session_state(session_id)

    report_path = state.get("report_path")

    if report_path:
        print("\nLatest report:")
        print(report_path)
    else:
        print("\nNo report has been generated yet.")


def main():

    session_id = create_session_id()

    print_banner()

    print("\nSession ID:", session_id)

    print(
        "\nAssistant: Welcome! Please provide "
        "a job description or candidate search query."
    )

    while True:

        try:

            user_input = input("\nRecruiter: ").strip()

            if not user_input:
                continue

            command = user_input.lower()

            if command in {"/exit", "/quit"}:
                print("\nAssistant: Goodbye!")
                break

            elif command == "/help":
                print_help()
                continue

            elif command == "/state":
                print_state(session_id)
                continue

            elif command == "/report":
                print_report(session_id)
                continue

            elif command == "/new":
                session_id = create_session_id()

                print("\nNew conversation started.")
                print("Session ID:", session_id)
                continue

            print("\nProcessing your request...\n")

            result = run_agent(
                user_input,
                session_id
            )

            print("\n" + "-" * 75)
            print("ASSISTANT RESPONSE")
            print("-" * 75)

            print(
                result.get(
                    "response",
                    "No response generated."
                )
            )

            print("\nStatus:", result.get("status"))

            if result.get("status") == "error":
                print(
                    "Error:",
                    result.get("error")
                )

            print("-" * 75)

        except (KeyboardInterrupt, EOFError):

            print("\n\nAssistant: Session ended.")
            break

        except Exception as exc:

            print(f"\nUnexpected error: {exc}")


if __name__ == "__main__":
    main()
