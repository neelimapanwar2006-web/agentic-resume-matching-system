
from pathlib import Path

import pandas as pd
import streamlit as st

from config import Config
from matching_agent import (
    run_agent,
    create_session_id,
    get_session_state
)


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Agentic Resume Matching System",
    page_icon="📋",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# 2. SESSION INITIALIZATION
# --------------------------------------------------

if "session_id" not in st.session_state:
    st.session_state.session_id = create_session_id()

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None


def start_new_session():

    st.session_state.session_id = create_session_id()
    st.session_state.chat_history = []


# --------------------------------------------------
# 3. SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.title("Recruitment Assistant")

    st.caption("Agentic AI Resume Matching System")

    st.divider()

    st.subheader("System Configuration")

    st.write("**LLM Provider:**", Config.LLM_PROVIDER)
    st.write("**Model:**", Config.OLLAMA_MODEL)
    st.write("**Retrieval:** FAISS + BM25")
    st.write("**Orchestration:** LangGraph")
    st.write("**Initial Screening:**", Config.INITIAL_TOP_K)
    st.write("**Final Shortlist:**", Config.FINAL_TOP_K)

    st.divider()

    st.button(
        "New Conversation",
        on_click=start_new_session,
        width="stretch"
    )

    st.caption(
        f"Session: {st.session_state.session_id[:8]}"
    )

    st.divider()

    st.subheader("Example Queries")

    st.markdown("""
- Find Frontend Developers with React and JavaScript.
- Compare the top 3 matches.
- Make Docker mandatory.
- Increase minimum experience to 5 years.
- Explain a candidate's ranking.
- Generate interview questions for CAND_041.
- Approve the shortlist.
""")

    st.divider()

    st.info(
        "This application uses synthetic resumes. "
        "All recommendations require human review."
    )


# --------------------------------------------------
# 4. APPLICATION HEADER
# --------------------------------------------------

st.title("Agentic Resume Matching System")

st.caption(
    "Intelligent candidate screening, conversational "
    "recruitment and evidence-based assessment"
)



# --------------------------------------------------
# 5. CHAT INPUT
# --------------------------------------------------

def submit_prompt():

    prompt = st.session_state.get("recruitment_chat_input")

    if prompt and prompt.strip():
        st.session_state.pending_prompt = prompt.strip()


st.chat_input(
    "Enter a job description or ask about candidates...",
    key="recruitment_chat_input",
    on_submit=submit_prompt
)

if st.session_state.pending_prompt:

    prompt = st.session_state.pending_prompt

    # Consume the pending submission before processing.
    st.session_state.pending_prompt = None

    try:

        with st.spinner(
            "Agent is processing your request..."
        ):

            result = run_agent(
                prompt,
                st.session_state.session_id
            )

        response = result.get(
            "response",
            "No response generated."
        )

    except Exception:

        response = (
            "An error occurred while processing your request. "
            "Please try again."
        )

    st.session_state.chat_history.extend([
        {
            "role": "user",
            "content": prompt
        },
        {
            "role": "assistant",
            "content": response
        }
    ])



# --------------------------------------------------
# 6. RETRIEVE CURRENT AGENT STATE
# --------------------------------------------------

state = get_session_state(
    st.session_state.session_id
)

ranked = state.get("ranked_candidates", [])
initial = state.get("initial_screening", [])
shortlist = state.get("shortlisted_candidates", [])
requirements = state.get("requirements", {})


# --------------------------------------------------
# 7. SCREENING METRICS
# --------------------------------------------------

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Candidates Retrieved",
    state.get("total_candidates_retrieved", 0)
)

col2.metric(
    "Candidates Analyzed",
    len(initial)
)

col3.metric(
    "Final Shortlist",
    len(shortlist)
)

col4.metric(
    "Refinement Rounds",
    state.get("iteration_count", 0)
)

st.divider()


# --------------------------------------------------
# 8. APPLICATION TABS
# --------------------------------------------------

chat_tab, ranking_tab, requirements_tab, report_tab = st.tabs([
    "AI Assistant",
    "Candidate Rankings",
    "Job Requirements",
    "Assessment Report"
])


# --------------------------------------------------
# 9. CONVERSATIONAL INTERFACE
# --------------------------------------------------

with chat_tab:

    if not st.session_state.chat_history:

        st.info(
            "Welcome! Enter a job description to "
            "start screening candidates."
        )

    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

    if state.get("feedback_status") == "approved":

        st.success(
            "The current shortlist has been approved "
            "for the next recruitment stage."
        )

    elif state.get("status") == "awaiting_feedback":

        st.info(
            "Screening completed. Awaiting human review."
        )


# --------------------------------------------------
# 10. CANDIDATE RANKINGS
# --------------------------------------------------

with ranking_tab:

    st.subheader("Final Shortlist")

    if shortlist:

        shortlist_df = pd.DataFrame([
            {
                "Rank": candidate.get("rank"),
                "Candidate ID": candidate.get("candidate_id"),
                "Name": candidate.get("name"),
                "Role": candidate.get("role"),
                "Experience": candidate.get("experience_years"),
                "Match Score": candidate.get("match_score"),
                "Status": candidate.get("screening_status")
            }
            for candidate in shortlist
        ])

        st.dataframe(
            shortlist_df,
            width="stretch",
            hide_index=True
        )

    else:

        st.info("No shortlisted candidates available.")

    st.divider()

    st.subheader("Top 10 Candidates")

    if initial:

        ranking_df = pd.DataFrame([
            {
                "Rank": candidate.get("rank"),
                "Candidate ID": candidate.get("candidate_id"),
                "Name": candidate.get("name"),
                "Experience": candidate.get("experience_years"),
                "Match Score": candidate.get("match_score"),
                "Status": candidate.get("screening_status")
            }
            for candidate in initial
        ])

        st.dataframe(
            ranking_df,
            width="stretch",
            hide_index=True
        )

        st.subheader("Candidate Match Scores")

        chart_data = ranking_df[
            ["Candidate ID", "Match Score"]
        ].set_index("Candidate ID")

        st.bar_chart(chart_data)

        st.download_button(
            label="Download Top 10 Rankings",
            data=ranking_df.to_csv(index=False),
            file_name="candidate_rankings.csv",
            mime="text/csv"
        )

    else:

        st.info("Run a candidate search first.")


# --------------------------------------------------
# 11. JOB REQUIREMENTS
# --------------------------------------------------

with requirements_tab:

    st.subheader("Current Job Requirements")

    if requirements:

        st.write(
            "**Job Title:**",
            requirements.get("job_title") or "Not specified"
        )

        left, right = st.columns(2)

        with left:

            st.markdown("### Mandatory Skills")

            for skill in requirements.get(
                "mandatory_skills", []
            ):
                st.write(f"- {skill}")

        with right:

            st.markdown("### Preferred Skills")

            for skill in requirements.get(
                "preferred_skills", []
            ):
                st.write(f"- {skill}")

        st.divider()

        st.write(
            "**Minimum Experience:**",
            requirements.get("min_experience_years")
        )

        st.write(
            "**Maximum Experience:**",
            requirements.get("max_experience_years")
        )

        with st.expander("Complete Structured Requirements"):

            st.json(requirements)

       
        changes = state.get("requirement_changes", [])

        if changes:

            st.subheader("Requirement Change History")

            changes_df = pd.DataFrame(changes)

            # Convert mixed data types for display.
            for column in ["previous_value", "updated_value"]:

                if column in changes_df.columns:

                    changes_df[column] = changes_df[column].apply(
                        lambda value: ", ".join(map(str, value))
                        if isinstance(value, list)
                        else str(value)
                    )

            st.dataframe(
                changes_df,
                width="stretch",
                hide_index=True
            )

    else:

        st.info("No job requirements extracted yet.")



# --------------------------------------------------
# 12. ASSESSMENT REPORT
# --------------------------------------------------

with report_tab:

    st.subheader("Candidate Assessment Report")

    report_content = state.get("report_content", "")
    report_path = state.get("report_path", "")

    if report_content:

        st.download_button(
            label="Download Assessment Report",
            data=report_content,
            file_name=(
                Path(report_path).name
                if report_path
                else "assessment_report.md"
            ),
            mime="text/markdown"
        )

        st.markdown(report_content)

    else:

        st.info("No assessment report generated yet.")


# --------------------------------------------------
# 13. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Airtribe AI Software Engineer Program | "
    "LangGraph • Ollama • FAISS • BM25 • Streamlit"
)

