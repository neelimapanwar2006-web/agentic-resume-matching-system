
"""
LangGraph-based Agentic Resume Matching System.

Integrates:
- Milestone 1 file system tools
- Milestone 2 hybrid RAG pipeline
- Requirement extraction
- Candidate scoring and ranking
- Conversational refinement
- Human feedback
"""

from langchain_core.messages import (
    HumanMessage,
    AIMessage
)

from langgraph.graph import (
    StateGraph,
    START,
    END
)

from agent_state import (
    AgentState,
    create_initial_state
)

from config import Config

from tools.matching_tools import (
    extract_requirements,
    compare_candidates,
    generate_interview_questions
)

from tools.rag_tools import search_resumes

from candidate_scoring import rank_candidates


# --------------------------------------------------
# 1. EXECUTION LOGGING
# --------------------------------------------------

def update_log(
    state: AgentState,
    message: str
) -> list[str]:
    """Append a workflow execution event."""

    print(f"[AGENT] {message}")

    return [
        *state.get("execution_log", []),
        message
    ]


def error_update(
    state: AgentState,
    message: str
) -> dict:
    """Return a consistent error state."""

    return {
        "status": "error",
        "error": message,
        "response": message,
        "execution_log": update_log(
            state,
            f"ERROR: {message}"
        )
    }


# --------------------------------------------------
# 2. PARSE JOB DESCRIPTION NODE
# --------------------------------------------------


def parse_jd_node(
    state: AgentState
) -> dict:
    """Validate and prepare the user job description."""

    user_input = state.get(
        "user_input", ""
    ).strip()

    if not user_input:

        return error_update(
            state,
            "Job description cannot be empty."
        )

    parsed_jd = " ".join(
        user_input.split()
    )

    return {
        "job_description": user_input,
        "parsed_jd": parsed_jd,
        "intent": "new_search",
        "status": "processing",
        "current_step": "parse_jd",
        "error": "",

        # Prevent stale screening results
        "feedback_status": "refinement_requested",
        "report_path": "",
        "report_content": "",
        "ranked_candidates": [],
        "shortlisted_candidates": [],
        "initial_screening": [],
        "deep_analysis": [],
        "recommendations": [],
        "ranking_explanations": [],
        "retrieved_candidates": [],
        "total_candidates_retrieved": 0,

        "messages": [
            HumanMessage(content=user_input)
        ],
        "execution_log": update_log(
            state,
            "Job description parsed successfully."
        )
    }


# --------------------------------------------------
# 3. EXTRACT REQUIREMENTS NODE
# --------------------------------------------------

def extract_requirements_node(
    state: AgentState
) -> dict:
    """Extract structured job requirements."""

    if state.get("status") == "error":
        return {}

    jd = state.get("parsed_jd", "")

    result = extract_requirements.invoke({
        "jd": jd
    })

    if not result.get("success"):

        return error_update(
            state,
            result.get(
                "error",
                "Requirement extraction failed."
            )
        )

    requirements = result["requirements"]

    return {
        "requirements": requirements,
        "previous_requirements": state.get(
            "requirements", {}
        ),
        "current_step": "extract_requirements",
        "execution_log": update_log(
            state,
            "Structured requirements extracted."
        )
    }


# --------------------------------------------------
# 4. BUILD SEARCH QUERY
# --------------------------------------------------

def build_search_query(
    requirements: dict
) -> str:
    """Convert structured requirements into a RAG query."""

    parts = []

    job_title = requirements.get(
        "job_title", ""
    )

    if job_title:
        parts.append(job_title)

    mandatory = requirements.get(
        "mandatory_skills", []
    )

    if mandatory:

        parts.append(
            "Required skills: "
            + ", ".join(mandatory)
        )

    preferred = requirements.get(
        "preferred_skills", []
    )

    if preferred:

        parts.append(
            "Preferred skills: "
            + ", ".join(preferred)
        )

    minimum = requirements.get(
        "min_experience_years"
    )

    if minimum is not None:

        parts.append(
            f"Minimum {minimum:g} years "
            "of professional experience"
        )

    responsibilities = requirements.get(
        "responsibilities", []
    )

    if responsibilities:

        parts.append(
            "Responsibilities: "
            + ", ".join(responsibilities)
        )

    return ". ".join(parts)


# --------------------------------------------------
# 5. SEARCH RESUMES NODE
# --------------------------------------------------

def search_resumes_node(
    state: AgentState
) -> dict:
    """Retrieve candidate evidence using hybrid RAG."""

    if state.get("status") == "error":
        return {}

    requirements = state.get(
        "requirements", {}
    )

    query = build_search_query(
        requirements
    )

    if not query:

        query = state.get(
            "parsed_jd", ""
        )

    if not query.strip():

        return error_update(
            state,
            "Unable to construct a search query."
        )

    # Retrieve the full synthetic candidate pool.
    # Initial screening will select the top 10
    # after evaluating mandatory requirements.

    result = search_resumes.invoke({
        "query": query,
        "top_k": 100
    })

    if not result.get("success"):

        return error_update(
            state,
            result.get(
                "error",
                "Resume retrieval failed."
            )
        )

    candidates = result["candidates"]

    if not candidates:

        return error_update(
            state,
            "No candidate resumes were retrieved."
        )

    return {
        "search_query": query,
        "retrieved_candidates": candidates,
        "total_candidates_retrieved": len(
            candidates
        ),
        "current_step": "search_resumes",
        "execution_log": update_log(
            state,
            f"Retrieved {len(candidates)} candidate resumes."
        )
    }



# --------------------------------------------------
# 6. MULTI-ROUND CANDIDATE SCREENING
# --------------------------------------------------

from datetime import datetime
from uuid import uuid4

from candidate_scoring import extract_candidate_profile
from tools.file_tools import write_file


def analyze_candidate(
    candidate: dict,
    resume: dict,
    requirements: dict
) -> dict:
    """Perform detailed candidate evidence analysis."""

    profile = extract_candidate_profile(
        content=resume["content"],
        filename=resume["filename"]
    )

    improvements = []

    for skill in candidate["missing_mandatory"]:

        improvements.append(
            f"Provide evidence of practical experience "
            f"with {skill}."
        )

    for skill in candidate["missing_preferred"]:

        improvements.append(
            f"Develop or document experience with {skill}."
        )

    if candidate["experience_status"] == "below_minimum":

        improvements.append(
            "Document additional relevant professional "
            "experience when available."
        )

    for item in candidate["review_items"]:

        improvements.append(item)

    if not improvements:

        improvements.append(
            "Validate documented technical skills "
            "through a structured interview."
        )

    if candidate["gaps"]:

        recommendation = (
            "Do not advance automatically; "
            "review documented requirement gaps."
        )

    elif candidate["review_items"]:

        recommendation = (
            "Consider for interview after "
            "verifying outstanding requirements."
        )

    elif candidate["match_score"] is None:

        recommendation = (
            "Clarify job requirements before "
            "making a screening recommendation."
        )

    else:

        recommendation = (
            "Consider for technical interview, "
            "subject to human review."
        )

    return {
        **candidate,

        "education": profile.education,

        "projects": profile.projects,

        "certifications": profile.certifications,

        "source_resume": profile.filename,

        "improvement_suggestions": improvements,

        "recommendation": recommendation,

        "human_review_required": True
    }


def rank_candidates_node(
    state: AgentState
) -> dict:
    """Perform initial screening and detailed analysis."""

    if state.get("status") == "error":
        return {}

    try:

        requirements = state["requirements"]

        retrieved = state["retrieved_candidates"]

        # ------------------------------------------
        # ROUND 1: Initial screening
        # ------------------------------------------

        ranked = rank_candidates(
            retrieved,
            requirements
        )

        initial_screening = ranked[
            :Config.INITIAL_TOP_K
        ]

        # ------------------------------------------
        # ROUND 2: Detailed evidence analysis
        # ------------------------------------------

        resume_lookup = {
            candidate["candidate_id"]: candidate
            for candidate in retrieved
        }

        deep_analysis = []

        for candidate in initial_screening:

            analysis = analyze_candidate(
                candidate=candidate,
                resume=resume_lookup[
                    candidate["candidate_id"]
                ],
                requirements=requirements
            )

            deep_analysis.append(analysis)

        # ------------------------------------------
        # ROUND 3: Final shortlist
        # ------------------------------------------

        eligible = [
            candidate
            for candidate in deep_analysis
            if not candidate["gaps"]
            and candidate["match_score"] is not None
        ]

        shortlisted = eligible[
            :Config.FINAL_TOP_K
        ]

        recommendations = []

        shortlisted_ids = {
            candidate["candidate_id"]
            for candidate in shortlisted
        }

        for candidate in deep_analysis:

            recommendations.append({

                "candidate_id": candidate[
                    "candidate_id"
                ],

                "match_score": candidate[
                    "match_score"
                ],

                "shortlisted": (
                    candidate["candidate_id"]
                    in shortlisted_ids
                ),

                "recommendation": candidate[
                    "recommendation"
                ],

                "human_review_required": True
            })

        explanations = []

        for candidate in ranked:

            explanations.append({

                "candidate_id": candidate[
                    "candidate_id"
                ],

                "rank": candidate["rank"],

                "match_score": candidate[
                    "match_score"
                ],

                "score_breakdown": candidate[
                    "score_breakdown"
                ],

                "strengths": candidate["strengths"],

                "gaps": candidate["gaps"],

                "review_items": candidate[
                    "review_items"
                ],

                "screening_status": candidate[
                    "screening_status"
                ]
            })

        log = update_log(
            state,
            f"Round 1: Screened {len(ranked)} candidates."
        )

        log.append(
            f"Round 2: Analyzed "
            f"{len(deep_analysis)} candidates."
        )

        log.append(
            f"Round 3: Shortlisted "
            f"{len(shortlisted)} candidates."
        )

        print("[AGENT]", log[-2])
        print("[AGENT]", log[-1])

        return {

            "ranked_candidates": ranked,

            "initial_screening": initial_screening,

            "deep_analysis": deep_analysis,

            "shortlisted_candidates": shortlisted,

            "recommendations": recommendations,

            "ranking_explanations": explanations,

            "current_step": "rank_candidates",

            "human_review_required": True,

            "execution_log": log
        }

    except Exception as exc:

        return error_update(
            state,
            f"Candidate ranking failed: {exc}"
        )

# --------------------------------------------------
# 7. AUTOMATED REPORT GENERATION
# --------------------------------------------------

def format_score(score):
    """Format a candidate match score."""

    if score is None:
        return "Not assessed"

    return f"{score:.2f}%"


def generate_report_node(
    state: AgentState
) -> dict:
    """Generate a detailed Markdown assessment report."""

    if state.get("status") == "error":
        return {}

    try:

        requirements = state["requirements"]

        ranked = state["ranked_candidates"]

        shortlist = state["shortlisted_candidates"]

        deep_analysis = state["deep_analysis"]

        timestamp = datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        lines = [

            "# Agentic Resume Matching Report",

            "",

            f"Generated: {timestamp}",

            "",

            "## 1. Job Requirements",

            "",

            f"- Job role: "
            f"{requirements.get('job_title') or 'Not specified'}",

            f"- Mandatory skills: "
            f"{', '.join(requirements.get('mandatory_skills', [])) or 'Not specified'}",

            f"- Preferred skills: "
            f"{', '.join(requirements.get('preferred_skills', [])) or 'Not specified'}",

            f"- Minimum experience: "
            f"{requirements.get('min_experience_years')}",

            f"- Maximum experience: "
            f"{requirements.get('max_experience_years')}",

            "",

            "## 2. Screening Summary",

            "",

            f"- Candidates retrieved: "
            f"{state['total_candidates_retrieved']}",

            f"- Candidates screened: {len(ranked)}",

            f"- Candidates deeply analyzed: "
            f"{len(deep_analysis)}",

            f"- Candidates shortlisted: "
            f"{len(shortlist)}",

            "",

            "## 3. Initial Screening Results",

            "",

            "| Rank | Candidate | Match Score | Status |",

            "|---|---|---|---|"
        ]

        for candidate in state["initial_screening"]:

            lines.append(

                f"| {candidate['rank']} "

                f"| {candidate['candidate_id']} "

                f"| {format_score(candidate['match_score'])} "

                f"| {candidate['screening_status']} |"
            )

        lines.extend([
            "",
            "## 4. Final Shortlist",
            ""
        ])

        if not shortlist:

            lines.append(
                "No candidates met the current "
                "assessed shortlisting criteria."
            )

        for candidate in shortlist:

            lines.extend([

                f"### {candidate['candidate_id']}",

                f"- Role: {candidate['role']}",

                f"- Experience: "
                f"{candidate['experience_years']} years",

                f"- Match score: "
                f"{format_score(candidate['match_score'])}",

                f"- Recommendation: "
                f"{candidate['recommendation']}",

                f"- Source: {candidate['filename']}",

                ""
            ])

        lines.extend([
            "",
            "## 5. Detailed Candidate Analysis",
            ""
        ])

        for candidate in deep_analysis:

            lines.extend([

                f"### Rank {candidate['rank']}: "
                f"{candidate['candidate_id']}",

                "",

                f"**Match score:** "
                f"{format_score(candidate['match_score'])}",

                "",

                f"**Experience:** "
                f"{candidate['experience_years']} years",

                "",

                f"**Skills:** "
                f"{', '.join(candidate['skills'])}",

                "",

                f"**Education:** "
                f"{candidate['education']}",

                "",

                "**Documented projects:**"
            ])

            for project in candidate["projects"]:

                lines.append(f"- {project}")

            lines.extend([
                "",
                "**Certifications:**"
            ])

            for certification in candidate["certifications"]:

                lines.append(f"- {certification}")

            lines.extend([
                "",
                "**Score breakdown:**"
            ])

            for criterion, points in candidate[
                "score_breakdown"
            ].items():

                lines.append(
                    f"- {criterion}: {points} points"
                )

            lines.extend([
                "",
                "**Strengths:**"
            ])

            for strength in candidate["strengths"]:

                lines.append(f"- {strength}")

            lines.extend([
                "",
                "**Documented requirement gaps:**"
            ])

            if candidate["gaps"]:

                for gap in candidate["gaps"]:

                    lines.append(f"- {gap}")

            else:

                lines.append(
                    "- No gaps in assessed criteria."
                )

            lines.extend([
                "",
                "**Improvement suggestions:**"
            ])

            for suggestion in candidate[
                "improvement_suggestions"
            ]:

                lines.append(f"- {suggestion}")

            lines.extend([

                "",

                f"**Recommendation:** "
                f"{candidate['recommendation']}",

                "",

                f"**Source resume:** "
                f"{candidate['source_resume']}",

                "",

                "---",

                ""
            ])

        lines.extend([

            "## 6. Human Review",

            "",

            "- All recommendations require human review.",

            "- Scores represent documented requirement "
            "alignment, not hiring probability.",

            "- Missing evidence does not prove "
            "a candidate lacks a skill.",

            "- Verify education, certifications and "
            "other unassessed requirements.",

            "- Final employment decisions remain "
            "with the authorized human recruiter.",

            "",

            "## 7. Methodology",

            "",

            "- Semantic retrieval: FAISS",

            "- Keyword retrieval: BM25",

            "- Hybrid ranking: Reciprocal Rank Fusion",

            "- Mandatory skills weight: 60%",

            "- Experience weight: 25%",

            "- Preferred skills weight: 15%",

            "- Unspecified scoring criteria are excluded "
            "and applicable weights are normalized.",

            "- Dataset: Synthetic resumes for testing only."
        ])

        report_content = "\n".join(lines)

        filename = (
            "matching_report_"
            + datetime.now().strftime("%Y%m%d_%H%M%S")
            + "_"
            + uuid4().hex[:8]
            + ".md"
        )

        report_path = Config.REPORT_DIR / filename

        result = write_file(
            str(report_path),
            report_content
        )

        if not result.get("success"):

            return error_update(
                state,
                result.get(
                    "error",
                    "Unable to save report."
                )
            )

        return {

            "report_content": report_content,

            "report_path": str(report_path),

            "current_step": "generate_report",

            "status": "awaiting_feedback",

            "feedback_status": "pending",

            "human_review_required": True,

            "response": (
                f"Screened {len(ranked)} candidates, "
                f"analyzed {len(deep_analysis)} and "
                f"shortlisted {len(shortlist)} "
                "for human review."
            ),

            "execution_log": update_log(
                state,
                f"Report generated: {filename}"
            )
        }

    except Exception as exc:

        return error_update(
            state,
            f"Report generation failed: {exc}"
        )


# --------------------------------------------------
# 8. CONVERSATIONAL ACTION NODES
# --------------------------------------------------

from conversation_manager import (
    detect_intent,
    refine_requirements
)

import json
import re


def conversation_response(
    state: AgentState,
    response: str,
    step: str,
    **extra
) -> dict:
    """Return a conversational response."""

    return {
        "response": response,

        "messages": [
            AIMessage(content=response)
        ],

        "current_step": step,

        "status": (
            "awaiting_feedback"
            if state.get("feedback_status") == "pending"
            and state.get("report_path")
            else "completed"
        ),

        "error": "",

        "execution_log": update_log(
            state,
            f"Completed: {step}"
        ),

        **extra
    }


def detect_intent_node(
    state: AgentState
) -> dict:
    """Identify the current conversational intent."""

    user_input = state.get(
        "user_input", ""
    ).strip()

    if not user_input:

        return error_update(
            state,
            "User input cannot be empty."
        )

    result = detect_intent(
        user_input,
        state.get("requirements", {})
    )

    if not result.get("success"):

        return error_update(
            state,
            result.get(
                "error",
                "Intent detection failed."
            )
        )

    return {

        "intent": result["intent"],

        "selected_candidate_ids": result.get(
            "candidate_ids", []
        ),

        "requested_top_n": result.get("top_n"),

        "clarification_required": False,

        "current_step": "detect_intent",

        "status": "processing",

        "error": "",

        "execution_log": update_log(
            state,
            f"Detected intent: {result['intent']}"
        )
    }


def refine_requirements_node(
    state: AgentState
) -> dict:
    """Update existing requirements before reranking."""

    if state.get("status") == "error":
        return {}

    feedback = state.get("user_input", "")

    result = refine_requirements(
        state.get("requirements", {}),
        feedback
    )

    if result.get("clarification_required"):

        return conversation_response(
            state,

            result.get(
                "question",
                "Please clarify the requested change."
            ),

            "refine_requirements",

            clarification_required=True,

            messages=[
                HumanMessage(content=feedback),
                AIMessage(
                    content=result.get(
                        "question",
                        "Please clarify the requested change."
                    )
                )
            ]
        )

    if not result.get("success"):

        return error_update(
            state,
            result.get(
                "error",
                "Requirement refinement failed."
            )
        )

    
    changes = result["changes"]

    return {

        "requirements": result["requirements"],

        "previous_requirements": result[
            "previous_requirements"
        ],

        "requirement_changes": [
            *state.get("requirement_changes", []),
            *changes
        ],

        "human_feedback": feedback,

        "feedback_status": "refinement_requested",

        # Prevent stale screening results
        "report_path": "",
        "report_content": "",
        "ranked_candidates": [],
        "shortlisted_candidates": [],
        "initial_screening": [],
        "deep_analysis": [],
        "recommendations": [],
        "ranking_explanations": [],
        "retrieved_candidates": [],
        "total_candidates_retrieved": 0,

        "human_review_required": True,

        "iteration_count": (
            state.get("iteration_count", 0) + 1
        ),

        "messages": [
            HumanMessage(content=feedback)
        ],

        "current_step": "refine_requirements",

        "status": "processing",

        "clarification_required": False,

        "execution_log": update_log(
            state,
            f"Updated {len(changes)} requirement fields."
        )
    }

# --------------------------------------------------
# 9. CANDIDATE REFERENCE RESOLUTION
# --------------------------------------------------

def resolve_candidate_ids(
    state: AgentState,
    default_top_n: int = 0
) -> list[str]:
    """Resolve explicit IDs, names or top-N references."""

    explicit_ids = state.get(
        "selected_candidate_ids", []
    )

    if explicit_ids:
        return list(dict.fromkeys(explicit_ids))

    user_input = state.get("user_input", "")

    ranked = state.get(
        "ranked_candidates", []
    )

    matches = []

    for candidate in ranked:

        name = candidate.get("name", "").strip()

        if not name:
            continue

        pattern = (
            r"\b"
            + re.escape(name)
            + r"\b"
        )

        match = re.search(
            pattern,
            user_input,
            re.IGNORECASE
        )

        if match:

            matches.append((
                match.start(),
                candidate["candidate_id"]
            ))

    if matches:

        matches.sort()

        return list(dict.fromkeys(
            candidate_id
            for _, candidate_id in matches
        ))

    # Support unique first-name references.

    first_names = {}

    for candidate in ranked:

        name = candidate.get("name", "").strip()

        if not name:
            continue

        first_name = name.split()[0].casefold()

        first_names.setdefault(
            first_name, []
        ).append(candidate["candidate_id"])

    for name, ids in first_names.items():

        match = re.search(
            r"\b" + re.escape(name) + r"\b",
            user_input,
            re.IGNORECASE
        )

        if match:

            if len(ids) > 1:

                raise ValueError(
                    f"Multiple candidates named {name}. "
                    "Please provide a candidate ID."
                )

            matches.append((
                match.start(),
                ids[0]
            ))

    if matches:

        matches.sort()

        return list(dict.fromkeys(
            candidate_id
            for _, candidate_id in matches
        ))

    top_n = state.get(
        "requested_top_n"
    ) or default_top_n

    if top_n:

        return [

            candidate["candidate_id"]

            for candidate in ranked[:top_n]
        ]

    return []

# --------------------------------------------------
# 10. CANDIDATE COMPARISON NODE
# --------------------------------------------------

def compare_candidates_node(
    state: AgentState
) -> dict:
    """Compare selected candidates side by side."""

    try:

        candidate_ids = resolve_candidate_ids(
            state,
            default_top_n=3
        )

        
        if len(candidate_ids) < 2:

            if not candidate_ids and not state.get("ranked_candidates"):

                return error_update(
                    state,
                    "No candidates have been screened in this "
                    "conversation yet. Please provide a job "
                    "description or candidate search criteria first. "
                    "Once screening is completed, I can compare "
                    "the top candidates."
                )

            return error_update(
                state,
                "At least two candidates are required for comparison. "
                "Please specify two or more candidate IDs or "
                "request a comparison of the top ranked candidates."
            )


        result = compare_candidates.invoke({

            "candidate_ids": candidate_ids,

            "requirements": (
                state.get("requirements") or None
            )
        })

        if not result.get("success"):

            return error_update(
                state,
                result.get(
                    "error",
                    "Candidate comparison failed."
                )
            )

        lines = [

            "## Candidate Comparison",

            "",

            "| Candidate | Experience | Match Score |",

            "|---|---|---|"
        ]

        for candidate in result["candidates"]:

            assessment = candidate.get(
                "assessment", {}
            )

            lines.append(

                f"| {candidate['candidate_id']} "

                f"| {candidate['experience_years']} years "

                f"| {format_score(assessment.get('match_score'))} |"
            )

        for candidate in result["candidates"]:

            assessment = candidate.get(
                "assessment", {}
            )

            lines.extend([

                "",

                f"### {candidate['candidate_id']}",

                f"- Skills: {', '.join(candidate['skills'])}",

                f"- Distinctive skills: "
                f"{', '.join(candidate['distinctive_skills']) or 'None'}",

                f"- Strengths: "
                f"{'; '.join(assessment.get('strengths', [])) or 'Not assessed'}",

                f"- Documented gaps: "
                f"{'; '.join(assessment.get('gaps', [])) or 'None reported'}",

                f"- Source: {candidate['filename']}"
            ])

        lines.extend([

            "",

            "Common skills: "
            + (
                ", ".join(result["common_skills"])
                or "None documented"
            )
        ])

        response = "\n".join(lines)

        return conversation_response(

            state,

            response,

            "compare_candidates",

            selected_candidate_ids=candidate_ids,

            comparison_result=result,

            messages=[
                HumanMessage(
                    content=state["user_input"]
                ),
                AIMessage(content=response)
            ]
        )

    except Exception as exc:

        return error_update(
            state,
            str(exc)
        )

# --------------------------------------------------
# 11. RANKING EXPLANATION NODE
# --------------------------------------------------

def explain_ranking_node(
    state: AgentState
) -> dict:
    """Explain candidate rankings using actual scores."""

    try:

        candidate_ids = resolve_candidate_ids(
            state
        )

        if not candidate_ids:

            return error_update(
                state,
                "Please specify candidate IDs or names."
            )

        ranked = {

            candidate["candidate_id"]: candidate

            for candidate in state.get(
                "ranked_candidates", []
            )
        }

        selected = []

        for candidate_id in candidate_ids:

            if candidate_id not in ranked:

                return error_update(
                    state,
                    f"{candidate_id} is not in the "
                    "current ranking."
                )

            selected.append(ranked[candidate_id])

        lines = [
            "## Ranking Explanation",
            ""
        ]

        for candidate in selected:

            lines.extend([

                f"### {candidate['candidate_id']}",

                f"- Rank: {candidate['rank']}",

                f"- Match score: "
                f"{format_score(candidate['match_score'])}",

                f"- Experience: "
                f"{candidate['experience_years']} years",

                f"- Status: "
                f"{candidate['screening_status']}",

                "",

                "**Score breakdown:**"
            ])

            for criterion, score in candidate[
                "score_breakdown"
            ].items():

                lines.append(
                    f"- {criterion}: {score}"
                )

            lines.append("\n**Strengths:**")

            for strength in candidate["strengths"]:

                lines.append(f"- {strength}")

            lines.append("\n**Documented gaps:**")

            for gap in candidate["gaps"]:

                lines.append(f"- {gap}")

            if not candidate["gaps"]:

                lines.append(
                    "- No documented gaps "
                    "in assessed criteria."
                )

            lines.append("\n**Items requiring verification:**")

            for item in candidate["review_items"]:

                lines.append(f"- {item}")

            if not candidate["review_items"]:

                lines.append("- None reported.")

            lines.append("")

        if len(selected) >= 2:

            ordered = sorted(
                selected,
                key=lambda candidate: candidate["rank"]
            )

            higher = ordered[0]

            lower = ordered[1]

            lines.append("## Why the ranking differs")

            lines.append(

                f"{higher['candidate_id']} is ranked "
                f"#{higher['rank']}, while "
                f"{lower['candidate_id']} is ranked "
                f"#{lower['rank']}."
            )

            if not higher["gaps"] and lower["gaps"]:

                lines.append(
                    "The higher-ranked candidate has "
                    "no documented mandatory requirement "
                    "gaps, while the other candidate "
                    "has documented gaps."
                )

            elif (
                higher["match_score"] is not None
                and lower["match_score"] is None
            ):

                lines.append(
                    "The higher-ranked candidate has "
                    "an assessable match score."
                )

            elif (
                higher["match_score"] is not None
                and lower["match_score"] is not None
                and higher["match_score"]
                > lower["match_score"]
            ):

                difference = (
                    higher["match_score"]
                    - lower["match_score"]
                )

                lines.append(

                    f"The higher-ranked candidate "
                    f"has a {difference:.2f} "
                    "percentage-point score advantage."
                )

            elif (
                higher.get("retrieval_score", 0)
                > lower.get("retrieval_score", 0)
            ):

                lines.append(
                    "Hybrid retrieval relevance "
                    "resolved the scoring tie."
                )

            else:

                lines.append(
                    "Equivalent ranking criteria were "
                    "resolved using the deterministic "
                    "candidate ID tie-breaker."
                )

        lines.append(

            "\nRanking reflects documented job "
            "requirement alignment and requires "
            "human review."
        )

        response = "\n".join(lines)

        return conversation_response(

            state,

            response,

            "explain_ranking",

            selected_candidate_ids=candidate_ids,

            messages=[
                HumanMessage(
                    content=state["user_input"]
                ),
                AIMessage(content=response)
            ]
        )

    except Exception as exc:

        return error_update(
            state,
            str(exc)
        )

# --------------------------------------------------
# 12. INTERVIEW QUESTIONS NODE
# --------------------------------------------------

def interview_questions_node(
    state: AgentState
) -> dict:
    """Generate candidate-specific interview questions."""

    try:

        candidate_ids = resolve_candidate_ids(
            state
        )

        if len(candidate_ids) != 1:

            return error_update(
                state,
                "Please specify exactly one candidate."
            )

        candidate_id = candidate_ids[0]

        result = generate_interview_questions.invoke({

            "candidate_id": candidate_id,

            "requirements": (
                state.get("requirements") or None
            )
        })

        if not result.get("success"):

            return error_update(
                state,
                result.get(
                    "error",
                    "Interview question generation failed."
                )
            )

        lines = [

            f"## Interview Questions: {candidate_id}",

            "",

            f"Role: {result['role']}",

            ""
        ]

        for question in result["questions"]:

            lines.extend([

                f"### Question "
                f"{question['question_number']}",

                f"**Category:** {question['category']}",

                f"**Difficulty:** {question['difficulty']}",

                "",

                question["question"],

                "",

                f"**Purpose:** {question['purpose']}",

                f"**Evidence:** {question['evidence']}",

                "",

                "**Expected answer points:**"
            ])

            for point in question[
                "expected_answer_points"
            ]:

                lines.append(f"- {point}")

            lines.append("")

        lines.append(
            "Generated questions require "
            "human interviewer review."
        )

        response = "\n".join(lines)

        return conversation_response(

            state,

            response,

            "interview_questions",

            interview_questions=result,

            selected_candidate_ids=candidate_ids,

            messages=[
                HumanMessage(
                    content=state["user_input"]
                ),
                AIMessage(content=response)
            ]
        )

    except Exception as exc:

        return error_update(
            state,
            str(exc)
        )



# --------------------------------------------------
# 13. GENERAL QUERY NODE
# --------------------------------------------------

def general_query_node(
    state: AgentState
) -> dict:
    """Handle general assistant capability queries."""

    response = """
## Resume Matching Assistant

I can help you with:

- Searching candidates using a job description.
- Refining mandatory and preferred skills.
- Updating experience requirements.
- Comparing candidates side by side.
- Explaining candidate rankings.
- Generating personalized interview questions.
- Reviewing the current shortlist.

Please provide a job description or select
one of these actions.
"""

    return conversation_response(
        state,
        response,
        "general_query",
        messages=[
            HumanMessage(
                content=state.get("user_input", "")
            ),
            AIMessage(content=response)
        ]
    )

# --------------------------------------------------
# 14. HUMAN FEEDBACK NODE
# --------------------------------------------------

def human_feedback_node(
    state: AgentState
) -> dict:
    """Pause the screening workflow for human review."""

    if state.get("status") == "error":
        return {}

    shortlist = state.get(
        "shortlisted_candidates", []
    )

    ranked = state.get(
        "ranked_candidates", []
    )

    lines = [

        "## Screening Completed",

        "",

        f"Candidates screened: {len(ranked)}",

        f"Candidates shortlisted: {len(shortlist)}",

        "",

        "## Current Shortlist",

        ""
    ]

    if not shortlist:

        lines.append(
            "No candidates met the current "
            "assessed shortlisting criteria."
        )

    for candidate in shortlist:

        lines.append(

            f"- {candidate['candidate_id']} | "

            f"{candidate['name']} | "

            f"{format_score(candidate['match_score'])} | "

            f"{candidate['experience_years']} years"
        )

    lines.extend([

        "",

        "## Available Next Actions",

        "",

        "- Approve the shortlist.",

        "- Compare the top 3 matches.",

        "- Explain a candidate's ranking.",

        "- Generate interview questions.",

        "- Modify mandatory or preferred skills.",

        "- Change experience requirements.",

        "",

        "The shortlist requires human review.",

        "No final hiring decision has been made."
    ])

    response = "\n".join(lines)

    return {

        "response": response,

        "messages": [
            AIMessage(content=response)
        ],

        "feedback_status": "pending",

        "human_feedback": "",

        "human_review_required": True,

        "current_step": "human_feedback",

        "status": "awaiting_feedback",

        "execution_log": update_log(
            state,
            "Awaiting human feedback."
        )
    }

# --------------------------------------------------
# 15. EXPLICIT SHORTLIST APPROVAL NODE
# --------------------------------------------------

def approve_shortlist_node(
    state: AgentState
) -> dict:
    """Record explicit human approval of the shortlist."""

    user_input = state.get(
        "user_input", ""
    ).strip()

    normalized = " ".join(
        user_input.casefold().split()
    ).rstrip(".!")

    approved_phrases = {

        "approve the shortlist",

        "approve shortlist",

        "i approve the shortlist",

        "i approve this shortlist",

        "approve the current shortlist"
    }

    # Do not rely only on LLM intent classification.

    if normalized not in approved_phrases:

        response = (
            "Explicit confirmation is required. "
            "Please type: Approve the shortlist"
        )

        return conversation_response(

            state,

            response,

            "approve_shortlist",

            messages=[
                HumanMessage(content=user_input),
                AIMessage(content=response)
            ]
        )

    if state.get("feedback_status") != "pending":

        return error_update(
            state,
            "There is no pending shortlist approval."
        )

    if not state.get("report_path"):

        return error_update(
            state,
            "Generate a screening report first."
        )

    shortlist = state.get(
        "shortlisted_candidates", []
    )

    if not shortlist:

        return error_update(
            state,
            "There are no shortlisted candidates "
            "to approve."
        )

    approved_ids = [

        candidate["candidate_id"]

        for candidate in shortlist
    ]

    response = (

        "## Shortlist Approved\n\n"

        "The recruiter has approved the following "
        "candidates for the next recruitment stage:\n\n"

        + "\n".join(
            f"- {candidate_id}"
            for candidate_id in approved_ids
        )

        + "\n\nFinal employment decisions still "
        "require authorized human review."
    )

    return {

        "response": response,

        "messages": [
            HumanMessage(content=user_input),
            AIMessage(content=response)
        ],

        "human_feedback": user_input,

        "feedback_status": "approved",

        "human_review_required": True,

        "current_step": "approve_shortlist",

        "status": "completed",

        "error": "",

        "execution_log": update_log(
            state,
            "Human approved the current shortlist."
        )
    }

# --------------------------------------------------
# 16. CONDITIONAL ROUTING
# --------------------------------------------------

from langgraph.checkpoint.memory import InMemorySaver


def route_intent(state: AgentState) -> str:
    """Route the request according to detected intent."""

    if state.get("status") == "error":
        return "end"

    intent = state.get("intent", "general_query")

    routes = {
        "new_search": "parse_jd",
        "refine_requirements": "refine_requirements",
        "compare_candidates": "compare_candidates",
        "explain_ranking": "explain_ranking",
        "interview_questions": "interview_questions",
        "approve": "approve_shortlist",
        "general_query": "general_query"
    }

    return routes.get(intent, "general_query")


def route_after_node(state: AgentState) -> str:
    """Stop execution if a node reports an error."""

    if state.get("status") == "error":
        return "end"

    return "continue"


def route_after_refinement(state: AgentState) -> str:
    """Rerank candidates after successful refinement."""

    if state.get("status") == "error":
        return "end"

    if state.get("clarification_required"):
        return "end"

    return "search_resumes"

# --------------------------------------------------
# 17. LANGGRAPH WORKFLOW CONSTRUCTION
# --------------------------------------------------

def build_matching_graph():
    """Build and compile the resume matching workflow."""

    workflow = StateGraph(AgentState)

    # ----------------------------------------------
    # Register workflow nodes
    # ----------------------------------------------

    workflow.add_node(
        "detect_intent",
        detect_intent_node
    )

    workflow.add_node(
        "parse_jd",
        parse_jd_node
    )

    workflow.add_node(
        "extract_requirements",
        extract_requirements_node
    )

    workflow.add_node(
        "search_resumes",
        search_resumes_node
    )

    workflow.add_node(
        "rank_candidates",
        rank_candidates_node
    )

    workflow.add_node(
        "generate_report",
        generate_report_node
    )

    workflow.add_node(
        "human_feedback",
        human_feedback_node
    )

    workflow.add_node(
        "refine_requirements",
        refine_requirements_node
    )

    workflow.add_node(
        "compare_candidates",
        compare_candidates_node
    )

    workflow.add_node(
        "explain_ranking",
        explain_ranking_node
    )

    workflow.add_node(
        "interview_questions",
        interview_questions_node
    )

    workflow.add_node(
        "approve_shortlist",
        approve_shortlist_node
    )

    workflow.add_node(
        "general_query",
        general_query_node
    )

    # ----------------------------------------------
    # Entry point
    # ----------------------------------------------

    workflow.add_edge(
        START,
        "detect_intent"
    )

    # ----------------------------------------------
    # Intent-based routing
    # ----------------------------------------------

    workflow.add_conditional_edges(

        "detect_intent",

        route_intent,

        {
            "parse_jd": "parse_jd",

            "refine_requirements":
                "refine_requirements",

            "compare_candidates":
                "compare_candidates",

            "explain_ranking":
                "explain_ranking",

            "interview_questions":
                "interview_questions",

            "approve_shortlist":
                "approve_shortlist",

            "general_query":
                "general_query",

            "end": END
        }
    )

    # ----------------------------------------------
    # Main screening workflow
    # ----------------------------------------------

    workflow.add_conditional_edges(

        "parse_jd",

        route_after_node,

        {
            "continue": "extract_requirements",
            "end": END
        }
    )

    workflow.add_conditional_edges(

        "extract_requirements",

        route_after_node,

        {
            "continue": "search_resumes",
            "end": END
        }
    )

    workflow.add_conditional_edges(

        "search_resumes",

        route_after_node,

        {
            "continue": "rank_candidates",
            "end": END
        }
    )

    workflow.add_conditional_edges(

        "rank_candidates",

        route_after_node,

        {
            "continue": "generate_report",
            "end": END
        }
    )

    workflow.add_conditional_edges(

        "generate_report",

        route_after_node,

        {
            "continue": "human_feedback",
            "end": END
        }
    )

    # ----------------------------------------------
    # Requirement refinement loop
    # ----------------------------------------------

    workflow.add_conditional_edges(

        "refine_requirements",

        route_after_refinement,

        {
            "search_resumes": "search_resumes",
            "end": END
        }
    )

    # ----------------------------------------------
    # Terminal nodes
    # ----------------------------------------------

    terminal_nodes = [

        "human_feedback",

        "compare_candidates",

        "explain_ranking",

        "interview_questions",

        "approve_shortlist",

        "general_query"
    ]

    for node in terminal_nodes:

        workflow.add_edge(node, END)

    # ----------------------------------------------
    # Conversation checkpointing
    # ----------------------------------------------

    memory = InMemorySaver()

    graph = workflow.compile(
        checkpointer=memory
    )

    return graph


# Compile one reusable graph instance.

matching_graph = build_matching_graph()

# --------------------------------------------------
# 18. CONVERSATION SESSION MANAGEMENT
# --------------------------------------------------

def create_session_id() -> str:
    """Generate a unique conversation session ID."""

    return str(uuid4())


def get_session_config(
    session_id: str
) -> dict:
    """Create LangGraph checkpoint configuration."""

    return {
        "configurable": {
            "thread_id": session_id
        }
    }


def run_agent(
    user_input: str,
    session_id: str
) -> dict:
    """Execute one conversational turn."""

    if not user_input.strip():

        return {
            "status": "error",
            "error": "User input cannot be empty.",
            "response": "Please enter a message."
        }

    config = get_session_config(
        session_id
    )

    try:

        snapshot = matching_graph.get_state(
            config
        )

        if not snapshot.values:

            input_state = create_initial_state(
                user_input=user_input
            )

        else:

            # Preserve previous conversation state.
            # Update only the current turn's fields.

            input_state = {
                "user_input": user_input,
                "status": "processing",
                "error": "",
                "response": "",
                "clarification_required": False,
                "selected_candidate_ids": [],
                "requested_top_n": None
            }

        result = matching_graph.invoke(

            input_state,

            config=config
        )

        return result

    except Exception as exc:

        return {
            "status": "error",
            "error": str(exc),
            "response": (
                f"Agent execution failed: {exc}"
            )
        }


def get_session_state(
    session_id: str
) -> dict:
    """Retrieve the latest saved conversation state."""

    config = get_session_config(
        session_id
    )

    snapshot = matching_graph.get_state(
        config
    )

    return dict(snapshot.values)



