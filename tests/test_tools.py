
"""Automated tests for file system tools."""

import pytest

from tools import file_tools


# --------------------------------------------------
# 1. TEST FIXTURE
# --------------------------------------------------

@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """Create an isolated temporary project workspace."""

    root = tmp_path / "workspace"
    root.mkdir()

    monkeypatch.setattr(file_tools, "BASE_DIR", root)

    resumes = root / "data" / "resumes"
    resumes.mkdir(parents=True)

    reports = root / "reports"
    reports.mkdir()

    (resumes / "sample.txt").write_text(
        "Candidate: Test Candidate\n"
        "Skills: Python, React, SQL\n"
        "Experience: 5 years\n"
        "Python development experience.",
        encoding="utf-8"
    )

    (resumes / "unsupported.csv").write_text(
        "name,skill",
        encoding="utf-8"
    )

    return root


# --------------------------------------------------
# 2. READ FILE TESTS
# --------------------------------------------------

def test_read_valid_file(workspace):

    result = file_tools.read_file(
        "data/resumes/sample.txt"
    )

    assert result["success"] is True
    assert "Python" in result["content"]
    assert result["metadata"]["name"] == "sample.txt"
    assert result["metadata"]["extension"] == ".txt"
    assert result["metadata"]["size_bytes"] > 0


def test_read_missing_file(workspace):

    result = file_tools.read_file(
        "data/resumes/missing.txt"
    )

    assert result["success"] is False
    assert "File not found" in result["error"]


def test_read_unsupported_file(workspace):

    result = file_tools.read_file(
        "data/resumes/unsupported.csv"
    )

    assert result["success"] is False
    assert "Unsupported file type" in result["error"]


def test_read_directory_as_file(workspace):

    result = file_tools.read_file("data/resumes")

    assert result["success"] is False
    assert "Path is not a file" in result["error"]


# --------------------------------------------------
# 3. LIST FILES TESTS
# --------------------------------------------------

def test_list_valid_directory(workspace):

    result = file_tools.list_files("data/resumes")

    assert isinstance(result, list)
    assert len(result) == 1
    assert result[0]["name"] == "sample.txt"


def test_list_missing_directory(workspace):

    result = file_tools.list_files("missing_directory")

    assert result[0]["success"] is False
    assert "Directory not found" in result[0]["error"]


def test_list_extension_filter(workspace):

    result = file_tools.list_files(
        "data/resumes",
        extension="TXT"
    )

    assert len(result) == 1
    assert result[0]["extension"] == ".txt"


def test_list_no_matching_extension(workspace):

    result = file_tools.list_files(
        "data/resumes",
        extension=".pdf"
    )

    assert result == []


# --------------------------------------------------
# 4. WRITE FILE TESTS
# --------------------------------------------------

def test_write_valid_report(workspace):

    result = file_tools.write_file(
        "reports/test_report.md",
        "# Candidate Assessment"
    )

    assert result["success"] is True

    report = workspace / "reports" / "test_report.md"

    assert report.exists()
    assert report.read_text(
        encoding="utf-8"
    ) == "# Candidate Assessment"


def test_write_nested_report(workspace):

    result = file_tools.write_file(
        "reports/nested/report.txt",
        "Test report"
    )

    assert result["success"] is True

    assert (
        workspace / "reports" / "nested" / "report.txt"
    ).exists()


def test_write_restricted_directory(workspace):

    result = file_tools.write_file(
        "data/resumes/unauthorized.txt",
        "Unauthorized content"
    )

    assert result["success"] is False
    assert "only inside reports" in result["error"]

    assert not (
        workspace / "data" / "resumes" / "unauthorized.txt"
    ).exists()


def test_write_unsupported_extension(workspace):

    result = file_tools.write_file(
        "reports/report.exe",
        "Invalid output"
    )

    assert result["success"] is False
    assert "Output must use" in result["error"]

    assert not (
        workspace / "reports" / "report.exe"
    ).exists()


# --------------------------------------------------
# 5. SEARCH FILE TESTS
# --------------------------------------------------

def test_search_matching_keyword(workspace):

    result = file_tools.search_in_file(
        "data/resumes/sample.txt",
        "Python"
    )

    assert result["success"] is True
    assert result["total_matches"] == 2
    assert len(result["matches"]) == 2


def test_search_case_insensitive(workspace):

    result = file_tools.search_in_file(
        "data/resumes/sample.txt",
        "PYTHON"
    )

    assert result["success"] is True
    assert result["total_matches"] == 2


def test_search_no_match(workspace):

    result = file_tools.search_in_file(
        "data/resumes/sample.txt",
        "Kubernetes"
    )

    assert result["success"] is True
    assert result["total_matches"] == 0
    assert result["matches"] == []


def test_search_empty_keyword(workspace):

    result = file_tools.search_in_file(
        "data/resumes/sample.txt",
        ""
    )

    assert result["success"] is False
    assert result["total_matches"] == 0
    assert "Keyword must not be empty" in result["error"]


def test_search_missing_file(workspace):

    result = file_tools.search_in_file(
        "data/resumes/missing.txt",
        "Python"
    )

    assert result["success"] is False
    assert result["total_matches"] == 0


# --------------------------------------------------
# 6. SECURITY TESTS
# --------------------------------------------------

def test_read_path_traversal(workspace):

    result = file_tools.read_file(
        "../outside.txt"
    )

    assert result["success"] is False
    assert "outside the project workspace" in result["error"]


def test_write_path_traversal(workspace):

    result = file_tools.write_file(
        "../outside.txt",
        "Unauthorized content"
    )

    assert result["success"] is False
    assert "outside the project workspace" in result["error"]

    assert not (workspace.parent / "outside.txt").exists()


def test_list_path_traversal(workspace):

    result = file_tools.list_files("../")

    assert result[0]["success"] is False
    assert "outside the project workspace" in result[0]["error"]


def test_read_absolute_external_path(workspace):

    outside_file = workspace.parent / "private.txt"

    outside_file.write_text(
        "Private content",
        encoding="utf-8"
    )

    result = file_tools.read_file(str(outside_file))

    assert result["success"] is False
    assert "outside the project workspace" in result["error"]


def test_write_report_directory_escape(workspace):

    result = file_tools.write_file(
        "reports/../data/resumes/unauthorized.txt",
        "Unauthorized content"
    )

    assert result["success"] is False
    assert "only inside reports" in result["error"]

    assert not (
        workspace / "data" / "resumes" / "unauthorized.txt"
    ).exists()

# --------------------------------------------------
# 7. REQUIREMENT EXTRACTION TESTS
# --------------------------------------------------

from unittest.mock import MagicMock

from tools import matching_tools
from tools.matching_tools import JobRequirements


@pytest.fixture
def mock_llm(monkeypatch):
    """Mock the LLM and its structured output."""

    llm = MagicMock()

    structured_llm = MagicMock()

    llm.with_structured_output.return_value = structured_llm

    monkeypatch.setattr(
        matching_tools,
        "get_llm",
        lambda: llm
    )

    return structured_llm


def test_extract_valid_requirements(mock_llm):

    mock_llm.invoke.return_value = JobRequirements(
        job_title="Frontend Developer",
        mandatory_skills=["React", "JavaScript", "REST API"],
        preferred_skills=["TypeScript", "Docker"],
        min_experience_years=3
    )

    result = matching_tools.extract_requirements.invoke({
        "jd": (
            "Find Frontend Developers with React, "
            "JavaScript and REST API as mandatory skills, "
            "TypeScript and Docker as preferred skills, "
            "and at least 3 years of experience."
        )
    })

    assert result["success"] is True

    requirements = result["requirements"]

    assert requirements["job_title"] == "Frontend Developer"

    assert requirements["mandatory_skills"] == [
        "React", "JavaScript", "REST API"
    ]

    assert requirements["preferred_skills"] == [
        "TypeScript", "Docker"
    ]

    assert requirements["min_experience_years"] == 3

    mock_llm.invoke.assert_called_once()


def test_extract_empty_job_description():

    result = matching_tools.extract_requirements.invoke({
        "jd": ""
    })

    assert result["success"] is False
    assert result["requirements"] == {}
    assert "cannot be empty" in result["error"]


def test_extract_whitespace_job_description():

    result = matching_tools.extract_requirements.invoke({
        "jd": "   "
    })

    assert result["success"] is False
    assert result["requirements"] == {}


def test_extract_experience_range(mock_llm):

    mock_llm.invoke.return_value = JobRequirements(
        job_title="Python Developer",
        mandatory_skills=["Python"],
        min_experience_years=3,
        max_experience_years=5
    )

    result = matching_tools.extract_requirements.invoke({
        "jd": "Python Developer with 3-5 years of experience."
    })

    assert result["success"] is True

    requirements = result["requirements"]

    assert requirements["min_experience_years"] == 3
    assert requirements["max_experience_years"] == 5


def test_extract_invalid_experience_range(mock_llm):

    mock_llm.invoke.return_value = JobRequirements(
        job_title="Python Developer",
        min_experience_years=8,
        max_experience_years=3
    )

    result = matching_tools.extract_requirements.invoke({
        "jd": "Python Developer with 8-3 years of experience."
    })

    assert result["success"] is False
    assert "Invalid experience range" in result["error"]


def test_extract_unspecified_experience(mock_llm):

    mock_llm.invoke.return_value = JobRequirements(
        job_title="Data Scientist",
        mandatory_skills=["Python", "SQL"]
    )

    result = matching_tools.extract_requirements.invoke({
        "jd": "Find a Data Scientist with Python and SQL."
    })

    assert result["success"] is True

    requirements = result["requirements"]

    assert requirements["min_experience_years"] is None
    assert requirements["max_experience_years"] is None


def test_extract_unspecified_job_title(mock_llm):

    mock_llm.invoke.return_value = JobRequirements(
        mandatory_skills=["Python", "SQL"]
    )

    result = matching_tools.extract_requirements.invoke({
        "jd": "Find candidates with Python and SQL."
    })

    assert result["success"] is True
    assert result["requirements"]["job_title"] == ""


def test_extract_no_structured_response(mock_llm):

    mock_llm.invoke.return_value = None

    result = matching_tools.extract_requirements.invoke({
        "jd": "Find Python Developers."
    })

    assert result["success"] is False
    assert "no structured requirements" in result["error"]


def test_extract_llm_failure(mock_llm):

    mock_llm.invoke.side_effect = RuntimeError(
        "LLM service unavailable"
    )

    result = matching_tools.extract_requirements.invoke({
        "jd": "Find Python Developers."
    })

    assert result["success"] is False
    assert "LLM service unavailable" in result["error"]
    assert result["requirements"] == {}

# --------------------------------------------------
# 8. CANDIDATE COMPARISON TESTS
# --------------------------------------------------

from types import SimpleNamespace


@pytest.fixture
def mock_candidate_profiles(monkeypatch):
    """Create predictable synthetic candidate profiles."""

    profiles = {
        "CAND_001": SimpleNamespace(
            candidate_id="CAND_001",
            name="Test Candidate A",
            role="Frontend Developer",
            experience_years=5,
            skills=["React", "JavaScript", "Docker"],
            education=[],
            projects=[],
            certifications=[],
            filename="CAND_001.txt"
        ),
        "CAND_002": SimpleNamespace(
            candidate_id="CAND_002",
            name="Test Candidate B",
            role="Frontend Developer",
            experience_years=3,
            skills=["React", "JavaScript", "TypeScript"],
            education=[],
            projects=[],
            certifications=[],
            filename="CAND_002.txt"
        ),
        "CAND_003": SimpleNamespace(
            candidate_id="CAND_003",
            name="Test Candidate C",
            role="Full Stack Developer",
            experience_years=7,
            skills=["React", "Python", "Docker"],
            education=[],
            projects=[],
            certifications=[],
            filename="CAND_003.txt"
        )
    }

    def fake_get_candidate_profile(candidate_id):

        if candidate_id not in profiles:
            raise ValueError(
                f"Candidate not found: {candidate_id}"
            )

        return profiles[candidate_id]

    monkeypatch.setattr(
        matching_tools,
        "get_candidate_profile",
        fake_get_candidate_profile
    )

    return profiles


def test_compare_two_candidates(mock_candidate_profiles):

    result = matching_tools.compare_candidates.invoke({
        "candidate_ids": ["CAND_001", "CAND_002"]
    })

    assert result["success"] is True
    assert result["total_candidates"] == 2
    assert len(result["candidates"]) == 2


def test_compare_three_candidates(mock_candidate_profiles):

    result = matching_tools.compare_candidates.invoke({
        "candidate_ids": [
            "CAND_001",
            "CAND_002",
            "CAND_003"
        ]
    })

    assert result["success"] is True
    assert result["total_candidates"] == 3


def test_compare_common_skills(mock_candidate_profiles):

    result = matching_tools.compare_candidates.invoke({
        "candidate_ids": ["CAND_001", "CAND_002"]
    })

    assert result["success"] is True

    assert set(result["common_skills"]) == {
        "react",
        "javascript"
    }


def test_compare_distinctive_skills(mock_candidate_profiles):

    result = matching_tools.compare_candidates.invoke({
        "candidate_ids": ["CAND_001", "CAND_002"]
    })

    assert result["success"] is True

    candidates = {
        candidate["candidate_id"]: candidate
        for candidate in result["candidates"]
    }

    assert candidates["CAND_001"]["distinctive_skills"] == [
        "docker"
    ]

    assert candidates["CAND_002"]["distinctive_skills"] == [
        "typescript"
    ]


def test_compare_shared_skill_not_distinctive(
    mock_candidate_profiles
):

    result = matching_tools.compare_candidates.invoke({
        "candidate_ids": [
            "CAND_001",
            "CAND_002",
            "CAND_003"
        ]
    })

    assert result["success"] is True
    assert result["common_skills"] == ["react"]

    candidates = {
        candidate["candidate_id"]: candidate
        for candidate in result["candidates"]
    }

    assert "docker" not in (
        candidates["CAND_001"]["distinctive_skills"]
    )

    assert "docker" not in (
        candidates["CAND_003"]["distinctive_skills"]
    )

    assert candidates["CAND_003"]["distinctive_skills"] == [
        "python"
    ]


def test_compare_duplicate_candidate_ids(
    mock_candidate_profiles
):

    result = matching_tools.compare_candidates.invoke({
        "candidate_ids": [
            "CAND_001",
            "CAND_001",
            "CAND_002"
        ]
    })

    assert result["success"] is True
    assert result["total_candidates"] == 2


def test_compare_normalized_candidate_ids(
    mock_candidate_profiles
):

    result = matching_tools.compare_candidates.invoke({
        "candidate_ids": [
            " cand_001 ",
            "cand_002",
            ""
        ]
    })

    assert result["success"] is True
    assert result["total_candidates"] == 2

    assert result["candidates"][0]["candidate_id"] == (
        "CAND_001"
    )


def test_compare_single_candidate():

    result = matching_tools.compare_candidates.invoke({
        "candidate_ids": ["CAND_001"]
    })

    assert result["success"] is False

    assert "At least two unique candidate IDs" in (
        result["error"]
    )


def test_compare_empty_candidate_list():

    result = matching_tools.compare_candidates.invoke({
        "candidate_ids": []
    })

    assert result["success"] is False

    assert "At least two unique candidate IDs" in (
        result["error"]
    )


def test_compare_only_duplicate_candidates():

    result = matching_tools.compare_candidates.invoke({
        "candidate_ids": [
            "CAND_001",
            "CAND_001"
        ]
    })

    assert result["success"] is False

    assert "At least two unique candidate IDs" in (
        result["error"]
    )


def test_compare_candidate_limit():

    candidate_ids = [
        f"CAND_{number:03d}"
        for number in range(1, 12)
    ]

    result = matching_tools.compare_candidates.invoke({
        "candidate_ids": candidate_ids
    })

    assert result["success"] is False

    assert "maximum of 10 candidates" in result["error"]


def test_compare_invalid_candidate_id(
    mock_candidate_profiles
):

    result = matching_tools.compare_candidates.invoke({
        "candidate_ids": ["CAND_001", "CAND_999"]
    })

    assert result["success"] is False
    assert "Candidate not found" in result["error"]


def test_compare_without_requirements(
    mock_candidate_profiles
):

    result = matching_tools.compare_candidates.invoke({
        "candidate_ids": ["CAND_001", "CAND_002"]
    })

    assert result["success"] is True
    assert result["requirements_applied"] is False

    for candidate in result["candidates"]:
        assert "assessment" not in candidate


def test_compare_with_requirements(
    mock_candidate_profiles,
    monkeypatch
):

    mock_score = MagicMock(return_value={
        "match_score": 100.0,
        "strengths": ["Required skills matched"],
        "gaps": [],
        "review_items": [],
        "screening_status": "Meets assessed requirements",
        "missing_mandatory": [],
        "missing_preferred": []
    })

    monkeypatch.setattr(
        matching_tools,
        "score_candidate",
        mock_score
    )

    requirements = {
        "mandatory_skills": ["React"],
        "preferred_skills": [],
        "min_experience_years": 3
    }

    result = matching_tools.compare_candidates.invoke({
        "candidate_ids": ["CAND_001", "CAND_002"],
        "requirements": requirements
    })

    assert result["success"] is True
    assert result["requirements_applied"] is True

    for candidate in result["candidates"]:

        assert "assessment" in candidate

        assert candidate["assessment"]["match_score"] == (
            100.0
        )

    assert mock_score.call_count == 2

    mock_score.assert_any_call(
        mock_candidate_profiles["CAND_001"],
        requirements
    )

    mock_score.assert_any_call(
        mock_candidate_profiles["CAND_002"],
        requirements
    )


def test_compare_profile_retrieval_failure(monkeypatch):

    def failing_profile_retrieval(candidate_id):

        raise RuntimeError(
            "Candidate profile retrieval failed"
        )

    monkeypatch.setattr(
        matching_tools,
        "get_candidate_profile",
        failing_profile_retrieval
    )

    result = matching_tools.compare_candidates.invoke({
        "candidate_ids": ["CAND_001", "CAND_002"]
    })

    assert result["success"] is False

    assert "Candidate profile retrieval failed" in (
        result["error"]
    )

# --------------------------------------------------
# 9. INTERVIEW QUESTION GENERATION TESTS
# --------------------------------------------------

import json

from pydantic import ValidationError

from tools.matching_tools import (
    InterviewQuestion,
    InterviewQuestionSet
)


@pytest.fixture
def sample_interview_questions():
    """Create a valid structured interview question set."""

    categories = [
        "Technical",
        "Technical",
        "Technical",
        "Project-Based",
        "Project-Based",
        "Problem-Solving",
        "Behavioral",
        "Technical"
    ]

    questions = []

    for number, category in enumerate(categories, start=1):

        questions.append(
            InterviewQuestion(
                category=category,
                difficulty="Medium",
                question=f"Explain your React experience {number}.",
                purpose="Evaluate documented technical experience.",
                expected_answer_points=[
                    "Explain the approach",
                    "Provide a relevant example"
                ],
                evidence="Documented React skill"
            )
        )

    return InterviewQuestionSet(questions=questions)


def test_generate_interview_questions_success(
    mock_llm,
    mock_candidate_profiles,
    sample_interview_questions
):

    mock_llm.invoke.return_value = sample_interview_questions

    result = matching_tools.generate_interview_questions.invoke({
        "candidate_id": "CAND_001"
    })

    assert result["success"] is True
    assert result["candidate_id"] == "CAND_001"
    assert result["candidate_name"] == "Test Candidate A"
    assert result["role"] == "Frontend Developer"
    assert result["experience_years"] == 5
    assert result["source_resume"] == "CAND_001.txt"

    mock_llm.invoke.assert_called_once()


def test_interview_exactly_eight_questions(
    mock_llm,
    mock_candidate_profiles,
    sample_interview_questions
):

    mock_llm.invoke.return_value = sample_interview_questions

    result = matching_tools.generate_interview_questions.invoke({
        "candidate_id": "CAND_001"
    })

    assert result["success"] is True
    assert result["total_questions"] == 8
    assert len(result["questions"]) == 8


def test_interview_question_numbering(
    mock_llm,
    mock_candidate_profiles,
    sample_interview_questions
):

    mock_llm.invoke.return_value = sample_interview_questions

    result = matching_tools.generate_interview_questions.invoke({
        "candidate_id": "CAND_001"
    })

    assert result["success"] is True

    numbers = [
        question["question_number"]
        for question in result["questions"]
    ]

    assert numbers == list(range(1, 9))


def test_interview_question_categories(
    mock_llm,
    mock_candidate_profiles,
    sample_interview_questions
):

    mock_llm.invoke.return_value = sample_interview_questions

    result = matching_tools.generate_interview_questions.invoke({
        "candidate_id": "CAND_001"
    })

    assert result["success"] is True

    valid_categories = {
        "Technical",
        "Project-Based",
        "Problem-Solving",
        "Behavioral",
        "Skill-Gap"
    }

    for question in result["questions"]:

        assert question["category"] in valid_categories


def test_interview_question_difficulty(
    mock_llm,
    mock_candidate_profiles,
    sample_interview_questions
):

    mock_llm.invoke.return_value = sample_interview_questions

    result = matching_tools.generate_interview_questions.invoke({
        "candidate_id": "CAND_001"
    })

    assert result["success"] is True

    for question in result["questions"]:

        assert question["difficulty"] in {
            "Easy",
            "Medium",
            "Hard"
        }


def test_interview_question_required_fields(
    mock_llm,
    mock_candidate_profiles,
    sample_interview_questions
):

    mock_llm.invoke.return_value = sample_interview_questions

    result = matching_tools.generate_interview_questions.invoke({
        "candidate_id": "CAND_001"
    })

    assert result["success"] is True

    required_fields = {
        "question_number",
        "category",
        "difficulty",
        "question",
        "purpose",
        "expected_answer_points",
        "evidence"
    }

    for question in result["questions"]:

        assert required_fields.issubset(question.keys())

        assert question["question"]
        assert question["purpose"]
        assert question["evidence"]

        assert isinstance(
            question["expected_answer_points"],
            list
        )

        assert len(question["expected_answer_points"]) > 0


def test_interview_human_review_required(
    mock_llm,
    mock_candidate_profiles,
    sample_interview_questions
):

    mock_llm.invoke.return_value = sample_interview_questions

    result = matching_tools.generate_interview_questions.invoke({
        "candidate_id": "CAND_001"
    })

    assert result["success"] is True
    assert result["human_review_required"] is True


def test_interview_without_requirements(
    mock_llm,
    mock_candidate_profiles,
    sample_interview_questions
):

    mock_llm.invoke.return_value = sample_interview_questions

    result = matching_tools.generate_interview_questions.invoke({
        "candidate_id": "CAND_001"
    })

    assert result["success"] is True
    assert result["requirements_applied"] is False

    messages = mock_llm.invoke.call_args.args[0]

    payload = json.loads(messages[1].content)

    assert payload["job_requirements"] is None
    assert payload["requirement_assessment"] is None


def test_interview_with_requirements(
    mock_llm,
    mock_candidate_profiles,
    sample_interview_questions,
    monkeypatch
):

    mock_llm.invoke.return_value = sample_interview_questions

    mock_score = MagicMock(return_value={
        "matched_mandatory": ["React"],
        "missing_mandatory": ["Python"],
        "missing_preferred": [],
        "gaps": ["Python is not documented"],
        "review_items": []
    })

    monkeypatch.setattr(
        matching_tools,
        "score_candidate",
        mock_score
    )

    requirements = {
        "mandatory_skills": ["React", "Python"],
        "preferred_skills": [],
        "min_experience_years": 3
    }

    result = matching_tools.generate_interview_questions.invoke({
        "candidate_id": "CAND_001",
        "requirements": requirements
    })

    assert result["success"] is True
    assert result["requirements_applied"] is True

    mock_score.assert_called_once_with(
        mock_candidate_profiles["CAND_001"],
        requirements
    )

    messages = mock_llm.invoke.call_args.args[0]

    payload = json.loads(messages[1].content)

    assert payload["job_requirements"] == requirements

    assert payload["requirement_assessment"][
        "missing_mandatory"
    ] == ["Python"]


def test_interview_candidate_evidence_payload(
    mock_llm,
    mock_candidate_profiles,
    sample_interview_questions
):

    mock_llm.invoke.return_value = sample_interview_questions

    result = matching_tools.generate_interview_questions.invoke({
        "candidate_id": "CAND_001"
    })

    assert result["success"] is True

    messages = mock_llm.invoke.call_args.args[0]

    payload = json.loads(messages[1].content)

    evidence = payload["candidate_evidence"]

    assert evidence["role"] == "Frontend Developer"
    assert evidence["experience_years"] == 5

    assert evidence["skills"] == [
        "React",
        "JavaScript",
        "Docker"
    ]

    assert "name" not in evidence
    assert "candidate_id" not in evidence


def test_interview_empty_candidate_id():

    result = matching_tools.generate_interview_questions.invoke({
        "candidate_id": ""
    })

    assert result["success"] is False
    assert result["questions"] == []
    assert "Candidate ID cannot be empty" in result["error"]


def test_interview_whitespace_candidate_id():

    result = matching_tools.generate_interview_questions.invoke({
        "candidate_id": "   "
    })

    assert result["success"] is False
    assert result["questions"] == []


def test_interview_invalid_candidate_id(
    mock_candidate_profiles
):

    result = matching_tools.generate_interview_questions.invoke({
        "candidate_id": "CAND_999"
    })

    assert result["success"] is False
    assert result["questions"] == []
    assert "Candidate not found" in result["error"]


def test_interview_no_structured_response(
    mock_llm,
    mock_candidate_profiles
):

    mock_llm.invoke.return_value = None

    result = matching_tools.generate_interview_questions.invoke({
        "candidate_id": "CAND_001"
    })

    assert result["success"] is False
    assert result["questions"] == []

    assert "No interview questions generated" in (
        result["error"]
    )


def test_interview_llm_failure(
    mock_llm,
    mock_candidate_profiles
):

    mock_llm.invoke.side_effect = RuntimeError(
        "LLM service unavailable"
    )

    result = matching_tools.generate_interview_questions.invoke({
        "candidate_id": "CAND_001"
    })

    assert result["success"] is False
    assert result["questions"] == []
    assert "LLM service unavailable" in result["error"]


# --------------------------------------------------
# 10. INTERVIEW SCHEMA VALIDATION TESTS
# --------------------------------------------------

def test_interview_schema_rejects_invalid_category(
    sample_interview_questions
):

    question = (
        sample_interview_questions.questions[0].model_dump()
    )

    question["category"] = "Invalid Category"

    with pytest.raises(ValidationError):

        InterviewQuestion(**question)


def test_interview_schema_rejects_invalid_difficulty(
    sample_interview_questions
):

    question = (
        sample_interview_questions.questions[0].model_dump()
    )

    question["difficulty"] = "Invalid Difficulty"

    with pytest.raises(ValidationError):

        InterviewQuestion(**question)


def test_interview_schema_rejects_fewer_questions(
    sample_interview_questions
):

    with pytest.raises(ValidationError):

        InterviewQuestionSet(
            questions=sample_interview_questions.questions[:7]
        )


def test_interview_schema_rejects_extra_questions(
    sample_interview_questions
):

    questions = sample_interview_questions.questions

    with pytest.raises(ValidationError):

        InterviewQuestionSet(
            questions=questions + [questions[0]]
        )
