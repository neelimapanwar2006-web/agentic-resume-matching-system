
"""Automated tests for candidate extraction, scoring and ranking."""

import pytest

from candidate_scoring import (
    CandidateProfile,
    extract_field,
    extract_section,
    extract_experience,
    extract_candidate_profile,
    normalize_skill,
    unique_requirements,
    score_candidate,
    rank_candidates
)


# --------------------------------------------------
# 1. TEST FIXTURES
# --------------------------------------------------

@pytest.fixture
def sample_resume():

    return """SYNTHETIC RESUME - FOR TESTING ONLY
Candidate ID: CAND_001
Name: Test Candidate
Target Role: Frontend Developer

# Professional Summary
Frontend developer with 5 years of professional experience.

# Technical Skills
React, JavaScript, REST API, Docker

# Work Experience
Total professional experience: 5 years

# Education
Bachelor of Technology

# Projects
- E-commerce application
- React dashboard

# Certifications
- JavaScript Certification
"""


@pytest.fixture
def sample_profile():

    return CandidateProfile(
        candidate_id="CAND_001",
        name="Test Candidate",
        role="Frontend Developer",
        experience_years=5,
        skills=[
            "React",
            "JavaScript",
            "REST API",
            "Docker"
        ],
        education="Bachelor of Technology",
        projects=["React dashboard"],
        certifications=["JavaScript Certification"],
        filename="CAND_001.txt"
    )


@pytest.fixture
def sample_requirements():

    return {
        "job_title": "Frontend Developer",
        "mandatory_skills": [
            "React",
            "JavaScript",
            "REST API"
        ],
        "preferred_skills": ["Docker"],
        "min_experience_years": 3
    }


# --------------------------------------------------
# 2. RESUME EVIDENCE EXTRACTION
# --------------------------------------------------

def test_extract_candidate_id(sample_resume):

    assert extract_field(
        sample_resume,
        "Candidate ID"
    ) == "CAND_001"


def test_extract_missing_field(sample_resume):

    assert extract_field(
        sample_resume,
        "Unknown Field"
    ) == ""


def test_extract_field_case_insensitive(sample_resume):

    assert extract_field(
        sample_resume,
        "candidate id"
    ) == "CAND_001"


def test_extract_skills_section(sample_resume):

    result = extract_section(
        sample_resume,
        "Technical Skills"
    )

    assert result == "React, JavaScript, REST API, Docker"


def test_extract_missing_section(sample_resume):

    assert extract_section(
        sample_resume,
        "Unknown Section"
    ) == ""


@pytest.mark.parametrize(
    "content, expected",
    [
        ("Total professional experience: 5 years", 5.0),
        ("Total professional experience: 2.5 years", 2.5),
        ("Total professional experience: 0 years", 0.0),
        ("Total professional experience: 1 year", 1.0),
        ("Has 4 years of professional experience", 4.0),
        ("Experience not documented", None)
    ]
)
def test_extract_experience(content, expected):

    assert extract_experience(content) == expected


def test_extract_complete_candidate_profile(sample_resume):

    profile = extract_candidate_profile(
        sample_resume,
        "CAND_001.txt"
    )

    assert profile.candidate_id == "CAND_001"
    assert profile.name == "Test Candidate"
    assert profile.role == "Frontend Developer"
    assert profile.experience_years == 5

    assert profile.skills == [
        "React",
        "JavaScript",
        "REST API",
        "Docker"
    ]

    assert profile.education == "Bachelor of Technology"

    assert profile.projects == [
        "E-commerce application",
        "React dashboard"
    ]

    assert profile.certifications == [
        "JavaScript Certification"
    ]

    assert profile.filename == "CAND_001.txt"
    assert profile.resume_content == sample_resume


def test_extract_empty_resume():

    with pytest.raises(
        ValueError,
        match="Resume content cannot be empty"
    ):

        extract_candidate_profile("")


def test_extract_missing_candidate_id():

    with pytest.raises(
        ValueError,
        match="Candidate ID is missing"
    ):

        extract_candidate_profile(
            "Name: Test Candidate"
        )


def test_extract_minimal_resume():

    profile = extract_candidate_profile(
        "Candidate ID: CAND_001"
    )

    assert profile.candidate_id == "CAND_001"
    assert profile.name == ""
    assert profile.role == ""
    assert profile.skills == []
    assert profile.experience_years is None


# --------------------------------------------------
# 3. SKILL NORMALIZATION
# --------------------------------------------------

@pytest.mark.parametrize(
    "skill, expected",
    [
        ("React", "react"),
        ("React.js", "react"),
        ("ReactJS", "react"),
        ("JS", "javascript"),
        ("TS", "typescript"),
        ("REST APIs", "rest api"),
        ("RESTful API", "rest api"),
        ("RESTful APIs", "rest api"),
        ("Postgres", "postgresql"),
        ("sklearn", "scikit-learn"),
        ("Amazon Web Services", "aws"),
        ("Microsoft Azure", "azure"),
        ("K8s", "kubernetes"),
        ("NodeJS", "node.js"),
        ("  REST   API  ", "rest api"),
        ("  PYTHON  ", "python"),
        ("", "")
    ]
)
def test_normalize_skill(skill, expected):

    assert normalize_skill(skill) == expected


def test_unique_requirements():

    result = unique_requirements([
        "React",
        "React.js",
        "REACT",
        "Python",
        "python",
        ""
    ])

    assert result == {
        "react": "React",
        "python": "Python"
    }


# --------------------------------------------------
# 4. SCORING ALGORITHM
# --------------------------------------------------

def test_perfect_match(
    sample_profile,
    sample_requirements
):

    result = score_candidate(
        sample_profile,
        sample_requirements
    )

    assert result["match_score"] == 100.0
    assert result["gaps"] == []
    assert result["review_items"] == []

    assert result["screening_status"] == (
        "Meets assessed requirements"
    )


def test_score_breakdown(
    sample_profile,
    sample_requirements
):

    result = score_candidate(
        sample_profile,
        sample_requirements
    )

    assert result["score_breakdown"] == {
        "mandatory_skills": 60.0,
        "experience": 25.0,
        "preferred_skills": 15.0
    }


def test_partial_mandatory_match(
    sample_profile,
    sample_requirements
):

    profile = sample_profile.model_copy(
        update={
            "skills": [
                "React",
                "JavaScript",
                "Docker"
            ]
        }
    )

    result = score_candidate(
        profile,
        sample_requirements
    )

    assert result["match_score"] == 80.0
    assert result["missing_mandatory"] == ["REST API"]
    assert result["gaps"]

    assert result["screening_status"] == (
        "Documented requirement gaps"
    )


def test_no_mandatory_skills_matched(
    sample_profile,
    sample_requirements
):

    profile = sample_profile.model_copy(
        update={"skills": ["Docker"]}
    )

    result = score_candidate(
        profile,
        sample_requirements
    )

    assert result["match_score"] == 40.0
    assert len(result["missing_mandatory"]) == 3


def test_missing_preferred_skill(
    sample_profile,
    sample_requirements
):

    profile = sample_profile.model_copy(
        update={
            "skills": [
                "React",
                "JavaScript",
                "REST API"
            ]
        }
    )

    result = score_candidate(
        profile,
        sample_requirements
    )

    assert result["match_score"] == 85.0
    assert result["missing_preferred"] == ["Docker"]
    assert result["gaps"] == []


def test_partial_preferred_skills(
    sample_profile,
    sample_requirements
):

    requirements = {
        **sample_requirements,
        "preferred_skills": ["Docker", "TypeScript"]
    }

    result = score_candidate(
        sample_profile,
        requirements
    )

    assert result["match_score"] == 92.5

    assert result["score_breakdown"][
        "preferred_skills"
    ] == 7.5


def test_duplicate_mandatory_skills(sample_profile):

    requirements = {
        "mandatory_skills": [
            "React",
            "React.js",
            "REACT"
        ]
    }

    result = score_candidate(
        sample_profile,
        requirements
    )

    assert result["match_score"] == 100.0
    assert result["matched_mandatory"] == ["React"]


def test_mandatory_preferred_overlap(sample_profile):

    requirements = {
        "mandatory_skills": ["React"],
        "preferred_skills": ["React.js", "Docker"]
    }

    result = score_candidate(
        sample_profile,
        requirements
    )

    assert result["match_score"] == 100.0
    assert result["matched_mandatory"] == ["React"]
    assert result["matched_preferred"] == ["Docker"]


def test_skill_alias_matching(sample_profile):

    requirements = {
        "mandatory_skills": [
            "ReactJS",
            "JS",
            "RESTful API"
        ]
    }

    result = score_candidate(
        sample_profile,
        requirements
    )

    assert result["match_score"] == 100.0
    assert result["missing_mandatory"] == []


def test_no_substring_skill_matching(sample_profile):

    requirements = {
        "mandatory_skills": ["Java"]
    }

    result = score_candidate(
        sample_profile,
        requirements
    )

    assert result["match_score"] == 0.0
    assert result["missing_mandatory"] == ["Java"]


# --------------------------------------------------
# 5. EXPERIENCE VALIDATION
# --------------------------------------------------

def test_experience_meets_minimum(
    sample_profile,
    sample_requirements
):

    result = score_candidate(
        sample_profile,
        sample_requirements
    )

    assert result["experience_status"] == (
        "meets_requirement"
    )

    assert result["score_breakdown"]["experience"] == 25.0


def test_experience_exact_minimum(sample_profile):

    result = score_candidate(
        sample_profile,
        {"min_experience_years": 5}
    )

    assert result["match_score"] == 100.0
    assert result["experience_status"] == (
        "meets_requirement"
    )


def test_experience_below_minimum(sample_profile):

    profile = sample_profile.model_copy(
        update={"experience_years": 2}
    )

    result = score_candidate(
        profile,
        {"min_experience_years": 5}
    )

    assert result["match_score"] == 40.0
    assert result["score_breakdown"]["experience"] == 10.0

    assert result["experience_status"] == (
        "below_minimum"
    )

    assert result["gaps"]


def test_experience_unknown(sample_profile):

    profile = sample_profile.model_copy(
        update={"experience_years": None}
    )

    result = score_candidate(
        profile,
        {"min_experience_years": 3}
    )

    assert result["match_score"] == 0.0
    assert result["experience_status"] == "unknown"
    assert result["review_items"]
    assert result["gaps"] == []

    assert result["screening_status"] == (
        "Requires human verification"
    )


def test_experience_above_maximum(sample_profile):

    result = score_candidate(
        sample_profile,
        {
            "min_experience_years": 2,
            "max_experience_years": 4
        }
    )

    assert result["match_score"] == 100.0

    assert result["experience_status"] == (
        "above_maximum"
    )

    assert result["review_items"]
    assert result["gaps"] == []


def test_experience_exact_maximum(sample_profile):

    result = score_candidate(
        sample_profile,
        {"max_experience_years": 5}
    )

    assert result["match_score"] == 100.0

    assert result["experience_status"] == (
        "meets_requirement"
    )


def test_invalid_experience_range(sample_profile):

    with pytest.raises(
        ValueError,
        match="Invalid experience range"
    ):

        score_candidate(
            sample_profile,
            {
                "min_experience_years": 8,
                "max_experience_years": 3
            }
        )


def test_zero_experience_requirement(sample_profile):

    profile = sample_profile.model_copy(
        update={"experience_years": 0}
    )

    result = score_candidate(
        profile,
        {"min_experience_years": 0}
    )

    assert result["match_score"] == 100.0

    assert result["experience_status"] == (
        "meets_requirement"
    )


def test_experience_not_required(sample_profile):

    result = score_candidate(
        sample_profile,
        {"mandatory_skills": ["React"]}
    )

    assert result["experience_status"] == "not_required"
    assert "experience" not in result["score_breakdown"]


# --------------------------------------------------
# 6. SCORE NORMALIZATION
# --------------------------------------------------

def test_normalize_mandatory_only(sample_profile):

    result = score_candidate(
        sample_profile,
        {
            "mandatory_skills": [
                "React",
                "Python"
            ]
        }
    )

    assert result["score_breakdown"][
        "mandatory_skills"
    ] == 30.0

    assert result["match_score"] == 50.0


def test_normalize_preferred_only(sample_profile):

    result = score_candidate(
        sample_profile,
        {"preferred_skills": ["Docker"]}
    )

    assert result["match_score"] == 100.0


def test_normalize_without_preferred_skills(
    sample_profile
):

    result = score_candidate(
        sample_profile,
        {
            "mandatory_skills": ["React", "Python"],
            "min_experience_years": 3
        }
    )

    assert result["match_score"] == pytest.approx(64.71)


def test_empty_requirements(sample_profile):

    result = score_candidate(
        sample_profile,
        {}
    )

    assert result["match_score"] is None
    assert result["score_breakdown"] == {}

    assert result["screening_status"] == (
        "Requires human verification"
    )


# --------------------------------------------------
# 7. ROLE ALIGNMENT AND HUMAN VERIFICATION
# --------------------------------------------------

def test_matching_job_role(
    sample_profile,
    sample_requirements
):

    result = score_candidate(
        sample_profile,
        sample_requirements
    )

    assert any(
        "Documented role matches requested role" in strength
        for strength in result["strengths"]
    )


def test_role_match_case_insensitive(sample_profile):

    result = score_candidate(
        sample_profile,
        {
            "job_title": " frontend developer ",
            "mandatory_skills": ["React"]
        }
    )

    assert result["match_score"] == 100.0
    assert result["review_items"] == []


def test_different_job_role(
    sample_profile,
    sample_requirements
):

    profile = sample_profile.model_copy(
        update={"role": "Full Stack Developer"}
    )

    result = score_candidate(
        profile,
        sample_requirements
    )

    assert result["match_score"] == 100.0
    assert result["gaps"] == []

    assert any(
        "Verify relevant responsibilities" in item
        for item in result["review_items"]
    )

    assert result["screening_status"] == (
        "Requires human verification"
    )


def test_missing_candidate_role(
    sample_profile,
    sample_requirements
):

    profile = sample_profile.model_copy(
        update={"role": ""}
    )

    result = score_candidate(
        profile,
        sample_requirements
    )

    assert result["match_score"] == 100.0

    assert any(
        "Verify candidate's role alignment" in item
        for item in result["review_items"]
    )


def test_other_requirements_manual_verification(
    sample_profile
):

    result = score_candidate(
        sample_profile,
        {
            "mandatory_skills": ["React"],
            "education": ["Bachelor's degree"],
            "certifications": ["AWS Certification"],
            "responsibilities": ["Lead development"],
            "additional_requirements": ["Code reviews"]
        }
    )

    assert result["match_score"] == 100.0
    assert len(result["review_items"]) == 4

    assert result["screening_status"] == (
        "Requires human verification"
    )


def test_documented_gaps_take_priority(sample_profile):

    result = score_candidate(
        sample_profile,
        {
            "mandatory_skills": ["Python"],
            "job_title": "Backend Developer"
        }
    )

    assert result["gaps"]
    assert result["review_items"]

    assert result["screening_status"] == (
        "Documented requirement gaps"
    )


# --------------------------------------------------
# 8. CANDIDATE RANKING
# --------------------------------------------------

def make_candidate(
    candidate_id,
    skills,
    experience=5,
    rrf_score=0.01
):

    content = (
        f"Candidate ID: {candidate_id}\n"
        f"Name: Test {candidate_id}\n"
        "Target Role: Frontend Developer\n"
        "# Technical Skills\n"
        f"{', '.join(skills)}\n"
        "# Work Experience\n"
        f"Total professional experience: "
        f"{experience} years\n"
    )

    return {
        "content": content,
        "filename": f"{candidate_id}.txt",
        "rrf_score": rrf_score
    }


def test_rank_candidates_by_match_score():

    candidates = [
        make_candidate(
            "CAND_001",
            ["React"]
        ),
        make_candidate(
            "CAND_002",
            ["React", "Docker"]
        )
    ]

    ranked = rank_candidates(
        candidates,
        {
            "mandatory_skills": ["React"],
            "preferred_skills": ["Docker"]
        }
    )

    assert ranked[0]["candidate_id"] == "CAND_002"
    assert ranked[0]["match_score"] == 100.0

    assert ranked[1]["candidate_id"] == "CAND_001"
    assert ranked[1]["match_score"] == 80.0


def test_rank_candidates_without_gaps_first():

    candidates = [
        make_candidate(
            "CAND_001",
            ["React", "Docker", "TypeScript"]
        ),
        make_candidate(
            "CAND_002",
            ["React", "Python"]
        )
    ]

    requirements = {
        "mandatory_skills": ["React", "Python"],
        "preferred_skills": ["Docker", "TypeScript"]
    }

    ranked = rank_candidates(
        candidates,
        requirements
    )

    assert ranked[0]["candidate_id"] == "CAND_002"
    assert ranked[0]["gaps"] == []
    assert ranked[1]["gaps"]


def test_rank_retrieval_score_tiebreaker():

    candidates = [
        make_candidate(
            "CAND_001",
            ["React"],
            rrf_score=0.01
        ),
        make_candidate(
            "CAND_002",
            ["React"],
            rrf_score=0.03
        )
    ]

    ranked = rank_candidates(
        candidates,
        {"mandatory_skills": ["React"]}
    )

    assert ranked[0]["candidate_id"] == "CAND_002"
    assert ranked[0]["retrieval_score"] == 0.03


def test_rank_candidate_id_tiebreaker():

    candidates = [
        make_candidate("CAND_003", ["React"]),
        make_candidate("CAND_001", ["React"]),
        make_candidate("CAND_002", ["React"])
    ]

    ranked = rank_candidates(
        candidates,
        {"mandatory_skills": ["React"]}
    )

    assert [
        candidate["candidate_id"]
        for candidate in ranked
    ] == [
        "CAND_001",
        "CAND_002",
        "CAND_003"
    ]


def test_rank_sequential_numbers():

    candidates = [
        make_candidate("CAND_001", ["React"]),
        make_candidate("CAND_002", ["React"]),
        make_candidate("CAND_003", ["React"])
    ]

    ranked = rank_candidates(
        candidates,
        {"mandatory_skills": ["React"]}
    )

    assert [
        candidate["rank"]
        for candidate in ranked
    ] == [1, 2, 3]


def test_rank_empty_candidates():

    assert rank_candidates(
        [],
        {"mandatory_skills": ["React"]}
    ) == []


def test_rank_without_requirements():

    candidates = [
        make_candidate("CAND_001", ["React"]),
        make_candidate("CAND_002", ["Python"])
    ]

    ranked = rank_candidates(
        candidates,
        {}
    )

    assert len(ranked) == 2

    for candidate in ranked:

        assert candidate["match_score"] is None

        assert candidate["screening_status"] == (
            "Requires human verification"
        )
