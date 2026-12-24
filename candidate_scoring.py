
"""
Candidate evidence extraction and scoring.

Extracts factual information directly from resumes.
Does not use synthetic metadata for candidate ranking.
"""

import re

from pydantic import BaseModel, Field


class CandidateProfile(BaseModel):
    """Structured candidate information."""

    candidate_id: str

    name: str = ""

    role: str = ""

    experience_years: float | None = Field(
        default=None,
        ge=0
    )

    skills: list[str] = Field(
        default_factory=list
    )

    education: str = ""

    projects: list[str] = Field(
        default_factory=list
    )

    certifications: list[str] = Field(
        default_factory=list
    )

    filename: str = ""

    resume_content: str = ""


SECTION_NAMES = [
    "Professional Summary",
    "Technical Skills",
    "Work Experience",
    "Education",
    "Projects",
    "Certifications"
]


def extract_field(content, field_name):
    """Extract a labelled resume field."""

    pattern = (
        rf"^{re.escape(field_name)}:"
        rf"[ \t]*(.+)$"
    )

    match = re.search(
        pattern,
        content,
        flags=re.MULTILINE | re.IGNORECASE
    )

    return match.group(1).strip() if match else ""


def extract_section(content, section_name):
    """Extract content between resume section headings."""

    lines = content.splitlines()

    collected = []
    collecting = False

    for line in lines:

        normalized = line.strip().lstrip("#").strip()

        if normalized.casefold() == section_name.casefold():

            collecting = True
            continue

        if collecting:

            if normalized.casefold() in {
                name.casefold()
                for name in SECTION_NAMES
            }:
                break

            if normalized:
                collected.append(line.strip())

    return "\n".join(collected)


def extract_experience(content):
    """Extract documented total professional experience."""

    patterns = [
        r"Total professional experience:\s*(\d+(?:\.\d+)?)\s*years?",
        r"(\d+(?:\.\d+)?)\s*years?\s+of professional experience"
    ]

    for pattern in patterns:

        match = re.search(
            pattern,
            content,
            flags=re.IGNORECASE
        )

        if match:
            return float(match.group(1))

    return None


def extract_candidate_profile(
    content: str,
    filename: str = ""
) -> CandidateProfile:
    """Extract structured evidence from resume text."""

    if not content.strip():
        raise ValueError("Resume content cannot be empty.")

    candidate_id = extract_field(
        content,
        "Candidate ID"
    )

    if not candidate_id:
        raise ValueError("Candidate ID is missing.")

    skills_section = extract_section(
        content,
        "Technical Skills"
    )

    skills = [
        skill.strip()
        for skill in skills_section.split(",")
        if skill.strip()
    ]

    projects_section = extract_section(
        content,
        "Projects"
    )

    projects = [
        line.lstrip("- ").strip()
        for line in projects_section.splitlines()
        if line.strip()
    ]

    certifications_section = extract_section(
        content,
        "Certifications"
    )

    certifications = [
        line.lstrip("- ").strip()
        for line in certifications_section.splitlines()
        if line.strip()
    ]

    return CandidateProfile(
        candidate_id=candidate_id,
        name=extract_field(content, "Name"),
        role=extract_field(content, "Target Role"),
        experience_years=extract_experience(content),
        skills=skills,
        education=extract_section(
            content,
            "Education"
        ),
        projects=projects,
        certifications=certifications,
        filename=filename,
        resume_content=content
    )


if __name__ == "__main__":

    import json

    from config import Config
    from tools.file_tools import read_file, list_files

    files = list_files(str(Config.RESUME_DIR))

    if not files:
        raise RuntimeError("No resumes found.")

    sample = files[0]

    result = read_file(sample["filepath"])

    if not result["success"]:
        raise RuntimeError(result["error"])

    profile = extract_candidate_profile(
        content=result["content"],
        filename=sample["name"]
    )

    print("\nCANDIDATE EVIDENCE EXTRACTION")
    print("=" * 60)

    print(json.dumps(
        profile.model_dump(
            exclude={"resume_content"}
        ),
        indent=4
    ))

# --------------------------------------------------
# CANDIDATE SCORING AND RANKING
# --------------------------------------------------

SKILL_ALIASES = {
    "react.js": "react",
    "reactjs": "react",
    "js": "javascript",
    "ts": "typescript",
    "rest apis": "rest api",
    "restful api": "rest api",
    "restful apis": "rest api",
    "postgres": "postgresql",
    "sklearn": "scikit-learn",
    "amazon web services": "aws",
    "microsoft azure": "azure",
    "k8s": "kubernetes",
    "nodejs": "node.js"
}


def normalize_skill(skill):
    """Normalize common technical skill aliases."""

    normalized = " ".join(
        skill.strip().casefold().split()
    )

    return SKILL_ALIASES.get(
        normalized,
        normalized
    )


def unique_requirements(items):
    """Remove duplicate requirements."""

    unique = {}

    for item in items:

        key = normalize_skill(item)

        if key:
            unique.setdefault(key, item)

    return unique


def score_candidate(
    profile: CandidateProfile,
    requirements: dict
) -> dict:
    """Evaluate documented job requirement alignment."""

    candidate_skills = {
        normalize_skill(skill)
        for skill in profile.skills
    }

    mandatory = unique_requirements(
        requirements.get("mandatory_skills", [])
    )

    preferred = unique_requirements(
        requirements.get("preferred_skills", [])
    )

    # Avoid counting mandatory skills twice.
    preferred = {
        key: value
        for key, value in preferred.items()
        if key not in mandatory
    }

    matched_mandatory = [
        value
        for key, value in mandatory.items()
        if key in candidate_skills
    ]

    missing_mandatory = [
        value
        for key, value in mandatory.items()
        if key not in candidate_skills
    ]

    matched_preferred = [
        value
        for key, value in preferred.items()
        if key in candidate_skills
    ]

    missing_preferred = [
        value
        for key, value in preferred.items()
        if key not in candidate_skills
    ]

    strengths = []
    gaps = []
    review_items = []

    earned_points = 0.0
    applicable_points = 0.0

    breakdown = {}

    # ----------------------------------------------
    # 1. Mandatory skills: 60 points
    # ----------------------------------------------

    if mandatory:

        mandatory_score = (
            len(matched_mandatory)
            / len(mandatory)
        ) * 60

        earned_points += mandatory_score
        applicable_points += 60

        breakdown["mandatory_skills"] = round(
            mandatory_score, 2
        )

    if matched_mandatory:

        strengths.append(
            "Documented mandatory skills: "
            + ", ".join(matched_mandatory)
        )

    if missing_mandatory:

        gaps.append(
            "Mandatory skills not documented: "
            + ", ".join(missing_mandatory)
        )

    # ----------------------------------------------
    # 2. Professional experience: 25 points
    # ----------------------------------------------

    minimum = requirements.get(
        "min_experience_years"
    )

    maximum = requirements.get(
        "max_experience_years"
    )

    experience = profile.experience_years

    if (
        minimum is not None
        and maximum is not None
        and maximum < minimum
    ):
        raise ValueError("Invalid experience range.")

    experience_status = "not_required"

    if minimum is not None or maximum is not None:

        applicable_points += 25
        experience_score = 0.0

        if experience is None:

            experience_status = "unknown"

            review_items.append(
                "Professional experience requires verification."
            )

        elif minimum is not None and experience < minimum:

            experience_status = "below_minimum"

            experience_score = (
                experience / minimum
            ) * 25

            gaps.append(
                f"Documented experience: {experience:g} years; "
                f"required minimum: {minimum:g} years."
            )

        elif maximum is not None and experience > maximum:

            experience_status = "above_maximum"

            experience_score = 25.0

            review_items.append(
                "Experience exceeds the stated maximum; "
                "confirm whether the limit is job-related."
            )

        else:

            experience_status = "meets_requirement"
            experience_score = 25.0

            strengths.append(
                f"Meets experience requirement: "
                f"{experience:g} years."
            )

        earned_points += experience_score

        breakdown["experience"] = round(
            experience_score, 2
        )

    # ----------------------------------------------
    # 3. Preferred skills: 15 points
    # ----------------------------------------------

    if preferred:

        preferred_score = (
            len(matched_preferred)
            / len(preferred)
        ) * 15

        earned_points += preferred_score
        applicable_points += 15

        breakdown["preferred_skills"] = round(
            preferred_score, 2
        )

    if matched_preferred:

        strengths.append(
            "Documented preferred skills: "
            + ", ".join(matched_preferred)
        )
        # ----------------------------------------------
    # Job-role alignment: manual verification
    # ----------------------------------------------

    required_role = (requirements.get("job_title") or "").strip()
    candidate_role = (profile.role or "").strip()

    if required_role:

        if not candidate_role:

            review_items.append(
                f"Verify candidate's role alignment with "
                f"{required_role}."
            )

        elif candidate_role.casefold() == required_role.casefold():

            strengths.append(
                f"Documented role matches requested role: "
                f"{required_role}."
            )

        else:

            review_items.append(
                f"Requested role: {required_role}; "
                f"documented role: {candidate_role}. "
                "Verify relevant responsibilities and "
                "transferable experience."
            )    

    # ----------------------------------------------
    # 4. Other requirements: manual verification
    # ----------------------------------------------

    for field in [
        "education",
        "certifications",
        "responsibilities",
        "additional_requirements"
    ]:

        for requirement in requirements.get(field, []):

            review_items.append(
                f"Verify {field}: {requirement}"
            )

    # ----------------------------------------------
    # 5. Normalize applicable scoring weights
    # ----------------------------------------------

    if applicable_points:

        final_score = round(
            earned_points / applicable_points * 100,
            2
        )

    else:

        final_score = None

    # ----------------------------------------------
    # 6. Generate screening status
    # ----------------------------------------------

    if gaps:

        screening_status = "Documented requirement gaps"

    elif review_items or final_score is None:

        screening_status = "Requires human verification"

    else:

        screening_status = "Meets assessed requirements"

    return {
        "candidate_id": profile.candidate_id,
        "name": profile.name,
        "role": profile.role,
        "filename": profile.filename,
        "experience_years": experience,
        "skills": profile.skills,
        "match_score": final_score,
        "score_breakdown": breakdown,
        "matched_mandatory": matched_mandatory,
        "missing_mandatory": missing_mandatory,
        "matched_preferred": matched_preferred,
        "missing_preferred": missing_preferred,
        "experience_status": experience_status,
        "strengths": strengths,
        "gaps": gaps,
        "review_items": review_items,
        "screening_status": screening_status
    }


def rank_candidates(
    candidates: list,
    requirements: dict
) -> list:
    """Rank retrieved candidates by requirement alignment."""

    ranked = []

    for candidate in candidates:

        profile = extract_candidate_profile(
            content=candidate["content"],
            filename=candidate.get("filename", "")
        )

        result = score_candidate(
            profile,
            requirements
        )

        result["retrieval_score"] = candidate.get(
            "rrf_score", 0.0
        )

        ranked.append(result)

    ranked.sort(
        key=lambda item: (
            bool(item["gaps"]),
            item["match_score"] is None,
            -(item["match_score"] or 0),
            -item["retrieval_score"],
            item["candidate_id"]
        )
    )

    for rank, candidate in enumerate(ranked, start=1):

        candidate["rank"] = rank

    return ranked
