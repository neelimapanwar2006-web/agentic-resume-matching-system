
"""
Generate 100 synthetic candidate resumes.

Formats:
- 40 TXT
- 30 PDF
- 30 DOCX

All candidates are fictional and created for testing.
"""

import random
import json

from docx import Document
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from xml.sax.saxutils import escape

from config import Config


random.seed(42)

ROLE_PROFILES = {
    "Frontend Developer": {
        "count": 20,
        "skills": [
            "React", "JavaScript", "TypeScript",
            "HTML", "CSS", "Redux", "Next.js",
            "REST API", "Jest", "Git"
        ]
    },
    "Backend Developer": {
        "count": 20,
        "skills": [
            "Python", "Django", "FastAPI",
            "Flask", "PostgreSQL", "REST API",
            "Docker", "Redis", "AWS", "Git"
        ]
    },
    "Full Stack Developer": {
        "count": 15,
        "skills": [
            "React", "JavaScript", "Python",
            "Django", "Node.js", "MongoDB",
            "PostgreSQL", "Docker", "REST API",
            "TypeScript"
        ]
    },
    "AI/ML Engineer": {
        "count": 15,
        "skills": [
            "Python", "Machine Learning", "PyTorch",
            "TensorFlow", "LangChain", "LangGraph",
            "RAG", "LLM", "FAISS", "FastAPI"
        ]
    },
    "Data Scientist": {
        "count": 10,
        "skills": [
            "Python", "SQL", "Pandas", "NumPy",
            "Scikit-learn", "Statistics", "XGBoost",
            "Power BI", "Machine Learning", "Tableau"
        ]
    },
    "Data Engineer": {
        "count": 10,
        "skills": [
            "Python", "SQL", "Apache Spark",
            "Databricks", "Airflow", "Kafka",
            "Azure", "AWS", "ETL", "Snowflake"
        ]
    },
    "DevOps Engineer": {
        "count": 10,
        "skills": [
            "Docker", "Kubernetes", "AWS",
            "Azure", "Terraform", "Jenkins",
            "Linux", "Git", "CI/CD", "Python"
        ]
    }
}

FIRST_NAMES = [
    "Aarav", "Mira", "Rohan", "Ananya",
    "Arjun", "Priya", "Kabir", "Isha",
    "Rahul", "Neha"
]

LAST_NAMES = [
    "Sharma", "Shah", "Patel", "Das",
    "Rao", "Mehta", "Verma", "Kapoor",
    "Singh", "Gupta"
]

EDUCATION = [
    "B.Tech Computer Science",
    "B.Tech Information Technology",
    "M.Tech Computer Science",
    "Master of Computer Applications",
    "B.Sc Computer Science",
    "M.Sc Data Science"
]


def create_candidate(candidate_id, name, role, skills):
    """Create a fictional candidate profile."""

    experience = random.randint(0, 12)

    selected_skills = random.sample(
        skills,
        random.randint(4, len(skills))
    )

    return {
        "candidate_id": candidate_id,
        "name": name,
        "role": role,
        "experience_years": experience,
        "skills": selected_skills,
        "education": random.choice(EDUCATION),
        "company": f"Fictional Tech Company {random.randint(1, 20)}",
        "projects": [
            f"Developed a prototype using {selected_skills[0]}.",
            f"Implemented application features using {selected_skills[1]}.",
            f"Tested and documented solutions using {selected_skills[2]}."
        ],
        "certifications": [
            f"Synthetic training credential in {selected_skills[0]}"
        ],
        "synthetic": True
    }


def format_resume(candidate):
    """Convert candidate information into resume text."""

    projects = "\n".join(
        f"- {project}" for project in candidate["projects"]
    )

    certifications = "\n".join(
        f"- {item}" for item in candidate["certifications"]
    )

    if candidate["experience_years"] == 0:
        work = "Entry-level candidate with academic project experience."
    else:
        work = (
            f'{candidate["role"]} at {candidate["company"]}\n'
            f'Total professional experience: '
            f'{candidate["experience_years"]} years.'
        )

    return f"""SYNTHETIC RESUME - FOR TESTING ONLY

Candidate ID: {candidate['candidate_id']}
Name: {candidate['name']}
Target Role: {candidate['role']}

# Professional Summary
{candidate['role']} with {candidate['experience_years']} years of professional experience.

# Technical Skills
{', '.join(candidate['skills'])}

# Work Experience
{work}

# Education
{candidate['education']}

# Projects
{projects}

# Certifications
{certifications}
"""


def save_txt(path, content):
    """Save resume as a TXT file."""

    path.write_text(content, encoding="utf-8")


def save_docx(path, content):
    """Save resume as a Word document."""

    document = Document()

    for line in content.splitlines():

        if line.startswith("# "):
            document.add_heading(line[2:], level=2)
        elif line.strip():
            document.add_paragraph(line)

    document.save(str(path))


def save_pdf(path, content):
    """Save resume as a PDF document."""

    styles = getSampleStyleSheet()
    elements = []

    for line in content.splitlines():

        if line.startswith("# "):
            elements.append(
                Paragraph(escape(line[2:]), styles["Heading2"])
            )

        elif line.strip():
            elements.append(
                Paragraph(escape(line), styles["BodyText"])
            )

        else:
            elements.append(Spacer(1, 6))

    document = SimpleDocTemplate(str(path))
    document.build(elements)


def generate_dataset():
    """Generate 100 fictional candidate resumes."""

    resume_dir = Config.RESUME_DIR
    resume_dir.mkdir(parents=True, exist_ok=True)

    existing = [
        path for path in resume_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in {".txt", ".pdf", ".docx"}
    ]

    if existing:
        raise RuntimeError(
            "Resume directory is not empty. "
            "Check existing files before generating the dataset."
        )

    names = [
        f"{first} {last}"
        for first in FIRST_NAMES
        for last in LAST_NAMES
    ]

    random.shuffle(names)

    formats = (
        ["txt"] * 40
        + ["pdf"] * 30
        + ["docx"] * 30
    )

    random.shuffle(formats)

    candidates = []
    candidate_number = 1

    for role, profile in ROLE_PROFILES.items():

        for _ in range(profile["count"]):

            candidate_id = f"CAND_{candidate_number:03d}"

            candidate = create_candidate(
                candidate_id,
                names[candidate_number - 1],
                role,
                profile["skills"]
            )

            extension = formats[candidate_number - 1]

            filename = f"{candidate_id}.{extension}"
            path = resume_dir / filename

            content = format_resume(candidate)

            if extension == "txt":
                save_txt(path, content)

            elif extension == "docx":
                save_docx(path, content)

            elif extension == "pdf":
                save_pdf(path, content)

            candidate["filename"] = filename

            candidates.append(candidate)

            print(f"Generated: {filename} | {role}")

            candidate_number += 1

    metadata_path = resume_dir.parent / "candidate_metadata.json"

    metadata_path.write_text(
        json.dumps(candidates, indent=4),
        encoding="utf-8"
    )

    print("\n" + "=" * 50)
    print("DATASET GENERATION COMPLETE")
    print("=" * 50)
    print(f"Total candidates: {len(candidates)}")
    print("TXT resumes: 40")
    print("PDF resumes: 30")
    print("DOCX resumes: 30")
    print(f"Resume directory: {resume_dir}")
    print(f"Metadata file: {metadata_path}")


if __name__ == "__main__":
    generate_dataset()
