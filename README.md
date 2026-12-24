
# Agentic Resume Matching System

An AI-powered conversational resume screening assistant built using LangGraph, LangChain, RAG, Ollama and Streamlit.

Developed as part of the Airtribe AI Software Engineer Program.

## Project Overview

The system helps recruiters screen resumes against job requirements, rank candidates, compare profiles, refine requirements conversationally and generate detailed screening reports.

All screening recommendations require human review. The system does not make final employment decisions.

## Key Features

- LangGraph-based agentic workflow
- Conversational job requirement extraction
- Hybrid resume retrieval using FAISS, BM25 and Reciprocal Rank Fusion
- Multi-round candidate screening
- Structured candidate scoring and ranking
- Candidate comparison
- Ranking explanations
- Dynamic requirement refinement and reranking
- Candidate-specific interview question generation
- Human shortlist approval
- Conversation state management
- Markdown report generation
- Streamlit and CLI interfaces
- Structured file system tools

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python 3.13 |
| Agent orchestration | LangGraph |
| LLM framework | LangChain |
| Local LLM | Ollama - Qwen 2.5 7B |
| Embeddings | all-MiniLM-L6-v2 |
| Vector search | FAISS |
| Keyword search | BM25 |
| Data validation | Pydantic |
| User interface | Streamlit |
| Testing | Pytest |
| Coverage | Pytest-cov |

## System Architecture

```mermaid
flowchart TD
    A([START]) --> B[Detect Intent]
    B --> C[Parse Job Description]
    C --> D[Extract Requirements]
    D --> E[Search Resumes]
    E --> F[Rank Candidates]
    F --> G[Generate Report]
    G --> H[Human Feedback]
    H --> Z([END])

    B --> I[Refine Requirements]
    I -->|Valid refinement| E
    I -->|Clarification required| Z

    B --> J[Compare Candidates]
    B --> K[Explain Ranking]
    B --> L[Generate Interview Questions]
    B --> M[Approve Shortlist]
    B --> N[General Query]

    J --> Z
    K --> Z
    L --> Z
    M --> Z
    N --> Z

    B -. Error .-> Z
    C -. Error .-> Z
    D -. Error .-> Z
    E -. Error .-> Z
    F -. Error .-> Z
    G -. Error .-> Z
    I -. Error .-> Z
```

Each conversation turn executes the relevant graph path.
LangGraph checkpointing maintains state across turns within a running process.

## Multi-Round Screening

### Round 1: Initial Screening

- Retrieve and assess up to 100 candidate resumes.
- Rank candidates against structured job requirements.
- Select the top 10 candidates for detailed analysis.

### Round 2: Deep Candidate Analysis

- Evaluate documented mandatory skills.
- Evaluate preferred skills.
- Assess professional experience.
- Identify strengths, gaps and verification requirements.
- Generate improvement suggestions.

### Round 3: Final Shortlist

- Select up to three eligible candidates.
- Generate detailed screening recommendations.
- Request explicit human approval for progression.

## Candidate Scoring Methodology

| Criterion | Weight |
|---|---:|
| Mandatory skills | 60% |
| Professional experience | 25% |
| Preferred skills | 15% |

Weights are normalized when criteria are unspecified.

Candidates with documented requirement gaps are ranked after candidates without documented gaps.

Scores represent documented requirement alignment, not hiring probabilities.

Education, certifications, role alignment and other unassessed requirements may require manual verification.

## Dataset

The project uses 100 synthetic candidate resumes.

| File format | Count |
|---|---:|
| TXT | 40 |
| PDF | 30 |
| DOCX | 30 |
| Total | 100 |

Candidate profiles cover frontend, backend, full-stack, AI/ML, data science, data engineering and DevOps roles.

All resumes are fictional and intended for testing.

## Project Structure

```text
agentic-resume-matching-system/
├── app.py
├── cli.py
├── matching_agent.py
├── agent_state.py
├── conversation_manager.py
├── candidate_scoring.py
├── rag_pipeline.py
├── llm_service.py
├── config.py
├── generate_dataset.py
├── demo_conversation.py
├── tools/
│   ├── __init__.py
│   ├── file_tools.py
│   ├── matching_tools.py
│   └── rag_tools.py
├── data/
│   ├── resumes/
│   └── job_descriptions/
├── docs/
├── reports/
├── vector_store/
├── tests/
│   ├── test_dataset.py
│   ├── test_tools.py
│   ├── test_candidate_scoring.py
│   ├── test_rag_pipeline.py
│   ├── test_matching_agent.py
│   └── test_conversations.py
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation

### 1. Create a virtual environment

```powershell
python -m venv .venv
```

### 2. Activate the environment

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 4. Configure environment variables

```powershell
Copy-Item .env.example .env
```

Configure the environment file for the selected model provider.

### 5. Configure Ollama

Install Ollama and download the local model.

```powershell
ollama pull qwen2.5:7b
```

Ensure the Ollama service is running.

## Running the Application

### Streamlit Interface

```powershell
python -m streamlit run app.py
```

Open the local URL displayed in the terminal.

### Command Line Interface

```powershell
python cli.py
```

### Conversation Demonstration

```powershell
python demo_conversation.py
```

## Example Conversation Flows

### Flow 1: Initial Candidate Search

User:

Find Frontend Developers with React, JavaScript and REST API as mandatory skills, TypeScript and Docker as preferred skills, and at least 3 years of professional experience.

Expected behavior:

- Extract structured job requirements.
- Retrieve 100 resumes from the supplied dataset.
- Analyze the top 10 candidates.
- Generate a shortlist of up to three candidates.
- Generate a screening report.

### Flow 2: Candidate Comparison

User:

Compare the top 3 matches side by side.

Expected behavior:

- Resolve the top three ranked candidates.
- Compare experience, skills, scores, strengths and gaps.

### Flow 3: Ranking Explanation

User:

Why did CAND_041 rank higher than CAND_047?

Expected behavior:

- Explain the ranking using documented scoring criteria.
- Explain retrieval relevance or other tie-breaking criteria where applicable.

Candidate IDs depend on the current ranking.

### Flow 4: Requirement Refinement

User:

Make Docker mandatory and increase minimum experience to 5 years.

Expected behavior:

- Update mandatory and preferred skills.
- Update the minimum experience requirement.
- Track requirement changes.
- Rerun retrieval and ranking.
- Generate an updated report and shortlist.

### Flow 5: Interview Questions

User:

Generate interview questions for CAND_041.

Expected behavior:

- Generate eight candidate-specific interview questions.
- Include difficulty, purpose, evidence and expected answer points.
- Require human interviewer review.

### Flow 6: Human Approval

User:

Approve the shortlist.

Expected behavior:

- Validate explicit approval.
- Approve eligible shortlisted candidates for the next recruitment stage.
- Preserve the requirement for human employment decisions.

## Automated Testing

Run the complete test suite:

```powershell
python -m pytest tests -q
```

Verified test results:

| Test suite | Passed |
|---|---:|
| Dataset | 5 |
| Tools | 65 |
| Candidate scoring | 69 |
| RAG pipeline | 69 |
| Matching agent | 299 |
| Conversation manager | 50 |
| Total | 557 |

All 557 tests passed.

## Code Coverage

```powershell
python -m pytest tests -q --cov=matching_agent --cov=agent_state --cov=conversation_manager --cov=candidate_scoring --cov=rag_pipeline --cov=tools --cov-report=term-missing --cov-report=html
```

Verified coverage results:

| Module | Coverage |
|---|---:|
| Matching agent | 98% |
| File system tools | 95% |
| Candidate scoring | 92% |
| Agent state | 87% |
| RAG pipeline | 87% |
| Matching tools | 82% |
| RAG tools | 75% |
| Conversation manager | 50% |
| Overall | 89% |

Coverage applies to the selected modules, not the entire application.

## Security and Responsible AI

- Workspace path traversal protection.
- File extension validation.
- File writing restricted to the reports directory.
- Environment secrets excluded through Git ignore rules.
- Explicit human shortlist approval.
- Synthetic candidate data used for development.
- Evidence-based screening recommendations.
- Human verification of missing or unassessed requirements.

## Known Limitations

- LLM outputs may vary between executions.
- Some automated tests use mocked model responses.
- Requirement preservation depends partly on LLM instruction following.
- Conversation checkpoints are stored in memory.
- File reading is restricted to the project workspace but not exclusively to resume directories.
- The application is an educational prototype and has not undergone a production security audit.
- Streamlit is manually tested and is not included in the reported coverage.
- Final recruitment decisions must be made by authorized human reviewers.

## Future Enhancements

- Persistent conversation storage.
- Authentication and role-based access control.
- Stronger document-level access restrictions.
- Expanded evaluation of retrieval and model accuracy.
- Deployment and monitoring.

## Author

Developed as part of the Airtribe AI Software Engineer Program.
