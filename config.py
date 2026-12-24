
"""
Central configuration for the Agentic Resume Matching System.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Project root directory
BASE_DIR = Path(__file__).resolve().parent

# Load environment variables
load_dotenv(BASE_DIR / ".env")


class Config:
    """Application configuration settings."""

    # LLM configuration
    LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")
    OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
    OLLAMA_BASE_URL = os.getenv(
        "OLLAMA_BASE_URL", "http://localhost:11434"
    )
    LLM_TEMPERATURE = float(
        os.getenv("LLM_TEMPERATURE", "0")
    )

    # Optional OpenAI configuration
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    # Embedding configuration
    EMBEDDING_MODEL = os.getenv(
        "EMBEDDING_MODEL",
        "sentence-transformers/all-MiniLM-L6-v2"
    )
    EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE", "cpu")

    # Directory configuration
    RESUME_DIR = BASE_DIR / os.getenv(
        "RESUME_DIR", "data/resumes"
    )
    JD_DIR = BASE_DIR / os.getenv(
        "JD_DIR", "data/job_descriptions"
    )
    VECTOR_STORE_DIR = BASE_DIR / os.getenv(
        "VECTOR_STORE_DIR", "vector_store"
    )
    REPORT_DIR = BASE_DIR / os.getenv(
        "REPORT_DIR", "reports"
    )

    # Screening configuration
    INITIAL_TOP_K = int(os.getenv("INITIAL_TOP_K", "10"))
    FINAL_TOP_K = int(os.getenv("FINAL_TOP_K", "3"))

    # RAG configuration
    CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
    CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))

    # Logging configuration
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

    @classmethod
    def create_directories(cls):
        """Create required directories if they do not exist."""

        directories = [
            cls.RESUME_DIR,
            cls.JD_DIR,
            cls.VECTOR_STORE_DIR,
            cls.REPORT_DIR,
        ]

        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)


# Initialize required directories
Config.create_directories()
