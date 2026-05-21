"""
resume_agent.py
---------------
Gemini-powered agent for parsing resumes and extracting structured information.

Responsibilities:
  - Extract a list of core technical skills from raw resume text.
  - Estimate the candidate's seniority tier (Junior / Mid-level / Senior / Lead).

Uses Gemini's structured JSON output mode to ensure reliable, typed responses.
"""

import os
from google import genai
from pydantic import BaseModel, Field
from typing import List

from app.utils import call_gemini_with_retry


class ExtractedSkills(BaseModel):
    """Structured output from the resume parsing agent."""
    skills: List[str] = Field(
        description="List of core technical skills extracted from the resume (e.g. Python, React, Docker)"
    )
    experience_level: str = Field(
        description="Estimated seniority tier: Junior, Mid-level, Senior, or Lead"
    )


def extract_resume_info(resume_text: str) -> ExtractedSkills:
    """
    Parse a resume and extract technical competencies and seniority level.

    Args:
        resume_text: Raw plain-text content of the candidate's resume.

    Returns:
        ExtractedSkills object with `skills` list and `experience_level` string.

    Raises:
        Exception: Propagates any Gemini API errors after retry exhaustion.
    """
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

    prompt = (
        "Analyze the following resume and extract:\n"
        "1. A comprehensive list of core technical skills and technologies.\n"
        "2. An estimated seniority tier based on years of experience and responsibilities.\n\n"
        f"Resume:\n{resume_text}"
    )

    response = call_gemini_with_retry(
        client.models.generate_content,
        model="gemini-2.5-flash",
        contents=prompt,
        config=genai.types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=ExtractedSkills,
        ),
    )

    return ExtractedSkills.model_validate_json(response.text)
