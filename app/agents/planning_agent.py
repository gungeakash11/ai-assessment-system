"""
planning_agent.py
-----------------
Gemini-powered agent for formulating a tailored technical exam plan.

Given a candidate's extracted skills and experience level, this agent uses Gemini
to produce a structured exam plan containing 3-5 modules. Each module specifies:
  - skill_tag:   The technical skill to assess
  - difficulty:  Target difficulty level (Beginner / Intermediate / Advanced / Expert)
  - topic_focus: A specific sub-topic to focus the interview question on

The raw JSON schema (instead of a Pydantic response_schema) is used here to avoid
Gemini's additionalProperties restriction on nested dicts.
"""

import os
from google import genai
from pydantic import BaseModel, Field
from typing import List

from app.utils import call_gemini_with_retry


class ExamModule(BaseModel):
    """A single module within the exam plan, targeting one skill area."""
    skill_tag: str = Field(
        description="The core technical skill to assess (e.g., Python, React, System Design)"
    )
    difficulty: str = Field(
        description="Target difficulty based on seniority: Beginner, Intermediate, Advanced, or Expert"
    )
    topic_focus: str = Field(
        description="Specific sub-topic within the skill to focus the question on"
    )


class ExamPlan(BaseModel):
    """The complete exam plan consisting of multiple assessment modules."""
    modules: List[ExamModule] = Field(
        description="3-5 exam modules tailored to the candidate's skills and seniority"
    )


# Explicit JSON schema avoids Gemini's additionalProperties restriction on Pydantic dicts
_EXAM_PLAN_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "modules": {
            "type": "ARRAY",
            "description": "List of exam modules tailored to the candidate",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "skill_tag": {
                        "type": "STRING",
                        "description": "The core technical skill to assess",
                    },
                    "difficulty": {
                        "type": "STRING",
                        "description": "Difficulty level: Beginner, Intermediate, Advanced, or Expert",
                    },
                    "topic_focus": {
                        "type": "STRING",
                        "description": "Specific sub-topic to focus the question on",
                    },
                },
                "required": ["skill_tag", "difficulty", "topic_focus"],
            },
        }
    },
    "required": ["modules"],
}


def formulate_exam_plan(skills: List[str], experience_level: str) -> ExamPlan:
    """
    Generate a tailored technical exam plan using Gemini.

    Args:
        skills:           List of technical skills extracted from the candidate's resume.
        experience_level: Seniority tier string (e.g., "Senior").

    Returns:
        ExamPlan object containing a list of ExamModule instances.

    Raises:
        Exception: Propagates any Gemini API errors after retry exhaustion.
    """
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

    prompt = (
        f"Based on the following technical skills: {skills}\n"
        f"and the candidate's experience level: {experience_level},\n"
        f"formulate a targeted technical interview plan with exactly 3 to 5 modules.\n"
        f"Each module must target a different skill area and set an appropriate difficulty."
    )

    response = call_gemini_with_retry(
        client.models.generate_content,
        model="gemini-2.5-flash",
        contents=prompt,
        config=genai.types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=_EXAM_PLAN_SCHEMA,
        ),
    )

    return ExamPlan.model_validate_json(response.text)
