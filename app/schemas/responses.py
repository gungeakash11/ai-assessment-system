"""
responses.py
------------
Pydantic response models for the FastAPI API endpoints.

These models define the structured shape of data returned by the API.
They are separate from Gemini-specific schemas (defined in main.py and agents/)
to maintain a clean separation of concerns.
"""

from pydantic import BaseModel, Field
from typing import List, Dict, Any


class AssessmentSessionResponse(BaseModel):
    """
    Response returned by POST /upload_resume.

    Contains the session ID needed for subsequent interview calls,
    plus the AI-extracted skills and generated exam plan.
    """
    session_id: str = Field(description="Unique session identifier — use this in all /interview/{session_id} calls")
    extracted_skills: List[str] = Field(description="Technical skills extracted from the uploaded resume")
    exam_plan: List[Dict[str, Any]] = Field(
        description="Ordered list of exam modules, each with skill_tag, difficulty, and topic_focus"
    )
