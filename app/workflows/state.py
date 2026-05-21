"""
state.py
--------
TypedDict definition for the LangGraph AssessmentState.

This shared state object is passed between graph nodes during the AI pipeline
(resume extraction → exam planning). All keys are typed explicitly for clarity
and IDE support.
"""

from typing import TypedDict, List, Dict, Any, Optional


class AssessmentState(TypedDict):
    """
    Shared state that flows through the LangGraph assessment pipeline.

    Fields are progressively populated as graph nodes execute:
      - Initialized before graph.invoke(): session_id, user_id, resume_text
      - Set by process_resume node:        extracted_skills, experience_level
      - Set by plan_exam node:             exam_plan, current_question_index, questions_pool
    """

    # Session identifiers (set before invoking the graph)
    session_id: str
    user_id: str

    # --- Resume Parsing (set by process_resume node) ---
    resume_text: str
    extracted_skills: List[str]
    experience_level: str  # e.g. "Junior", "Mid-level", "Senior", "Lead"

    # --- Exam Planning (set by plan_exam node) ---
    # Each dict has keys: skill_tag, difficulty, topic_focus
    exam_plan: List[Dict[str, Any]]

    # --- Session State (populated after graph; managed by REST endpoints) ---
    current_question_index: int
    questions_pool: List[Dict[str, Any]]  # Reserved for future in-memory use

    # --- Final Output ---
    responses: List[Dict[str, Any]]
    final_report: Optional[Dict[str, Any]]
