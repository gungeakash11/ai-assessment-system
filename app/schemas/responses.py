from pydantic import BaseModel
from typing import List, Optional, Dict, Any

class ResumeUploadRequest(BaseModel):
    resume_text: str

class AssessmentSessionResponse(BaseModel):
    session_id: str
    extracted_skills: List[str]
    exam_plan: List[Dict[str, Any]]

class CandidateAnswerRequest(BaseModel):
    session_id: str
    question_id: str
    answer: str

class QuestionResponse(BaseModel):
    question_id: str
    question_text: str
    skill_tag: str

class EvaluationResponse(BaseModel):
    score: int
    feedback: str
