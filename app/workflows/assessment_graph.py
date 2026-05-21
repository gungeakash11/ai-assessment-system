"""
assessment_graph.py
-------------------
LangGraph orchestration pipeline for the technical assessment system.

Graph structure (linear, 2-node DAG):
  [process_resume] --> [plan_exam] --> END

  - process_resume: Calls the resume agent to extract skills and experience level.
  - plan_exam:      Calls the planning agent to generate a structured exam plan.

The graph is compiled once at application startup and reused across all requests.
"""

from langgraph.graph import StateGraph, END

from app.workflows.state import AssessmentState
from app.agents.resume_agent import extract_resume_info
from app.agents.planning_agent import formulate_exam_plan


def process_resume_node(state: AssessmentState) -> dict:
    """
    Node 1: Extract technical skills and experience level from the resume text.

    Calls the Gemini-powered resume agent and updates the shared state with
    the parsed skills list and seniority tier.
    """
    extracted = extract_resume_info(state["resume_text"])
    return {
        "extracted_skills": extracted.skills,
        "experience_level": extracted.experience_level,
    }


def plan_exam_node(state: AssessmentState) -> dict:
    """
    Node 2: Formulate a tailored 3-5 module exam plan based on extracted skills.

    Calls the Gemini-powered planning agent and returns a serialized list of
    exam modules, each containing a skill_tag, difficulty, and topic_focus.
    """
    plan = formulate_exam_plan(state["extracted_skills"], state["experience_level"])
    return {
        "exam_plan": [module.model_dump() for module in plan.modules],
        "current_question_index": 0,
        "questions_pool": [],  # Populated later via pgvector DB search in main.py
    }


def build_assessment_graph():
    """
    Compile and return the LangGraph assessment pipeline.

    Returns a compiled StateGraph ready for invocation via graph.invoke(state).
    """
    graph = StateGraph(AssessmentState)

    graph.add_node("process_resume", process_resume_node)
    graph.add_node("plan_exam", plan_exam_node)

    graph.set_entry_point("process_resume")
    graph.add_edge("process_resume", "plan_exam")
    graph.add_edge("plan_exam", END)

    return graph.compile()
