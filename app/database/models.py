from sqlalchemy import Column, String, Integer, ForeignKey, DateTime, Text, func
from sqlalchemy.dialects.postgresql import UUID, JSONB
from pgvector.sqlalchemy import Vector
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()

class User(Base):
    __tablename__ = 'users'
    
    id = Column(UUID(as_uuid=True), primary_key=True, server_default=func.gen_random_uuid())
    name = Column(String(255), nullable=False)
    email = Column(String(255), unique=True, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

class AssessmentSession(Base):
    __tablename__ = 'assessment_sessions'
    
    id = Column(UUID(as_uuid=True), primary_key=True, server_default=func.gen_random_uuid())
    user_id = Column(UUID(as_uuid=True), ForeignKey('users.id', ondelete='CASCADE'))
    extracted_skills = Column(JSONB)
    exam_plan = Column(JSONB)
    questions_list = Column(JSONB)
    current_step = Column(String(50), default='INITIALIZATION')
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    
    user = relationship("User")

class QuestionBank(Base):
    __tablename__ = 'question_bank'
    
    id = Column(UUID(as_uuid=True), primary_key=True, server_default=func.gen_random_uuid())
    skill_tag = Column(String(100), nullable=False)
    difficulty = Column(String(50), nullable=False)
    question_text = Column(Text, nullable=False)
    rubric = Column(JSONB)
    embedding = Column(Vector(384))

class CandidateResponse(Base):
    __tablename__ = 'candidate_responses'
    
    id = Column(UUID(as_uuid=True), primary_key=True, server_default=func.gen_random_uuid())
    session_id = Column(UUID(as_uuid=True), ForeignKey('assessment_sessions.id', ondelete='CASCADE'))
    question_id = Column(UUID(as_uuid=True), ForeignKey('question_bank.id', ondelete='SET NULL'), nullable=True)
    candidate_answer = Column(Text, nullable=False)
    score = Column(Integer)
    feedback = Column(Text)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    session = relationship("AssessmentSession")
    question = relationship("QuestionBank")
