"""
seed.py
-------
One-time script to populate the question_bank table with curated interview questions
and their pre-computed vector embeddings.

Run from the project root:
    python -m app.database.seed

Requires DATABASE_URL to be set in the .env file.
"""

import os
import asyncio
import logging
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from sentence_transformers import SentenceTransformer
from app.database.models import QuestionBank, Base
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    raise EnvironmentError(
        "DATABASE_URL is not set. Copy .env.example to .env and configure your database URL."
    )

# Seed questions data
SEED_QUESTIONS = [
    {
        "skill_tag": "Python",
        "difficulty": "Beginner",
        "question_text": "Explain the difference between a list and a tuple in Python. When would you use one over the other?",
        "rubric": {
            "ideal_points": [
                "Lists are mutable (can change), tuples are immutable (cannot change).",
                "Tuples are generally faster and consume slightly less memory than lists.",
                "Tuples can be used as dictionary keys if they contain hashable elements; lists cannot.",
                "Use lists for homogeneous collections that may change. Use tuples for heterogeneous data structures or read-only constants."
            ]
        }
    },
    {
        "skill_tag": "Python",
        "difficulty": "Intermediate",
        "question_text": "What is a decorator in Python, and how do you write a custom decorator that accepts arguments?",
        "rubric": {
            "ideal_points": [
                "A decorator is a function that takes another function as an argument and extends its behavior without modifying it.",
                "To accept arguments in a decorator, you need three nested functions: an outer wrapper factory (takes decorator arguments), a middle decorator (takes the function), and an inner wrapper (takes the function arguments).",
                "Mentions using @functools.wraps to preserve the original function's docstring and name."
            ]
        }
    },
    {
        "skill_tag": "Python",
        "difficulty": "Advanced",
        "question_text": "How does Python's Global Interpreter Lock (GIL) affect multi-threading and multi-processing applications, and how has this evolved in recent Python versions?",
        "rubric": {
            "ideal_points": [
                "The GIL is a mutex that protects access to Python objects, preventing multiple threads from executing Python bytecodes at once.",
                "For CPU-bound tasks, multi-threading in Python does not provide true parallelism because threads must wait for the GIL. Multi-processing bypasses the GIL by spawning separate processes.",
                "For I/O-bound tasks, multi-threading is still highly effective as the GIL is released during I/O operations.",
                "Mentions recent developments such as PEP 683 (per-interpreter GIL) or PEP 703 (making the GIL optional)."
            ]
        }
    },
    {
        "skill_tag": "React",
        "difficulty": "Beginner",
        "question_text": "What is the difference between state and props in React, and when should you use each?",
        "rubric": {
            "ideal_points": [
                "Props (properties) are read-only inputs passed down from parent to child components.",
                "State is a local, mutable data store managed inside the component itself.",
                "Updating props is handled by the parent, whereas updating state triggers a re-render of the component and its children.",
                "Use state for interactive data that changes over time (forms, toggles). Use props to make components reusable and receive configuration."
            ]
        }
    },
    {
        "skill_tag": "React",
        "difficulty": "Intermediate",
        "question_text": "Explain the React useEffect hook. What happens when the dependency array is: 1) omitted, 2) empty, and 3) populated? How do you handle cleanup?",
        "rubric": {
            "ideal_points": [
                "Omitted array: the effect runs after every single render.",
                "Empty array []: the effect runs once after mount, and the clean-up (if any) runs once on unmount.",
                "Populated array [a, b]: the effect runs on mount and whenever any dependency value changes.",
                "Cleanup is handled by returning a function from the useEffect callback. This cleanup function runs before the effect re-runs or when the component unmounts."
            ]
        }
    },
    {
        "skill_tag": "React",
        "difficulty": "Advanced",
        "question_text": "What are stale closures in React hooks (like useEffect or useCallback)? How do they happen, and how do you resolve them?",
        "rubric": {
            "ideal_points": [
                "Stale closures occur when a hook closure captures old variables/state from a previous render cycle instead of the current one.",
                "This happens when state variables referenced inside the hook are omitted from the dependency array.",
                "Resolution 1: Add all referenced variables to the dependency array.",
                "Resolution 2: Use a functional state update (e.g., setVal(prev => prev + 1)) to get the latest state without dependency tracking.",
                "Resolution 3: Use useRef to store the latest value, since refs persist across renders and don't create closures."
            ]
        }
    },
    {
        "skill_tag": "System Design",
        "difficulty": "Intermediate",
        "question_text": "What is horizontal vs vertical scaling? Compare them in terms of cost, complexity, and performance.",
        "rubric": {
            "ideal_points": [
                "Vertical scaling (scale up) adds resources (CPU, RAM) to a single server. Horizontal scaling (scale out) adds more servers to a resource pool.",
                "Vertical scaling is simpler (no distributed systems complexity) but has physical limits and is prone to single point of failure (SPOF).",
                "Horizontal scaling is highly resilient, supports infinite scale, but requires load balancers, database replication, and network orchestration.",
                "Cost: Vertical scaling becomes exponentially expensive; horizontal scaling uses commodity hardware but increases operational overhead."
            ]
        }
    },
    {
        "skill_tag": "System Design",
        "difficulty": "Advanced",
        "question_text": "Design a rate limiter for a high-traffic API. What algorithm would you choose, and how would you scale it horizontally across multiple regions?",
        "rubric": {
            "ideal_points": [
                "Rate limiting algorithms: Token Bucket, Leaky Bucket, Fixed Window, Sliding Window Log, or Sliding Window Counter.",
                "Use an in-memory key-value store like Redis to track request timestamps/counters with low latency.",
                "To scale horizontally: load balancer routes request, rate limiter checks Redis. Use Redis cluster or master-replica setup.",
                "Address synchronization/race conditions using Redis Lua scripts or locks.",
                "Manage multi-region latency using local caching with asynchronous replication or geo-routing."
            ]
        }
    },
    {
        "skill_tag": "SQL",
        "difficulty": "Intermediate",
        "question_text": "What is the difference between INNER JOIN, LEFT JOIN, and RIGHT JOIN? How does a database index speed up join queries?",
        "rubric": {
            "ideal_points": [
                "INNER JOIN returns rows where there is a match in both tables.",
                "LEFT JOIN returns all rows from the left table, and matched rows from the right table. RIGHT JOIN is the inverse.",
                "Indexes speed up joins by allowing the database engine to perform index lookups or merge joins rather than nested loop full table scans.",
                "Creating indexes on foreign key / join columns is crucial for optimal join query performance."
            ]
        }
    }
]

async def main():
    logger.info("Loading SentenceTransformer embedding model (all-MiniLM-L6-v2)...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    logger.info("Connecting to database...")
    engine = create_async_engine(DATABASE_URL, echo=False)

    AsyncSessionLocal = async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )

    async with AsyncSessionLocal() as session:
        # Skip seeding if the question bank already has data
        from sqlalchemy import select, func
        count_result = await session.execute(select(func.count(QuestionBank.id)))
        existing_count = count_result.scalar()

        if existing_count and existing_count > 0:
            logger.info("Question bank already has %d questions. Skipping seeding.", existing_count)
            await engine.dispose()
            return

        logger.info("Generating embeddings and seeding %d questions...", len(SEED_QUESTIONS))
        for q in SEED_QUESTIONS:
            # Build a descriptive text that captures skill + difficulty + question context for embedding
            embed_text = (
                f"Skill: {q['skill_tag']} | "
                f"Difficulty: {q['difficulty']} | "
                f"Question: {q['question_text']}"
            )
            embedding = model.encode(embed_text).tolist()

            qb = QuestionBank(
                skill_tag=q["skill_tag"],
                difficulty=q["difficulty"],
                question_text=q["question_text"],
                rubric=q["rubric"],
                embedding=embedding,
            )
            session.add(qb)

        await session.commit()
        logger.info("Database seeded successfully with %d questions.", len(SEED_QUESTIONS))

    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
