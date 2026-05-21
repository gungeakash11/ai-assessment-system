"""
utils.py
--------
Shared utility functions for the AI Technical Assessment system.

Currently provides:
  - call_gemini_with_retry: Wraps any Gemini API call with exponential backoff and jitter.
"""

import time
import random
import logging

logger = logging.getLogger(__name__)


def call_gemini_with_retry(fn, *args, max_retries: int = 6, initial_delay: float = 2.0, **kwargs):
    """
    Call a Gemini API function with automatic exponential backoff on failure.

    Retries are triggered on any exception (rate limits, transient errors, timeouts).
    On the final attempt, the exception is re-raised for the caller to handle.

    Args:
        fn:            The Gemini API callable (e.g., client.models.generate_content).
        *args:         Positional arguments forwarded to `fn`.
        max_retries:   Maximum number of attempts before raising (default: 6).
        initial_delay: Base delay in seconds for the first retry (default: 2.0).
                       Each subsequent retry doubles the delay (exponential backoff)
                       with a small random jitter added for thundering-herd avoidance.
        **kwargs:      Keyword arguments forwarded to `fn`.

    Returns:
        The return value of `fn` on success.

    Raises:
        Exception: The last exception raised by `fn` after all retries are exhausted.

    Example:
        response = call_gemini_with_retry(
            client.models.generate_content,
            model="gemini-2.5-flash",
            contents="Hello!",
        )
    """
    delay = initial_delay
    for attempt in range(max_retries):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            if attempt == max_retries - 1:
                raise  # Re-raise the original exception on final attempt

            jitter = random.uniform(0.1, 0.5)
            logger.warning(
                "Gemini call failed (attempt %d/%d): %s — retrying in %.1fs",
                attempt + 1,
                max_retries,
                e,
                delay + jitter,
            )
            time.sleep(delay + jitter)
            delay *= 2.0  # Exponential backoff
