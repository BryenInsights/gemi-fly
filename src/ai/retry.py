"""Shared retry logic for Gemini API calls."""

import time
from typing import TypeVar, Callable, Optional

T = TypeVar("T")


def retry_with_backoff(
    operation: Callable[[], T],
    max_retries: int,
    base_backoff: int | Callable[[Exception | None], int],
    retryable_exceptions: tuple[type[Exception], ...],
    non_retryable_exceptions: tuple[type[Exception], ...],
    on_retry: Callable[[Exception, int, int], None] | None = None,
    on_failure: Callable[[Exception], None] | None = None,
    default: T | None = None,
) -> T | None:
    """Execute an operation with exponential backoff retry.

    Args:
        operation: Callable that performs the API call and returns a result.
            Should raise RetryableEmpty to signal an empty response that
            should be retried, or return the successful result.
        max_retries: Maximum number of retry attempts.
        base_backoff: Base for exponential backoff. Either a fixed int or a
            callable that receives the last error and returns the base.
        retryable_exceptions: Exception types that should trigger a retry.
        non_retryable_exceptions: Exception types that should immediately
            return the default (no retry).
        on_retry: Called with (error, attempt, backoff) before each retry sleep.
        on_failure: Called with the final error when all retries exhausted.
        default: Value to return when all retries are exhausted or a
            non-retryable error occurs.

    Returns:
        The result of operation() on success, or default on failure.
    """
    _last_error: Exception | None = None

    for attempt in range(max_retries + 1):
        try:
            if attempt > 0:
                bb = base_backoff(_last_error) if callable(base_backoff) else base_backoff
                backoff = bb ** attempt
                if on_retry:
                    on_retry(_last_error, attempt, backoff)
                time.sleep(backoff)

            return operation()

        except non_retryable_exceptions as e:
            if on_failure:
                on_failure(e)
            return default

        except retryable_exceptions as e:
            _last_error = e
            if attempt < max_retries:
                continue
            if on_failure:
                on_failure(e)
            return default

        except Exception as e:
            if on_failure:
                on_failure(e)
            return default

    return default


class RetryableEmpty(Exception):
    """Raised by operation callables to signal an empty response that should be retried."""
    pass
