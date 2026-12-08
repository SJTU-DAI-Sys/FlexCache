"""Single-worker queue contract for the published asynchronous LPC predictor.

This module starts nothing on import.  The experiment owner starts exactly one
worker in its owned process group, reserves its GPU memory, and shares each
request's prediction with all TP ranks.  Queue transport is intentionally left
to that serving integration rather than adding an independent HTTP server here.
"""

from __future__ import annotations

import math
import time

from .upstream import (
    DEFAULT_CHECKPOINT, DEFAULT_EMBEDDING, combine_user_requests, load_predictor,
)


def prediction_request(request_id, session_id, current_turn, messages):
    """Create a request using only the conversation visible at this request.

    No benchmark Agent/ordinary class, final session length, termination label,
    next arrival time, or future gap is accepted by this interface.
    """
    if not isinstance(request_id, str) or not request_id:
        raise ValueError("LPC prediction requires a current request identity")
    if not isinstance(session_id, str) or not session_id:
        raise ValueError("LPC prediction requires a current conversation identity")
    if type(current_turn) is not int or current_turn < 0:
        raise ValueError("LPC current turn must be a nonnegative integer")
    return {"request_id": request_id, "session_id": session_id,
            "current_turn": current_turn,
            "conversation_input": combine_user_requests(messages)}


def predict_request(predictor, request):
    """Perform the author's unmodified text-embedding plus MLP computation."""
    required = {"request_id", "session_id", "current_turn", "conversation_input"}
    if set(request) != required:
        raise ValueError("LPC prediction request has missing or unsupported metadata")
    if not isinstance(request["conversation_input"], str):
        raise ValueError("LPC preprocessed conversation input must be text")
    started = time.monotonic()
    probability = predictor.predict_single_processed(
        request["conversation_input"], request["current_turn"],
    )
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise RuntimeError("LPC predictor returned an invalid continuation probability")
    return {"request_id": request["request_id"], "session_id": request["session_id"],
            "current_turn": request["current_turn"], "prob_has_next": probability,
            "status": "complete", "prediction_seconds": time.monotonic() - started}


def run_prediction_worker(request_queue, result_queue, *, ready_queue=None,
                          checkpoint=DEFAULT_CHECKPOINT, embedding_path=DEFAULT_EMBEDDING,
                          device="cuda:0", startup_barrier=None):
    """Blocking entry point for one explicitly launched owned child process.

    Predictions run serially in the author's worker order, in parallel with LLM
    execution.  ``None`` stops the worker.  Errors are reported, never replaced
    by a fabricated score.  If an unfinished prediction reaches request release,
    the serving adapter separately implements and records the author's published
    temporary-zero fallback; it must not delay requests to force that condition.
    """
    try:
        predictor = load_predictor(checkpoint, embedding_path=embedding_path, device=device)
        # No encoder/head initialization may overlap even the first prewarm.
        # The model load mutex has already been released before this barrier.
        if startup_barrier is not None:
            startup_barrier.wait()
    except BaseException:
        if startup_barrier is not None:
            startup_barrier.abort()
        raise
    if ready_queue is not None:
        ready_queue.put({"status": "ready", "device": str(device),
                         "upstream_provenance": predictor.upstream_provenance})
    while True:
        request = request_queue.get()
        if request is None:
            if hasattr(request_queue, "task_done"):
                request_queue.task_done()
            return
        try:
            response = predict_request(predictor, request)
        except Exception as exc:
            response = {"request_id": request.get("request_id"), "status": "error",
                        "error": f"{type(exc).__name__}: {exc}"}
        finally:
            if hasattr(request_queue, "task_done"):
                request_queue.task_done()
        result_queue.put(response)
