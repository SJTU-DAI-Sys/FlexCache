#!/usr/bin/env python3
"""Explicit-plan fixed-context or causal fixed-16 HTTP replay.

Only structured chat bodies are accepted. Source labels remain offline in the
client results and never travel in request bodies, metadata or headers. Each request owns one connection and one POST attempt.
Results deliberately omit prompt text, output text, headers and error bodies.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import socket
import ssl
import sys
import threading
import time
from urllib.parse import urlsplit


SCHEMA = "flexkv.no_oracle_explicit_plan_http_replay.v1"
POLICIES = ("lru", "tlru", "lpc", "unicache", "flexcache")
PLAN_SCHEMA = "flexkv.frozen_release_plan.v1"
ROOT = Path(__file__).resolve().parents[1]


class ReplayInputError(ValueError):
    pass


def dumps(value, *, sorted_keys=False):
    return json.dumps(value, ensure_ascii=False, sort_keys=sorted_keys,
                      separators=(",", ":"), allow_nan=False)


def digest(value, *, sorted_keys=False):
    return hashlib.sha256(dumps(value, sorted_keys=sorted_keys).encode()).hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def finite_nonnegative(value):
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value) and value >= 0)


@dataclass(frozen=True)
class ReplayRecord:
    ordinal: int
    request_id: str
    session_id: str
    turn: int
    ready_s: float
    predecessor_request_id: str | None
    predecessor_gap_s: float
    source_region: str
    unicache_type: str | None
    body: dict
    source_body_sha256: str
    wire_body_sha256: str
    expected_prompt_tokens: int
    rendered_token_ids_sha256: str | None
    source_family: str | None
    schedule_phase: str | None
    schedule_phase_index: int | None = None


@dataclass(frozen=True)
class ReplayPlan:
    release_s: dict[str, float]
    sha256: str
    seed: int
    input_sha256: str


def context_inventory(records):
    """Bind a plan to IDs, classes, all frozen bodies and rendered token hashes."""
    return [dict(request_id=r.request_id, session_id=r.session_id, turn=r.turn,
                 source_region=r.source_region, source_body_sha256=r.source_body_sha256,
                 wire_body_sha256=r.wire_body_sha256,
                 rendered_token_ids_sha256=r.rendered_token_ids_sha256,
                 expected_prompt_tokens=r.expected_prompt_tokens) for r in records]


def load_plan(path, records, *, input_sha256):
    raw = Path(path).resolve(strict=True).read_bytes()
    try:
        data = json.loads(raw)
        if (data.get("schema") != PLAN_SCHEMA or data.get("input_sha256") != input_sha256
                or data.get("context_inventory_sha256") != digest(context_inventory(records), sorted_keys=True)
                or data.get("requests") != len(records)
                or data.get("generation_tokens") != 16):
            raise ReplayInputError("Plan is not bound to this complete frozen trace and generation contract.")
        rows = data["releases"]
        if not isinstance(rows, list) or len(rows) != len(records):
            raise ReplayInputError("Plan must contain every frozen request exactly once.")
        release, previous = {}, {}
        for row, rec in zip(rows, records):
            ready = row["planned_release_s"]
            if row["request_id"] != rec.request_id or not finite_nonnegative(ready):
                raise ReplayInputError("Plan order/ID or planned release is invalid.")
            if (rec.predecessor_request_id is not None and
                    ready < previous[rec.session_id] + rec.predecessor_gap_s - 1e-9):
                raise ReplayInputError("Plan must preserve same-session release order and intentional gaps.")
            release[rec.request_id] = float(ready)
            previous[rec.session_id] = float(ready)
        seed = data["seed"]
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ReplayInputError("Plan seed must be an integer.")
        return ReplayPlan(release, hashlib.sha256(raw).hexdigest(), seed, input_sha256)
    except (KeyError, TypeError, ValueError) as exc:
        if isinstance(exc, ReplayInputError):
            raise
        raise ReplayInputError("Malformed release plan.") from exc


def load_trace(path):
    """Validate all session dependencies and budgets before any network call."""
    raw = Path(path).resolve(strict=True).read_bytes()
    records, seen, previous, regions = [], set(), {}, {}
    for line_number, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            rid, sid, turn = row["request_id"], row["session_id"], row["turn"]
            ready, gap = row["ready_s"], row["predecessor_gap_s"]
            pred = row["predecessor_request_id"]
            if not isinstance(rid, str) or not rid or rid in seen or not isinstance(sid, str) or not sid:
                raise ReplayInputError("IDs must be nonempty and request IDs unique.")
            if isinstance(turn, bool) or not isinstance(turn, int) or turn < 0:
                raise ReplayInputError("turn must be a nonnegative integer.")
            if not finite_nonnegative(ready) or not finite_nonnegative(gap):
                raise ReplayInputError("Arrival and predecessor gap must be finite and nonnegative.")
            if sid not in previous:
                if pred is not None or gap != 0 or turn not in (0, 1):
                    raise ReplayInputError("A complete first turn must have no predecessor and zero gap.")
            else:
                last = previous[sid]
                if pred != last.request_id or turn != last.turn + 1 or ready < last.ready_s:
                    raise ReplayInputError("Session predecessor, turn sequence or static arrival is invalid.")
            region = row["region"]
            if region not in ("agent", "request"):
                raise ReplayInputError("Offline source region must be agent or request.")
            offline_type = row.get("unicache_type")
            phase_index = row.get("schedule_phase_index")
            if phase_index is not None and (type(phase_index) is not int or phase_index < 0):
                raise ReplayInputError("schedule_phase_index must be a nonnegative integer.")
            if sid in previous and phase_index is not None and previous[sid].schedule_phase_index is not None:
                if phase_index < previous[sid].schedule_phase_index:
                    raise ReplayInputError("A session cannot move backwards across phases.")
            if offline_type is not None and (not isinstance(offline_type, str) or not offline_type):
                raise ReplayInputError("Optional offline unicache_type must be a nonempty string.")
            if sid in regions and regions[sid] != region:
                raise ReplayInputError("A session cannot change source class.")
            body = row["body"]
            if (not isinstance(body, dict) or not isinstance(body.get("messages"), list)
                    or not body["messages"] or any(not isinstance(m, dict) for m in body["messages"])):
                raise ReplayInputError("A structured chat body with messages is required.")
            if any(k in body for k in ("prompt", "input_ids", "prompt_token_ids", "input_embeddings")):
                raise ReplayInputError("Token-ID/embedding-only prompts are forbidden.")
            if (body.get("max_tokens") != 16 or body.get("min_tokens") != 16
                    or body.get("ignore_eos") is not True or body.get("temperature") != 0
                    or body.get("reasoning_effort") != "none"
                    or body.get("chat_template_kwargs", {}).get("thinking") is not False):
                raise ReplayInputError("Input must preserve the frozen fixed-16 generation contract.")
            extra = body.get("vllm_xargs") or {}
            if (any(k.startswith("flexkv_") for k in body)
                    or not isinstance(extra, dict) or any(k.startswith("flexkv_") for k in extra)):
                raise ReplayInputError("Input must not contain preinjected source-label metadata.")
            expected = row["expected_prompt_tokens"]
            if isinstance(expected, bool) or not isinstance(expected, int) or expected < 1:
                raise ReplayInputError("expected_prompt_tokens must be a positive integer.")
            wire_hash = digest(body)
            if row.get("wire_body_sha256") is not None and row["wire_body_sha256"] != wire_hash:
                raise ReplayInputError("Frozen insertion-order body digest mismatch.")
            rec = ReplayRecord(len(records), rid, sid, turn, float(ready), pred, float(gap),
                region, offline_type, body, row.get("source_body_sha256", digest(body, sorted_keys=True)),
                wire_hash, expected, row.get("rendered_token_ids_sha256"), row.get("source_family"),
                row.get("schedule_phase"), phase_index)
            records.append(rec)
            seen.add(rid)
            previous[sid], regions[sid] = rec, region
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            message = str(exc) if isinstance(exc, ReplayInputError) else "Malformed request schema."
            raise ReplayInputError(f"Invalid trace line {line_number}: {message}") from exc
    if not records:
        raise ReplayInputError("The input trace is empty.")
    return records, hashlib.sha256(raw).hexdigest()


def endpoint(base_url):
    parsed = urlsplit(base_url)
    if (parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username
            or parsed.password or parsed.query or parsed.fragment):
        raise ReplayInputError("base-url must be HTTP(S), without credentials, query or fragment.")
    path = parsed.path.rstrip("/")
    if not path.endswith("/chat/completions"):
        path += "/chat/completions"
    return parsed, path


def tracking_id(record):
    """Opaque join key; raw IDs and their source/class names stay client-side."""
    return "fc_" + hashlib.sha256(record.request_id.encode("utf-8")).hexdigest()[:32]


def prepare_payload(record, *, model):
    # True category/source and future timing stay client-side. Every method
    # receives the same opaque session and currently visible user-turn count.
    payload = dict(record.body)
    extra = dict(payload.get("vllm_xargs") or {})
    if (any(key.startswith("flexkv_") for key in payload)
            or any(key.startswith("flexkv_") for key in extra)):
        raise ReplayInputError("Input must not contain preinjected source-label metadata.")
    extra["flexkv_client_request_id"] = tracking_id(record)
    # Current neutral conversation metadata is shared by every compared method.
    extra["client_session_id"] = "fc_s_" + hashlib.sha256(record.session_id.encode("utf-8")).hexdigest()[:32]
    extra["client_turn"] = max(0, sum(message.get("role") == "user" for message in record.body["messages"]) - 1)
    payload["vllm_xargs"] = extra
    payload["model"], payload["stream"] = model, True
    options = dict(payload.get("stream_options") or {})
    options["include_usage"] = True
    payload["stream_options"] = options
    return payload


def meaningful_tool_delta(value):
    if isinstance(value, dict):
        return bool(value.get("id") or value.get("name") or value.get("arguments")
                    or meaningful_tool_delta(value.get("function")))
    return any(meaningful_tool_delta(x) for x in value) if isinstance(value, list) else False


def usage_number(value):
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def base_result(record):
    return dict(ordinal=record.ordinal, request_id=record.request_id, client_tracking_id=tracking_id(record),
        session_id=record.session_id,
        turn=record.turn, ready_s=record.ready_s, static_ready_s=record.ready_s,
        predecessor_request_id=record.predecessor_request_id, predecessor_gap_s=record.predecessor_gap_s,
        source_region=record.source_region, traffic_class=record.source_region,
        unicache_type=record.unicache_type, source_family=record.source_family,
        schedule_phase=record.schedule_phase, source_body_sha256=record.source_body_sha256,
        frozen_wire_body_sha256=record.wire_body_sha256,
        rendered_token_ids_sha256=record.rendered_token_ids_sha256,
        expected_prompt_tokens=record.expected_prompt_tokens, effective_ready_s=None,
        effective_t_ready_s=None, predecessor_completed_s=None, eligible_observed_s=None,
        concurrency_acquired_s=None, send_s=None, response_headers_s=None,
        first_content_s=None, first_reasoning_s=None, first_tool_delta_s=None,
        first_token_s=None, done_s=None, completed_s=None, stream_done=False,
        http_status=None, prompt_tokens=None, completion_tokens=None, cached_tokens=None,
        reasoning_tokens=None, cache_usage_available=False, server_request_id=None,
        sse_json_events=0, status="error", error_type=None, http_attempts=0,
        ttft_ms=None, ready_ttft_ms=None, client_wait_ms=None, e2e_ms=None,
        schedule_delay_ms=None, dependency_wait_ms=None, intentional_gap_wait_ms=None,
        scheduler_delay_ms=None, concurrency_wait_ms=None, executor_wait_ms=None,
        planned_release_s=record.ready_s, replay_mode=None, plan_sha256=None,
        planned_ttft_ms=None, dependency_release_delay_ms=None,
        client_queue_ms=None, release_observed_s=None, post_send_s=None)


def perform_request(record, payload, *, base_url, timeout_s, headers, origin,
                    drain_deadline_s, timing, live_results=None):
    """Blocking worker: one connection, one POST, a total wall-clock watchdog."""
    parsed, path = endpoint(base_url)
    result = base_result(record)
    result.update(timing)
    result["wire_payload_sha256"] = digest(payload)
    if live_results is not None:
        live_results[record.request_id] = result
    connection, response, watchdog = None, None, None
    timed_out = threading.Event()
    try:
        encoded = dumps(payload).encode()
        remaining = min(timeout_s, drain_deadline_s - (time.monotonic() - origin))
        if remaining <= 0:
            result["error_type"] = "drain_timeout"
            return result
        connection_type = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
        kwargs = dict(host=parsed.hostname, port=parsed.port, timeout=remaining)
        if parsed.scheme == "https":
            kwargs["context"] = ssl.create_default_context()
        connection = connection_type(**kwargs)

        def expire():
            timed_out.set()
            sock = connection.sock
            # With Connection: close, http.client may detach its socket when
            # returning HTTPResponse. The response still owns the live socket.
            if sock is None and response is not None and response.fp is not None:
                sock = getattr(getattr(response.fp, "raw", None), "_sock", None)
            if sock is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            connection.close()

        watchdog = threading.Timer(remaining, expire)
        watchdog.daemon = True
        watchdog.start()
        actual_headers = dict(headers)
        actual_headers.update({"Content-Type": "application/json", "Accept": "text/event-stream",
                               "Connection": "close", "X-Request-Id": tracking_id(record)})
        result["send_s"] = time.monotonic() - origin
        result["http_attempts"] = 1
        connection.request("POST", path, body=encoded, headers=actual_headers)
        response = connection.getresponse()
        result["response_headers_s"] = time.monotonic() - origin
        result["http_status"] = response.status
        if response.status != 200:
            result["error_type"] = "http_status"
            return result
        if response.getheader("Content-Type", "").split(";", 1)[0].strip().lower() != "text/event-stream":
            result["error_type"] = "not_event_stream"
            return result

        def process_event(lines):
            data = "\n".join(line[5:].lstrip(" ") for line in lines if line.startswith("data:"))
            if not data:
                return
            now = time.monotonic() - origin
            if data.strip() == "[DONE]":
                result["stream_done"], result["done_s"] = True, now
                return
            value = json.loads(data)
            if not isinstance(value, dict):
                raise ValueError("Invalid SSE JSON object")
            result["sse_json_events"] += 1
            if isinstance(value.get("id"), str):
                result["server_request_id"] = value["id"]
            if value.get("error") is not None:
                result["error_type"] = "server_stream_error"
            usage = value.get("usage")
            if isinstance(usage, dict):
                for key in ("prompt_tokens", "completion_tokens"):
                    number = usage_number(usage.get(key))
                    if number is not None:
                        result[key] = number
                detail = usage.get("prompt_tokens_details")
                if isinstance(detail, dict):
                    result["cached_tokens"] = usage_number(detail.get("cached_tokens"))
                detail = usage.get("completion_tokens_details")
                if isinstance(detail, dict):
                    result["reasoning_tokens"] = usage_number(detail.get("reasoning_tokens"))
            for choice in value.get("choices") or []:
                delta = choice.get("delta") or {}
                content = delta.get("content") or choice.get("text")
                reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                tool = (meaningful_tool_delta(delta.get("tool_calls"))
                        or meaningful_tool_delta(delta.get("function_call")))
                for name, meaningful in (("first_content_s", content), ("first_reasoning_s", reasoning),
                                         ("first_tool_delta_s", tool)):
                    if meaningful and result[name] is None:
                        result[name] = now
                if (content or reasoning or tool) and result["first_token_s"] is None:
                    result["first_token_s"] = now

        event_lines = []
        while not result["stream_done"]:
            line = response.readline()
            if not line:
                if event_lines:
                    process_event(event_lines)
                break
            decoded = line.decode("utf-8").rstrip("\r\n")
            if decoded:
                event_lines.append(decoded)
            else:
                process_event(event_lines)
                event_lines = []
        if timed_out.is_set():
            result["error_type"] = "request_timeout"
        if result["error_type"] is None:
            if not result["stream_done"]:
                result["error_type"] = "missing_done"
            elif result["first_token_s"] is None:
                result["error_type"] = "missing_meaningful_output"
            elif result["prompt_tokens"] is None or result["completion_tokens"] is None:
                result["error_type"] = "missing_usage"
            elif result["cached_tokens"] is not None and result["cached_tokens"] > result["prompt_tokens"]:
                result["error_type"] = "invalid_cached_token_count"
            elif result["prompt_tokens"] != record.expected_prompt_tokens:
                result["error_type"] = "prompt_token_count_mismatch"
            elif result["completion_tokens"] != 16:
                result["error_type"] = "fixed_output_token_count_mismatch"
            else:
                result["status"] = "success"
        return result
    except Exception as exc:
        result["error_type"] = "request_timeout" if timed_out.is_set() else type(exc).__name__
        return result
    finally:
        if watchdog is not None:
            watchdog.cancel()
        if connection is not None:
            connection.close()
        if response is not None:
            response.close()
        result["completed_s"] = time.monotonic() - origin
        send, first, ready = result["send_s"], result["first_token_s"], result["effective_ready_s"]
        result["ttft_ms"] = (first - send) * 1000 if first is not None and send is not None else None
        result["ready_ttft_ms"] = (first - ready) * 1000 if first is not None else None
        result["client_wait_ms"] = (send - ready) * 1000 if send is not None else None
        result["e2e_ms"] = (result["completed_s"] - send) * 1000 if send is not None else None
        result["executor_wait_ms"] = (send - result["concurrency_acquired_s"]) * 1000 if send is not None else None
        result["cache_usage_available"] = result["cached_tokens"] is not None
        result["post_send_s"] = send
        result["planned_ttft_ms"] = ((first-result["planned_release_s"])*1000
                                      if first is not None and result["planned_release_s"] is not None else None)
        result["client_queue_ms"] = result["client_wait_ms"]


def quantiles(values):
    values = sorted(values)
    if not values:
        return dict(count=0, mean=None, p50=None, p90=None, p95=None, p99=None)
    def q(p):
        x = (len(values) - 1) * p
        i = math.floor(x)
        return values[i] if i + 1 == len(values) else values[i] + (x-i) * (values[i+1]-values[i])
    return dict(count=len(values), mean=sum(values)/len(values), p50=q(.5), p90=q(.9), p95=q(.95), p99=q(.99))


def aggregate(rows, *, duration_s, slo_thresholds_ms=(1000., 5000., 10000.)):
    successful = [r for r in rows if r["status"] == "success"]
    cached = [r for r in successful if r["cache_usage_available"]]
    prompts = sum(r["prompt_tokens"] for r in successful)
    hits = sum(r["cached_tokens"] for r in cached)
    return dict(planned_requests=len(rows), terminal_requests=len(rows), successful_requests=len(successful),
        failed_requests=sum(r["status"] == "error" for r in rows),
        skipped_dependency_requests=sum(r["status"] == "skipped_dependency" for r in rows),
        drain_timeout_requests=sum(r["status"] == "drain_timeout" for r in rows),
        status_counts=dict(Counter(r["status"] for r in rows)), done_requests=sum(r["stream_done"] for r in rows),
        cache_usage_requests=len(cached), prompt_tokens=prompts,
        completion_tokens=sum(r["completion_tokens"] for r in successful),
        cached_tokens=hits if len(cached) == len(successful) else None,
        token_weighted_cache_hit_rate=hits/prompts if prompts and len(cached) == len(successful) else None,
        ttft_ms=quantiles([r["ttft_ms"] for r in successful]),
        ready_ttft_ms=quantiles([r["ready_ttft_ms"] for r in successful]),
        planned_ttft_ms=quantiles([r["planned_ttft_ms"] for r in successful if r["planned_ttft_ms"] is not None]),
        client_wait_ms=quantiles([r["client_wait_ms"] for r in successful]),
        schedule_delay_ms=quantiles([r["schedule_delay_ms"] for r in successful]),
        concurrency_wait_ms=quantiles([r["concurrency_wait_ms"] for r in successful]),
        replay_successful_requests_per_s=len(successful)/duration_s if duration_s else None,
        slo_goodput=dict(metric="successful first-output requests per complete replay wall second",
            capacity_claim=False, denominator_s=duration_s,
            thresholds=[dict(threshold_ms=threshold,
                **{metric: dict(successful_within_threshold=sum(r[metric] is not None and r[metric] <= threshold for r in successful)
                        if any(r[metric] is not None for r in successful) else None,
                    requests_per_s=sum(r[metric] is not None and r[metric] <= threshold for r in successful)/duration_s
                    if duration_s and any(r[metric] is not None for r in successful) else None)
                    for metric in ("ttft_ms", "ready_ttft_ms", "planned_ttft_ms")})
                for threshold in slo_thresholds_ms]),
        error_counts=dict(Counter(r["error_type"] for r in rows if r.get("error_type"))))


async def replay(records, *, output, base_url, model, policy="lru", max_inflight=128,
                 timeout_s=1800, drain_timeout_s=7200, headers=None, input_sha256=None,
                 frozen_protocol_sha256=None, input_manifest_sha256=None, input_manifest_verified=False,
                 mode="causal", plan=None):
    if mode == "phase_gated_closed_loop":
        from closed_loop import replay_closed
        return await replay_closed(records, http=sys.modules[__name__], output=output,
            base_url=base_url, model=model, policy=policy, max_inflight=max_inflight,
            timeout_s=timeout_s, drain_timeout_s=drain_timeout_s, headers=headers,
            input_sha256=input_sha256, frozen_protocol_sha256=frozen_protocol_sha256,
            input_manifest_sha256=input_manifest_sha256, input_manifest_verified=input_manifest_verified,
            plan=plan)
    endpoint(base_url)
    if (isinstance(max_inflight, bool) or not isinstance(max_inflight, int) or max_inflight < 1
            or not finite_nonnegative(timeout_s) or timeout_s <= 0
            or not finite_nonnegative(drain_timeout_s) or drain_timeout_s <= 0
            or policy not in POLICIES
            or mode not in ("fixed_context", "causal")):
        raise ReplayInputError("Invalid replay policy, concurrency or timeout.")
    if plan is not None and (set(plan.release_s) != {r.request_id for r in records}
                             or plan.input_sha256 != input_sha256):
        raise ReplayInputError("Plan requests/input digest do not match replay input.")
    releases = plan.release_s if plan is not None else {r.request_id: r.ready_s for r in records}
    payloads = {r.request_id: prepare_payload(r, model=model) for r in records}
    output = Path(output)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    first_arrival = min(releases.values())
    drain_deadline_s = max(releases.values()) + drain_timeout_s
    origin = time.monotonic()
    origin_wall = time.time()
    origin_pair_uncertainty = time.monotonic()-origin
    started_utc = utc()
    run_protocol = dict(schema=SCHEMA, created_utc=utc(), input_sha256=input_sha256,
        origin_monotonic_s=origin, origin_wall_time_s=origin_wall,
        origin_clock_pair_uncertainty_s=origin_pair_uncertainty,
        frozen_protocol_sha256=frozen_protocol_sha256, input_manifest_sha256=input_manifest_sha256,
        input_manifest_verified=input_manifest_verified,
        replay_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        requests=len(records), sessions=len({r.session_id for r in records}),
        model=model if model == "flexkv-benchmark" else "<model>",
        replay_mode=mode, plan_sha256=plan.sha256 if plan else None, plan_seed=plan.seed if plan else None,
        base_url="<endpoint>", policy=policy, max_inflight=max_inflight, timeout_s=timeout_s,
        drain_timeout_s=drain_timeout_s, drain_deadline_s=drain_deadline_s,
        effective_ready=("frozen planned release; predecessor success/completion does not gate release"
            if mode == "fixed_context" else
            "max(frozen planned release, actual successful predecessor completed_s + predecessor_gap_s)"),
        ttft="first meaningful output - actual POST send; includes connection establishment",
        ready_ttft="first meaningful output - effective_ready; excludes predecessor execution and intentional gap",
        planned_ttft="first meaningful output - frozen planned release; includes dependency release delay in causal mode",
        client_wait="send - effective_ready; scheduler/concurrency/executor components recorded separately",
        drain="absolute origin-relative last planned release + drain_timeout_s; all remaining turns terminal at deadline",
        duration="last terminal completed_s - first frozen planned release; includes drain, waits and failures",
        connections="one new connection; one POST attempt; no redirect or automatic POST retry",
        session_failure=("independent full-history requests continue after any preceding failure"
                         if mode == "fixed_context" else "block all dependent turns; other sessions continue"),
        source_labels="true source class/family and future timings stay offline; every method receives a common opaque session ID and visible user-message turn index",
        online_classification="serving policy may infer request class only from the current structured request",
        request_tracking="fc_ + first 32 hex characters of SHA256(raw client request_id UTF-8); identical in the sole flexkv xarg and X-Request-Id",
        classification_evaluation="join predicted request_registered server audit by opaque client_tracking_id to client-only source_region truth; classifier duration recorded server-side as flexkv_classification_elapsed_ms",
        serving_payload_contract="identical across lru/tlru/lpc/flexcache; original chat body plus model alias, streaming usage, opaque request/session tracking and visible user-message turn index",
        generation="preserve frozen fixed16 body; enable streaming usage; model alias only overwritten",
        historical_context="recorded history unchanged; generated text never feeds later turns",
        interpretation=("cache-service experiment with independently replayable complete historical contexts; not a causal Agent run"
            if mode == "fixed_context" else "dependent session experiment with policy-dependent later arrival times"),
        slo_goodput="threshold-successful first outputs / complete replay wall duration; not sustainable throughput capacity",
        sensitive_fields="no raw body, generated text, HTTP error body or headers saved")
    atomic_json(output / "protocol.json", run_protocol)
    semaphore = asyncio.Semaphore(max_inflight)
    complete = {r.request_id: asyncio.Event() for r in records}
    results, live_timing, live_results = {}, {}, {}
    executor = ThreadPoolExecutor(max_workers=max_inflight, thread_name_prefix="gap-http")
    stream = (output / "requests.jsonl").open("x")

    def record_result(record, result):
        if record.request_id in results:
            return
        results[record.request_id] = result
        stream.write(dumps(result) + "\n")
        stream.flush()
        complete[record.request_id].set()
        counts = Counter(r["status"] for r in results.values())
        atomic_json(output / "progress.json", dict(schema=SCHEMA, status="running", updated_utc=utc(),
            planned_requests=len(records), terminal_requests=len(results), successful_requests=counts["success"],
            failed_requests=counts["error"], skipped_dependency_requests=counts["skipped_dependency"],
            drain_timeout_requests=counts["drain_timeout"], inflight=sum(t.get("concurrency_acquired_s") is not None
                and rid not in results for rid, t in live_timing.items()), replay_elapsed_s=time.monotonic()-origin))

    async def one(record):
        planned = releases[record.request_id]
        timing = dict(effective_ready_s=None, effective_t_ready_s=None, predecessor_completed_s=None,
                      eligible_observed_s=None, concurrency_acquired_s=None,
                      planned_release_s=planned, replay_mode=mode, plan_sha256=plan.sha256 if plan else None)
        live_timing[record.request_id] = timing
        pred_done = None
        if mode == "causal" and record.predecessor_request_id is not None:
            await complete[record.predecessor_request_id].wait()
            predecessor = results[record.predecessor_request_id]
            if predecessor["status"] != "success":
                result = base_result(record)
                result.update(timing)
                result.update(status="skipped_dependency", error_type="preceding_turn_failed",
                              completed_s=time.monotonic()-origin,
                              predecessor_completed_s=predecessor["completed_s"])
                record_result(record, result)
                return
            pred_done = predecessor["completed_s"]
        effective = max(planned, pred_done + record.predecessor_gap_s) if pred_done is not None else planned
        timing.update(effective_ready_s=effective, effective_t_ready_s=effective, predecessor_completed_s=pred_done,
            schedule_delay_ms=(effective-planned)*1000, dependency_release_delay_ms=(effective-planned)*1000,
            dependency_wait_ms=max(0., pred_done-planned)*1000 if pred_done is not None else 0.,
            intentional_gap_wait_ms=(effective-max(planned, pred_done))*1000 if pred_done is not None else 0.)
        await asyncio.sleep(max(0., effective-(time.monotonic()-origin)))
        timing["eligible_observed_s"] = time.monotonic()-origin
        timing["release_observed_s"] = timing["eligible_observed_s"]
        timing["scheduler_delay_ms"] = (timing["eligible_observed_s"]-effective)*1000
        async with semaphore:
            timing["concurrency_acquired_s"] = time.monotonic()-origin
            timing["concurrency_wait_ms"] = (timing["concurrency_acquired_s"]-timing["eligible_observed_s"])*1000
            loop = asyncio.get_running_loop()
            result = await loop.run_in_executor(executor, lambda: perform_request(record, payloads[record.request_id],
                base_url=base_url, timeout_s=timeout_s, headers=headers or {}, origin=origin,
                drain_deadline_s=drain_deadline_s, timing=dict(timing), live_results=live_results))
        record_result(record, result)

    tasks = [asyncio.create_task(one(r), name=r.request_id) for r in records]
    drain_exceeded = False
    try:
        done, pending = await asyncio.wait(tasks, timeout=max(0., drain_deadline_s-(time.monotonic()-origin)))
        # Unexpected local errors must stop the run instead of leaving missing records.
        for task in done:
            if not task.cancelled() and task.exception() is not None:
                raise task.exception()
        if pending:
            drain_exceeded = True
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            # Each in-flight worker has the same absolute wall-clock deadline.
            # Let its watchdog close the response, then preserve its actual
            # attempt/send/usage fields rather than inventing an unsent row.
            await asyncio.to_thread(executor.shutdown, wait=True, cancel_futures=True)
            now = time.monotonic()-origin
            for rec in records:
                if rec.request_id not in results:
                    if rec.request_id in live_results:
                        result = dict(live_results[rec.request_id])
                        result["status_at_drain"] = result["status"]
                    else:
                        result = base_result(rec)
                        result.update(live_timing.get(rec.request_id, {}))
                    result.update(status="drain_timeout", error_type="drain_timeout", completed_s=now)
                    record_result(rec, result)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        executor.shutdown(wait=True, cancel_futures=True)
        stream.close()
    elapsed = time.monotonic()-origin
    duration = max(r["completed_s"] for r in results.values())-first_arrival
    rows = list(results.values())
    summary = dict(schema=SCHEMA, started_utc=started_utc, completed_utc=utc(), input_sha256=input_sha256,
        origin_monotonic_s=origin, origin_wall_time_s=origin_wall,
        origin_clock_pair_uncertainty_s=origin_pair_uncertainty,
        frozen_protocol_sha256=frozen_protocol_sha256, policy=policy, replay_wall_s=duration,
        replay_mode=mode, plan_sha256=plan.sha256 if plan else None, plan_seed=plan.seed if plan else None,
        replay_elapsed_s=elapsed, first_planned_arrival_s=first_arrival, drain_deadline_s=drain_deadline_s,
        drain_timed_out=drain_exceeded, **aggregate(rows, duration_s=duration))
    summary["stream_audit_passed"] = len(results) == len(records) and summary["successful_requests"] == len(records)
    summary["performance_comparison_valid"] = summary["stream_audit_passed"]
    summary["failure_denominator_policy"] = "retain all terminal rows and complete replay wall denominator; failed runs are diagnostic only"
    summary["cache_analysis_ready"] = summary["stream_audit_passed"] and summary["cache_usage_requests"] == len(records)
    summary["by_region"] = {region: aggregate([r for r in rows if r["source_region"] == region], duration_s=duration)
                            for region in ("agent", "request")}
    summary["by_schedule_phase"] = {phase: aggregate([r for r in rows if r["schedule_phase"] == phase], duration_s=duration)
        for phase in sorted({r["schedule_phase"] for r in rows if r["schedule_phase"] is not None})}
    summary["requests_sha256"] = hashlib.sha256((output/"requests.jsonl").read_bytes()).hexdigest()
    atomic_json(output / "summary.json", summary)
    atomic_json(output / "progress.json", dict(schema=SCHEMA, status="completed" if summary["stream_audit_passed"] else "failed",
        updated_utc=utc(), planned_requests=len(records), terminal_requests=len(results),
        successful_requests=summary["successful_requests"], failed_requests=summary["failed_requests"],
        skipped_dependency_requests=summary["skipped_dependency_requests"], inflight=0,
        drain_timeout_requests=summary["drain_timeout_requests"], replay_elapsed_s=elapsed))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policy", choices=POLICIES, required=True)
    parser.add_argument("--mode", "--replay-mode", choices=("fixed_context", "causal", "phase_gated_closed_loop"), required=True)
    parser.add_argument("--plan", "--arrival-plan", type=Path, required=True, help="Frozen release sidecar shared across all compared methods")
    parser.add_argument("--max-inflight", type=int, default=128)
    parser.add_argument("--timeout-s", type=float, default=1800)
    parser.add_argument("--drain-timeout-s", type=float, default=7200)
    parser.add_argument("--manifest", type=Path, default=ROOT/"manifest.json")
    parser.add_argument("--protocol", type=Path, default=ROOT/"protocol.json")
    parser.add_argument("--allow-unmanifested-input", action="store_true", help="Explicit smoke-test input only; recorded in runtime protocol")
    parser.add_argument("--headers-file", type=Path)
    args = parser.parse_args()
    records, input_sha = load_trace(args.input)
    plan = load_plan(args.plan, records, input_sha256=input_sha)
    manifest_raw = args.manifest.read_bytes()
    manifest = json.loads(manifest_raw)
    if not args.allow_unmanifested_input:
        known = [v for v in manifest.get("artifacts", {}).values()
                 if (args.manifest.parent / v["path"]).resolve() == args.input.resolve()]
        if len(known) != 1 or known[0]["sha256"] != input_sha:
            raise ReplayInputError("Input path/hash must match the frozen manifest.")
    protocol_raw = args.protocol.read_bytes()
    frozen = json.loads(protocol_raw)
    expected_protocol = manifest.get("artifacts", {}).get("protocol.json", {}).get("sha256")
    if expected_protocol != hashlib.sha256(protocol_raw).hexdigest():
        raise ReplayInputError("Frozen protocol digest does not match the input manifest.")
    if (not frozen.get("requires_gap_aware_adapter") or frozen.get("generation", {}).get("max_tokens") != 16
            or frozen.get("transport", {}).get("automatic_POST_retries") is not False):
        raise ReplayInputError("Unexpected frozen protocol contract.")
    headers = {}
    if args.headers_file:
        headers = json.loads(args.headers_file.read_text())
        if not isinstance(headers, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k,v in headers.items()):
            raise ReplayInputError("headers-file must contain a string-to-string JSON object.")
    if os.environ.get("FLEXKV_API_KEY") and not any(k.lower() == "authorization" for k in headers):
        headers["Authorization"] = "Bearer " + os.environ["FLEXKV_API_KEY"]
    summary = asyncio.run(replay(records, output=args.output, base_url=args.base_url, model=args.model,
        policy=args.policy, max_inflight=args.max_inflight, timeout_s=args.timeout_s,
        drain_timeout_s=args.drain_timeout_s, headers=headers, input_sha256=input_sha,
        frozen_protocol_sha256=hashlib.sha256(protocol_raw).hexdigest(),
        input_manifest_sha256=hashlib.sha256(manifest_raw).hexdigest(),
        input_manifest_verified=not args.allow_unmanifested_input, mode=args.mode, plan=plan))
    print(dumps(dict(status="completed" if summary["stream_audit_passed"] else "failed",
        requests=summary["terminal_requests"], successful=summary["successful_requests"],
        cache_analysis_ready=summary["cache_analysis_ready"])))
    return 0 if summary["stream_audit_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
