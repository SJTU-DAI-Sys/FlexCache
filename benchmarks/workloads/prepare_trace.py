#!/usr/bin/env python3
"""Convert ordered OpenAI-compatible requests into a DeepSeek-V4 fixed-16 benchmark trace."""
import argparse
import json
from pathlib import Path
import sys

BENCHMARKS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BENCHMARKS), str(BENCHMARKS.parent / "src")]
import replay_http as replay
from flexkv_vllm.classifier_assets.derived_input import DerivedInputExtractor


def convert(source, target):
    extractor = DerivedInputExtractor()
    sessions = {}
    with source.open() as stream, target.open("x") as output:
        for i, line in enumerate(stream):
            if not line.strip():
                continue
            item = json.loads(line)
            sid = item["session_id"]
            prev_id, turn = sessions.get(sid, (None, 0))
            rid = item.get("request_id", f"request-{i}")
            original = item["body"]
            body = {**original, "max_tokens": 16, "min_tokens": 16, "ignore_eos": True,
                    "temperature": 0, "reasoning_effort": "none",
                    "chat_template_kwargs": {**original.get("chat_template_kwargs", {}), "thinking": False}}
            if "max_completion_tokens" in body:
                body.pop("max_completion_tokens")
            result, = extractor.extract_many([body])
            if result["arrival_status"] != "ok":
                raise ValueError(f"Cannot reconstruct the prompt on line {i+1}: {result['arrival_error']}")
            row = dict(request_id=rid, session_id=sid, turn=turn, region=item["region"],
                       body=body, predecessor_request_id=prev_id, predecessor_gap_s=0, ready_s=i,
                       expected_prompt_tokens=result["arrival_prompt_token_count"],
                       source_body_sha256=replay.digest(original, sorted_keys=True),
                       wire_body_sha256=replay.digest(body), schedule_phase_index=item.get("schedule_phase_index", 0))
            if "source_family" in item:
                row["source_family"] = item["source_family"]
            output.write(replay.dumps(row) + "\n")
            sessions[sid] = (rid, turn+1)
    records, sha = replay.load_trace(target)
    phases = sorted({r.schedule_phase_index for r in records})
    if phases != list(range(len(phases))):
        raise ValueError("Phase numbers must start at zero and be contiguous")
    return {"requests": len(records), "sessions": len(sessions), "sha256": sha}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="JSONL rows with session_id, region and body")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    from tempfile import TemporaryDirectory
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        result = convert(args.input, Path(tmp) / "requests.jsonl")
        # Linking in the destination filesystem publishes the complete file without overwriting an existing trace.
        args.output.hardlink_to(Path(tmp) / "requests.jsonl")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
