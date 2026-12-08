"""Resolve native workload evidence after moving it to another machine."""
import hashlib
import json
from pathlib import Path


def audited_inputs(receipt_path, input_dir, *, need_checks=False):
    receipt = json.loads(receipt_path.read_text())
    if receipt["status"] != "passed":
        raise ValueError(f"Source receipt must record a passed audit: {receipt_path}")
    records = dict(receipt["inputs"])
    keys = ["trace", "native_token_ids", "classifications"]
    if need_checks:
        records["checks"] = receipt["detail"]
        keys.append("checks")
    result = {}
    for key in keys:
        record = records[key]
        name = Path(record["path"]).name
        for folder in (input_dir, receipt_path.parent):
            path = folder / name
            if path.is_file():
                with path.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() == record["sha256"]:
                        result[key] = path
                        break
        else:
            raise ValueError(f"Missing {name} with the SHA256 recorded in {receipt_path}")
    return result
