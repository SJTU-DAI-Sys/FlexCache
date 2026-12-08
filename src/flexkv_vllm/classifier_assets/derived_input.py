#!/usr/bin/env python3
"""CPU-only, versioned reconstruction of request prefixes under one V4 template.

These are newly computed arrival features, not captured ``tokenized.*`` values.
Nothing is written into client.input_ids or req.*. No response is consulted.
Only the vendor encoder, tokenizers and regex are needed; vLLM is not imported.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any, Iterable, Mapping, Sequence

HERE = Path(__file__).resolve().parent
VERSION = "reconstructed_v4_tokenization_v2"


class UnsupportedInput(ValueError):
    """The prefix cannot be reconstructed without inventing unavailable input."""


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def text_content(value: Any) -> str:
    """Normalize textual content parts; never fetch or guess media contents."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if not isinstance(value, list):
        raise UnsupportedInput("nontext_content_object")
    parts = []
    for part in value:
        if isinstance(part, str):
            parts.append(part)
            continue
        if not isinstance(part, Mapping):
            raise UnsupportedInput("invalid_content_part")
        kind = part.get("type")
        if kind in ("text", "input_text", "output_text"):
            if not isinstance(part.get("text"), str):
                raise UnsupportedInput("text_part_without_text")
            parts.append(part["text"])
        elif kind == "refusal" and isinstance(part.get("refusal"), str):
            parts.append(part["refusal"])
        else:
            raise UnsupportedInput("unsupported_content_part:" + str(kind))
    return "\n\n".join(parts)


def tool_definition(tool: Any) -> dict:
    """Keep full advertised schemas, adding only the encoder's function wrapper.

    Native namespace/custom/builtin schemas remain verbatim inside that wrapper.
    This is a documented representation for reconstruction, not a claim that a
    target OpenAI serving endpoint would accept every original tool schema.
    """
    if not isinstance(tool, Mapping):
        raise UnsupportedInput("invalid_tool_definition")
    if isinstance(tool.get("function"), Mapping):
        function = copy.deepcopy(dict(tool["function"]))
    else:
        function = copy.deepcopy(dict(tool))
    return {"type": "function", "function": function}


def tool_call(name: Any, arguments: Any, call_id: Any = None) -> dict:
    if not isinstance(name, str) or not name:
        raise UnsupportedInput("tool_call_without_name")
    if isinstance(arguments, str):
        try:
            decoded = json.loads(arguments)
        except (TypeError, ValueError) as error:
            raise UnsupportedInput("tool_arguments_not_json_object") from error
    else:
        decoded = arguments
    if not isinstance(decoded, Mapping):
        raise UnsupportedInput("tool_arguments_not_json_object")
    result = {"type": "function", "function": {"name": name, "arguments": copy.deepcopy(dict(decoded))}}
    if call_id is not None:
        result["id"] = str(call_id)
    return result


def chat_messages(body: Mapping[str, Any]) -> tuple[list[dict], list[dict], list[str]]:
    raw = body.get("messages")
    if not isinstance(raw, list):
        raise UnsupportedInput("messages_not_observed")
    messages = []
    for item in raw:
        if not isinstance(item, Mapping):
            raise UnsupportedInput("invalid_message")
        role = item.get("role")
        if role not in ("system", "developer", "user", "assistant", "tool", "function"):
            raise UnsupportedInput("unsupported_role:" + str(role))
        message = {"role": "tool" if role == "function" else role, "content": text_content(item.get("content"))}
        if item.get("tool_call_id") is not None:
            message["tool_call_id"] = str(item["tool_call_id"])
        calls = []
        for call in item.get("tool_calls") or []:
            function = call.get("function") if isinstance(call, Mapping) else None
            if not isinstance(function, Mapping):
                raise UnsupportedInput("tool_call_without_function")
            calls.append(tool_call(function.get("name"), function.get("arguments"), call.get("id")))
        if item.get("function_call"):
            call = item["function_call"]
            calls.append(tool_call(call.get("name"), call.get("arguments")))
        if calls:
            message["tool_calls"] = calls
        reasoning = item.get("reasoning", item.get("reasoning_content"))
        if reasoning is not None:
            message["reasoning"] = text_content(reasoning)
        messages.append(message)
    native_tools = body.get("tools") or body.get("functions") or []
    if not isinstance(native_tools, list):
        raise UnsupportedInput("tools_not_list")
    return messages, [tool_definition(t) for t in native_tools], []


def responses_messages(body: Mapping[str, Any]) -> tuple[list[dict], list[dict], list[str]]:
    messages, tools, warnings = [], [], []
    if body.get("instructions"):
        messages.append({"role": "system", "content": text_content(body["instructions"])})
    for tool in body.get("tools") or []:
        tools.append(tool_definition(tool))
    items = body.get("input")
    if isinstance(items, str):
        items = [{"type": "message", "role": "user", "content": items}]
    if not isinstance(items, list):
        raise UnsupportedInput("responses_input_not_observed")
    for item in items:
        if not isinstance(item, Mapping):
            raise UnsupportedInput("invalid_responses_item")
        kind = item.get("type", "message")
        if kind == "message":
            role = item.get("role", "user")
            if role not in ("system", "developer", "user", "assistant"):
                raise UnsupportedInput("unsupported_responses_role:" + str(role))
            messages.append({"role": role, "content": text_content(item.get("content"))})
        elif kind == "additional_tools":
            tools.extend(tool_definition(t) for t in item.get("tools") or [])
        elif kind in ("function_call", "custom_tool_call"):
            args = {"input": item.get("input", "")} if kind == "custom_tool_call" else item.get("arguments")
            messages.append({"role": "assistant", "content": "", "tool_calls": [tool_call(item.get("name"), args, item.get("call_id", item.get("id")))]})
        elif kind in ("function_call_output", "custom_tool_call_output"):
            message = {"role": "tool", "content": text_content(item.get("output"))}
            if item.get("call_id") is not None:
                message["tool_call_id"] = str(item["call_id"])
            messages.append(message)
        elif kind == "reasoning":
            summary = item.get("summary") or []
            # Summary parts use summary_text; encrypted opaque bytes are not text.
            parts = []
            for part in summary:
                if not isinstance(part, Mapping) or part.get("type") not in ("summary_text", "text") or not isinstance(part.get("text"), str):
                    raise UnsupportedInput("unsupported_reasoning_summary")
                parts.append(part["text"])
            if parts:
                messages.append({"role": "assistant", "content": "", "reasoning": "\n\n".join(parts)})
            if item.get("encrypted_content"):
                warnings.append("opaque_encrypted_reasoning_not_reconstructed")
        else:
            raise UnsupportedInput("unsupported_responses_item:" + str(kind))
    return messages, tools, warnings


def anthropic_messages(body: Mapping[str, Any]) -> tuple[list[dict], list[dict], list[str]]:
    messages, tools = [], [tool_definition(t) for t in body.get("tools") or []]
    if body.get("system"):
        messages.append({"role": "system", "content": text_content(body["system"])})
    raw = body.get("messages")
    if not isinstance(raw, list):
        raise UnsupportedInput("messages_not_observed")
    for item in raw:
        # Captured compatible gateways may retain explicit system/developer
        # messages even when their content blocks follow the Anthropic format.
        if not isinstance(item, Mapping) or item.get("role") not in ("system", "developer", "user", "assistant", "tool"):
            raise UnsupportedInput("invalid_anthropic_message")
        content = item.get("content")
        if not isinstance(content, list):
            messages.append({"role": item["role"], "content": text_content(content)})
            continue
        texts, calls, results, reasoning = [], [], [], []
        for block in content:
            kind = block.get("type") if isinstance(block, Mapping) else None
            if kind == "text":
                texts.append(text_content([block]))
            elif kind == "thinking":
                if not isinstance(block.get("thinking"), str):
                    raise UnsupportedInput("invalid_thinking_block")
                reasoning.append(block["thinking"])
            elif kind == "tool_use":
                calls.append(tool_call(block.get("name"), block.get("input"), block.get("id")))
            elif kind == "tool_result":
                results.append({"role": "tool", "tool_call_id": str(block.get("tool_use_id", "")), "content": text_content(block.get("content"))})
            else:
                raise UnsupportedInput("unsupported_anthropic_block:" + str(kind))
        if texts or calls or reasoning or not results:
            message = {"role": item["role"], "content": "\n\n".join(texts)}
            if calls:
                message["tool_calls"] = calls
            if reasoning:
                message["reasoning"] = "\n\n".join(reasoning)
            messages.append(message)
        messages.extend(results)
    return messages, tools, []


def normalize_prefix(body: Mapping[str, Any], protocol: str) -> tuple[list[dict], list[dict], list[str]]:
    if not isinstance(body, Mapping):
        raise UnsupportedInput("body_not_object")
    if body.get("input_ids") is not None or body.get("input_embeds") is not None:
        raise UnsupportedInput("pretokenized_or_embedded_input_has_no_reconstructed_text")
    if any(body.get(k) is not None for k in ("image", "audio", "video", "image_data", "audio_data", "video_data")):
        raise UnsupportedInput("multimodal_input_not_reconstructed")
    handlers = {"chat": chat_messages, "responses": responses_messages, "anthropic": anthropic_messages}
    if protocol not in handlers:
        raise UnsupportedInput("unsupported_protocol:" + str(protocol))
    messages, tools, warnings = handlers[protocol](body)
    if not messages:
        raise UnsupportedInput("empty_conversation")
    return messages, tools, warnings


class DerivedInputExtractor:
    def __init__(self, tokenizer_path: str | Path | None = None, encoding_path: str | Path | None = None):
        from tokenizers import Tokenizer
        self.tokenizer_path = Path(tokenizer_path or HERE / "vendor/tokenizer.json")
        if self.tokenizer_path.is_dir():
            self.tokenizer_path /= "tokenizer.json"
        self.encoding_path = Path(encoding_path or HERE / "vendor/deepseek_v4_encoding.py")
        spec = importlib.util.spec_from_file_location("arrival_fixed_v4_encoder", self.encoding_path)
        if spec is None or spec.loader is None:
            raise RuntimeError("cannot_load_fixed_encoder")
        encoder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(encoder)
        self.encode_messages = encoder.encode_messages
        self.tokenizer = Tokenizer.from_file(str(self.tokenizer_path))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()

    def manifest(self) -> dict:
        config = self.tokenizer_path.with_name("tokenizer_config.json")
        return {"version": VERSION, "provenance": "reconstructed_v4_tokenization_not_native_capture",
                "model": "DeepSeek-V4-Flash", "thinking_mode": "chat", "drop_thinking": True,
                "add_special_tokens": False, "truncation": False, "padding": False,
                "tokenizer_sha256": file_sha256(self.tokenizer_path),
                "tokenizer_config_sha256": file_sha256(config) if config.exists() else None,
                "encoder_sha256": file_sha256(self.encoding_path), "extractor_sha256": file_sha256(Path(__file__)),
                "packages": {p: importlib.metadata.version(p) for p in ("tokenizers", "regex")},
                "policy": {"all_sources": "same fixed V4 chat encoder; no label/source/model/default sampling inputs",
                           "text_parts": "explicit textual parts joined with two newlines; media unsupported",
                           "tools": "OpenAI function body unwrapped; all other advertised schemas retained verbatim in encoder function wrapper",
                           "responses_custom_calls": "literal custom input wrapped in input argument; visible historical reasoning retained; opaque bytes flagged",
                           "input_boundary": "only request body prefix; no future responses; no client.input_ids or req.* mutation",
                           "measurement": "Python len(rendered V4 prompt) and exact local tokenizer token count; not raw messages character count",
                           "limitations": "protocol canonicalization is a declared reconstruction convention; native endpoint acceptance and native served token IDs are not claimed"}}

    def render(self, body: Mapping[str, Any], protocol: str = "chat") -> tuple[str, list[str]]:
        messages, tools, warnings = normalize_prefix(body, protocol)
        messages = copy.deepcopy(messages)
        # vLLM 0.34 attaches tool definitions to the first system message.
        if tools:
            system = next((message for message in messages if message["role"] == "system"), None)
            if system is None:
                system = {"role": "system"}
                messages.insert(0, system)
            system["tools"] = tools
        prompt = self.encode_messages(messages, thinking_mode="chat", drop_thinking=True, reasoning_effort=None)
        return prompt, warnings

    def extract_many(self, bodies: Sequence[Mapping[str, Any]], protocols: Sequence[str] | None = None,
                     include_token_ids: bool = False) -> list[dict]:
        protocols = list(protocols) if protocols is not None else ["chat"] * len(bodies)
        if len(bodies) != len(protocols):
            raise ValueError("protocol_count_mismatch")
        results, prompts, positions = [], [], []
        for i, (body, protocol) in enumerate(zip(bodies, protocols)):
            result = {"arrival_status": "unsupported", "arrival_version": VERSION,
                      "arrival_input_protocol": protocol, "arrival_rendered_prompt_chars": None,
                      "arrival_prompt_token_count": None, "arrival_prompt_sha256": None}
            try:
                prompt, warnings = self.render(body, protocol)
                result.update(arrival_status="ok", arrival_rendered_prompt_chars=len(prompt),
                              arrival_prompt_sha256=hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                              arrival_normalization_warnings=sorted(set(warnings)))
                positions.append(i)
                prompts.append(prompt)
            except (UnsupportedInput, ValueError, TypeError, KeyError, AssertionError, NotImplementedError) as error:
                # Never substitute a zero length or fabricated content on failure.
                result["arrival_error"] = type(error).__name__ + ":" + str(error).splitlines()[0][:180]
            results.append(result)
        if prompts:
            encoded = self.tokenizer.encode_batch(prompts, add_special_tokens=False)
            for position, encoding in zip(positions, encoded):
                results[position]["arrival_prompt_token_count"] = len(encoding.ids)
                if include_token_ids:
                    results[position]["arrival_reconstructed_token_ids"] = encoding.ids
        return results


def batches(stream: Iterable[str], size: int):
    batch = []
    for line in stream:
        if line.strip():
            item = json.loads(line)
            if not isinstance(item, dict):
                raise ValueError("JSONL records must be objects")
            batch.append(item)
            if len(batch) == size:
                yield batch
                batch = []
    if batch:
        yield batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="JSONL {id, body, protocol}; stdin if omitted")
    parser.add_argument("--output", type=Path, help="JSONL derived features; stdout if omitted")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--tokenizer-path", type=Path)
    parser.add_argument("--encoding-path", type=Path)
    parser.add_argument("--protocol", choices=("chat", "responses", "anthropic"), default="chat")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--include-token-ids", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    extractor = DerivedInputExtractor(args.tokenizer_path, args.encoding_path)
    manifest = extractor.manifest()
    counts = {"rows": 0, "ok": 0, "unsupported": 0}
    source = args.input.open() if args.input else sys.stdin
    destination = args.output.open("w") if args.output else sys.stdout
    try:
        for items in batches(source, args.batch_size):
            bodies = [item.get("body", item) for item in items]
            protocols = [item.get("protocol", args.protocol) for item in items]
            for item, result in zip(items, extractor.extract_many(bodies, protocols, args.include_token_ids)):
                for key in ("id", "row_id", "row_index", "parent_id"):
                    if key in item:
                        result[key] = item[key]
                destination.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
                counts["rows"] += 1
                counts[result["arrival_status"]] += 1
            destination.flush()
    finally:
        if args.input:
            source.close()
        if args.output:
            destination.close()
        manifest["counts"] = counts
        args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
