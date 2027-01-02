# SPDX-License-Identifier: Apache-2.0
"""
Auto-detecting tool call parser for vllm-mlx.

Automatically detects and parses tool calls from various model formats.
"""

import json
import math
import re
import uuid
from collections.abc import Callable, Sequence
from typing import Any

from .abstract_tool_parser import (
    ExtractedToolCallInformation,
    ToolParser,
    ToolParserManager,
)
from .deepseek_v4_tool_parser import (
    TOOL_CALLS_START as DSML_TOOL_CALLS_START,
)
from .deepseek_v4_tool_parser import DeepSeekV4ToolParser
from .gemma4_tool_parser import Gemma4ToolParser
from .glm47_tool_parser import Glm47ToolParser

_NEMOTRON_PARAM_PATTERN = re.compile(r"<parameter=([^>]+)>(.*?)</parameter>", re.DOTALL)


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Non-finite JSON number: {value}")
    return number


def _resolve_ref(ref: Any, root: dict[str, Any]) -> Any:
    """Return the target of a local ``#/$defs/Name`` reference, or None."""
    if not isinstance(ref, str) or not ref.startswith("#/"):
        return None
    target: Any = root
    for part in ref[2:].split("/"):
        if not isinstance(target, dict):
            return None
        target = target.get(part.replace("~1", "/").replace("~0", "~"))
    return target


def _schema_allows(
    schema: Any, kind: str, root: dict[str, Any], seen: tuple[str, ...] = ()
) -> bool:
    """Whether a parameter schema accepts a JSON type, also when composed."""
    if not isinstance(schema, dict):
        return False
    declared = schema.get("type")
    if declared == kind or (isinstance(declared, list) and kind in declared):
        return True
    if declared is None and kind == "string":
        # An enum without a type still tells that its values are text.
        values = schema.get("enum")
        values = values if isinstance(values, list) else [schema.get("const")]
        if any(isinstance(value, str) for value in values):
            return True
    ref = schema.get("$ref")
    if isinstance(ref, str) and ref not in seen:
        if _schema_allows(_resolve_ref(ref, root), kind, root, (*seen, ref)):
            return True
    return any(
        _schema_allows(option, kind, root, seen)
        for group in ("anyOf", "oneOf", "allOf")
        if isinstance(schema.get(group), list)
        for option in schema[group]
    )


def _decode_json_value(value: str) -> Any:
    value = value.strip()
    try:
        return json.loads(
            value, parse_float=_finite_float, parse_constant=_finite_float
        )
    except ValueError:
        # Not JSON, or a non-finite number that JSON cannot represent.
        return value


def parse_nemotron_parameters(
    name: str,
    params_block: str,
    request: dict[str, Any] | None,
    decode: Callable[[str], Any] = _decode_json_value,
) -> dict[str, Any]:
    """Decode the XML parameters of a ``<function=name>`` call.

    Parameters that the tool declares as strings keep their text. ``decode``
    converts all the others.
    """
    properties = {}
    root: dict[str, Any] = {}
    for tool in (request or {}).get("tools") or ():
        function = tool.get("function") if isinstance(tool, dict) else None
        if not isinstance(function, dict) or function.get("name") != name:
            continue
        parameters = function.get("parameters")
        if isinstance(parameters, dict):
            root = parameters
            parameters = _resolve_ref(root.get("$ref"), root) or root
        if isinstance(parameters, dict) and isinstance(
            parameters.get("properties"), dict
        ):
            properties = parameters["properties"]
        break

    arguments = {}
    for key, value in _NEMOTRON_PARAM_PATTERN.findall(params_block):
        key = key.strip()
        # Multiline calls frame parameter values with one newline on each side.
        # A lone newline cannot be both of them.
        if len(value) >= 2 and value.startswith("\n") and value.endswith("\n"):
            value = value[1:-1]
        schema = properties.get(key)
        if _schema_allows(schema, "string", root):
            is_null = value.strip() == "null" and _schema_allows(schema, "null", root)
            arguments[key] = None if is_null else value
        else:
            arguments[key] = decode(value)
    return arguments


def generate_tool_id() -> str:
    """Generate a unique tool call ID."""
    return f"call_{uuid.uuid4().hex[:8]}"


@ToolParserManager.register_module(["auto", "generic"])
class AutoToolParser(ToolParser):
    """
    Auto-detecting tool call parser.

    Tries multiple formats in order:
    1. Gemma 4: <|tool_call>call:name{...}<tool_call|>
    1b. DeepSeek-V4 DSML: <｜DSML｜tool_calls>...
    1c. GLM-4.7: <tool_call>name\n<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>
    2. Mistral: [TOOL_CALLS] ...
    3. Qwen bracket: [Calling tool: func_name({...})]
    4. Qwen/Hermes XML: <tool_call>{"name": "...", "arguments": {...}}</tool_call>
    5. Llama: <function=name>{"arg": "value"}</function>
    6. Nemotron: <tool_call><function=name>...</function></tool_call>
    7. Raw JSON: {"name": "...", "arguments": {...}}

    This is the default parser when no specific parser is selected.
    """

    # Patterns for different formats
    MISTRAL_TOKEN = "[TOOL_CALLS]"
    MISTRAL_ARGS_TOKEN = "[ARGS]"

    # GLM-4.7's native format opens with a bare function name right after
    # <tool_call> (e.g. "Bash\n<arg_key>..." or "Bash</tool_call>" for a
    # no-arg call). Qwen/Hermes's XML format opens with a JSON object
    # ("{...}") instead, so anchoring on a leading identifier char keeps
    # this from ever matching Qwen's blob. Detection has to be stricter
    # than Glm47ToolParser's own FUNC_DETAIL_PATTERN, which is ambiguous
    # and does match Qwen's blob.
    GLM_NATIVE_PATTERN = re.compile(
        r"<tool_call>\s*[A-Za-z_][\w.]*\s*(?:\n|<arg_key>|</tool_call>)"
    )

    QWEN_BRACKET_PATTERN = re.compile(
        r"\[Calling tool:\s*(\w+)\((\{.*?\})\)\]", re.DOTALL
    )
    QWEN_XML_PATTERN = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
    LLAMA_PATTERN = re.compile(r"<function=([^>]+)>(\{.*?\})</function>", re.DOTALL)
    NEMOTRON_PATTERN = re.compile(
        r"<tool_call>\s*<function=([^>]+)>(.*?)</function>\s*</tool_call>", re.DOTALL
    )
    BARE_BRACKET_PATTERN = re.compile(r"\[(\w+)\((\{.*?\})\)\]", re.DOTALL)
    BARE_BRACKET_PARTIAL_PATTERN = re.compile(r"\[\w+\($")
    # Auto includes DSML, whose opening marker must be buffered from its first
    # ``<`` rather than after the complete marker becomes visible.
    REQUIRES_EAGER_STREAMING = True

    def __init__(self, tokenizer=None):
        super().__init__(tokenizer)
        self._dsml_parser = DeepSeekV4ToolParser(tokenizer)
        self._legacy_stream_text = ""
        self._legacy_stream_request: dict[str, Any] | None = None

    def reset(self) -> None:
        super().reset()
        self._dsml_parser.reset()
        self._legacy_stream_text = ""
        self._legacy_stream_request = None

    def extract_tool_calls(
        self, model_output: str, request: dict[str, Any] | None = None
    ) -> ExtractedToolCallInformation:
        """
        Extract tool calls by trying all known formats.
        """
        tool_calls: list[dict[str, Any]] = []
        cleaned_text = model_output

        # 1. Try Gemma 4 format (most distinctive marker)
        if "<|tool_call>" in model_output:
            gemma_parser = Gemma4ToolParser()
            result = gemma_parser.extract_tool_calls(model_output, request)
            if result.tools_called:
                return result

        # 1b. Try DeepSeek-V4 DSML. The marker carries the model's private
        # ｜DSML｜ token, so a false positive is not realistic.
        if DSML_TOOL_CALLS_START in model_output:
            dsml_parser = DeepSeekV4ToolParser()
            result = dsml_parser.extract_tool_calls(model_output, request)
            if result.tools_called:
                return result

        # 1c. Try GLM-4.7 native format (bare name after <tool_call>, not
        # JSON) before falling through to the Qwen/Hermes XML pattern below,
        # which expects a JSON object there instead.
        # Inspect the first opening tag only. Searching later tags can mistake
        # literal GLM markup inside a Qwen/Hermes JSON argument for a tool call.
        tool_call_start = model_output.find("<tool_call>")
        if tool_call_start >= 0 and self.GLM_NATIVE_PATTERN.match(
            model_output, tool_call_start
        ):
            glm_parser = Glm47ToolParser()
            result = glm_parser.extract_tool_calls(model_output, request)
            if result.tools_called:
                return result

        # 2. Try Mistral format
        if self.MISTRAL_TOKEN in model_output:
            parts = model_output.split(self.MISTRAL_TOKEN)
            content = parts[0].strip()
            raw_tool_calls = parts[1:]

            for raw in raw_tool_calls:
                raw = raw.strip()
                if not raw:
                    continue

                # New Mistral formats: func_name[ARGS]{...} (v11+) and
                # func_name{...}
                if not raw.startswith("[") and "{" in raw:
                    args_idx = raw.find(self.MISTRAL_ARGS_TOKEN)
                    end_name = raw.find("{")
                    if 0 <= args_idx < end_name:
                        name = raw[:args_idx].strip()
                        args = raw[args_idx + len(self.MISTRAL_ARGS_TOKEN) :]
                    else:
                        name = raw[:end_name].strip()
                        args = raw[end_name:]
                    if name:
                        tool_calls.append(
                            {"id": generate_tool_id(), "name": name, "arguments": args}
                        )
                    continue

                # Old Mistral format: [{"name": "...", "arguments": {...}}]
                try:
                    parsed = json.loads(raw)
                    if isinstance(parsed, list):
                        for item in parsed:
                            if isinstance(item, dict) and "name" in item:
                                args = item.get("arguments", {})
                                tool_calls.append(
                                    {
                                        "id": generate_tool_id(),
                                        "name": item["name"],
                                        "arguments": (
                                            json.dumps(args, ensure_ascii=False)
                                            if isinstance(args, dict)
                                            else str(args)
                                        ),
                                    }
                                )
                except json.JSONDecodeError:
                    pass

            if tool_calls:
                return ExtractedToolCallInformation(
                    tools_called=True,
                    tool_calls=tool_calls,
                    content=content if content else None,
                )

        # 3. Try Qwen bracket pattern
        bracket_matches = self.QWEN_BRACKET_PATTERN.findall(model_output)
        for name, args_str in bracket_matches:
            try:
                arguments = json.loads(args_str)
                tool_calls.append(
                    {
                        "id": generate_tool_id(),
                        "name": name.strip(),
                        "arguments": (
                            json.dumps(arguments, ensure_ascii=False)
                            if isinstance(arguments, dict)
                            else str(arguments)
                        ),
                    }
                )
            except json.JSONDecodeError:
                tool_calls.append(
                    {
                        "id": generate_tool_id(),
                        "name": name.strip(),
                        "arguments": args_str,
                    }
                )

        if bracket_matches:
            cleaned_text = self.QWEN_BRACKET_PATTERN.sub("", cleaned_text).strip()

        # 4. Try bare bracket format: [func({...})]
        bare_matches = self.BARE_BRACKET_PATTERN.findall(cleaned_text)
        for name, args_str in bare_matches:
            try:
                arguments = json.loads(args_str)
                tool_calls.append(
                    {
                        "id": generate_tool_id(),
                        "name": name.strip(),
                        "arguments": (
                            json.dumps(arguments, ensure_ascii=False)
                            if isinstance(arguments, dict)
                            else str(arguments)
                        ),
                    }
                )
            except json.JSONDecodeError:
                tool_calls.append(
                    {
                        "id": generate_tool_id(),
                        "name": name.strip(),
                        "arguments": args_str,
                    }
                )

        if bare_matches:
            cleaned_text = self.BARE_BRACKET_PATTERN.sub("", cleaned_text).strip()

        # 5. Try Nemotron pattern (before Qwen XML as it's more specific)
        nemotron_matches = self.NEMOTRON_PATTERN.findall(cleaned_text)
        for name, params_block in nemotron_matches:
            name = name.strip()
            arguments = parse_nemotron_parameters(name, params_block, request)
            tool_calls.append(
                {
                    "id": generate_tool_id(),
                    "name": name,
                    "arguments": json.dumps(arguments, ensure_ascii=False),
                }
            )

        if nemotron_matches:
            cleaned_text = self.NEMOTRON_PATTERN.sub("", cleaned_text).strip()

        # 6. Try Qwen/Hermes XML pattern
        xml_matches = self.QWEN_XML_PATTERN.findall(cleaned_text)
        for match in xml_matches:
            try:
                data = json.loads(match)
                name = data.get("name", "")
                arguments = data.get("arguments", {})
                if name:
                    tool_calls.append(
                        {
                            "id": generate_tool_id(),
                            "name": name,
                            "arguments": (
                                json.dumps(arguments, ensure_ascii=False)
                                if isinstance(arguments, dict)
                                else str(arguments)
                            ),
                        }
                    )
            except json.JSONDecodeError:
                continue

        if xml_matches:
            cleaned_text = self.QWEN_XML_PATTERN.sub("", cleaned_text).strip()

        # 7. Try Llama pattern
        llama_matches = self.LLAMA_PATTERN.findall(cleaned_text)
        for name, args_str in llama_matches:
            try:
                arguments = json.loads(args_str)
                tool_calls.append(
                    {
                        "id": generate_tool_id(),
                        "name": name.strip(),
                        "arguments": (
                            json.dumps(arguments, ensure_ascii=False)
                            if isinstance(arguments, dict)
                            else str(arguments)
                        ),
                    }
                )
            except json.JSONDecodeError:
                tool_calls.append(
                    {
                        "id": generate_tool_id(),
                        "name": name.strip(),
                        "arguments": args_str,
                    }
                )

        if llama_matches:
            cleaned_text = self.LLAMA_PATTERN.sub("", cleaned_text).strip()

        # 8. Fallback: Try raw JSON
        if not tool_calls:
            raw_calls = self._parse_raw_json_tool_calls(cleaned_text)
            if raw_calls:
                tool_calls.extend(raw_calls)
                cleaned_text = ""

        if tool_calls:
            return ExtractedToolCallInformation(
                tools_called=True,
                tool_calls=tool_calls,
                content=cleaned_text if cleaned_text else None,
            )
        else:
            return ExtractedToolCallInformation(
                tools_called=False, tool_calls=[], content=model_output
            )

    @staticmethod
    def _raw_json_arguments(call: dict[str, Any]) -> str:
        """Serialize parameters while preserving explicit arguments."""
        if "arguments" in call:
            args = call["arguments"]
            if isinstance(args, dict):
                return json.dumps(args, ensure_ascii=False)
            return str(args)
        return json.dumps(call.get("parameters", {}), ensure_ascii=False)

    def _parse_raw_json_tool_calls(self, text: str) -> list[dict[str, Any]]:
        """
        Parse raw JSON tool calls from text.

        Handles:
        - Single JSON object with a tool name and optional arguments or parameters
        - JSON array: [{...}, {...}]
        """
        if not text:
            return []

        text = text.strip()
        tool_calls = []

        # Try JSON array first
        if text.startswith("["):
            try:
                parsed = json.loads(text)
                if isinstance(parsed, list):
                    for item in parsed:
                        if isinstance(item, dict):
                            # Support "name" and "type" fields (Granite)
                            func_name = item.get("name") or item.get("type")
                            if func_name:
                                tool_calls.append(
                                    {
                                        "id": generate_tool_id(),
                                        "name": func_name,
                                        "arguments": self._raw_json_arguments(item),
                                    }
                                )
                    return tool_calls
            except json.JSONDecodeError:
                pass

        # Find JSON objects with balanced braces
        depth = 0
        start = None

        for i, char in enumerate(text):
            if char == "{":
                if depth == 0:
                    start = i
                depth += 1
            elif char == "}":
                depth -= 1
                if depth < 0:
                    # Reset on unbalanced braces
                    depth = 0
                    start = None
                    continue
                if depth == 0 and start is not None:
                    json_str = text[start : i + 1]
                    try:
                        obj = json.loads(json_str)
                        if isinstance(obj, dict):
                            # Support both "name" and "type" fields
                            func_name = obj.get("name") or obj.get("type")
                            if func_name:
                                tool_calls.append(
                                    {
                                        "id": generate_tool_id(),
                                        "name": func_name,
                                        "arguments": self._raw_json_arguments(obj),
                                    }
                                )
                    except json.JSONDecodeError:
                        pass
                    start = None

        return tool_calls

    def _extract_legacy_tool_calls_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int] | None = None,
        current_token_ids: Sequence[int] | None = None,
        delta_token_ids: Sequence[int] | None = None,
        request: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """
        Extract tool calls from streaming model output.

        Uses simple heuristics to detect when a tool call might be complete.
        """
        # Check for any tool call markers
        markers = [
            "<|tool_call>",
            self.MISTRAL_TOKEN,
            "[Calling tool:",
            "[",
            "<tool_call>",
            "<function=",
        ]

        has_marker = any(m in current_text for m in markers) and (
            self.BARE_BRACKET_PARTIAL_PATTERN.search(current_text) is not None
            or self.BARE_BRACKET_PATTERN.search(current_text) is not None
            or "[Calling tool:" in current_text
            or self.MISTRAL_TOKEN in current_text
            or "<" in current_text
        )

        if (
            self.BARE_BRACKET_PARTIAL_PATTERN.search(current_text) is not None
            and self.BARE_BRACKET_PATTERN.search(current_text) is None
        ):
            return None

        if not has_marker:
            return {"content": delta_text}

        # Check for completion markers
        end_markers = ["<tool_call|>", "</tool_call>", "</function>", ")]"]
        if any(m in delta_text for m in end_markers):
            result = self.extract_tool_calls(current_text, request)
            if result.tools_called:
                return self._new_streaming_tool_calls(result.tool_calls)

        return None

    def extract_tool_calls_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int] | None = None,
        current_token_ids: Sequence[int] | None = None,
        delta_token_ids: Sequence[int] | None = None,
        request: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Run DSML buffering before the legacy auto-detection formats."""
        if request is not None:
            self._legacy_stream_request = request
        dsml_result = self._dsml_parser.extract_tool_calls_streaming(
            previous_text,
            current_text,
            delta_text,
            previous_token_ids,
            current_token_ids,
            delta_token_ids,
            request,
        )
        if dsml_result is None or "tool_calls" in dsml_result:
            return dsml_result

        safe_delta = dsml_result.get("content", "")
        safe_previous = self._legacy_stream_text
        self._legacy_stream_text += safe_delta
        return self._extract_legacy_tool_calls_streaming(
            safe_previous,
            self._legacy_stream_text,
            safe_delta,
            previous_token_ids,
            current_token_ids,
            delta_token_ids,
            self._legacy_stream_request,
        )

    def finalize_streaming(self, current_text: str) -> dict[str, Any] | None:
        """Flush DSML prefixes or truncated blocks at end of generation."""
        result = self._dsml_parser.finalize_streaming(current_text)
        if result is not None and "tool_calls" in result:
            return result

        legacy = None
        safe_delta = ""
        if result is not None:
            safe_delta = result.get("content", "")
            safe_previous = self._legacy_stream_text
            self._legacy_stream_text += safe_delta
            legacy = self._extract_legacy_tool_calls_streaming(
                safe_previous,
                self._legacy_stream_text,
                safe_delta,
                request=self._legacy_stream_request,
            )

        # Mistral calls have no closing marker, so the streaming path above may
        # never see them complete. If no call was emitted yet, leave them to the
        # server's end-of-stream fallback, which also applies the schema types.
        # That fallback does not run once a call was emitted (for example when an
        # argument contained an end marker), so recover the later calls here.
        if (
            self.prev_tool_call_arr
            and (legacy is None or "tool_calls" not in legacy)
            and self.MISTRAL_TOKEN in self._legacy_stream_text
        ):
            final = self.extract_tool_calls(
                self._legacy_stream_text, self._legacy_stream_request
            )
            if final.tools_called:
                new_calls = self._new_streaming_tool_calls(final.tool_calls)
                if new_calls is not None:
                    return new_calls

        if result is None:
            return None
        return legacy if legacy is not None else {"content": safe_delta}
