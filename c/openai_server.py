#!/usr/bin/env python3
"""Dependency-free OpenAI-compatible HTTP gateway for the colibri engine."""

import argparse
import codecs
import collections
import contextlib
import json
import math
import mimetypes
import os
import select
import queue
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit


HERE = Path(__file__).resolve().parent


def default_engine():
    """The engine next to this file. Since #391 it is built as `colibri`; `glm` stays as a
    fallback so an old tree (or an old hand-built binary) still starts. Reported by
    @RDouglasSharp in #488: the default still said `glm`, so `python3 openai_server.py`
    on a clean checkout looked for a file the build no longer produces."""
    for name in ("colibri", "colibri.exe", "glm", "glm.exe"):
        candidate = HERE / name
        if candidate.exists():
            return candidate
    return HERE / "colibri"
END = b"\x01\x01END\x01\x01\n"
READY = b"\x01\x01READY\x01\x01\n"
MAX_BODY = 4 << 20
PROFILE_TURNS = 120           # rolling window of per-turn PROF snapshots kept for /profile
DEFAULT_CORS_ORIGINS = (
    "http://127.0.0.1:8000",
    "http://localhost:8000",
    "http://127.0.0.1:5173",
    "http://localhost:5173",
    "http://tauri.localhost",
    "tauri://localhost",
)


class APIError(Exception):
    def __init__(self, status, message, param=None, code=None, error_type="invalid_request_error",
                 headers=None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.param = param
        self.code = code
        self.error_type = error_type
        self.headers = headers or {}


class ClientCancelled(Exception):
    pass


def error_object(error):
    return {"error": {"message": error.message, "type": error.error_type,
                      "param": error.param, "code": error.code}}


def _engine_error(fields, message):
    """Turn an engine ERROR frame into the right exception type.

    CONTEXT_EXCEEDED is a client mistake, not a server fault: the prompt is longer than the
    engine's context. Report it the way every OpenAI-compatible server does, so clients that
    know how to compact a conversation actually get the chance to (previously the engine
    silently truncated the prompt instead, which is #401)."""
    if fields and fields[0] == "CONTEXT_EXCEEDED":
        limit = fields[2] if len(fields) > 2 else "the context"
        used = fields[1] if len(fields) > 1 else "?"
        return APIError(400,
                        f"Prompt ({used} tokens) exceeds context size ({limit} tokens). "
                        f"Please shorten the conversation, or restart the server with a larger CTX.",
                        "messages", "context_length_exceeded")
    return RuntimeError(message)


class GenerationScheduler:
    """Bounded FIFO admission for the engine's independent KV contexts."""

    def __init__(self, max_queue=8, queue_timeout=300, capacity=1):
        if max_queue < 0:
            raise ValueError("max_queue cannot be negative")
        if queue_timeout <= 0:
            raise ValueError("queue_timeout must be positive")
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.max_queue = max_queue
        self.queue_timeout = queue_timeout
        self.capacity = capacity
        self.free_slots = set(range(capacity))
        self.condition = threading.Condition()
        self.queue = collections.deque()
        self.active = 0
        self.closed = False
        self.admitted = 0
        self.completed = 0
        self.rejected = 0
        self.timed_out = 0
        self.cancelled = 0

    @contextlib.contextmanager
    def admit(self, cancelled=None, slot=None):
        ticket = object()
        entry = (ticket, slot)          # (#B2) remember each waiter's target slot for fair, per-slot admission
        queued_at = time.monotonic()
        with self.condition:
            if self.closed:
                raise APIError(503, "The inference scheduler is shutting down.", None,
                               "scheduler_closed", "server_error")
            # A free, unreserved slot means we will not queue, so max_queue (even 0)
            # does not apply; counting `active` alone rejected requests with a free slot.
            if self._available_slot(slot) is None and len(self.queue) >= self.max_queue:
                self.rejected += 1
                raise APIError(429, "The inference queue is full.", None, "queue_full",
                               "rate_limit_error", {"Retry-After": "1"})
            self.queue.append(entry)
            deadline = queued_at + self.queue_timeout
            while True:
                # closed -> cancelled -> deadline -> slot: a cancelled or expired waiter
                # must not grab a slot that happened to free up on this wakeup.
                if self.closed:
                    self.queue.remove(entry)
                    self.condition.notify_all()
                    raise APIError(503, "The inference scheduler is shutting down.", None,
                                   "scheduler_closed", "server_error")
                if cancelled and cancelled():
                    self.queue.remove(entry)
                    self.cancelled += 1
                    self.condition.notify_all()
                    raise ClientCancelled()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self.queue.remove(entry)
                    self.timed_out += 1
                    self.condition.notify_all()
                    raise APIError(429, "Timed out waiting for the inference engine.", None,
                                   "queue_timeout", "rate_limit_error", {"Retry-After": "1"})
                available = self._available_slot(slot, ticket)
                if available is not None:
                    break
                self.condition.wait(min(remaining, 0.25))
            self.queue.remove(entry)
            self.free_slots.remove(available)
            self.active += 1
            self.admitted += 1
            wait_seconds = time.monotonic() - queued_at
        outcome = "completed"
        try:
            yield wait_seconds, available
        except ClientCancelled:
            outcome = "cancelled"       # released normally, but not a completed generation
            raise
        finally:
            with self.condition:
                self.active -= 1
                self.free_slots.add(available)
                setattr(self, outcome, getattr(self, outcome) + 1)
                self.condition.notify_all()

    def _available_slot(self, slot, ticket=None):
        """(#B2) The slot this waiter may take now, or None. Caller holds the lock.

        Earlier waiters pinned to a slot reserve only that slot; an earlier any-slot waiter
        has priority over every free slot. (The old rule only ever considered min(free_slots),
        so an any-slot waiter could stall behind a pinned waiter while other slots sat idle.)
        With ticket=None the whole queue counts as earlier (used for the queue-full check).
        ponytail: O(queue) scan per wakeup -- negligible at the default max_queue."""
        candidates = self.free_slots.copy() if slot is None else self.free_slots & {slot}
        for earlier_ticket, earlier_slot in self.queue:
            if earlier_ticket is ticket:
                break
            if earlier_slot is None:
                return None
            candidates.discard(earlier_slot)
        return min(candidates, default=None)

    def snapshot(self):
        with self.condition:
            return {"active": self.active, "queued": len(self.queue),
                    "capacity": self.capacity,
                    "max_queue": self.max_queue, "queue_timeout_seconds": self.queue_timeout,
                    "admitted": self.admitted, "completed": self.completed,
                    "rejected": self.rejected, "timed_out": self.timed_out,
                    "cancelled": self.cancelled}

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify_all()


def content_text(content, param):
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise APIError(400, "Message content must be a string or an array of text parts.", param)
    parts = []
    for index, part in enumerate(content):
        if not isinstance(part, dict) or part.get("type") not in ("text", "input_text"):
            raise APIError(400, "Colibri currently supports text message content only.",
                           f"{param}.{index}", "unsupported_content_type")
        if not isinstance(part.get("text"), str):
            raise APIError(400, "Text content parts require a string `text` field.",
                           f"{param}.{index}.text")
        parts.append(part["text"])
    return "".join(parts)


# ---- GLM-5.2 tool calling -----------------------------------------------------------------
# The model expresses tool calls as ordinary text (from chat_template.jinja):
#   <tool_call>{name}<arg_key>{k}</arg_key><arg_value>{v}</arg_value>...</tool_call>
# and tool results come back as <|observation|><tool_response>{content}</tool_response>.
# We render those markers into the prompt and parse them back into OpenAI `tool_calls`.
import re

BOX_START, BOX_END = "<tool_call>", "</tool_call>"
TR_OPEN,  TR_CLOSE = "<tool_response>", "</tool_response>"
THINK_OPEN, THINK_CLOSE = "<think>", "</think>"

_BOX_RE  = re.compile(re.escape(BOX_START) + r"(.*?)" + re.escape(BOX_END), re.DOTALL)
_ARG_RE  = re.compile(r"<arg_key>([^<]*)</arg_key><arg_value>(.*?)</arg_value>", re.DOTALL)
_NAME_RE = re.compile(r"\s*([A-Za-z0-9_.\-]+)")
_TAG_RE  = re.compile(r"</?arg_key>|</?arg_value>")
# A closing tag the model started but never finished ("</tool_cal", "</tool"), at end of reply.
_PARTIAL_END_RE = re.compile(r"<(?:/(?:t(?:o(?:o(?:l(?:_(?:c(?:a(?:l)?)?)?)?)?)?)?)?)?\Z")

# De-mangler: opt-in recovery for heavily-quantized models that drop the
# <arg_key>K</arg_key><arg_value> structure. Default OFF (never rewrites well-formed output).
_SALVAGE = os.environ.get("COLI_TOOL_SALVAGE", "0") == "1"


def _tool_param_order(tools):
    """name -> ordered param names (required first) from the request schema, for de-mangling."""
    out = {}
    for tool in (tools or []):
        fn = tool.get("function", tool) if isinstance(tool, dict) else {}
        name = fn.get("name")
        if not name:
            continue
        params = ((fn.get("parameters") or {}).get("properties") or {})
        required = list((fn.get("parameters") or {}).get("required") or [])
        out[name] = required + [p for p in params if p not in required]
    return out


def _tool_param_types(tools):
    """name -> {param: declared JSON-schema type}. The model emits every argument as text;
    without the schema a string-typed value that happens to look numeric ("12345" for an
    order id, an SKU, a phone number) would be json.loads()'d into an int and the tool would
    receive the wrong type."""
    out = {}
    for tool in (tools or []):
        fn = tool.get("function", tool) if isinstance(tool, dict) else {}
        name = fn.get("name")
        if not name:
            continue
        props = ((fn.get("parameters") or {}).get("properties") or {})
        types = {}
        for key, spec in props.items():
            if isinstance(spec, dict):
                t = spec.get("type")
                if isinstance(t, list):          # {"type": ["string", "null"]}
                    t = next((x for x in t if x != "null"), None)
                types[key] = t
        out[name] = types
    return out


def _coerce_arg(value, declared):
    """Decode a raw <arg_value> according to the declared schema type.

    A string-typed parameter is kept verbatim -- never parsed as JSON. Everything else keeps
    the previous permissive behaviour (parse if it parses, otherwise leave as text)."""
    if declared == "string":
        return value
    try:
        parsed = json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return value
    if declared in ("integer", "number") and isinstance(parsed, bool):
        return value                              # `true` is not a number
    if declared and declared not in ("integer", "number", "boolean", "object", "array"):
        return value
    return parsed


def _unclosed_tail(reply, tools):
    """Body of a trailing <tool_call> that was never closed, or None.

    Only returned when the recovery is unambiguous, so ordinary prose that merely mentions
    "<tool_call>" can never be turned into a call. Both conditions must hold:
      * the last BOX_START is not followed by a BOX_END (a closed box is the strict parser's job);
      * the tail carries a complete <arg_key>..</arg_value> pair, OR it is exactly the name of a
        tool the client declared (the zero-argument case).
    """
    start = reply.rfind(BOX_START)
    if start < 0 or BOX_END in reply[start:]:
        return None
    inner = _PARTIAL_END_RE.sub("", reply[start + len(BOX_START):])
    if _ARG_RE.search(inner):
        return inner
    declared = {(t.get("function", t) if isinstance(t, dict) else {}).get("name")
                for t in (tools or []) if isinstance(t, dict)}
    return inner if inner.strip() in declared else None


def parse_tool_calls(reply, tools=None):
    """Return (content, tool_calls). Strict GLM parse; optional de-mangler (COLI_TOOL_SALVAGE=1)
    rescues malformed int4 output by mapping a lone payload onto the tool's primary parameter."""
    param_order = _tool_param_order(tools)
    param_types = _tool_param_types(tools)
    calls, salvaged = [], []
    # #401: a box the model opened but never closed -- it ran out of budget, or the closing tag
    # came out mangled ("</tool_cal"). The call itself is often perfectly well-formed, but the
    # strict regex needs BOTH tags, so the client used to get *zero* tool_calls. Recover the tail,
    # but only when it is unambiguous (see _unclosed_tail) so prose can never fabricate a call.
    boxes = [m.group(1) for m in _BOX_RE.finditer(reply)]
    tail = _unclosed_tail(reply, tools)
    if tail is not None:
        boxes.append(tail)
    for inner in boxes:
        name_match = _NAME_RE.match(inner)
        name = name_match.group(1) if name_match else inner.strip()
        args = {}
        types = param_types.get(name, {})
        for arg in _ARG_RE.finditer(inner):
            key, value = arg.group(1), arg.group(2)
            args[key] = _coerce_arg(value, types.get(key))
        if not args and _SALVAGE:
            rest = inner[name_match.end():] if name_match else ""
            payload = _TAG_RE.sub("", rest).strip()
            if payload.startswith("(") and payload.endswith(")"):
                payload = payload[1:-1].strip()
            if payload:
                key = (param_order.get(name) or ["input"])[0]
                try:
                    payload = json.loads(payload)
                except (json.JSONDecodeError, TypeError, ValueError):
                    pass
                args = {key: payload}
                salvaged.append(name)
        calls.append({"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                      "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}})
    if tools and not calls and re.search(r"</?tool_call>|</?arg_key>|</?arg_value>", reply):
        # Diagnosi per la #401: il client ha dichiarato i tools e il modello ha PROVATO la
        # sintassi, ma il parse rigoroso non ha agganciato nulla (tipico output int4 storpiato).
        # EN: #401 field diagnosis: tools were declared and the model attempted the syntax,
        # EN: but the strict parse matched nothing (typically quantization-mangled output).
        sys.stderr.write("[api] tools declared and tool-call markers present, but no call "
                         "parsed -- output may be quantization-mangled; try COLI_TOOL_SALVAGE=1\n")
        sys.stderr.flush()
    text = _BOX_RE.sub("", reply)
    if tail is not None:                       # drop the recovered tail from the visible content
        text = text[:text.rindex(BOX_START)]
    if ARCH == "inkling":
        text = strip_inkling_markers(text)   # thinking is reasoning, not answer
    if THINK_CLOSE in text:
        text = text.split(THINK_CLOSE, 1)[1]
    text = text.replace(THINK_OPEN, "").replace(THINK_CLOSE, "")
    if calls:
        dm, rec = len(salvaged), (1 if tail is not None else 0)
        sys.stderr.write("[api] tool-calls: %d total, %d strict, %d unclosed-recovered, "
                         "%d de-mangled [%s]%s\n"
                         % (len(calls), max(0, len(calls) - dm - rec), rec, dm,
                            "CLEAN" if dm == 0 and rec == 0 else "RECOVERED",
                            (" -> " + ", ".join(salvaged)) if dm else ""))
        sys.stderr.flush()
    return text.strip(), calls


ARCH = "glm"   # set in main(): "glm" | "inkling" (auto-detected from the model's config.json)

INK_THINK, INK_TEXT = "<|content_thinking|>", "<|content_text|>"


class InklingStreamSplit:
    """Strips Inkling's content markers from the visible stream and withholds
    <|content_thinking|> sections from `content` (they are reasoning, not
    answer). Buffers partial markers across chunk boundaries so a marker split
    between two DATA frames never leaks."""

    def __init__(self, on_content, on_reasoning=None):
        self.on_content = on_content
        self.on_reasoning = on_reasoning
        self.mode = "content"
        self.buf = ""

    def feed(self, piece):
        self.buf += piece
        while True:
            hits = [(i, m) for i, m in ((self.buf.find(INK_THINK), INK_THINK),
                                        (self.buf.find(INK_TEXT), INK_TEXT)) if i >= 0]
            if not hits:
                hold = self._tail_hold()
                out = self.buf[:len(self.buf) - hold] if hold else self.buf
                self.buf = self.buf[len(self.buf) - hold:] if hold else ""
                self._emit(out)
                return
            i, m = min(hits)
            self._emit(self.buf[:i])
            self.mode = "reasoning" if m == INK_THINK else "content"
            self.buf = self.buf[i + len(m):]

    def _tail_hold(self):
        for k in range(min(len(self.buf), 24), 0, -1):
            if INK_THINK.startswith(self.buf[-k:]) or INK_TEXT.startswith(self.buf[-k:]):
                return k
        return 0

    def _emit(self, text):
        if not text:
            return
        text = _INK_MARKER.sub("", text)
        if not text:
            return
        if self.mode == "content":
            self.on_content(text)
        elif self.on_reasoning:
            self.on_reasoning(text)

    def close(self):
        self._emit(self.buf)
        self.buf = ""


import re as _re
_INK_MARKER = _re.compile(r"<\|(?:content_\w+|end_message|message_\w+|audio_end|unused_\d+)\|>")

def strip_inkling_markers(text):
    """Remove <|content_thinking|>…<|content_text|> sections, then any stray
    control markers (end_message, role/content tokens) the model emits."""
    while INK_THINK in text:
        pre, _, rest = text.partition(INK_THINK)
        _, _, after = rest.partition(INK_TEXT)
        text = pre + after
    return _INK_MARKER.sub("", text)


def split_inkling(text):
    """Split raw Inkling output into (content, reasoning). Thinking blocks
    (<|content_thinking|>…<|content_text|>) become reasoning — including an
    UNTERMINATED trailing block (budget ran out mid-thought), which partitions
    to everything after the opener — so a think-only generation surfaces its
    reasoning instead of collapsing to an empty answer."""
    reasoning = []
    while INK_THINK in text:
        pre, _, rest = text.partition(INK_THINK)
        think, _, after = rest.partition(INK_TEXT)
        reasoning.append(think)
        text = pre + after
    return _INK_MARKER.sub("", text), _INK_MARKER.sub("", "".join(reasoning))


def render_chat_inkling(messages, enable_thinking=False, reasoning_effort=None, tools=None,
                        tool_choice=None):
    """Text-only subset of Inkling's chat_template.jinja: role tokens with
    <|content_text|> parts and <|end_message|> terminators, an assistant
    <|content_model_end_sampling|> after each prior model turn, the
    thinking-effort hint appended after the messages (the template's fallback
    branch), then <|message_model|> as the generation prompt."""
    if not isinstance(messages, list) or not messages:
        raise APIError(400, "`messages` must be a non-empty array.", "messages")
    if tools or (tool_choice not in (None, "none")):
        raise APIError(400, "Tool use is not wired up for the Inkling engine yet.",
                       "tools", "unsupported_parameter")
    role_token = {"user": "<|message_user|>", "system": "<|message_system|>",
                  "developer": "<|message_system|>", "assistant": "<|message_model|>",
                  "tool": "<|message_tool|>"}
    # Thinking effort — template default is 0.9, but at single-machine decode
    # speeds unrequested reasoning burns the whole token budget before the answer
    # starts, so we default it OFF unless the client asks.
    effort_map = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7,
                  "high": 0.9, "max": 0.99}
    if reasoning_effort in effort_map:
        eff = effort_map[reasoning_effort]
    else:
        eff = 0.9 if enable_thinking else 0.0
    effort_str = ("<|message_system|><|content_text|>Thinking effort level: "
                  f"{0 if eff == 0.0 else eff}<|end_message|>")

    prompt = []
    effort_emitted = False
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise APIError(400, "Each message must be an object.", f"messages.{index}")
        role = message.get("role")
        rtok = role_token.get(role)
        if rtok is None:
            raise APIError(400, f"Unsupported role {role!r}.", f"messages.{index}.role")
        # the template emits the effort hint inline, right before the first
        # non-system message — not at the end. Position matters: it changes the
        # exact token sequence the model was trained on.
        if not effort_emitted and role not in ("system", "developer"):
            prompt.append(effort_str)
            effort_emitted = True
        raw = message.get("content")
        text = content_text(raw, f"messages.{index}.content") if raw is not None else ""
        prompt.append(f"{rtok}<|content_text|>{text}<|end_message|>")
        if role == "assistant":
            prompt.append("<|content_model_end_sampling|>")
    if not effort_emitted:                       # all-system edge case: fallback
        prompt.append(effort_str)
    prompt.append("<|message_model|>")           # add_generation_prompt
    # Thinking off: prefill the content channel. Without this the model can still
    # sample <|content_thinking|> as its first token (the effort hint is only a
    # soft signal), open a reasoning block, and burn the whole token budget before
    # reaching <|content_text|> — which the splitter then strips to an empty
    # answer. Ending the prompt at <|message_model|><|content_text|> forces content
    # mode; it is exactly the sequence every non-thinking turn is trained on.
    if eff == 0.0:
        prompt.append("<|content_text|>")
    return "".join(prompt)


LAGUNA_DEFAULT_SYSTEM = ("You are a helpful, conversationally-fluent assistant made by Poolside. "
                         "You are here to be helpful to users through natural language conversations.")

def render_chat_laguna(messages, enable_thinking=False, reasoning_effort=None, tools=None,
                       tool_choice=None):
    """Poolside Laguna chat template: 〈|EOS|〉 BOS, <system>/<user>/<assistant> role
    tags, generation prompt ends <assistant><think> (thinking on) or <assistant></think>
    (thinking off — closes the think channel immediately so the model answers directly)."""
    if not isinstance(messages, list) or not messages:
        raise APIError(400, "`messages` must be a non-empty array.", "messages")
    if tools or (tool_choice not in (None, "none")):
        raise APIError(400, "Tool use is not wired up for the Laguna engine yet.",
                       "tools", "unsupported_parameter")
    think = bool(enable_thinking or (reasoning_effort not in (None, "none", "minimal")))
    msgs = list(messages)
    sys = LAGUNA_DEFAULT_SYSTEM
    if msgs and msgs[0].get("role") in ("system", "developer"):
        sys = content_text(msgs[0].get("content"), "messages.0.content") if msgs[0].get("content") is not None else ""
        msgs = msgs[1:]
    prompt = ["〈|EOS|〉"]
    if sys.strip() or think:
        prompt.append(f"<system>{sys.rstrip()}</system>\n")
    for index, message in enumerate(msgs):
        role = message.get("role")
        text = content_text(message.get("content"), f"messages.{index}.content") if message.get("content") is not None else ""
        if role == "user":
            prompt.append(f"<user>{text}</user>\n")
        elif role == "assistant":
            prompt.append(f"<assistant>{text}</assistant>")
        elif role in ("system", "developer"):
            prompt.append(f"<system>{text}</system>\n")
        else:
            raise APIError(400, f"Unsupported role {role!r}.", f"messages.{index}.role")
    prompt.append("<assistant>" + ("<think>" if think else "</think>"))
    return "".join(prompt)


def split_laguna(text):
    """Laguna reasoning is between <think> and </think>; the answer follows </think>."""
    if "</think>" in text:
        reasoning, _, content = text.partition("</think>")
        return content.lstrip("\n"), reasoning.replace("<think>", "").strip()
    return text, ""



# ---------------------------------------------------------------- Qwen3.5-MoE
# Byte-matched against the shipped chat_template.jinja. Qwen3.5 does NOT use GLM's
# <arg_key>/<arg_value> form: a call is
#   <tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call>
# and tool RESULTS come back as a *user* turn wrapping <tool_response>. Both differ from
# every other arch here, so Qwen3.5 gets its own renderer and parser rather than a flag.
Q35_TOOL_RULES = (
    "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:"
    "\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n"
    "</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\n"
    "that can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n"
    "- Function calls MUST follow the specified format: an inner <function=...></function> block "
    "must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n"
    "- You may provide optional reasoning for your function call in natural language BEFORE the "
    "function call, but NOT after\n- If there is no function call available, answer the question "
    "like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>"
)


def _q35_text(content):
    """Flatten OpenAI content (string or part list) to text; Qwen3.5 vision is unsupported here."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    out = []
    for part in content:
        if isinstance(part, dict):
            if part.get("type") in (None, "text") and part.get("text"):
                out.append(part["text"])
            elif "image" in part or part.get("type") in ("image", "image_url"):
                raise APIError(400, "this engine builds the text tower only: image input is "
                                    "not supported.", "messages")
        elif isinstance(part, str):
            out.append(part)
    return "".join(out)


def render_chat_qwen35(messages, enable_thinking=False, reasoning_effort=None, tools=None,
                       tool_choice=None):
    """Render Qwen3.5-MoE's chat template (text-only subset)."""
    if not isinstance(messages, list) or not messages:
        raise APIError(400, "`messages` must be a non-empty array.", "messages")
    if isinstance(tool_choice, dict):
        forced = ((tool_choice.get("function") or {}).get("name") or tool_choice.get("name"))
        if forced:
            tools = [t for t in (tools or [])
                     if ((t.get("function", t) if isinstance(t, dict) else {}).get("name") == forced)]
    elif tool_choice == "none":
        tools = None

    sys_msg = messages[0] if messages[0].get("role") == "system" else None
    sys_text = _q35_text(sys_msg.get("content")).strip() if sys_msg else ""
    out = []
    if tools:
        out.append("<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>")
        for tool in tools:
            fn = tool.get("function", tool) if isinstance(tool, dict) else {}
            clean = {k: v for k, v in fn.items() if k not in ("defer_loading", "strict")}
            out.append("\n" + json.dumps({"type": "function", "function": clean}, ensure_ascii=False)
                       if tool.get("type") == "function" else "\n" + json.dumps(clean, ensure_ascii=False))
        out.append("\n</tools>")
        out.append(Q35_TOOL_RULES)
        if sys_text:
            out.append("\n\n" + sys_text)
        out.append("<|im_end|>\n")
    elif sys_text:
        out.append("<|im_start|>system\n" + sys_text + "<|im_end|>\n")

    body = messages[1:] if sys_msg else messages
    # The template only re-emits <think> blocks for assistant turns AFTER the last real user
    # query; earlier reasoning is dropped. Find that boundary the same way it does.
    last_query = -1
    for i, msg in enumerate(body):
        if msg.get("role") != "user":
            continue
        txt = _q35_text(msg.get("content")).strip()
        if not (txt.startswith("<tool_response>") and txt.endswith("</tool_response>")):
            last_query = i
    prev_role = None
    for i, msg in enumerate(body):
        role = msg.get("role")
        content = _q35_text(msg.get("content")).strip()
        if role == "user":
            out.append("<|im_start|>user\n" + content + "<|im_end|>\n")
        elif role == "assistant":
            reasoning = msg.get("reasoning_content") or ""
            if not isinstance(reasoning, str):
                reasoning = ""
            if not reasoning and "</think>" in content:
                head, _, tail = content.partition("</think>")
                reasoning = head.rsplit("<think>", 1)[-1].strip("\n")
                content = tail.lstrip("\n")
            reasoning = reasoning.strip()
            if i > last_query:
                out.append("<|im_start|>assistant\n<think>\n" + reasoning + "\n</think>\n\n" + content)
            else:
                out.append("<|im_start|>assistant\n" + content)
            for j, call in enumerate(msg.get("tool_calls") or []):
                fn = call.get("function", call)
                args = fn.get("arguments") or "{}"
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except (json.JSONDecodeError, TypeError, ValueError):
                        args = {}
                lead = "\n\n" if (j == 0 and content.strip()) else ("\n" if j else "")
                out.append(lead + "<tool_call>\n<function=" + str(fn.get("name", "")) + ">\n")
                for key, val in (args or {}).items():
                    if not isinstance(val, str):
                        val = json.dumps(val, ensure_ascii=False)
                    out.append("<parameter=" + str(key) + ">\n" + val + "\n</parameter>\n")
                out.append("</function>\n</tool_call>")
            out.append("<|im_end|>\n")
        elif role in ("tool", "function"):
            # tool results are a USER turn wrapping <tool_response>; consecutive results share it
            if prev_role not in ("tool", "function"):
                out.append("<|im_start|>user")
            out.append("\n<tool_response>\n" + content + "\n</tool_response>")
            nxt = body[i + 1].get("role") if i + 1 < len(body) else None
            if nxt not in ("tool", "function"):
                out.append("<|im_end|>\n")
        elif role == "system":
            raise APIError(400, "system message must be first.", "messages")
        else:
            raise APIError(400, f"unexpected message role {role!r}.", "messages")
        prev_role = role

    out.append("<|im_start|>assistant\n")
    # The template PREFILLS the opening <think>, so generation starts inside the reasoning
    # block and the model emits only the closing tag. split_qwen35 relies on this.
    out.append("<think>\n\n</think>\n\n" if not enable_thinking else "<think>\n")
    return "".join(out)


def split_qwen35(text):
    """Reasoning ends at </think>. The opening tag was prefilled into the prompt, so output
    normally has no <think> of its own -- everything up to </think> is reasoning."""
    if "</think>" in text:
        reasoning, _, content = text.partition("</think>")
        return content.lstrip("\n"), reasoning.replace("<think>", "").strip()
    return text, ""


_Q35_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
_Q35_FN_RE = re.compile(r"<function=([^>\s]+)\s*>(.*)", re.S)
_Q35_PARAM_RE = re.compile(r"<parameter=([^>\s]+)\s*>\n?(.*?)\n?</parameter>", re.S)


def parse_tool_calls_qwen35(reply, tools=None):
    """Return (content, tool_calls) for Qwen3.5's <function=>/<parameter=> syntax."""
    types = _tool_param_types(tools)
    calls = []
    for box in _Q35_CALL_RE.finditer(reply):
        fn = _Q35_FN_RE.match(box.group(1).strip())
        if not fn:
            continue
        name = fn.group(1)
        args = {}
        for prm in _Q35_PARAM_RE.finditer(fn.group(2)):
            args[prm.group(1)] = _coerce_arg(prm.group(2), types.get(name, {}).get(prm.group(1)))
        calls.append({"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                      "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}})
    if tools and not calls and "<tool_call>" in reply:
        sys.stderr.write("[api] qwen35: tool_call markers present but nothing parsed -- "
                         "output may be quantization-mangled\n")
        sys.stderr.flush()
    return _Q35_CALL_RE.sub("", reply).strip(), calls


def render_chat(messages, enable_thinking=False, reasoning_effort=None, tools=None,
                tool_choice=None):
    """Render the text-only subset of the official GLM-5.2 chat template."""
    if not isinstance(messages, list) or not messages:
        raise APIError(400, "`messages` must be a non-empty array.", "messages")
    prompt = ["[gMASK]<sop>"]
    if enable_thinking:
        effort = "High" if reasoning_effort == "high" else "Max"
        prompt.append(f"<|system|>Reasoning Effort: {effort}")
    forced = None
    if isinstance(tool_choice, dict):
        forced = ((tool_choice.get("function") or {}).get("name")
                  or tool_choice.get("name"))
        if forced:
            tools = [t for t in (tools or [])
                     if ((t.get("function", t) if isinstance(t, dict) else {}).get("name") == forced)]
    elif tool_choice == "none":
        tools = None                              # the client forbade tools: do not offer them
    if tools:
        # AUTHORITATIVE GLM-5.2 tool-declaration block (byte-matches chat_template.jinja): the
        # `# Tools` + <tools></tools> XML structure is what the model was trained on. A made-up
        # preamble makes it hallucinate other frameworks' syntax (e.g. `end_action`).
        prompt.append("<|system|>\n# Tools\n\nYou may call one or more functions to assist with the "
                      "user query.\n\nYou are provided with function signatures within <tools></tools> "
                      "XML tags:\n<tools>\n")
        for tool in tools:
            fn = tool.get("function", tool) if isinstance(tool, dict) else {}
            clean = {k: v for k, v in fn.items() if k not in ("defer_loading", "strict")}
            prompt.append(json.dumps(clean, ensure_ascii=False) + "\n")
        prompt.append("</tools>\n\nFor each function call, output the function name and arguments "
                      "within the following XML format:\n<tool_call>{function-name}"
                      "<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value>"
                      "<arg_key>{arg-key-2}</arg_key><arg_value>{arg-value-2}</arg_value>...</tool_call>")
        if forced:
            prompt.append(f"\n\nYou must call the function `{forced}`. Do not answer directly.")
        elif tool_choice == "required":
            prompt.append("\n\nYou must call one of the functions above. Do not answer directly.")
    prev_tool = False
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise APIError(400, "Each message must be an object.", f"messages.{index}")
        role = message.get("role")
        if role in ("system", "developer"):
            prompt.append(f"<|system|>{content_text(message.get('content'), f'messages.{index}.content')}")
        elif role == "user":
            prompt.append(f"<|user|>{content_text(message.get('content'), f'messages.{index}.content')}")
        elif role == "assistant":
            # content may be null when the message is purely tool_calls
            raw = message.get("content")
            text = content_text(raw, f"messages.{index}.content") if raw is not None else ""
            reasoning = message.get("reasoning_content")
            if reasoning is None:
                reasoning = ""
            elif not isinstance(reasoning, str):
                raise APIError(400, "`reasoning_content` must be a string.",
                               f"messages.{index}.reasoning_content")
            prompt.append(f"<|assistant|><think>{reasoning}</think>{text.strip()}")
            for tc in (message.get("tool_calls") or []):
                fn = tc.get("function", tc) if isinstance(tc, dict) else {}
                args = fn.get("arguments", "{}")
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except (json.JSONDecodeError, TypeError):
                        args = {}
                prompt.append(BOX_START + (fn.get("name") or ""))
                for key, value in (args or {}).items():
                    prompt.append(f"<arg_key>{key}</arg_key><arg_value>"
                                  + (value if isinstance(value, str)
                                     else json.dumps(value, ensure_ascii=False)) + "</arg_value>")
                prompt.append(BOX_END)
        elif role == "tool":
            if not prev_tool:                       # one <|observation|> per consecutive tool run
                prompt.append("<|observation|>")
            prompt.append(TR_OPEN + content_text(message.get("content"), f"messages.{index}.content") + TR_CLOSE)
        else:
            raise APIError(400, f"Unsupported message role: {role!r}.",
                           f"messages.{index}.role", "unsupported_role")
        prev_tool = (role == "tool")
    prompt.append("<|assistant|><think>" if enable_thinking else
                  "<|assistant|><think></think>")
    return "".join(prompt)


# ---------------------------------------------------------------- GLM-5.3-Flash
# Ported from upstream colibri's render_chat_glm53, which is pinned byte for byte against
# the checkpoint's chat_template.jinja. Not a variant of GLM-5.2's: the reasoning-effort
# system line is ALWAYS present (the template defaults it to Max), only Low/High/Max
# exist, the generation prompt OPENS <think> (there is no thinking-off form), and tools
# are declared with GLM-5.3's own preamble and spacing. Calls come back in GLM-5.2's
# <tool_call>name<arg_key>..</arg_key><arg_value>..</arg_value> form, so parse_tool_calls
# serves both. Reasoning is always generated; the gateway surfaces it as
# reasoning_content and keeps content clean.
GLM53_TOOL_PREAMBLE = ("<|system|>\n# Tools\n\nYou may call one or more functions to assist with the "
                       "user query.\n\nYou are provided with function signatures within <tools></tools> "
                       "XML tags:\n<tools>\n")
GLM53_TOOL_EPILOGUE = ("\n</tools>\n\nFor each function call, output the function name and arguments "
                       "within the following XML format:\n<tool_call>{function-name}<arg_key>{arg-key-1}"
                       "</arg_key><arg_value>{arg-value-1}</arg_value><arg_key>{arg-key-2}</arg_key>"
                       "<arg_value>{arg-value-2}</arg_value>...</tool_call>")


def _glm53_tool_json(tool):
    """One signature as the template serializes it: client key order, defer_loading and
    strict dropped."""
    fn = tool.get("function", tool) if isinstance(tool, dict) else None
    if not isinstance(fn, dict):
        raise APIError(400, "Each tool must be an object.", "tools")
    return "{" + ", ".join(f'"{k}": {json.dumps(v, ensure_ascii=False)}'
                           for k, v in fn.items() if k not in ("defer_loading", "strict")) + "}"


def render_chat_glm53(messages, enable_thinking=False, reasoning_effort=None, tools=None,
                      tool_choice=None):
    if not isinstance(messages, list) or not messages:
        raise APIError(400, "`messages` must be a non-empty array.", "messages")
    forced = None
    if isinstance(tool_choice, dict):
        forced = ((tool_choice.get("function") or {}).get("name") or tool_choice.get("name"))
        if forced:
            tools = [t for t in (tools or [])
                     if ((t.get("function", t) if isinstance(t, dict) else {}).get("name") == forced)]
    elif tool_choice == "none":
        tools = None
    effort = {"minimal": "Low", "low": "Low", "medium": "High", "high": "High",
              "xhigh": "Max"}.get(reasoning_effort, "Max" if enable_thinking else "Low")
    prompt = ["[gMASK]<sop>", f"<|system|>Reasoning Effort: {effort}"]
    if tools:
        prompt.append(GLM53_TOOL_PREAMBLE
                      + "".join(f"\n{_glm53_tool_json(t)}\n\n" for t in tools
                                if not (t.get("function", t) if isinstance(t, dict) else {}).get("defer_loading"))
                      + GLM53_TOOL_EPILOGUE)
        if forced:
            prompt.append(f"\n\nYou must call the function `{forced}`. Do not answer directly.")
        elif tool_choice == "required":
            prompt.append("\n\nYou must call one of the functions above. Do not answer directly.")
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise APIError(400, "Each message must be an object.", f"messages.{index}")
        role = message.get("role")
        raw = message.get("content")
        text = content_text(raw, f"messages.{index}.content") if raw is not None else ""
        if role in ("system", "developer"):
            prompt.append(f"<|system|>{text}")
        elif role == "user":
            prompt.append(f"<|user|>{text}")
        elif role == "tool":
            prompt.append(f"<|observation|>{TR_OPEN}{text}{TR_CLOSE}")
        elif role == "assistant":
            reasoning = message.get("reasoning_content")
            if reasoning is not None and not isinstance(reasoning, str):
                raise APIError(400, "`reasoning_content` must be a string.",
                               f"messages.{index}.reasoning_content")
            if reasoning is None and THINK_CLOSE in text:
                reasoning = text.split(THINK_CLOSE)[0].split(THINK_OPEN)[-1]
                text = text.split(THINK_CLOSE)[-1]
            calls = []
            for tc in (message.get("tool_calls") or []):
                fn = tc.get("function", tc) if isinstance(tc, dict) else {}
                args = fn.get("arguments", "{}")
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except (json.JSONDecodeError, TypeError):
                        args = {}
                calls.append(BOX_START + (fn.get("name") or "") + "".join(
                    f"<arg_key>{k}</arg_key><arg_value>"
                    + (v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)) + "</arg_value>"
                    for k, v in (args if isinstance(args, dict) else {}).items()) + BOX_END)
            body = text.strip()
            tail = "\n" + "".join(calls) + "\n" if calls else ""
            if calls and not body:
                tail = tail.lstrip("\n")    # the model writes </think><tool_call> with no newline
            prompt.append(f"<|assistant|>{THINK_OPEN}{reasoning or ''}{THINK_CLOSE}{body}{tail}")
        else:
            raise APIError(400, f"Unsupported message role: {role!r}.",
                           f"messages.{index}.role", "unsupported_role")
    prompt.append("<|assistant|><think>")
    return "".join(prompt)


# ---------------------------------------------------------------- Inkling-2 / Inkling-2-Mini
# Ported from upstream colibri's Inkling-2 chat renderer / stream splitter (chat_template.jinja).
# Every part of a model turn is <|message_model|>[name]<|content_KIND|>...<|end_message|>, closed
# by <|content_model_end_sampling|>. Thinking lives in <|content_thinking|>, answers in
# <|content_text|>, and tool calls in <|content_invoke_tool_json|>{"name":...,"args":{...}}.
INK2_CALL_OPEN, INK2_CALL_CLOSE = "\ue000", "\ue001"
_INK2_TOKEN = _re.compile(r"<\|[a-z_0-9]+\|>")
_INK2_PREFIX = _re.compile(r"<(?:\|[a-z_0-9]*\|?)?\Z")


class Inkling2StreamSplit:
    def __init__(self, on_content, on_reasoning=None, on_reasoning_end=None, keep_calls=False):
        self.on_content = on_content
        self.on_reasoning = on_reasoning
        self.on_reasoning_end = on_reasoning_end
        self.keep_calls = keep_calls
        self.mode = "content"   # content | reasoning | call | idle
        self.buf = ""

    def feed(self, piece):
        self.buf += piece
        while True:
            m = _INK2_TOKEN.search(self.buf)
            if not m:
                cut = self.buf.rfind("<")
                if cut >= 0 and _INK2_PREFIX.match(self.buf, cut):
                    self._emit(self.buf[:cut])
                    self.buf = self.buf[cut:]
                else:
                    self._emit(self.buf)
                    self.buf = ""
                return
            self._emit(self.buf[:m.start()])
            self._marker(m.group(0))
            self.buf = self.buf[m.end():]

    def _marker(self, tok):
        if tok == "<|content_thinking|>":
            self._end_part()
            self.mode = "reasoning"
        elif tok == "<|content_text|>":
            self._end_part()
            self.mode = "content"
        elif tok == "<|content_invoke_tool_json|>":
            self._end_part()
            self.mode = "call"
            if self.keep_calls:
                self.on_content(INK2_CALL_OPEN)
        elif tok in ("<|end_message|>", "<|content_model_end_sampling|>") or tok.startswith("<|message_"):
            self._end_part()
            self.mode = "idle"

    def _end_part(self):
        if self.mode == "reasoning" and self.on_reasoning_end:
            self.on_reasoning_end()
        elif self.mode == "call" and self.keep_calls:
            self.on_content(INK2_CALL_CLOSE)

    def _emit(self, text):
        if not text:
            return
        if self.mode == "content":
            self.on_content(text)
        elif self.mode == "reasoning":
            if self.on_reasoning:
                self.on_reasoning(text)
        elif self.mode == "call" and self.keep_calls:
            self.on_content(text)

    def close(self):
        tail, self.buf = self.buf, ""
        self._emit(tail)
        self._end_part()
        self.mode = "idle"

    finish = close


def split_inkling2(text, keep_calls=False):
    out, why = [], []
    split = Inkling2StreamSplit(out.append, why.append, keep_calls=keep_calls)
    split.feed(text or "")
    split.close()
    return "".join(out), "".join(why)


def _ink2_tool_fn(tool):
    if isinstance(tool, dict):
        fn = tool.get("function", tool)
        if isinstance(fn, dict):
            return fn
    return {}


def parse_inkling2_tool_calls(reply, tools=None):
    reply = reply or ""
    names = {_ink2_tool_fn(t).get("name") for t in (tools or [])}
    calls, content, pos = [], [], 0
    while True:
        i = reply.find(INK2_CALL_OPEN, pos)
        if i < 0:
            content.append(reply[pos:])
            break
        content.append(reply[pos:i])
        j = reply.find(INK2_CALL_CLOSE, i + 1)
        body = reply[i + 1:j if j >= 0 else len(reply)]
        pos = j + 1 if j >= 0 else len(reply)
        try:
            obj = json.loads(body)
        except ValueError:
            continue
        if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
            continue
        args = obj.get("args", {})
        if not isinstance(args, dict) or (tools and obj["name"] not in names):
            continue
        try:
            encoded_args = json.dumps(args, ensure_ascii=False, allow_nan=False)
        except ValueError:
            continue
        calls.append({
            "id": "call_" + uuid.uuid4().hex[:24],
            "type": "function",
            "function": {"name": obj["name"], "arguments": encoded_args},
        })
    text = "".join(content).replace(INK2_CALL_OPEN, "").replace(INK2_CALL_CLOSE, "")
    return text.strip(), calls


def render_chat_inkling2(messages, enable_thinking=False, reasoning_effort=None, tools=None,
                         tool_choice=None, add_generation_prompt=True):
    """Text-only subset of Inkling-2 / Inkling-2-Mini's chat_template.jinja."""
    if not isinstance(messages, list) or not messages:
        raise APIError(400, "`messages` must be a non-empty array.", "messages")
    forced = None
    if isinstance(tool_choice, dict):
        fn = tool_choice.get("function") if isinstance(tool_choice.get("function"), dict) else tool_choice
        forced = fn.get("name") if isinstance(fn, dict) else None
    if tool_choice == "none":
        tools = None
    elif forced:
        tools = [t for t in (tools or []) if _ink2_tool_fn(t).get("name") == forced]
        if not tools:
            raise APIError(400, f"`tool_choice` names {forced!r}, which `tools` does not declare.", "tool_choice")
    elif tool_choice == "required" and not tools:
        raise APIError(400, "`tool_choice` is \"required\" but no `tools` were given.", "tool_choice")

    role_token = {"user": "<|message_user|>", "system": "<|message_system|>",
                  "developer": "<|message_system|>", "assistant": "<|message_model|>",
                  "tool": "<|message_tool|>"}
    effort_map = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7,
                  "high": 0.9, "xhigh": 0.99, "max": 0.99}
    if reasoning_effort in effort_map:
        eff = effort_map[reasoning_effort]
    else:
        eff = 0.9 if enable_thinking else 0.0
    effort_str = f"<|message_system|><|content_text|>Thinking effort level: {0 if eff == 0.0 else eff}<|end_message|>"

    prompt = []
    if tools:
        specs = []
        for index, tool in enumerate(tools):
            fn = _ink2_tool_fn(tool)
            if not isinstance(fn.get("name"), str) or not fn["name"]:
                raise APIError(400, "Each tool needs a function name.", f"tools.{index}")
            specs.append({
                "description": fn.get("description") or "",
                "name": fn["name"],
                "parameters": fn.get("parameters") or {},
                "type": (tool.get("type") if isinstance(tool, dict) else None) or "function",
            })
        prompt.append("<|message_system|>tool_declare<|content_xml|>"
                      + json.dumps(specs, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
                      + "<|end_message|>")
        if tool_choice == "required" or forced:
            prompt.append("<|message_system|><|content_text|>"
                          "You must call one of the declared tools rather than answering directly."
                          "<|end_message|>")

    call_names = {}
    for message in messages:
        if isinstance(message, dict) and message.get("role") == "assistant":
            for tc in message.get("tool_calls") or []:
                if isinstance(tc, dict) and isinstance(tc.get("function"), dict) and tc.get("id"):
                    call_names[tc["id"]] = tc["function"].get("name")

    effort_emitted = False
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise APIError(400, "Each message must be an object.", f"messages.{index}")
        role = message.get("role")
        if not isinstance(role, str) or role not in role_token:
            raise APIError(400, f"Unsupported role {role!r}.", f"messages.{index}.role")
        if not effort_emitted and role not in ("system", "developer"):
            prompt.append(effort_str)
            effort_emitted = True
        rtok = role_token[role]
        name = message.get("name")
        if role == "tool" and not (isinstance(name, str) and name):
            name = call_names.get(message.get("tool_call_id"))
        if role in ("assistant", "tool") and isinstance(name, str) and name:
            rtok += name
        tool_calls = message.get("tool_calls") if role == "assistant" else None
        if tool_calls is not None and not isinstance(tool_calls, list):
            raise APIError(400, "`tool_calls` must be an array.", f"messages.{index}.tool_calls")
        open_turn = (not add_generation_prompt and role == "assistant" and index == len(messages) - 1)
        reasoning = message.get("reasoning_content") if role == "assistant" else None
        if reasoning is not None and not isinstance(reasoning, str):
            raise APIError(400, "`reasoning_content` must be a string.", f"messages.{index}.reasoning_content")
        if reasoning:
            prompt.append(f"{rtok}<|content_thinking|>{reasoning}<|end_message|>")

        raw = message.get("content")
        if isinstance(raw, list):
            texts = [content_text([part], f"messages.{index}.content") if isinstance(part, dict)
                     else content_text(part, f"messages.{index}.content") for part in raw]
        elif raw is None:
            texts = []
        else:
            text = content_text(raw, f"messages.{index}.content")
            texts = [text] if (text or not (reasoning or tool_calls)) else []
        if open_turn and not texts and not tool_calls:
            texts = [""]
        for k, text in enumerate(texts):
            last = open_turn and not tool_calls and k == len(texts) - 1
            prompt.append(f"{rtok}<|content_text|>{text}" + ("" if last else "<|end_message|>"))
        for k, tc in enumerate(tool_calls or []):
            where = f"messages.{index}.tool_calls.{k}"
            fn = tc.get("function") if isinstance(tc, dict) else None
            if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"]:
                raise APIError(400, "A tool call needs a function name.", where)
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    raise APIError(400, "A tool call's `arguments` must be a JSON object.",
                                   where + ".function.arguments")
            if not isinstance(args, dict):
                raise APIError(400, "A tool call's `arguments` must be a JSON object.",
                               where + ".function.arguments")
            body = ",".join(json.dumps(key, ensure_ascii=False) + ":"
                            + json.dumps(args[key], separators=(",", ":"), ensure_ascii=False)
                            for key in sorted(args))
            prompt.append(f"<|message_model|>{fn['name']}<|content_invoke_tool_json|>"
                          + '{"name":' + json.dumps(fn["name"], ensure_ascii=False)
                          + ',"args":{' + body + "}}<|end_message|>")
        if role == "assistant" and not open_turn:
            prompt.append("<|content_model_end_sampling|>")

    if not effort_emitted:
        prompt.append(effort_str)
    if add_generation_prompt and eff == 0.0 and not tools:
        prompt.append("<|message_model|><|content_text|>")
    return "".join(prompt)


def chat_renderer():
    return {"inkling": render_chat_inkling, "inkling2": render_chat_inkling2,
            "laguna": render_chat_laguna, "qwen35": render_chat_qwen35, "qwen4": render_chat_qwen35,
            "glm53": render_chat_glm53}.get(ARCH, render_chat)


# ---- Anthropic Messages API (#343) --------------------------------------------------------
# A translation layer, NOT a second engine path: /v1/messages rewrites an Anthropic-shaped
# request into the exact OpenAI-shaped body the existing path already validates, so prompt
# rendering, scheduling, generation and tool parsing stay single-sourced. Only the request
# translation and the response/SSE shapes are new. Claude Code is the reference client.

ANTHROPIC_LOCAL_SIGNATURE = "colibri-local"  # opaque compatibility metadata, not a crypto proof


class ThinkingStreamSplit:
    """Split GLM's reasoning marker without leaking markers across stream chunks."""
    MARKERS = (THINK_OPEN, THINK_CLOSE)

    def __init__(self, on_thinking, on_text, on_thinking_end=None):
        self.on_thinking = on_thinking
        self.on_text = on_text
        self.on_thinking_end = on_thinking_end
        self.thinking = True
        self.buf = ""

    def _emit(self, text):
        if text:
            (self.on_thinking if self.thinking else self.on_text)(text)

    def feed(self, chunk):
        self.buf += chunk
        while True:
            hits = [(offset, marker) for marker in self.MARKERS
                    if (offset := self.buf.find(marker)) >= 0]
            if hits:
                offset, marker = min(hits, key=lambda hit: hit[0])
                self._emit(self.buf[:offset])
                self.buf = self.buf[offset + len(marker):]
                if marker == THINK_CLOSE and self.thinking:
                    self.thinking = False
                    if self.on_thinking_end:
                        self.on_thinking_end()
                continue

            hold = 0
            for size in range(1, min(len(self.buf), max(map(len, self.MARKERS)) - 1) + 1):
                if any(marker.startswith(self.buf[-size:]) for marker in self.MARKERS):
                    hold = size
            flush = len(self.buf) - hold
            if flush:
                self._emit(self.buf[:flush])
                self.buf = self.buf[flush:]
            return

    def finish(self):
        self._emit(self.buf)
        self.buf = ""


ThinkingStreamSplit.close = ThinkingStreamSplit.finish   # same interface as InklingStreamSplit


def split_thinking_reply(text):
    """Return the marker-free (thinking, answer) portions of one GLM reply."""
    thinking, answer = [], []
    split = ThinkingStreamSplit(thinking.append, answer.append)
    split.feed(text)
    split.finish()
    return "".join(thinking), "".join(answer)


def _anthropic_block_text(blocks, param):
    """Text out of an Anthropic content array (tool_result content is the same shape)."""
    if isinstance(blocks, str):
        return blocks
    if not isinstance(blocks, list):
        raise APIError(400, "Content must be a string or an array of blocks.", param)
    parts = []
    for index, block in enumerate(blocks):
        if not isinstance(block, dict) or block.get("type") != "text":
            raise APIError(400, "Colibri currently supports text blocks only here.",
                           f"{param}.{index}", "unsupported_content_type")
        if not isinstance(block.get("text"), str):
            raise APIError(400, "Text blocks require a string `text` field.", f"{param}.{index}.text")
        parts.append(block["text"])
    return "".join(parts)


def anthropic_to_openai(body):
    """Anthropic request -> (messages, tools, tool_choice) in OpenAI shape."""
    messages = []
    system = body.get("system")
    if isinstance(system, str):
        if system:
            messages.append({"role": "system", "content": system})
    elif isinstance(system, list):
        text = _anthropic_block_text(system, "system")
        if text:
            messages.append({"role": "system", "content": text})
    elif system is not None:
        raise APIError(400, "`system` must be a string or an array of text blocks.", "system")

    raw = body.get("messages")
    if not isinstance(raw, list) or not raw:
        raise APIError(400, "`messages` must be a non-empty array.", "messages")
    for index, message in enumerate(raw):
        if not isinstance(message, dict):
            raise APIError(400, "Each message must be an object.", f"messages.{index}")
        role = message.get("role")
        if role not in ("user", "assistant"):
            raise APIError(400, f"Unsupported message role: {role!r}. Anthropic messages are "
                           "`user` or `assistant`; a system prompt goes in the top-level `system`.",
                           f"messages.{index}.role", "unsupported_role")
        content = message.get("content")
        if isinstance(content, str):
            messages.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            raise APIError(400, "Message content must be a string or an array of blocks.",
                           f"messages.{index}.content")
        texts, reasoning, calls, results = [], [], [], []
        for j, block in enumerate(content):
            where = f"messages.{index}.content.{j}"
            if not isinstance(block, dict):
                raise APIError(400, "Each content block must be an object.", where)
            kind = block.get("type")
            if kind == "text":
                if not isinstance(block.get("text"), str):
                    raise APIError(400, "Text blocks require a string `text` field.", f"{where}.text")
                texts.append(block["text"])
            elif kind == "thinking":
                if role != "assistant":
                    raise APIError(400, "`thinking` blocks are valid only in assistant messages.",
                                   f"{where}.type", "unsupported_content_type")
                if not isinstance(block.get("thinking"), str):
                    raise APIError(400, "Thinking blocks require a string `thinking` field.",
                                   f"{where}.thinking")
                if not isinstance(block.get("signature"), str):
                    raise APIError(400, "Thinking blocks require a string `signature` field.",
                                   f"{where}.signature")
                reasoning.append(block["thinking"])
            elif kind == "tool_use":
                name = block.get("name")
                if not isinstance(name, str) or not name:
                    raise APIError(400, "`tool_use` blocks require a string `name`.", f"{where}.name")
                arguments = block.get("input")
                if arguments is None:
                    arguments = {}
                if not isinstance(arguments, dict):
                    raise APIError(400, "`tool_use.input` must be an object.", f"{where}.input")
                calls.append({"id": block.get("id") or ("toolu_" + uuid.uuid4().hex[:24]),
                              "type": "function",
                              "function": {"name": name,
                                           "arguments": json.dumps(arguments, ensure_ascii=False)}})
            elif kind == "tool_result":
                results.append({"role": "tool",
                                "tool_call_id": block.get("tool_use_id") or "",
                                "content": _anthropic_block_text(block.get("content", ""),
                                                                 f"{where}.content")})
            else:
                raise APIError(400, "Colibri supports `text`, `tool_use` and `tool_result` "
                               "content blocks only.", f"{where}.type", "unsupported_content_type")
        # tool results precede the user's own text: they answer the previous assistant turn
        messages.extend(results)
        text = "".join(texts)
        if role == "assistant":
            if text or reasoning or calls:
                entry = {"role": "assistant", "content": text or None}
                if reasoning:
                    entry["reasoning_content"] = "".join(reasoning)
                if calls:
                    entry["tool_calls"] = calls
                messages.append(entry)
        elif text or not results:
            messages.append({"role": "user", "content": text})
    return messages


def anthropic_tools(body):
    """Anthropic tools/tool_choice -> OpenAI shape (validated downstream by generation_options)."""
    raw = body.get("tools")
    if raw is None:
        tools = None
    elif not isinstance(raw, list):
        raise APIError(400, "`tools` must be an array.", "tools")
    else:
        tools = []
        for index, tool in enumerate(raw):
            if not isinstance(tool, dict):
                raise APIError(400, "Each tool must be an object.", f"tools.{index}")
            name = tool.get("name")
            if not isinstance(name, str) or not name:
                raise APIError(400, "Each tool requires a string `name`.", f"tools.{index}.name")
            schema = tool.get("input_schema")
            if schema is not None and not isinstance(schema, dict):
                raise APIError(400, "`input_schema` must be an object.", f"tools.{index}.input_schema")
            function = {"name": name, "parameters": schema or {"type": "object", "properties": {}}}
            if isinstance(tool.get("description"), str):
                function["description"] = tool["description"]
            tools.append({"type": "function", "function": function})
        tools = tools or None

    choice = body.get("tool_choice")
    if choice is None:
        return tools, None
    if not isinstance(choice, dict):
        raise APIError(400, "`tool_choice` must be an object.", "tool_choice")
    kind = choice.get("type")
    if kind == "auto":
        return tools, "auto"
    if kind == "any":
        return tools, "required"
    if kind == "none":
        return tools, "none"
    if kind == "tool":
        name = choice.get("name")
        if not isinstance(name, str) or not name:
            raise APIError(400, "`tool_choice.name` is required when type is `tool`.",
                           "tool_choice.name")
        return tools, {"type": "function", "function": {"name": name}}
    raise APIError(400, "`tool_choice.type` must be auto, any, none, or tool.", "tool_choice.type",
                   "unsupported_value")


# Generic whitespace-tolerant JSON grammar for response_format {"type": "json_object"}.
# Draft-source semantics: positions with one legal byte draft; jws points just keep
# the walker alive through the model's own spacing (see docs/grammar-draft.md).
GENERIC_JSON_GBNF = (
    'root ::= jws jval jws\n'
    'jval ::= jobj | jarr | jstr | jnum | "true" | "false" | "null"\n'
    'jobj ::= "{" jws ( jstr jws ":" jws jval jws ( "," jws jstr jws ":" jws jval jws )* )? "}"\n'
    'jarr ::= "[" jws ( jval jws ( "," jws jval jws )* )? "]"\n'
    'jstr ::= "\\"" jchar* "\\""\n'
    'jchar ::= [^"\\\\\\x00-\\x1f] | "\\\\" ( ["\\\\/bfnrt] | "u" jhex jhex jhex jhex )\n'
    'jhex ::= [0-9a-fA-F]\n'
    'jnum ::= "-"? ( "0" | [1-9] [0-9]* ) ( "." [0-9]+ )? ( ( "e" | "E" ) ( "+" | "-" )? [0-9]+ )?\n'
    'jws ::= ( " " | "\\t" | "\\n" | "\\r" )*\n'
)

def generation_options(body, limit):
    if body.get("n", 1) != 1:
        raise APIError(400, "Colibri currently supports `n=1` only.", "n", "unsupported_value")
    # `tools`/`functions` are handled by render_chat (declaration) + parse_tool_calls (output).
    # Validate tools/functions structure early so malformed input fails with a clear error.
    tools_raw = body.get("tools") or body.get("functions")
    if tools_raw is not None:
        if not isinstance(tools_raw, list):
            raise APIError(400, "`tools` must be a non-empty array.", "tools", "invalid_value")
        if not tools_raw:
            raise APIError(400, "`tools` must be a non-empty array.", "tools", "invalid_value")
        for idx, tool in enumerate(tools_raw):
            if not isinstance(tool, dict):
                raise APIError(400, f"Each tool must be an object, got {type(tool).__name__} at index {idx}.",
                               f"tools.{idx}", "invalid_value")
            fn = tool.get("function", tool) if isinstance(tool, dict) else {}
            if not isinstance(fn, dict):
                raise APIError(400, f"Tool function must be an object at index {idx}.",
                               f"tools.{idx}.function", "invalid_value")
            if not fn.get("name"):
                raise APIError(400, f"Each tool must have a `name` at index {idx}.",
                               f"tools.{idx}.function.name", "invalid_value")
            if not isinstance(fn["name"], str):
                raise APIError(400, f"Tool `name` must be a string at index {idx}.",
                               f"tools.{idx}.function.name", "invalid_value")
    choice = body.get("tool_choice")
    if choice is not None:
        if isinstance(choice, str):
            if choice not in ("auto", "none", "required"):
                raise APIError(400, "`tool_choice` must be one of \"auto\", \"none\", \"required\", "
                                    "or a function object.", "tool_choice", "unsupported_value")
        elif isinstance(choice, dict):
            name = (choice.get("function") or {}).get("name") or choice.get("name")
            if not name:
                raise APIError(400, "`tool_choice` function object must include a name.",
                               "tool_choice", "invalid_value")
            declared = [(t.get("function", t) if isinstance(t, dict) else {}).get("name")
                        for t in (body.get("tools") or body.get("functions") or [])]
            if name not in declared:
                raise APIError(400, f"`tool_choice` names {name!r}, which is not in `tools`.",
                               "tool_choice", "invalid_value")
        else:
            raise APIError(400, "`tool_choice` must be a string or a function object.",
                           "tool_choice", "invalid_value")
        if choice != "none" and not (body.get("tools") or body.get("functions")):
            raise APIError(400, "`tool_choice` requires `tools`.", "tool_choice", "invalid_value")
    if body.get("stop") is not None:
        raise APIError(400, "Custom stop sequences are not supported yet.", "stop", "unsupported_parameter")
    if body.get("logprobs"):
        raise APIError(400, "Log probabilities are not supported yet.", "logprobs", "unsupported_parameter")
    if body.get("frequency_penalty", 0) or body.get("presence_penalty", 0):
        raise APIError(400, "Token penalties are not supported yet.", None, "unsupported_parameter")
    if body.get("seed") is not None:
        raise APIError(400, "Per-request seeds are not supported yet.", "seed", "unsupported_parameter")
    # response_format -> optional per-request grammar for the engine's grammar-forced
    # draft source (#70/#148). NEVER a sampling constraint: drafts are verified, so a
    # schema the engine cannot compile degrades to "no speedup", not to an error and
    # not to changed output. json_schema payloads are forwarded as-is (the engine
    # compiles them via schema_gbnf.h); {"type": "gbnf"} is a raw-GBNF extension.
    grammar = None
    response_format = body.get("response_format")
    if response_format is not None and response_format != {"type": "text"}:
        if not isinstance(response_format, dict) or "type" not in response_format:
            raise APIError(400, "`response_format` must be an object with a `type`.",
                           "response_format", "invalid_value")
        ftype = response_format["type"]
        if ftype == "json_object":
            grammar = GENERIC_JSON_GBNF
        elif ftype == "json_schema":
            schema = (response_format.get("json_schema") or {}).get("schema")
            if not isinstance(schema, dict):
                raise APIError(400, "`response_format.json_schema.schema` must be an object.",
                               "response_format", "invalid_value")
            grammar = json.dumps(schema)
        elif ftype == "gbnf":
            grammar = response_format.get("grammar")
            if not isinstance(grammar, str) or not grammar.strip():
                raise APIError(400, "`response_format.grammar` must be a non-empty GBNF string.",
                               "response_format", "invalid_value")
        else:
            raise APIError(400, "`response_format.type` must be \"text\", \"json_object\", "
                                "\"json_schema\" or \"gbnf\".",
                           "response_format", "unsupported_value")
        if grammar is not None and len(grammar.encode("utf-8")) > (1 << 20):
            raise APIError(400, "`response_format` grammar/schema exceeds 1 MiB.",
                           "response_format", "invalid_value")

    maximum = body.get("max_completion_tokens")
    maximum_param = "max_completion_tokens"
    if maximum is None:
        maximum = body.get("max_tokens")
        maximum_param = "max_tokens"
    if maximum is None:
        # Client omitted max_tokens: honor the operator's configured budget (--max-tokens /
        # --ngen), not an arbitrary 256 — `coli serve --ngen 32768` must mean 32768 (#382).
        # Generation still ends at EOS, so this is a cap, not a target.
        maximum = limit
    temperature = body.get("temperature")
    top_p = body.get("top_p")
    temperature = 0.7 if temperature is None else temperature
    top_p = 0.9 if top_p is None else top_p
    if isinstance(maximum, bool) or not isinstance(maximum, int) or maximum < 1:
        raise APIError(400, f"`{maximum_param}` must be a positive integer.", maximum_param)
    if maximum > limit:
        maximum = limit   # clamp to the server's --max-tokens cap instead of 400 (#260): OpenAI
                          # clients (opencode/ai-sdk) default to large max_tokens; rejecting breaks them.
    if (isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or
            not math.isfinite(temperature) or not 0 <= temperature <= 2):
        raise APIError(400, "`temperature` must be between 0 and 2.", "temperature")
    if (isinstance(top_p, bool) or not isinstance(top_p, (int, float)) or
            not math.isfinite(top_p) or not 0 < top_p <= 1):
        raise APIError(400, "`top_p` must be greater than 0 and at most 1.", "top_p")
    return maximum, float(temperature), float(top_p), grammar


def read_engine_turn(stream, sentinel, on_bytes):
    pending = b""
    while True:
        byte = stream.read(1)
        if byte == b"":
            raise RuntimeError("colibri engine exited unexpectedly")
        pending += byte
        if pending.endswith(sentinel):
            data = pending[:-len(sentinel)]
            if data:
                on_bytes(data)
            break
        if len(pending) > len(sentinel):
            on_bytes(pending[:-len(sentinel)])
            pending = pending[-len(sentinel):]

    fields = stream.readline().decode("utf-8", "replace").strip().split()
    if len(fields) < 5 or fields[0] != "STAT":
        raise RuntimeError(f"invalid engine status: {' '.join(fields)}")
    return {
        "completion_tokens": int(fields[1]),
        "tokens_per_second": float(fields[2]),
        "cache_hit_percent": float(fields[3]),
        "rss_gb": float(fields[4]),
        "prompt_tokens": int(fields[5]) if len(fields) > 5 else 0,
        "length_limited": bool(int(fields[6])) if len(fields) > 6 else False,
    }


def _write_all(stream, data, frame):
    """Write all of `data` to the engine's stdin. It is an unbuffered pipe (bufsize=0), whose
    write() is one os.write() and may be short; a dropped tail would desync the engine's
    framing. A dead engine (EPIPE) or no progress becomes a named RuntimeError, so it reaches
    the client as a 500 instead of do_POST's silent client-hangup path (BrokenPipeError is a
    ConnectionError)."""
    written = 0
    try:
        while written < len(data):
            sent = stream.write(data[written:] if written else data)
            if not sent:                     # None/0: no progress, would spin forever
                raise RuntimeError(f"failed to write {frame} to the engine "
                                   f"(stdin took {written} of {len(data)} bytes)")
            written += sent
        stream.flush()
    except OSError as error:
        raise RuntimeError(f"failed to write {frame} to the engine ({error})") from error


class Engine:
    def __init__(self, executable, model, cap=8, max_tokens=1024, env=None, kv_slots=1):
        self.model = model            # snapshot dir; /tokenize reads its tokenizer.json
        child_env = dict(env or os.environ, SNAP=str(model), SERVE="1", SERVE_BATCH="1",
                         NGEN=str(max_tokens), KV_SLOTS=str(kv_slots))
        self.process = subprocess.Popen(
            [str(executable), str(cap)], env=child_env, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, bufsize=0,
        )
        self.write_lock = threading.Lock()
        self.pending_lock = threading.Lock()
        self.pending = {}
        self.next_request_id = 1
        self.closed = False
        self.dispatcher_error = None
        self.kv_slots = kv_slots
        self.tiers = None
        self.hwinfo = None
        self.emap = None
        self.hits = None
        self.hits_seq = 0                      # latest "TIERS" snapshot from the engine
        self.profile = collections.deque(maxlen=PROFILE_TURNS)  # per-turn phase timings
        self.profile_seq = 0
        read_engine_turn(self.process.stdout, READY, lambda _: None)
        self.dispatcher = threading.Thread(target=self._dispatch_stdout,
                                           name="colibri-stdout", daemon=True)
        self.dispatcher.start()

    @staticmethod
    def _stats(fields):
        if len(fields) < 5 or fields[0] != "STAT":
            raise RuntimeError(f"invalid engine status: {' '.join(fields)}")
        return {
            "completion_tokens": int(fields[1]),
            "tokens_per_second": float(fields[2]),
            "cache_hit_percent": float(fields[3]),
            "rss_gb": float(fields[4]),
            "prompt_tokens": int(fields[5]) if len(fields) > 5 else 0,
            "length_limited": bool(int(fields[6])) if len(fields) > 6 else False,
        }

    def _fail_pending(self, error):
        with self.pending_lock:
            requests = list(self.pending.values())
            self.pending.clear()
        for events in requests:
            events.put(("error", error))

    def _read_exact(self, size):
        chunks = []
        remaining = size
        while remaining:
            chunk = self.process.stdout.read(remaining)
            if chunk == b"":
                raise RuntimeError("truncated engine DATA payload")
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def _dispatch_stdout(self):
        try:
            while True:
                line = self.process.stdout.readline()
                if line == b"":
                    raise RuntimeError("colibri engine exited unexpectedly")
                fields = line.decode("utf-8", "replace").strip().split()
                if not fields:
                    continue
                kind = fields[0]
                if kind == "DATA" and len(fields) == 3:
                    request_id = fields[1]
                    size = int(fields[2])
                    if not 0 <= size <= 65536:
                        raise RuntimeError("invalid engine DATA size")
                    data = self._read_exact(size)
                    if self._read_exact(1) != b"\n":
                        raise RuntimeError("invalid engine DATA terminator")
                    with self.pending_lock:
                        events = self.pending.get(request_id)
                    if events is not None:
                        events.put(("data", data))
                elif kind == "DONE" and len(fields) >= 7:
                    request_id = fields[1]
                    stats = self._stats(fields[2:])
                    with self.pending_lock:
                        events = self.pending.pop(request_id, None)
                    if events is not None:
                        events.put(("done", stats))
                elif kind == "HWINFO" and len(fields) >= 7:
                    parts = " ".join(fields[6:]).split("|")
                    self.hwinfo = {"cores": int(fields[1]), "ram_total_gb": float(fields[2]),
                                   "ram_avail_gb": float(fields[3]), "gpus": int(fields[4]),
                                   "vram_total_gb": float(fields[5]),
                                   "cpu": parts[0].strip() if len(parts)>0 else "",
                                   "gpu": parts[1].strip() if len(parts)>1 else ""}
                elif kind == "EMAP" and len(fields) == 4:
                    self.emap = {"rows": int(fields[1]), "cols": int(fields[2]), "map": fields[3]}
                elif kind == "HITS" and len(fields) == 4:
                    self.hits = fields[3]
                    self.hits_seq += 1
                elif kind == "PROF" and len(fields) >= 10:
                    # per-turn phase timings: where the engine spent this turn's wall time
                    self.profile.append({
                        "wall_s": float(fields[1]),
                        "prompt_tokens": int(fields[2]),
                        "completion_tokens": int(fields[3]),
                        "expert_disk_s": float(fields[4]),
                        "expert_wait_s": float(fields[5]),
                        "expert_matmul_s": float(fields[6]),
                        "attention_s": float(fields[7]),
                        "lm_head_s": float(fields[8]),
                        "forwards": int(fields[9]),
                    })
                    self.profile_seq += 1
                elif kind == "TIERS" and len(fields) >= 6:
                    self.tiers = {"vram": int(fields[1]), "ram": int(fields[2]),
                                  "disk": int(fields[3]), "vram_gb": float(fields[4]),
                                  "ram_gb": float(fields[5])}
                elif kind == "ERROR" and len(fields) >= 2:
                    request_id = fields[1]
                    message = " ".join(fields[2:]) or "engine request failed"
                    with self.pending_lock:
                        events = self.pending.pop(request_id, None)
                    if events is not None:
                        events.put(("error", _engine_error(fields[2:], message)))
                else:
                    raise RuntimeError(f"invalid engine response: {' '.join(fields)}")
        except Exception as error:
            if not self.closed:
                self.dispatcher_error = error
                self._fail_pending(error)

    def generate(self, prompt, max_tokens, temperature, top_p, on_text, cache_slot=0,
                 cancelled=None, grammar=None):
        if isinstance(cache_slot, bool) or not isinstance(cache_slot, int) or not 0 <= cache_slot < self.kv_slots:
            raise APIError(400, "Invalid cache slot.", "cache_slot")
        payload = prompt.encode("utf-8")
        if b"\0" in payload:
            raise APIError(400, "NUL bytes are not supported in prompts.", "messages")
        gpayload = grammar.encode("utf-8") if grammar else b""
        if b"\0" in gpayload:
            raise APIError(400, "NUL bytes are not supported in grammars.", "response_format")
        decoder = codecs.getincrementaldecoder("utf-8")("replace")

        def decode(data):
            text = decoder.decode(data)
            if text:
                on_text(text)

        events = queue.Queue()
        with self.pending_lock:
            if self.closed:
                raise RuntimeError("colibri engine is shutting down")
            if self.dispatcher_error is not None:
                raise RuntimeError("colibri engine dispatcher stopped") from self.dispatcher_error
            if self.process.poll() is not None:
                raise RuntimeError("colibri engine is not running")
            request_id = str(self.next_request_id)
            self.next_request_id += 1
            self.pending[request_id] = events
        header = (f"SUBMIT {request_id} {cache_slot} {len(payload)} {max_tokens} "
                  f"{temperature:.8g} {top_p:.8g}"
                  + (f" {len(gpayload)}" if gpayload else "") + "\n").encode()
        try:
            with self.write_lock:
                if self.process.poll() is not None:
                    raise RuntimeError("colibri engine is not running")
                _write_all(self.process.stdin, header + payload + gpayload + b"\n", "SUBMIT")
        except Exception:
            with self.pending_lock:
                self.pending.pop(request_id, None)
            raise

        def send_cancel():
            try:
                with self.write_lock:
                    _write_all(self.process.stdin, f"CANCEL {request_id}\n".encode(), "CANCEL")
            except Exception:
                # No DONE/ERROR will ever answer a CANCEL that never reached the engine.
                with self.pending_lock:
                    self.pending.pop(request_id, None)
                raise

        cancel_sent = False
        while True:
            try:
                kind, value = events.get(timeout=0.05)
            except queue.Empty:
                # Poll while idle too: during prefill no DATA frame arrives, so a client that
                # disconnected there would otherwise never send CANCEL and the turn would run
                # to its token limit holding the slot.
                if not cancel_sent and cancelled and cancelled():
                    cancel_sent = True
                    send_cancel()
                continue
            if kind == "data":
                if not cancel_sent:
                    decode(value)
                    if cancelled and cancelled():
                        cancel_sent = True
                        send_cancel()
            elif kind == "done":
                tail = decoder.decode(b"", final=True)
                if tail:
                    on_text(tail)
                return value
            elif cancel_sent and isinstance(value, RuntimeError) and str(value) == "CANCELLED":
                raise ClientCancelled()
            else:
                raise value

    def close(self):
        with self.pending_lock:
            if self.closed:
                return
            self.closed = True
        self._fail_pending(RuntimeError("colibri engine is shutting down"))
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        if self.dispatcher is not threading.current_thread():
            self.dispatcher.join(timeout=5)


def model_object(model_id, created):
    return {"id": model_id, "object": "model", "created": created, "owned_by": "colibri",
            "tool_use": True, "multimodal": False}


def _parse_cache_slot(body, kv_slots):
    """Read `cache_slot` (sabrewing) or fall back to `id_slot` (llama.cpp; -1 means auto)."""
    field = "cache_slot"
    slot = body.get("cache_slot")
    if slot is None and "id_slot" in body and body.get("id_slot") is not None:
        field = "id_slot"
        slot = body.get("id_slot")
        if not isinstance(slot, bool) and isinstance(slot, int) and slot == -1:
            return None
    if (slot is not None and
            (isinstance(slot, bool) or not isinstance(slot, int) or not 0 <= slot < kv_slots)):
        raise APIError(400, f"`{field}` must be an integer between 0 and {kv_slots - 1}.", field)
    return slot


class APIServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, engine, model_id, api_key=None, max_tokens=1024,
                 cors_origins=DEFAULT_CORS_ORIGINS, max_queue=8, queue_timeout=300,
                 kv_slots=1, n_ctx=None, model_dir=None):
        super().__init__(address, APIHandler)
        self.engine = engine
        self.model_id = model_id
        self.api_key = api_key
        self.max_tokens = max_tokens
        self.scheduler = GenerationScheduler(max_queue, queue_timeout, kv_slots)
        self.kv_slots = kv_slots
        self.n_ctx = n_ctx
        self.cors_origins = tuple(cors_origins)
        self.created = int(time.time())
        self._model_dir = model_dir
        self._tok = False          # False = not tried yet, None = unavailable
        self._tok_lock = threading.Lock()
        if self._model_dir or getattr(engine, "model", None):
            threading.Thread(target=self.hf_tokenizer, name="tok-prewarm", daemon=True).start()

    def hf_tokenizer(self):
        """Tokenizer for /tokenize, loaded from the model's own tokenizer.json.

        Optional by design: the inference path never needs it (the engine tokenizes),
        it only serves clients that want exact token counts for context fitting. If the
        `tokenizers` package or the file is missing we return None and /tokenize 404s,
        which is what those clients already fall back from."""
        if self._tok is not False:
            return self._tok
        with self._tok_lock:
            if self._tok is not False:
                return self._tok
            tok = None
            try:
                from tokenizers import Tokenizer
                model_dir = self._model_dir or getattr(self.engine, "model", None)
                path = Path(model_dir) / "tokenizer.json" if model_dir else None
                if path is not None and path.is_file():
                    tok = Tokenizer.from_file(str(path))
            except Exception as exc:      # missing package, unreadable file, bad json
                sys.stderr.write(f"[api] /tokenize unavailable: {exc}\n")
            self._tok = tok
            return tok


def _content_length(value):
    # int() also accepts signs, spaces and underscores; HTTP lengths are 1*DIGIT, and
    # read_json and the drain must agree on exactly where the body ends.
    value = value.strip()
    if not value.isascii() or not value.isdigit():
        raise ValueError("invalid Content-Length")
    return int(value)


class _DeadlineReader:
    """rfile wrapper with a CUMULATIVE deadline for reading one request. The socket timeout
    is per recv(), so a client dripping a byte every 29 s renews it forever (slowloris).
    Every read here does at most one recv (peek/read1), each bounded by the time left."""

    def __init__(self, raw, sock, per_read, budget):
        self._raw, self._sock, self._per_read = raw, sock, per_read
        self._expires = time.monotonic() + budget

    def _arm(self):
        left = self._expires - time.monotonic()
        if left <= 0:
            raise TimeoutError("request read deadline exceeded")
        self._sock.settimeout(min(self._per_read, left))

    def readline(self, limit=-1):
        out = bytearray()
        while limit < 0 or len(out) < limit:
            self._arm()
            ahead = self._raw.peek(1)
            if not ahead:
                break
            end = ahead.find(b"\n")
            take = len(ahead) if end < 0 else end + 1
            if limit >= 0:
                take = min(take, limit - len(out))
            out += self._raw.read(take)          # already buffered: no further recv
            if out.endswith(b"\n"):
                break
        return bytes(out)

    def read(self, size=-1):
        out = bytearray()
        while size < 0 or len(out) < size:
            self._arm()
            chunk = self._raw.read1(65536 if size < 0 else size - len(out))
            if not chunk:
                break
            out += chunk
        return bytes(out)

    def __getattr__(self, name):
        return getattr(self._raw, name)


class APIHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 30   # per socket operation; renewed by every byte, so READ_DEADLINE is the
                   # cumulative bound that actually stops a slowloris request read
    READ_DEADLINE = 30
    server_version = "sabrewing"
    _committed = False    # status line already on the wire (reset per request)
    _body_read = False    # request body fully consumed, nothing left to drain

    def log_message(self, fmt, *args):
        sys.stderr.write("[api] %s - %s\n" % (self.address_string(), fmt % args))

    def setup(self):
        super().setup()
        self._raw_rfile = self.rfile

    def handle_one_request(self):
        """One handler serves every request on a keep-alive connection, so per-request state
        resets here. The drain afterwards fixes keep-alive desync: an early 401/403/400
        returns before read_json(), leaving the body in the socket, and the next readline()
        would parse it as a request line (`Bad request syntax ('{...}POST ...')`)."""
        self._committed = False
        self._body_read = False
        self.rfile = _DeadlineReader(self._raw_rfile, self.connection,
                                     self.timeout, self.READ_DEADLINE)
        super().handle_one_request()
        if not self.close_connection:
            self._drain_request_body()

    def send_response(self, code, message=None):
        self._committed = True
        try:
            # The request is read; generation may take minutes, so drop the read deadline.
            self.connection.settimeout(self.timeout)
        except OSError:
            pass
        super().send_response(code, message)

    def _drain_request_body(self):
        """Consume an unread body so the next request line is at the head of the stream.
        Where it can't be swallowed safely, close: an unreusable connection is correct,
        a desynchronised one is not."""
        if self._body_read or getattr(self, "headers", None) is None:
            return
        self._body_read = True
        if (self.headers.get_all("Transfer-Encoding")
                or len(self.headers.get_all("Content-Length", [])) > 1):
            self.close_connection = True       # not framed by one Content-Length
            return
        try:
            remaining = _content_length(self.headers.get("Content-Length", "0"))
        except ValueError:
            self.close_connection = True
            return
        if remaining > MAX_BODY:
            self.close_connection = True       # don't read megabytes to keep a socket warm
            return
        try:
            while remaining > 0:
                chunk = self.rfile.read(min(remaining, 65536))
                if not chunk:
                    break
                remaining -= len(chunk)
        except OSError:                        # incl. the read deadline
            pass
        if remaining:
            self.close_connection = True

    def send_json(self, status, body, request_id=None, headers=None):
        data = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        if self.close_connection:
            self.send_header("Connection", "close")
        if request_id:
            self.send_header("x-request-id", request_id)
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.send_cors_headers()
        self.end_headers()
        self.wfile.write(data)

    def send_cors_headers(self):
        origin = self.headers.get("Origin")
        if not origin or ("*" not in self.server.cors_origins and origin not in self.server.cors_origins):
            return
        self.send_header("Access-Control-Allow-Origin", "*" if "*" in self.server.cors_origins else origin)
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, x-api-key, anthropic-version")
        self.send_header("Access-Control-Expose-Headers",
                         "x-request-id, x-colibri-queue-wait-ms, Retry-After")
        self.send_header("Access-Control-Max-Age", "600")
        if "*" not in self.server.cors_origins:
            self.send_header("Vary", "Origin")

    LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1", ""}

    def _is_authed(self):
        """True if no key is configured, or a correct key was presented. Anthropic clients
        (Claude Code, the Anthropic SDKs) authenticate with `x-api-key`, not `Bearer` — both
        are accepted, and both are compared in constant time."""
        if not self.server.api_key:
            return True
        import hmac
        if hmac.compare_digest(self.headers.get("Authorization", ""),
                               f"Bearer {self.server.api_key}"):
            return True
        return hmac.compare_digest(self.headers.get("x-api-key", ""), self.server.api_key)

    def require_auth(self):
        if not self._is_authed():
            raise APIError(401, "Invalid or missing API key.", None, "invalid_api_key",
                           "authentication_error")

    def _check_host(self):
        """DNS-rebinding guard: a web page can resolve a hostname to 127.0.0.1 and
        drive this local server unless we pin the Host header to loopback / the bind
        address. Rejects requests whose Host is anything else. (#SEC-7)"""
        host = self.headers.get("Host", "")
        if host.startswith("["):
            name = host[1:].split("]", 1)[0]                       # [ipv6]:port
        elif host.count(":") == 1:
            name = host.rsplit(":", 1)[0]                          # host:port / ipv4:port
        else:
            name = host                                            # bare host / bracketless ipv6
        name = name.strip().lower()
        allowed = set(self.LOOPBACK_HOSTS)
        try:
            bind_addr = str(self.server.server_address[0]).strip("[]").lower()
            allowed.add(bind_addr)
            if bind_addr in ("0.0.0.0", "::", ""):
                local_addr = str(self.connection.getsockname()[0]).strip("[]").lower()
                allowed.add(local_addr)
                if local_addr.startswith("::ffff:"):
                    allowed.add(local_addr[7:])
        except Exception:
            pass
        if name not in allowed:
            raise APIError(403, "Host header not allowed.", None, "forbidden")

    def read_json(self):
        # There is no de-chunker here, and two Content-Lengths are not a boundary to guess
        # (TE would take precedence over CL per RFC 9112 6.3): refuse, and close.
        if self.headers.get_all("Transfer-Encoding"):
            self.close_connection = True
            raise APIError(400, "Transfer-Encoding is not supported; send one Content-Length.")
        if len(self.headers.get_all("Content-Length", [])) > 1:
            self.close_connection = True
            raise APIError(400, "Multiple Content-Length headers are not supported.")
        try:
            length = _content_length(self.headers.get("Content-Length", "0"))
        except ValueError:
            self.close_connection = True
            raise APIError(400, "Invalid Content-Length header.")
        if length < 1 or length > MAX_BODY:
            raise APIError(400, f"Request body must be between 1 and {MAX_BODY} bytes.")
        try:
            raw = self.rfile.read(length)
        except TimeoutError:
            self.close_connection = True
            raise APIError(408, "Timed out reading the request body.", None, "request_timeout")
        self._body_read = len(raw) == length   # a short read: the drain sees EOF and closes
        try:
            body = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise APIError(400, "Request body must be valid JSON.")
        try:
            # An escaped lone surrogate ("\ud83d") parses, but no UTF-8 can carry it and every
            # prompt is sent to the engine as UTF-8: a 400 here, not a 500 from generate().
            json.dumps(body, ensure_ascii=False).encode("utf-8")
        except UnicodeEncodeError:
            raise APIError(400, "Request body contains an unpaired UTF-16 surrogate escape; "
                                "strings must be valid Unicode.")
        if not isinstance(body, dict):
            raise APIError(400, "Request body must be a JSON object.")
        return body

    # llama.cpp's /tokenize, because clients use it to fit a context window and the
    # alternative is guessing. egirl falls back to len/3.5 when this 404s, which is off by
    # 20-30% on code — the sort of error that turns "fits in 32k" into a mid-run retrim.
    # Uses the tokenizer.json the model already ships. The `tokenizers` package is
    # optional: without it we 404 exactly as before and clients keep estimating, so this
    # never becomes a hard dependency of the gateway.
    def tokenize(self, body, request_id):
        content = body.get("content")
        if not isinstance(content, str):
            raise APIError(400, "`content` must be a string.", "content")
        tok = self.server.hf_tokenizer()
        if tok is None:
            raise APIError(404, "Not found.", None, "not_found")
        ids = tok.encode(content, add_special_tokens=bool(body.get("add_special", False))).ids
        self.send_json(200, {"tokens": ids}, request_id)

    def check_model(self, body):
        # A single-model server has nothing to disambiguate, so an ABSENT `model` means
        # "the one you serve" — llama.cpp behaves this way and clients written against it
        # (egirl's provider, for one) omit the field entirely. Rejecting that with a 404
        # for model `None` is a bad error for a request that was unambiguous. A model name
        # that is present but wrong is still a 404, since that request asked for something
        # this server does not have.
        model = body.get("model")
        if model is None:
            return
        if model != self.server.model_id:
            raise APIError(404, f"The model `{model}` does not exist.", "model", "model_not_found")

    WEB_DIST = Path(__file__).resolve().parent.parent / "web" / "dist"

    def serve_static(self, path):
        """Serve the built web UI (web/dist) so `coli web` is one process.
        Read-only, no auth (same trust level as /health), traversal-safe."""
        if path.startswith("/v1/") or path == "/health":
            return False
        base = self.WEB_DIST.resolve()
        if not base.is_dir():
            return False
        rel = unquote(path).lstrip("/") or "index.html"
        target = (base / rel).resolve()
        try:
            target.relative_to(base)
        except ValueError:
            target = None
        if target is None or not target.is_file():
            if path == "/" or "." not in rel:      # SPA fallback
                target = base / "index.html"
                if not target.is_file():
                    return False
            else:
                return False
        ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        data = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_cors_headers()
        self.end_headers()
        self.wfile.write(data)
        return True

    def do_GET(self):
        request_id = "req_" + uuid.uuid4().hex
        try:
            self._check_host()
            path = urlsplit(self.path).path
            if path == "/health":
                # Liveness is always public; hardware/scheduler internals only when a
                # request is authed (or no key set), so a configured key isn't leaked
                # past a bare 200 to an unauthenticated probe. (#SEC-8)
                payload = {"status": "ok"}
                if self._is_authed():
                    payload["scheduler"] = self.server.scheduler.snapshot()
                    payload["kv_slots"] = self.server.kv_slots
                    tiers = getattr(self.server.engine, "tiers", None) if self.server.engine else None
                    if tiers: payload["tiers"] = tiers
                    hwinfo = getattr(self.server.engine, "hwinfo", None) if self.server.engine else None
                    if hwinfo: payload["hwinfo"] = hwinfo
                self.send_json(200, payload, request_id)
                return
            if path == "/experts":
                payload = {"rows": 0, "cols": 0, "map": "", "hits": "", "seq": 0}
                eng = self.server.engine
                if self._is_authed() and eng and getattr(eng, "emap", None):   # (#SEC-8) hide routing telemetry unless authed
                    payload.update(eng.emap)
                    payload["hits"] = eng.hits or ""
                    payload["seq"] = eng.hits_seq
                self.send_json(200, payload, request_id)
                return
            if path == "/profile":
                # (#SEC-8) same gate as /health and /experts: per-turn token counts and timings
                # are telemetry; the web UI already sends its key here.
                eng = self.server.engine
                payload = {"seq": 0, "turns": []}
                if self._is_authed() and eng:
                    payload["seq"] = getattr(eng, "profile_seq", 0)
                    payload["turns"] = list(getattr(eng, "profile", ()) or ())
                self.send_json(200, payload, request_id)
                return
            if path == "/props":
                self.require_auth()
                gen_settings = {}
                if self.server.n_ctx is not None:
                    gen_settings["n_ctx"] = self.server.n_ctx
                self.send_json(200, {
                    "default_generation_settings": gen_settings,
                    "modalities": {"vision": False},
                    "total_slots": self.server.kv_slots,
                }, request_id)
                return
            if self.serve_static(path):
                return
            self.require_auth()
            if path == "/v1/models":
                self.send_json(200, {"object": "list", "data": [model_object(
                    self.server.model_id, self.server.created)]}, request_id)
            elif path.startswith("/v1/models/") and unquote(path[11:]) == self.server.model_id:
                self.send_json(200, model_object(self.server.model_id, self.server.created), request_id)
            else:
                raise APIError(404, "Not found.", None, "not_found")
        except APIError as error:
            self.send_json(error.status, error_object(error), request_id, error.headers)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_OPTIONS(self):
        try:                                   # (#SEC-7) apply the Host guard uniformly, incl. CORS preflight
            self._check_host()
        except APIError:
            self.send_response(403)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(204)
        self.send_header("Content-Length", "0")
        self.send_cors_headers()
        self.end_headers()

    def do_POST(self):
        request_id = "req_" + uuid.uuid4().hex
        try:
            self._check_host()
            self.require_auth()
            body = self.read_json()
            self.check_model(body)
            path = urlsplit(self.path).path
            if path == "/v1/chat/completions":
                self.chat_completion(body, request_id)
            elif path == "/v1/completions":
                self.completion(body, request_id)
            elif path == "/v1/messages":
                self.anthropic_messages(body, request_id)
            elif path in ("/tokenize", "/v1/tokenize"):
                self.tokenize(body, request_id)
            else:
                raise APIError(404, "Not found.", None, "not_found")
        except APIError as error:
            self._fail(error, request_id)
        except ClientCancelled:
            pass
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as error:
            self.log_error("request failed: %s", error)
            try:
                self._fail(APIError(500, "The colibri engine failed to process the request.",
                                    None, "engine_error", "server_error"), request_id)
            except OSError:
                pass

    def _fail(self, error, request_id):
        """Report an error unless a response is already on the wire: after a streaming 200,
        a second status line would land inside the SSE body. Then all we can do is close."""
        if self._committed:
            self.close_connection = True
            return
        self.send_json(error.status, self.error_body(error), request_id, error.headers)

    def error_body(self, error):
        """Anthropic clients parse a different error envelope; the OpenAI one is unchanged."""
        if urlsplit(self.path).path != "/v1/messages":
            return error_object(error)
        return {"type": "error", "error": {"type": error.error_type, "message": error.message}}

    def generation(self, body, prompt, request_id, chat, tools=None, tool_choice=None):
        # COLI_DEBUG tees the engine transaction to stderr: 1 = decoded output stream only,
        # 2 = both sides (rendered prompt + output). render_chat already folds prior turns and
        # tool results into `prompt`, so level 2 is the full conversation the engine saw.
        try:
            dbg = int(os.environ.get("COLI_DEBUG", "0"))
        except ValueError:
            dbg = 0
        if dbg >= 2:
            sys.stderr.write(f"\n===== PROMPT [{request_id}] =====\n{prompt}\n===== OUTPUT [{request_id}] =====\n")
            sys.stderr.flush()
        maximum, temperature, top_p, grammar = generation_options(body, self.server.max_tokens)
        if grammar is not None and ARCH in ("inkling", "inkling2"):
            # inkling / inkling2 serve loops speak the 6-field SUBMIT header only; sending
            # the grammar payload extension would desync stdin framing.
            raise APIError(400, "`response_format` grammars are not supported by the Inkling "
                                "engine yet.", "response_format", "unsupported_parameter")
        # tools and tool_choice come from chat_completion() already processed/filtered
        if chat and tool_choice == "none":
            tools = None          # client forbade tools: never surface tool_calls
        cache_slot = _parse_cache_slot(body, self.server.kv_slots)
        stream = body.get("stream", False)
        if not isinstance(stream, bool):
            raise APIError(400, "`stream` must be a boolean.", "stream")
        stream_options = body.get("stream_options") if stream else None
        if stream and stream_options is not None and not isinstance(stream_options, dict):
            raise APIError(400, "`stream_options` must be an object.", "stream_options")
        include_usage = bool((stream_options or {}).get("include_usage"))
        object_name = "chat.completion" if chat else "text_completion"
        id_prefix = "chatcmpl-" if chat else "cmpl-"
        completion_id = id_prefix + uuid.uuid4().hex
        created = int(time.time())

        with self.server.scheduler.admit(self.client_disconnected, cache_slot) as admission, \
                contextlib.ExitStack() as stream_cleanup:
            queue_wait, cache_slot = admission
            queue_headers = {"x-colibri-queue-wait-ms": str(round(queue_wait * 1000))}
            if not stream:
                output = []
                stats = self.server.engine.generate(
                    prompt, maximum, temperature, top_p, output.append, cache_slot,
                    self.client_disconnected, grammar=grammar)
                text = "".join(output)
                reasoning = ""
                if ARCH == "inkling":
                    text, reasoning = split_inkling(text)
                elif ARCH == "inkling2":
                    text, reasoning = split_inkling2(text, keep_calls=bool(chat and tools))
                elif ARCH == "laguna":
                    text, reasoning = split_laguna(text)
                elif ARCH in ("qwen35", "qwen4"):
                    text, reasoning = split_qwen35(text)
                elif ARCH == "glm53":                   # the prompt opened <think>
                    reasoning, text = split_thinking_reply(text)
                length_finish = "length" if stats["length_limited"] else "stop"
                if chat and tools:
                    content, calls = (parse_inkling2_tool_calls if ARCH == "inkling2"
                                      else parse_tool_calls_qwen35 if ARCH in ("qwen35", "qwen4")
                                      else parse_tool_calls)(text, tools)
                    message = {"role": "assistant", "content": content or None, "refusal": None}
                    if reasoning:
                        message["reasoning_content"] = reasoning
                    if calls:
                        message["tool_calls"] = calls
                    finish = "tool_calls" if calls else length_finish
                    choice = {"index": 0, "message": message, "logprobs": None, "finish_reason": finish}
                else:
                    _msg = {"role": "assistant", "content": text, "refusal": None}
                    if reasoning:
                        _msg["reasoning_content"] = reasoning
                    choice = ({"index": 0, "message": _msg,
                               "logprobs": None, "finish_reason": length_finish} if chat else
                              {"index": 0, "text": text, "logprobs": None, "finish_reason": length_finish})
                self.send_json(200, {"id": completion_id, "object": object_name, "created": created,
                    "model": self.server.model_id, "choices": [choice], "usage": self.usage(stats)},
                    request_id, queue_headers)
                return

            stream_object = "chat.completion.chunk" if chat else object_name
            connected = True
            started = [False]
            # KEEPALIVE: engine.generate() blocks SILENTLY during the (minutes-long) cold
            # prefill, and the client drops the socket after its idle timeout. A background pump
            # emits a reasoning_content "." delta (the channel that reliably resets the client's
            # timer and lands in the thinking panel, so answer content stays clean) whenever no
            # event has been written for KA_GAP seconds. All wfile writes share ka_lock so the
            # pump and event() never interleave; last_write gates the pump so it stays quiet
            # while real tokens are flowing (e.g. during decode). Headers are committed lazily on
            # the first event (first token, keepalive, or final chunk) so immediate engine errors
            # like CONTEXT_EXCEEDED still return a real HTTP 400 JSON body even when stream=True.
            ka_lock = threading.Lock()
            last_write = [time.time()]
            ka_stop = threading.Event()
            KA_GAP = 10.0
            dbg_echo = dbg >= 1   # tee decoded tokens to stderr (COLI_DEBUG level parsed in generation())

            def _write_sse(event_body):
                nonlocal connected
                data = json.dumps(event_body, ensure_ascii=False, separators=(",", ":"))
                try:
                    self.wfile.write(f"data: {data}\n\n".encode())
                    self.wfile.flush()
                    last_write[0] = time.time()
                except OSError:
                    connected = False

            def _ensure_started_locked():
                nonlocal connected
                if started[0] or not connected:
                    return
                started[0] = True
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("X-Accel-Buffering", "no")
                    # SSE has no Content-Length: the close IS the end of the message, so say so now --
                    # if generation raises after this 200, the socket must still not be reused.
                    self.send_header("Connection", "close")
                    self.close_connection = True
                    self.send_header("x-request-id", request_id)
                    for name, value in queue_headers.items(): self.send_header(name, value)
                    self.send_cors_headers()
                    self.end_headers()
                except OSError:
                    connected = False
                    return
                if chat:
                    role_body = {"id": completion_id, "object": stream_object, "created": created,
                                 "model": self.server.model_id,
                                 "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""},
                                              "logprobs": None, "finish_reason": None}]}
                    if include_usage:
                        role_body["usage"] = None
                    _write_sse(role_body)

            def event(choices, usage_marker=False):
                if not connected:
                    return
                event_body = {"id": completion_id, "object": stream_object, "created": created,
                              "model": self.server.model_id, "choices": choices}
                if include_usage:
                    event_body["usage"] = None if not usage_marker else usage_marker
                with ka_lock:
                    if not connected:
                        return
                    _ensure_started_locked()
                    if connected:
                        _write_sse(event_body)

            def _keepalive():
                ping = [{"index": 0, "delta": ({"reasoning_content": "."} if chat else {"content": ""}),
                         "logprobs": None, "finish_reason": None}]
                while not ka_stop.wait(1.0):
                    if not connected:
                        return
                    if time.time() - last_write[0] >= KA_GAP:
                        event(ping)

            def emit(text):
                choice = ({"index": 0, "delta": {"content": text}, "logprobs": None,
                           "finish_reason": None} if chat else
                          {"index": 0, "text": text, "logprobs": None, "finish_reason": None})
                event([choice])

            def emit_reasoning(text):     # thinking → reasoning_content deltas (chat only)
                event([{"index": 0, "delta": {"reasoning_content": text},
                        "logprobs": None, "finish_reason": None}])

            splitter = (InklingStreamSplit(emit, emit_reasoning if chat else None)
                        if ARCH == "inkling" else
                        Inkling2StreamSplit(emit, emit_reasoning if chat else None)
                        if ARCH == "inkling2" else
                        ThinkingStreamSplit(emit_reasoning if chat else (lambda _t: None), emit)
                        if ARCH == "glm53" else None)

            ka_thread = threading.Thread(target=_keepalive, daemon=True)
            ka_thread.start()
            # Stop the pump on every exit (engine error, cancel), not just success.
            stream_cleanup.callback(ka_thread.join, timeout=2)
            stream_cleanup.callback(ka_stop.set)
            # `connected` only flips on a failed write; also poll the socket so a client
            # that leaves during the silent prefill is cancelled promptly.
            gone = lambda: not connected or self.client_disconnected()
            if chat and tools:
                # Suppress tool-call markers from the streamed content and parse the authoritative
                # calls from the FULL reply after generation. Hold back a marker-length tail so a
                # tool-call opener split across engine chunks is still caught.
                tool_mark = INK2_CALL_OPEN if ARCH == "inkling2" else BOX_START
                sp = {"buf": "", "tool": False}
                hold = len(tool_mark) - 1
                raw = []
                def emit_tools(chunk):
                    raw.append(chunk)
                    if dbg_echo:
                        sys.stderr.write(chunk); sys.stderr.flush()
                    if sp["tool"]:
                        return
                    sp["buf"] += chunk
                    cut = sp["buf"].find(tool_mark)
                    if cut >= 0:
                        if cut:
                            emit(sp["buf"][:cut])
                        sp["buf"] = ""
                        sp["tool"] = True
                        return
                    flush = max(0, len(sp["buf"]) - hold)
                    if flush:
                        emit(sp["buf"][:flush])
                        sp["buf"] = sp["buf"][flush:]
                tsplit = (Inkling2StreamSplit(emit_tools, emit_reasoning, keep_calls=True)
                          if ARCH == "inkling2" else
                          ThinkingStreamSplit(emit_reasoning, emit_tools)
                          if ARCH == "glm53" else None)
                stats = self.server.engine.generate(
                    prompt, maximum, temperature, top_p, tsplit.feed if tsplit else emit_tools,
                    cache_slot, gone, grammar=grammar)
                if tsplit:
                    tsplit.finish()
                if not sp["tool"] and sp["buf"]:
                    emit(sp["buf"])                     # no tool call happened: flush held tail
                _content, calls = (parse_inkling2_tool_calls if ARCH == "inkling2"
                                   else parse_tool_calls_qwen35 if ARCH in ("qwen35", "qwen4")
                                   else parse_tool_calls)("".join(raw), tools)
                for i, tc in enumerate(calls):
                    event([{"index": 0, "delta": {"tool_calls": [{"index": i, "id": tc["id"],
                             "type": "function", "function": {"name": tc["function"]["name"],
                             "arguments": tc["function"]["arguments"]}}]},
                            "logprobs": None, "finish_reason": None}])
                finish = "tool_calls" if calls else ("length" if stats["length_limited"] else "stop")
            else:
                def emit_plain(chunk):
                    if dbg_echo:
                        sys.stderr.write(chunk); sys.stderr.flush()
                    (splitter.feed if splitter else emit)(chunk)
                stats = self.server.engine.generate(
                    prompt, maximum, temperature, top_p, emit_plain, cache_slot,
                    gone, grammar=grammar)
                if splitter:
                    splitter.close()
                finish = "length" if stats["length_limited"] else "stop"
            ka_stop.set()                          # generation done: stop the keepalive pump
            ka_thread.join(timeout=2)
            final_choice = ({"index": 0, "delta": {}, "logprobs": None, "finish_reason": finish}
                            if chat else {"index": 0, "text": "", "logprobs": None,
                                          "finish_reason": finish})
            event([final_choice])
            if include_usage:
                event([], self.usage(stats))
            if connected:
                with ka_lock:                          # (#B9) share the pump's lock so [DONE] can't interleave a keepalive write
                    try:
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    except OSError:
                        pass

    def client_disconnected(self):
        try:
            readable, _, _ = select.select([self.connection], [], [], 0)
            if not readable:
                return False
            flags = socket.MSG_PEEK | getattr(socket, "MSG_DONTWAIT", 0)
            return self.connection.recv(1, flags) == b""
        except (OSError, ValueError):
            return True

    @staticmethod
    def usage(stats):
        prompt = stats["prompt_tokens"]
        completion = stats["completion_tokens"]
        return {"prompt_tokens": prompt, "completion_tokens": completion,
                "total_tokens": prompt + completion}

    def chat_completion(self, body, request_id):
        reasoning_effort = body.get("reasoning_effort")
        efforts = (None, "none", "minimal", "low", "medium", "high", "xhigh")
        if reasoning_effort not in efforts:
            raise APIError(400, "`reasoning_effort` must be none, minimal, low, medium, high, or xhigh.",
                           "reasoning_effort")
        chat_template_kwargs = body.get("chat_template_kwargs")
        if chat_template_kwargs is not None and not isinstance(chat_template_kwargs, dict):
            raise APIError(400, "`chat_template_kwargs` must be an object.", "chat_template_kwargs")
        ctk_has_think = isinstance(chat_template_kwargs, dict) and "enable_thinking" in chat_template_kwargs
        if ctk_has_think and not isinstance(chat_template_kwargs["enable_thinking"], bool):
            raise APIError(400, "`chat_template_kwargs.enable_thinking` must be a boolean.",
                           "chat_template_kwargs.enable_thinking")
        # COLI_THINK=1 makes thinking the default when the client sends NEITHER reasoning_effort
        # nor enable_thinking (top-level or chat_template_kwargs, like llama.cpp / vLLM / egirl).
        # An explicit client value always wins. Default off => exact OpenAI-standard behavior.
        if (reasoning_effort is None and "enable_thinking" not in body and not ctk_has_think
                and os.environ.get("COLI_THINK", "0") == "1"):
            reasoning_effort = "high"
        if "enable_thinking" in body:
            enable_thinking = body["enable_thinking"]
        elif ctk_has_think:
            enable_thinking = chat_template_kwargs["enable_thinking"]
        else:
            enable_thinking = reasoning_effort not in (None, "none")
        if not isinstance(enable_thinking, bool):
            raise APIError(400, "`enable_thinking` must be a boolean.", "enable_thinking")
        tools = body.get("tools") or body.get("functions") or None
        tool_choice = body.get("tool_choice")
        prompt = chat_renderer()(body.get("messages"), enable_thinking, reasoning_effort, tools,
                          tool_choice)
        self.generation(body, prompt, request_id, True, tools, tool_choice)

    # ---- Anthropic /v1/messages (#343) ----------------------------------------------------
    ANTHROPIC_STOP = {"stop": "end_turn", "length": "max_tokens", "tool_calls": "tool_use"}

    def anthropic_messages(self, body, request_id):
        for unsupported, why in (("stop_sequences", "custom stop sequences"),
                                 ("top_k", "top-k sampling")):
            if body.get(unsupported) not in (None, [], ""):
                raise APIError(400, f"Colibri does not support `{unsupported}` ({why}) yet.",
                               unsupported, "unsupported_value")
        messages = anthropic_to_openai(body)
        tools, tool_choice = anthropic_tools(body)
        thinking = body.get("thinking")
        if thinking is not None and not isinstance(thinking, dict):
            raise APIError(400, "`thinking` must be an object.", "thinking")
        enable_thinking = bool(thinking and thinking.get("type") == "enabled")
        if not enable_thinking and thinking is None and os.environ.get("COLI_THINK", "0") == "1":
            enable_thinking = True
        if body.get("max_tokens") is None:
            raise APIError(400, "`max_tokens` is required.", "max_tokens")
        # Reuse the OpenAI path's own validation by handing it an equivalent body.
        translated = {"messages": messages, "max_tokens": body.get("max_tokens"),
                      "temperature": body.get("temperature"), "top_p": body.get("top_p"),
                      "stream": body.get("stream", False), "cache_slot": body.get("cache_slot")}
        if tools:
            translated["tools"] = tools
        if tool_choice is not None:
            translated["tool_choice"] = tool_choice
        if tool_choice == "none":
            tools = None
        # the arch's own template: this used to render GLM-5.2's for every model
        prompt = chat_renderer()(messages, enable_thinking, "high" if enable_thinking else None,
                                 tools, tool_choice)
        self.anthropic_generation(translated, prompt, request_id, tools, enable_thinking)

    def anthropic_generation(self, body, prompt, request_id, tools, enable_thinking):
        maximum, temperature, top_p, grammar = generation_options(body, self.server.max_tokens)
        cache_slot = _parse_cache_slot(body, self.server.kv_slots)
        stream = body.get("stream", False)
        if not isinstance(stream, bool):
            raise APIError(400, "`stream` must be a boolean.", "stream")
        message_id = "msg_" + uuid.uuid4().hex[:24]

        def blocks_and_stop(text, stats):
            """Split a finished reply into Anthropic content blocks + stop_reason."""
            content = []
            if ARCH == "inkling2":
                text, reasoning = split_inkling2(text, keep_calls=bool(tools))
                if enable_thinking:
                    content.append({"type": "thinking", "thinking": reasoning,
                                    "signature": ANTHROPIC_LOCAL_SIGNATURE})
            elif enable_thinking or ARCH == "glm53":
                reasoning, text = split_thinking_reply(text)
                if enable_thinking:
                    content.append({"type": "thinking", "thinking": reasoning,
                                    "signature": ANTHROPIC_LOCAL_SIGNATURE})
            calls = []
            if tools:
                text, calls = (parse_inkling2_tool_calls if ARCH == "inkling2"
                               else parse_tool_calls_qwen35 if ARCH in ("qwen35", "qwen4")
                               else parse_tool_calls)(text, tools)
            if text:
                content.append({"type": "text", "text": text})
            for call in calls:
                function = call["function"]
                try:
                    arguments = json.loads(function["arguments"])
                except (json.JSONDecodeError, TypeError):
                    arguments = {}
                content.append({"type": "tool_use", "id": call["id"],
                                "name": function["name"], "input": arguments})
            reason = "tool_calls" if calls else ("length" if stats["length_limited"] else "stop")
            return content, self.ANTHROPIC_STOP[reason]

        with self.server.scheduler.admit(self.client_disconnected, cache_slot) as admission, \
                contextlib.ExitStack() as stream_cleanup:
            queue_wait, cache_slot = admission
            queue_headers = {"x-colibri-queue-wait-ms": str(round(queue_wait * 1000))}
            if not stream:
                output = []
                stats = self.server.engine.generate(
                    prompt, maximum, temperature, top_p, output.append, cache_slot,
                    self.client_disconnected, grammar=grammar)
                content, stop_reason = blocks_and_stop("".join(output), stats)
                self.send_json(200, {
                    "id": message_id, "type": "message", "role": "assistant",
                    "model": self.server.model_id, "content": content,
                    "stop_reason": stop_reason, "stop_sequence": None,
                    "usage": {"input_tokens": stats["prompt_tokens"],
                              "output_tokens": stats["completion_tokens"]}},
                    request_id, queue_headers)
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "close")   # see the OpenAI path: SSE is close-framed
            self.close_connection = True
            self.send_header("x-request-id", request_id)
            for name, value in queue_headers.items():
                self.send_header(name, value)
            self.send_cors_headers()
            self.end_headers()
            connected = [True]
            write_lock = threading.Lock()
            last_write = [time.time()]
            ka_stop = threading.Event()

            def send_event(name, payload):
                if not connected[0]:
                    return
                data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
                with write_lock:
                    try:
                        self.wfile.write(f"event: {name}\ndata: {data}\n\n".encode())
                        self.wfile.flush()
                        last_write[0] = time.time()
                    except OSError:
                        connected[0] = False

            # Anthropic has a first-class keepalive event, so the cold prefill (minutes) does
            # not need the OpenAI path's reasoning-delta trick: `ping` is in the protocol.
            def keepalive():
                while not ka_stop.wait(1.0):
                    if not connected[0]:
                        return
                    if time.time() - last_write[0] >= 10.0:
                        send_event("ping", {"type": "ping"})

            send_event("message_start", {"type": "message_start", "message": {
                "id": message_id, "type": "message", "role": "assistant",
                "model": self.server.model_id, "content": [], "stop_reason": None,
                "stop_sequence": None, "usage": {"input_tokens": 0, "output_tokens": 0}}})
            text_index = 1 if enable_thinking else 0
            stream_state = {"thinking_closed": not enable_thinking,
                            "text_started": not enable_thinking}
            if enable_thinking:
                send_event("content_block_start", {"type": "content_block_start", "index": 0,
                    "content_block": {"type": "thinking", "thinking": "", "signature": ""}})
            else:
                send_event("content_block_start", {"type": "content_block_start", "index": 0,
                                                   "content_block": {"type": "text", "text": ""}})
            ka_thread = threading.Thread(target=keepalive, daemon=True)
            ka_thread.start()
            stream_cleanup.callback(ka_thread.join, timeout=2)
            stream_cleanup.callback(ka_stop.set)

            raw = []
            tool_mark = INK2_CALL_OPEN if ARCH == "inkling2" else BOX_START
            state = {"buf": "", "in_tool": False}
            hold = len(tool_mark) - 1

            def emit_text(chunk):
                if not chunk:
                    return
                if not stream_state["thinking_closed"]:
                    close_thinking()
                if not stream_state["text_started"]:
                    stream_state["text_started"] = True
                    send_event("content_block_start", {"type": "content_block_start",
                        "index": text_index, "content_block": {"type": "text", "text": ""}})
                send_event("content_block_delta", {"type": "content_block_delta",
                    "index": text_index, "delta": {"type": "text_delta", "text": chunk}})

            def emit_answer(chunk):
                if not tools:
                    emit_text(chunk)
                    return
                if state["in_tool"]:
                    return                       # tool markers never reach the client as text
                state["buf"] += chunk
                cut = state["buf"].find(tool_mark)
                if cut >= 0:
                    if cut:
                        emit_text(state["buf"][:cut])
                    state["buf"] = ""
                    state["in_tool"] = True
                    return
                flush = max(0, len(state["buf"]) - hold)
                if flush:
                    emit_text(state["buf"][:flush])
                    state["buf"] = state["buf"][flush:]

            def emit_thinking(chunk):
                if stream_state["thinking_closed"]:
                    return
                send_event("content_block_delta", {"type": "content_block_delta", "index": 0,
                    "delta": {"type": "thinking_delta", "thinking": chunk}})

            def close_thinking():
                if stream_state["thinking_closed"]:
                    return
                stream_state["thinking_closed"] = True
                send_event("content_block_delta", {"type": "content_block_delta", "index": 0,
                    "delta": {"type": "signature_delta",
                              "signature": ANTHROPIC_LOCAL_SIGNATURE}})
                send_event("content_block_stop", {"type": "content_block_stop", "index": 0})

            split = (Inkling2StreamSplit(emit_answer, emit_thinking if enable_thinking else None,
                                         close_thinking if enable_thinking else None,
                                         keep_calls=bool(tools)) if ARCH == "inkling2"
                     else ThinkingStreamSplit(emit_thinking, emit_answer, close_thinking) if enable_thinking
                     else ThinkingStreamSplit(lambda _t: None, emit_answer) if ARCH == "glm53" else None)

            def on_text(chunk):
                raw.append(chunk)
                (split.feed if split else emit_answer)(chunk)

            stats = self.server.engine.generate(
                prompt, maximum, temperature, top_p, on_text, cache_slot,
                lambda: not connected[0] or self.client_disconnected(), grammar=grammar)
            if split:
                split.finish()
                close_thinking()               # budget exhaustion before </think>
            if tools and not state["in_tool"] and state["buf"]:
                emit_text(state["buf"])
            ka_stop.set()
            ka_thread.join(timeout=2)
            if stream_state["text_started"]:
                send_event("content_block_stop", {"type": "content_block_stop",
                                                  "index": text_index})

            content, stop_reason = blocks_and_stop("".join(raw), stats)
            index = text_index + 1 if stream_state["text_started"] else 1
            for block in content:
                if block["type"] != "tool_use":
                    continue                     # thinking/text blocks were streamed above
                send_event("content_block_start", {"type": "content_block_start", "index": index,
                    "content_block": {"type": "tool_use", "id": block["id"],
                                      "name": block["name"], "input": {}}})
                send_event("content_block_delta", {"type": "content_block_delta", "index": index,
                    "delta": {"type": "input_json_delta",
                              "partial_json": json.dumps(block["input"], ensure_ascii=False)}})
                send_event("content_block_stop", {"type": "content_block_stop", "index": index})
                index += 1
            send_event("message_delta", {"type": "message_delta",
                "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                "usage": {"output_tokens": stats["completion_tokens"]}})
            send_event("message_stop", {"type": "message_stop"})

    def completion(self, body, request_id):
        prompt = body.get("prompt")
        if not isinstance(prompt, str):
            raise APIError(400, "Colibri currently requires `prompt` to be a string.", "prompt")
        if not prompt:
            raise APIError(400, "`prompt` must not be empty.", "prompt")
        self.generation(body, prompt, request_id, False)


def detect_ctx_from_model(model, env=None, arch=None):
    merged = os.environ if env is None else {**os.environ, **env}
    family = ARCH if arch is None else arch

    def _pos_int(raw):
        try:
            v = int(raw)
            return v if v > 0 else None
        except (TypeError, ValueError):
            return None

    if family == "inkling2":
        cfg_ctx = None
        try:
            with open(Path(model) / "config.json") as fh:
                cfg = json.load(fh)
            tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
            cfg_ctx = _pos_int(
                cfg.get("max_position_embeddings")
                or tc.get("max_position_embeddings")
                or cfg.get("model_max_length")
                or tc.get("model_max_length")
            )
        except (OSError, ValueError, TypeError):
            pass
        limit = cfg_ctx or 65536
        override = _pos_int(merged.get("CTX_MAX") or merged.get("CTX"))
        return min(limit, override) if override else limit
    if family in ("inkling", "laguna", "qwen35", "qwen4", "glm53"):
        return _pos_int(merged.get("CTX_MAX")) or 8192
    return _pos_int(merged.get("CTX")) or 4096


def serve(model, host="127.0.0.1", port=8000, model_id="glm-5.2-colibri", api_key=None,
          cap=8, max_tokens=1024, engine=None, env=None, cors_origins=None,
          max_queue=8, queue_timeout=300, kv_slots=1):
    if engine is None:
        engine = default_engine()
    if not 1 <= max_tokens:
        raise ValueError("max_tokens must be positive")
    if not 1 <= port <= 65535:
        raise ValueError("port must be between 1 and 65535")
    if max_queue < 0:
        raise ValueError("max_queue cannot be negative")
    if queue_timeout <= 0:
        raise ValueError("queue_timeout must be positive")
    if not 1 <= kv_slots <= 16:
        raise ValueError("kv_slots must be between 1 and 16")
    if host not in ("127.0.0.1", "localhost", "::1") and not api_key:
        # (#SEC-6) Fail closed: an unauthenticated engine on a non-loopback bind exposes
        # a compute-heavy API to the network. Refuse unless explicitly overridden.
        if os.environ.get("COLI_ALLOW_INSECURE_BIND") == "1":
            print("WARNING: binding %s beyond localhost with NO auth (COLI_ALLOW_INSECURE_BIND=1)" % host,
                  file=sys.stderr)
        else:
            print("refusing to bind %s beyond localhost without COLI_API_KEY set "
                  "(set COLI_ALLOW_INSECURE_BIND=1 to override)" % host, file=sys.stderr)
            sys.exit(1)
    origins = DEFAULT_CORS_ORIGINS if cors_origins is None else tuple(cors_origins)
    # Bind before starting the 744B engine. A stale/occupied port must fail in
    # milliseconds rather than loading hundreds of GB and leaking a child.
    n_ctx = detect_ctx_from_model(model, env)
    server = APIServer((host, port), None, model_id, api_key, max_tokens, origins,
                       max_queue, queue_timeout, kv_slots, n_ctx=n_ctx, model_dir=model)
    runtime = None
    previous_sigterm = signal.getsignal(signal.SIGTERM)
    try:
        runtime = Engine(engine,model,cap,max_tokens,env,kv_slots)
        server.engine = runtime
        print(f"OpenAI-compatible API listening on http://{host}:{port}/v1", file=sys.stderr)
        signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=server.shutdown, daemon=True).start())
        server.serve_forever()
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm)
        server.scheduler.close()
        server.server_close()
        if runtime is not None:
            runtime.close()


def detect_arch_from_config(cfg):
    mt = cfg.get("model_type") or ""
    tc_mt = (cfg.get("text_config") or {}).get("model_type") or "" if isinstance(cfg.get("text_config"), dict) else ""
    mts = f"{mt} {tc_mt}"
    return ("inkling2" if "inkling2" in mts else "inkling" if "inkling" in mts
            else "laguna" if "laguna" in mts
            else "qwen4" if "qwen4" in mts
            else "qwen35" if "qwen3_5" in mts or "qwen35" in mts
            else "glm53" if "glm5_next" in mts else "glm")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.environ.get("COLI_MODEL"), required=not os.environ.get("COLI_MODEL"))
    parser.add_argument("--engine", default=str(default_engine()))
    parser.add_argument("--arch", choices=("auto", "glm", "glm53", "inkling", "inkling2", "laguna", "qwen35", "qwen4"), default="auto",
                        help="chat-template family; auto reads model_type from the model's config.json")
    parser.add_argument("--lora", default=os.environ.get("LORA"),
                        help="LoRA adapter directory (Tinker raw format; inkling engine only)")
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    parser.add_argument("--model-id", default=os.environ.get("COLI_MODEL_ID"))
    parser.add_argument("--api-key", default=os.environ.get("COLI_API_KEY"))
    parser.add_argument("--cors-origin", action="append", default=None,
                        help="allowed browser origin; repeat as needed (use '*' for any origin)")
    parser.add_argument("--cap", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--max-queue", type=int, default=int(os.environ.get("COLI_MAX_QUEUE", "8")))
    parser.add_argument("--queue-timeout", type=float,
                        default=float(os.environ.get("COLI_QUEUE_TIMEOUT", "300")))
    parser.add_argument("--kv-slots", type=int, default=int(os.environ.get("COLI_KV_SLOTS", "1")))
    args = parser.parse_args()
    global ARCH
    ARCH = args.arch
    if ARCH == "auto":
        try:
            with open(Path(args.model) / "config.json") as fh:
                ARCH = detect_arch_from_config(json.load(fh))
        except OSError:
            ARCH = "glm"
    if args.model_id is None:
        args.model_id = {"inkling": "inkling-colibri", "inkling2": "inkling-2-sabrewing",
                         "laguna": "laguna-s-2.1-colibri",
                         "qwen35": "qwen3.5-35b-a3b-sabrewing",
                         "qwen4": "qwen4-35b-a3b-sabrewing",
                         "glm53": "glm-5.3-flash-sabrewing"}.get(ARCH, "glm-5.2-colibri")
    if args.lora:
        # the engine reads LORA from its environment (serve-mode twin of -l)
        os.environ["LORA"] = str(args.lora)
    serve(args.model, args.host, args.port, args.model_id, args.api_key,
          args.cap,args.max_tokens,args.engine,cors_origins=args.cors_origin,
          max_queue=args.max_queue,queue_timeout=args.queue_timeout,kv_slots=args.kv_slots)


if __name__ == "__main__":
    main()
