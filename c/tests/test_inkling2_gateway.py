"""Inkling-2 / Inkling-2-Mini gateway tests: chat template, stream splitter, tool calls, arch detection."""
import json
import os
import re
import sys
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import openai_server as srv  # noqa: E402

TOOLS = [{
    "type": "function",
    "function": {
        "name": "meteo",
        "description": "Weather lookup",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}]


class Inkling2Template(unittest.TestCase):
    def test_plain_turn_thinking_off_opens_content_text(self):
        got = srv.render_chat_inkling2([{"role": "user", "content": "hi"}])
        want = (
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
            "<|message_user|><|content_text|>hi<|end_message|>"
            "<|message_model|><|content_text|>"
        )
        self.assertEqual(got, want)

    def test_plain_turn_thinking_on_lets_model_pick_channel(self):
        got = srv.render_chat_inkling2([{"role": "user", "content": "hi"}], enable_thinking=True)
        want = (
            "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
            "<|message_user|><|content_text|>hi<|end_message|>"
        )
        self.assertEqual(got, want)

    def test_effort_ladder(self):
        cases = (
            ("none", "0"),
            ("minimal", "0.1"),
            ("low", "0.2"),
            ("medium", "0.7"),
            ("high", "0.9"),
            ("xhigh", "0.99"),
            ("max", "0.99"),
        )
        for effort, expected in cases:
            got = srv.render_chat_inkling2([{"role": "user", "content": "x"}],
                                           enable_thinking=True, reasoning_effort=effort)
            self.assertIn(f"Thinking effort level: {expected}<|end_message|>", got)

    def test_system_and_developer_precede_effort_hint(self):
        msgs = [
            {"role": "system", "content": "Be brief."},
            {"role": "developer", "content": "Use metric."},
            {"role": "user", "content": "Temp?"},
        ]
        got = srv.render_chat_inkling2(msgs, enable_thinking=False)
        want = (
            "<|message_system|><|content_text|>Be brief.<|end_message|>"
            "<|message_system|><|content_text|>Use metric.<|end_message|>"
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
            "<|message_user|><|content_text|>Temp?<|end_message|>"
            "<|message_model|><|content_text|>"
        )
        self.assertEqual(got, want)

    def test_tools_history_and_tool_result_name_resolution(self):
        msgs = [
            {"role": "user", "content": "Weather in Rome?"},
            {
                "role": "assistant",
                "reasoning_content": "Need weather tool.",
                "content": "",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "meteo", "arguments": '{"city": "Rome"}'},
                }],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "24C sunny"},
        ]
        got = srv.render_chat_inkling2(msgs, enable_thinking=False, tools=TOOLS)
        self.assertTrue(got.startswith("<|message_system|>tool_declare<|content_xml|>"))
        self.assertIn(
            '<|message_model|><|content_thinking|>Need weather tool.<|end_message|>',
            got,
        )
        self.assertIn(
            '<|message_model|>meteo<|content_invoke_tool_json|>'
            '{"name":"meteo","args":{"city":"Rome"}}<|end_message|>'
            '<|content_model_end_sampling|>',
            got,
        )
        self.assertIn("<|message_tool|>meteo<|content_text|>24C sunny<|end_message|>", got)
        # With tools declared, model must be free to emit invoke_tool_json rather than forced text.
        self.assertFalse(got.endswith("<|message_model|><|content_text|>"))

    def test_tool_choice_variants(self):
        none_prompt = srv.render_chat_inkling2(
            [{"role": "user", "content": "hi"}], tools=TOOLS, tool_choice="none")
        self.assertNotIn("tool_declare", none_prompt)

        req_prompt = srv.render_chat_inkling2(
            [{"role": "user", "content": "hi"}], tools=TOOLS, tool_choice="required")
        self.assertIn("You must call one of the declared tools", req_prompt)

        named_prompt = srv.render_chat_inkling2(
            [{"role": "user", "content": "hi"}], tools=TOOLS,
            tool_choice={"type": "function", "function": {"name": "meteo"}})
        self.assertIn("You must call one of the declared tools", named_prompt)

        with self.assertRaises(srv.APIError):
            srv.render_chat_inkling2(
                [{"role": "user", "content": "hi"}], tools=TOOLS,
                tool_choice={"type": "function", "function": {"name": "missing"}})

    def test_open_assistant_prefill_without_generation_prompt(self):
        msgs = [
            {"role": "user", "content": "Complete:"},
            {"role": "assistant", "content": "The answer is "},
        ]
        got = srv.render_chat_inkling2(msgs, add_generation_prompt=False)
        self.assertTrue(got.endswith("<|message_model|><|content_text|>The answer is "))
        self.assertNotIn("<|content_model_end_sampling|>", got)


class Inkling2SplittingAndTools(unittest.TestCase):
    def test_stream_split_char_by_char_never_leaks_markers_or_headers(self):
        raw = (
            "<|message_model|><|content_thinking|>weigh it up<|end_message|>"
            "<|message_model|>meteo<|content_invoke_tool_json|>"
            '{"name":"meteo","args":{"city":"Rome"}}<|end_message|>'
            "<|message_model|><|content_text|>Sunny in Rome.<|end_message|>"
            "<|content_model_end_sampling|>"
        )
        content, reasoning, ended = [], [], []
        split = srv.Inkling2StreamSplit(
            content.append, reasoning.append, lambda: ended.append(True), keep_calls=False)
        for ch in raw:
            split.feed(ch)
        split.close()
        self.assertEqual("".join(reasoning), "weigh it up")
        self.assertEqual("".join(content), "Sunny in Rome.")
        self.assertEqual(len(ended), 1)

    def test_split_and_parse_tool_calls_roundtrip(self):
        raw = (
            "<|message_model|><|content_thinking|>check<|end_message|>"
            "<|message_model|><|content_text|>Checking now.<|end_message|>"
            "<|message_model|>meteo<|content_invoke_tool_json|>"
            '{"name":"meteo","args":{"city":"Rome"}}<|end_message|>'
            "<|content_model_end_sampling|>"
        )
        text, why = srv.split_inkling2(raw, keep_calls=True)
        self.assertEqual(why, "check")
        clean, calls = srv.parse_inkling2_tool_calls(text, TOOLS)
        self.assertEqual(clean, "Checking now.")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "meteo")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"city": "Rome"})

    def test_parse_tool_calls_filters_invalid_and_undeclared(self):
        s = (
            f"{srv.INK2_CALL_OPEN}" + '{"name":"meteo","args":{"city":"Rome"}}' + f"{srv.INK2_CALL_CLOSE}"
            f"{srv.INK2_CALL_OPEN}" + '{"name":"unknown","args":{}}' + f"{srv.INK2_CALL_CLOSE}"
            f"{srv.INK2_CALL_OPEN}" + 'not json' + f"{srv.INK2_CALL_CLOSE}"
            f"{srv.INK2_CALL_OPEN}" + '{"name":"meteo","args":[1,2]}' + f"{srv.INK2_CALL_CLOSE}"
        )
        clean, calls = srv.parse_inkling2_tool_calls(s, TOOLS)
        self.assertEqual(clean, "")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "meteo")


class Inkling2AutoDetect(unittest.TestCase):
    def test_detect_arch_distinguishes_inkling2_from_inkling(self):
        self.assertEqual(srv.detect_arch_from_config({"model_type": "inkling2_loop"}), "inkling2")
        self.assertEqual(srv.detect_arch_from_config({"model_type": "inkling2"}), "inkling2")
        self.assertEqual(
            srv.detect_arch_from_config({
                "model_type": "inkling2_vl",
                "text_config": {"model_type": "inkling2_loop"},
            }),
            "inkling2",
        )
        self.assertEqual(
            srv.detect_arch_from_config({
                "model_type": "multimodal",
                "text_config": {"model_type": "inkling2"},
            }),
            "inkling2",
        )
        self.assertEqual(srv.detect_arch_from_config({"model_type": "inkling"}), "inkling")
        self.assertEqual(srv.detect_arch_from_config({"model_type": "glm5_next"}), "glm53")
        self.assertEqual(srv.detect_arch_from_config({"model_type": "laguna"}), "laguna")


class _FakeInk2Engine:
    def __init__(self, fail_with=None):
        self.calls = []
        self.fail_with = fail_with

    def generate(self, prompt, max_tokens, temperature, top_p, on_text, cache_slot=0,
                 is_cancelled=None, grammar=None):
        self.calls.append((prompt, max_tokens, temperature, top_p, cache_slot))
        if self.fail_with is not None:
            raise self.fail_with
        on_text("<|message_model|><|content_thinking|>plan<|end_message|>"
                "<|message_model|><|content_text|>done<|end_message|>"
                "<|content_model_end_sampling|>")
        return {"prompt_tokens": 12, "completion_tokens": 4, "length_limited": False}


class Inkling2ClientCompatHTTP(unittest.TestCase):
    """Wire-level checks for OpenAI/llama.cpp clients (including egirl)."""

    def setUp(self):
        self.engine = _FakeInk2Engine()
        self.arch_patch = patch.object(srv, "ARCH", "inkling2")
        self.arch_patch.start()
        self.server = srv.APIServer(("127.0.0.1", 0), self.engine, "inkling-2-sabrewing",
                                    kv_slots=4, n_ctx=65536)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.server.scheduler.close()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.arch_patch.stop()

    def _post(self, path, body):
        req = Request(self.base + path, data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"}, method="POST")
        return urlopen(req, timeout=2)

    def test_props_and_model_capabilities(self):
        with urlopen(self.base + "/props", timeout=2) as resp:
            props = json.load(resp)
        self.assertEqual(props["default_generation_settings"]["n_ctx"], 65536)
        self.assertEqual(props["modalities"], {"vision": False})
        self.assertEqual(props["total_slots"], 4)

        with urlopen(self.base + "/v1/models", timeout=2) as resp:
            model = json.load(resp)["data"][0]
        self.assertTrue(model["tool_use"])
        self.assertFalse(model["multimodal"])

    def test_chat_template_kwargs_toggles_thinking_and_overrides_coli_think(self):
        with self._post("/v1/chat/completions", {
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {"enable_thinking": True},
        }) as resp:
            self.assertEqual(resp.status, 200)
        self.assertIn("Thinking effort level: 0.9<|end_message|>", self.engine.calls[-1][0])

        with patch.dict(os.environ, {"COLI_THINK": "1"}):
            with self._post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "hi"}],
                "chat_template_kwargs": {"enable_thinking": False},
            }) as resp:
                self.assertEqual(resp.status, 200)
        self.assertIn("Thinking effort level: 0<|end_message|>", self.engine.calls[-1][0])

        with self.assertRaises(HTTPError) as caught:
            self._post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "hi"}],
                "chat_template_kwargs": {"enable_thinking": "yes"},
            })
        self.assertEqual(caught.exception.code, 400)

    def test_id_slot_fallback_and_auto_sentinel(self):
        with self._post("/v1/chat/completions", {
            "messages": [{"role": "user", "content": "hi"}],
            "id_slot": 2,
        }) as resp:
            self.assertEqual(resp.status, 200)
        self.assertEqual(self.engine.calls[-1][4], 2)

        with self._post("/v1/chat/completions", {
            "messages": [{"role": "user", "content": "hi"}],
            "id_slot": -1,
        }) as resp:
            self.assertEqual(resp.status, 200)
        self.assertIn(self.engine.calls[-1][4], range(4))

    def test_streaming_context_exceeded_returns_http_400_json(self):
        self.engine.fail_with = srv._engine_error(
            ["CONTEXT_EXCEEDED", "9000", "8192"], "CONTEXT_EXCEEDED 9000 8192"
        )
        with self.assertRaises(HTTPError) as caught:
            self._post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "too long"}],
                "stream": True,
                "stream_options": {"include_usage": True},
            })
        self.assertEqual(caught.exception.code, 400)
        err = json.load(caught.exception)["error"]
        self.assertEqual(err["code"], "context_length_exceeded")
        m = re.search(r"Prompt \((\d+) tokens\) exceeds context size \((\d+) tokens\)", err["message"])
        self.assertIsNotNone(m)
        self.assertEqual((m.group(1), m.group(2)), ("9000", "8192"))

    def test_detect_ctx_reads_model_max_length_and_honors_ctx_max_above_64k(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "config.json").write_text(json.dumps({
                "model_type": "inkling2_loop",
                "text_config": {"model_max_length": 1048576},
            }))
            self.assertEqual(srv.detect_ctx_from_model(td, {"CTX_MAX": "262144"}), 262144)
            self.assertEqual(srv.detect_ctx_from_model(td, {}), 1048576)


if __name__ == "__main__":
    unittest.main()
