"""Inkling-2 / Inkling-2-Mini gateway tests: chat template, stream splitter, tool calls, arch detection."""
import json
import os
import sys
import unittest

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


if __name__ == "__main__":
    unittest.main()
