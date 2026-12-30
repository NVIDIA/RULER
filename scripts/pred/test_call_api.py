"""Offline prediction tests. Run with python -m unittest discover -s scripts/pred."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

from client_wrappers import GeminiClient, OpenAIClient, VLLMClient

with patch.object(sys, "argv", ["call_api.py", "--task", "niah_single_1",
                               "--data_dir", ".", "--save_dir", "."]):
    import call_api


class PredictionTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        task = root / "niah_single_1"
        task.mkdir()
        rows = [
            {"index": i, "input": str(i), "answer_prefix": ":", "outputs": [str(i)]}
            for i in [5, 8, 3, 7, 2]
        ]
        (task / "validation.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        self.output = root / "niah_single_1.jsonl"
        settings = patch.multiple(call_api.args, data_dir=root, save_dir=root,
                                  batch_size=2, threads=2)
        settings.start()
        self.addCleanup(settings.stop)

    def predict(self, model):
        with patch.object(call_api, "get_llm", return_value=model):
            call_api.main()

    def rows(self):
        return [json.loads(line) for line in self.output.read_text(encoding="utf-8").splitlines()]

    def test_parallel_batches_keep_input_order_and_last_short_batch(self):
        second = Event()

        def generate(prompts):
            if prompts[0] == "5:":
                self.assertTrue(second.wait(timeout=5))
            else:
                second.set()
            return [{"text": [p]} for p in prompts]

        self.predict(SimpleNamespace(process_batch=generate))
        rows = self.rows()
        self.assertEqual([r["index"] for r in rows], [5, 8, 3, 7, 2])
        self.assertEqual([r["pred"] for r in rows], ["5:", "8:", "3:", "7:", "2:"])
        self.assertTrue(all(r["pred"] == r["input"] for r in rows))

    def test_incomplete_response_fails_then_resumes_at_the_missing_batch(self):
        def generate(prompts):
            if prompts[0] == "3:":
                return [{"text": "only one"}]
            return [{"text": p} for p in prompts]

        with self.assertRaisesRegex(ValueError, "2.*1"):
            self.predict(SimpleNamespace(process_batch=generate))
        self.assertEqual([r["index"] for r in self.rows()], [5, 8])

        def complete(prompts):
            self.assertFalse({"5:", "8:"}.intersection(prompts))
            return [{"text": []} for p in prompts]

        self.predict(SimpleNamespace(process_batch=complete))
        rows = self.rows()
        self.assertEqual([r["index"] for r in rows], [5, 8, 3, 7, 2])
        self.assertEqual([r["pred"] for r in rows[2:]], ["", "", ""])

    def test_failed_worker_reaches_caller(self):
        generate = Mock(side_effect=RuntimeError("request failed"))
        with patch.object(call_api.args, "threads", 1):
            with self.assertRaisesRegex(RuntimeError, "request failed"):
                self.predict(SimpleNamespace(process_batch=generate))
        generate.assert_called_once()
        self.assertEqual(self.rows(), [])

    def test_bad_text_does_not_publish_a_partial_batch(self):
        model = SimpleNamespace(process_batch=lambda prompts: [{"text": "ok"}, {"text": [None]}])
        with patch.object(call_api.args, "threads", 1):
            with self.assertRaisesRegex(ValueError, "index 8"):
                self.predict(model)
        self.assertEqual(self.rows(), [])

    def test_local_client_does_not_change_shared_generation_options(self):
        options = dict(tokens_to_generate=12, temperature=0.5, top_p=1.0, top_k=5,
                       random_seed=0, stop=[])
        client = VLLMClient(server_host="localhost", **options)
        client._send_request = lambda request: {"text": [request["prompt"]]}
        self.predict(client)
        self.assertEqual(client.generation_kwargs, options)
        self.assertEqual([r["pred"] for r in self.rows()], ["5:", "8:", "3:", "7:", "2:"])

    def test_openai_budget_and_messages_are_local_to_each_request(self):
        client = OpenAIClient.__new__(OpenAIClient)
        client.max_length = 32
        client.generation_kwargs = {"tokens_to_generate": 12}
        client._count_tokens = lambda messages: 30 if messages[0]["content"] == "5:" else 1

        def send(request):
            text = str(request["tokens_to_generate"])
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])

        client._send_request = Mock(side_effect=send)
        with patch.object(call_api.args, "threads", 1):
            self.predict(client)
        self.assertEqual([r["pred"] for r in self.rows()], ["2", "12", "12", "12", "12"])
        self.assertEqual(client.generation_kwargs, {"tokens_to_generate": 12})
        self.assertEqual(client._send_request.call_args_list[0].args[0]["msgs"][0]["content"], "5:")

    def test_gemini_single_prompt_client_handles_the_last_short_batch(self):
        client = GeminiClient.__new__(GeminiClient)
        client.max_input_length = 20
        client.model = Mock()
        client.model.count_tokens.return_value.total_tokens = 2
        client.config = {}
        part = SimpleNamespace(text="answer")
        candidate = SimpleNamespace(content=SimpleNamespace(parts=[part]))
        client._send_request = Mock(return_value=SimpleNamespace(candidates=[candidate]))
        with patch.object(call_api.args, "threads", 1):
            self.predict(client)
        self.assertEqual([r["pred"] for r in self.rows()], ["answer"] * 5)
