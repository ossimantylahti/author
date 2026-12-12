"""Regression tests for the optional Astra model selector."""
import io
import os
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest import mock

# Importing editoi initialises an SDK client but does not make API requests.
os.environ.setdefault("OPENAI_API_KEY", "sk-test-placeholder")

import editoi


class AstraModelSelectionTests(unittest.TestCase):
    def test_default_model_remains_sol(self):
        self.assertEqual(editoi.DEFAULT_MODEL, "gpt-5.6-sol")
        self.assertNotIn("gpt-6.1-astra", editoi.MODEL_FALLBACKS)
        self.assertNotIn("gpt-6.2-astra", editoi.MODEL_FALLBACKS)
        self.assertNotIn("gpt-6.3-astra", editoi.MODEL_FALLBACKS)

    def test_versioned_astra_models_are_selectable(self):
        for model in ("gpt-6.1-astra", "gpt-6.2-astra", "gpt-6.3-astra"):
            with self.subTest(model=model):
                self.assertIn(model, editoi.SELECTABLE_MODELS)
                self.assertEqual(
                    editoi._parse_cli_args([f"--model={model}", "book.txt"]),
                    (model, ["book.txt"]),
                )
                self.assertTrue(editoi._supports_explicit_cache(model))

    def test_picker_selects_versioned_astra_models(self):
        with mock.patch.dict(os.environ, {"OPENAI_MODEL": "gpt-5.6-sol"}):
            for number, model in (("3", "gpt-6.1-astra"), ("4", "gpt-6.2-astra"), ("5", "gpt-6.3-astra")):
                with self.subTest(model=model), mock.patch(
                    "builtins.input", return_value=number
                ):
                    self.assertEqual(
                        editoi._parse_cli_args(["--select-model", "book.txt"]),
                        (model, ["book.txt"]),
                    )

    def test_picker_enter_preserves_environment_model(self):
        with mock.patch.dict(os.environ, {"OPENAI_MODEL": "gpt-5.6-terra"}), mock.patch(
            "builtins.input", return_value=""
        ):
            self.assertEqual(
                editoi._parse_cli_args(["--select-model", "book.txt"]),
                ("gpt-5.6-terra", ["book.txt"]),
            )

    def test_picker_is_not_launched_by_default(self):
        with mock.patch.dict(os.environ, {"OPENAI_MODEL": "gpt-5.6-sol"}), mock.patch(
            "builtins.input", side_effect=AssertionError("Picker should not run")
        ):
            self.assertEqual(
                editoi._parse_cli_args(["book.txt"]),
                ("gpt-5.6-sol", ["book.txt"]),
            )

    def test_api_not_found_for_preview_model_is_explained_before_fallback(self):
        class ModelNotFound(Exception):
            pass

        fake_client = mock.Mock()

        def retrieve(model_name):
            if model_name == "gpt-6.1-astra":
                raise ModelNotFound("No such model")
            return object()

        fake_client.models.retrieve.side_effect = retrieve
        output = io.StringIO()
        with (
            mock.patch.object(editoi, "MODEL", "gpt-6.1-astra"),
            mock.patch.object(editoi, "ACTIVE_MODEL", None),
            mock.patch.object(editoi, "NotFoundError", ModelNotFound),
            mock.patch.object(editoi, "client", fake_client),
            redirect_stdout(output),
        ):
            editoi._select_startup_model()
            self.assertEqual(editoi.ACTIVE_MODEL, editoi.DEFAULT_MODEL)

        self.assertIn("OpenAI API returned NotFound", output.getvalue())
        self.assertIn("not a documented API model ID", output.getvalue())
        self.assertIn("gpt-6-astra", output.getvalue())

    def test_picker_marks_unpublished_models(self):
        output = io.StringIO()
        with mock.patch("builtins.input", return_value=""), redirect_stdout(output):
            selected = editoi._choose_model("gpt-5.6-sol")
        self.assertEqual(selected, "gpt-5.6-sol")
        lines = output.getvalue().splitlines()
        self.assertIn("ei julkaistu API:ssa", next(line for line in lines if "gpt-6.1-astra" in line))
        for model in ("gpt-6.2-astra", "gpt-6.3-astra"):
            self.assertNotIn("ei julkaistu API:ssa", next(line for line in lines if model in line))

    def test_astra_63_is_selected_via_env_and_cli(self):
        with mock.patch.dict(os.environ, {"OPENAI_MODEL": "gpt-6.3-astra"}):
            self.assertEqual(editoi._parse_cli_args(["book.txt"]), ("gpt-6.3-astra", ["book.txt"]))
            self.assertEqual(editoi._parse_cli_args(["--model", "gpt-6.2-astra", "book.txt"]), ("gpt-6.2-astra", ["book.txt"]))
        self.assertEqual(editoi._parse_cli_args(["--model", "gpt-6.3-astra", "book.txt"]), ("gpt-6.3-astra", ["book.txt"]))

    def test_astra_63_uses_existing_responses_and_cache_path(self):
        fake_client = mock.Mock()
        model = "gpt-6.3-astra"
        with (
            mock.patch.object(editoi, "MODEL", model),
            mock.patch.object(editoi, "ACTIVE_MODEL", None),
            mock.patch.object(editoi, "client", fake_client),
            redirect_stdout(io.StringIO()),
        ):
            editoi._select_startup_model()
            fake_client.models.retrieve.assert_called_once_with(model)
            self.assertEqual(editoi.ACTIVE_MODEL, model)
            editoi._create_initial_response("manuscript", "question", "cache-key")
            initial = fake_client.responses.create.call_args.kwargs
            self.assertEqual(initial["model"], model)
            self.assertEqual(initial["max_output_tokens"], 16000)
            self.assertEqual(initial["input"][0]["content"][0]["prompt_cache_breakpoint"], {"mode": "explicit"})
            self.assertEqual(initial["prompt_cache_options"], {"mode": "explicit", "ttl": "30m"})
            self.assertEqual(initial["prompt_cache_key"], "cache-key")
            editoi._create_followup_response("response-id", "follow-up", "cache-key")
            followup = fake_client.responses.create.call_args.kwargs
            self.assertEqual(followup["model"], model)
            self.assertEqual(followup["max_output_tokens"], 16000)
            self.assertEqual(followup["previous_response_id"], "response-id")
            self.assertEqual(followup["prompt_cache_options"], initial["prompt_cache_options"])
            self.assertEqual(followup["prompt_cache_key"], "cache-key")

    def test_astra_63_not_found_is_not_reported_as_unpublished(self):
        class ModelNotFound(Exception):
            pass

        fake_client = mock.Mock()
        fake_client.models.retrieve.side_effect = [ModelNotFound("No access"), object()]
        output = io.StringIO()
        with (
            mock.patch.object(editoi, "MODEL", "gpt-6.3-astra"),
            mock.patch.object(editoi, "ACTIVE_MODEL", None),
            mock.patch.object(editoi, "NotFoundError", ModelNotFound),
            mock.patch.object(editoi, "client", fake_client),
            redirect_stdout(output),
        ):
            editoi._select_startup_model()
            self.assertEqual(editoi.ACTIVE_MODEL, editoi.DEFAULT_MODEL)
        self.assertIn("OpenAI API returned NotFound", output.getvalue())
        self.assertNotIn("future-model placeholder", output.getvalue())

    def test_selected_model_is_first_and_fallbacks_are_unchanged(self):
        for model in ("gpt-6.2-astra", "gpt-6.3-astra"):
            with self.subTest(model=model), mock.patch.object(editoi, "MODEL", model):
                candidates = editoi._candidate_models()
                self.assertEqual(candidates[0], model)
                self.assertEqual(candidates[1:], editoi.MODEL_FALLBACKS)


class ModelResponseLimitTests(unittest.TestCase):
    ASTRA_MODELS = ("gpt-6-astra", "gpt-6.2-astra", "gpt-6.3-astra")
    DEFAULT_MODELS = (*editoi.MODEL_FALLBACKS, "gpt-6.2-sol", "gpt-6.1-astra", "unknown-model")

    @staticmethod
    def response(output_tokens, status="incomplete", reason="max_output_tokens", response_id="response-id"):
        return SimpleNamespace(
            id=response_id,
            output_text="Visible text",
            status=status,
            incomplete_details=SimpleNamespace(reason=reason) if reason else None,
            usage=SimpleNamespace(output_tokens=output_tokens),
        )

    def test_limits_for_all_known_astras_and_default_models(self):
        for model in self.ASTRA_MODELS:
            with self.subTest(model=model):
                self.assertEqual(editoi._response_limits(model), (16000, 2))
        for model in self.DEFAULT_MODELS:
            with self.subTest(model=model):
                self.assertEqual(editoi._response_limits(model), (4000, 10))

    def test_initial_and_followup_requests_use_correct_model_limit(self):
        for model, expected in (("gpt-5.6-sol", 4000), *[(m, 16000) for m in self.ASTRA_MODELS]):
            fake_client = mock.Mock()
            with (
                self.subTest(model=model),
                mock.patch.object(editoi, "MODEL", model),
                mock.patch.object(editoi, "ACTIVE_MODEL", None),
                mock.patch.object(editoi, "client", fake_client),
                redirect_stdout(io.StringIO()),
            ):
                editoi._create_initial_response("book", "question", "key")
                editoi._create_followup_response("response-id", "follow-up", "key")
                self.assertEqual(
                    [call.kwargs["max_output_tokens"] for call in fake_client.responses.create.call_args_list],
                    [expected, expected],
                )
                self.assertEqual(
                    [call.kwargs["model"] for call in fake_client.responses.create.call_args_list],
                    [model, model],
                )

    def test_near_limit_heuristic_uses_active_model_not_requested_model(self):
        for model, limit in (("gpt-5.6-sol", 4000), ("gpt-6.3-astra", 16000)):
            with (
                self.subTest(model=model),
                mock.patch.object(editoi, "MODEL", "gpt-6.3-astra"),
                mock.patch.object(editoi, "ACTIVE_MODEL", model),
            ):
                self.assertFalse(editoi._should_continue(self.response(limit - 51, "completed", None), 0))
                self.assertTrue(editoi._should_continue(self.response(limit - 50, "completed", None), 0))
                self.assertTrue(editoi._should_continue(self.response(limit), 0))
                self.assertFalse(editoi._should_continue(self.response(limit, "incomplete", "content_filter"), 0))

    def test_automatic_followups_stop_at_model_limit_for_new_and_manual_questions(self):
        for model, limit, max_followups in (("gpt-5.6-sol", 4000, 10), ("gpt-6.3-astra", 16000, 2)):
            for previous_id in (None, "previous-id"):
                fake_client = mock.Mock()
                fake_client.responses.create.side_effect = [
                    self.response(limit, response_id=f"response-{i}") for i in range(max_followups + 1)
                ]
                output = io.StringIO()
                with (
                    self.subTest(model=model, previous_id=previous_id),
                    mock.patch.object(editoi, "MODEL", model),
                    mock.patch.object(editoi, "ACTIVE_MODEL", model),
                    mock.patch.object(editoi, "client", fake_client),
                    redirect_stdout(output),
                ):
                    answer, last_id = editoi.ask_question("book", "question", "key", previous_id)
                    self.assertEqual(last_id, f"response-{max_followups}")
                    self.assertEqual(answer.count("Visible text"), max_followups + 1)
                    calls = fake_client.responses.create.call_args_list
                    self.assertEqual(len(calls), max_followups + 1)
                    self.assertTrue(all(call.kwargs["max_output_tokens"] == limit for call in calls))
                    self.assertEqual(calls[0].kwargs.get("previous_response_id"), previous_id)
                    self.assertIn("Automatic continuation limit reached", output.getvalue())

    def test_real_request_fallback_uses_default_limits_for_entire_chain(self):
        class ModelNotFound(Exception):
            pass

        fake_client = mock.Mock()
        fake_client.responses.create.side_effect = [
            ModelNotFound("Astra unavailable"),
            *[self.response(4000, response_id=f"fallback-{i}") for i in range(11)],
        ]
        with (
            mock.patch.object(editoi, "MODEL", "gpt-6.3-astra"),
            mock.patch.object(editoi, "ACTIVE_MODEL", "gpt-6.3-astra"),
            mock.patch.object(editoi, "NotFoundError", ModelNotFound),
            mock.patch.object(editoi, "client", fake_client),
            redirect_stdout(io.StringIO()),
        ):
            _, last_id = editoi.ask_question("book", "question", "key")
            self.assertEqual(editoi.ACTIVE_MODEL, editoi.DEFAULT_MODEL)
            self.assertEqual(last_id, "fallback-10")
        calls = fake_client.responses.create.call_args_list
        self.assertEqual(len(calls), 12)
        self.assertEqual(calls[0].kwargs["max_output_tokens"], 16000)
        self.assertEqual(calls[0].kwargs["model"], "gpt-6.3-astra")
        self.assertTrue(all(call.kwargs["max_output_tokens"] == 4000 for call in calls[1:]))
        self.assertTrue(all(call.kwargs["model"] == editoi.DEFAULT_MODEL for call in calls[1:]))

    def test_startup_fallback_uses_default_limits_from_first_request(self):
        class ModelNotFound(Exception):
            pass

        fake_client = mock.Mock()
        fake_client.models.retrieve.side_effect = [ModelNotFound("Astra unavailable"), object()]
        fake_client.responses.create.return_value = self.response(1000, "completed", None)
        with (
            mock.patch.object(editoi, "MODEL", "gpt-6.3-astra"),
            mock.patch.object(editoi, "ACTIVE_MODEL", None),
            mock.patch.object(editoi, "NotFoundError", ModelNotFound),
            mock.patch.object(editoi, "client", fake_client),
            redirect_stdout(io.StringIO()),
        ):
            editoi._select_startup_model()
            editoi.ask_question("book", "question", "key")
        fake_client.responses.create.assert_called_once()
        self.assertEqual(fake_client.responses.create.call_args.kwargs["model"], editoi.DEFAULT_MODEL)
        self.assertEqual(fake_client.responses.create.call_args.kwargs["max_output_tokens"], 4000)


if __name__ == "__main__":
    unittest.main()
