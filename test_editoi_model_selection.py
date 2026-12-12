"""Regression tests for the optional Astra model selector."""
import io
import os
import unittest
from contextlib import redirect_stdout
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
            self.assertEqual(initial["input"][0]["content"][0]["prompt_cache_breakpoint"], {"mode": "explicit"})
            self.assertEqual(initial["prompt_cache_options"], {"mode": "explicit", "ttl": "30m"})
            self.assertEqual(initial["prompt_cache_key"], "cache-key")
            editoi._create_followup_response("response-id", "follow-up", "cache-key")
            followup = fake_client.responses.create.call_args.kwargs
            self.assertEqual(followup["model"], model)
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


if __name__ == "__main__":
    unittest.main()
