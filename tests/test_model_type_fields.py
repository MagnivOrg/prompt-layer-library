import importlib.util
import pathlib
import unittest


def _load_model_type():
    path = pathlib.Path(__file__).resolve().parents[1] / "promptlayer" / "types" / "prompt_template.py"
    spec = importlib.util.spec_from_file_location("prompt_template_types", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Model


class TestModelTypeFields(unittest.TestCase):
    def test_model_optional_fields_include_display_name_and_params(self):
        Model = _load_model_type()
        self.assertIn("model_config_display_name", Model.__optional_keys__)
        self.assertIn("display_params", Model.__optional_keys__)
        self.assertIn("provider", Model.__required_keys__)
        self.assertIn("name", Model.__required_keys__)
        self.assertIn("parameters", Model.__required_keys__)

    def test_model_accepts_api_payload_fields(self):
        Model = _load_model_type()
        model = {
            "provider": "OpenRouter",
            "name": "nousresearch/hermes-3-llama-3.1-405b",
            "parameters": {},
            "display_params": {},
            "model_config_display_name": "Hermes-Llama-405B",
        }
        self.assertEqual(model["model_config_display_name"], "Hermes-Llama-405B")
        self.assertEqual(model["display_params"], {})
        self.assertIn("model_config_display_name", Model.__annotations__)


if __name__ == "__main__":
    unittest.main()
