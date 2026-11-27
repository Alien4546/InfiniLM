"""CPU-only regression checks for the competition generation contract.

Run with: python -m unittest discover -s examples/songshan_h3 -p test_official_profile.py
These tests do not generate video or validate its similarity to the official output.
"""

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


WRAPPER = Path(__file__).with_name("run_fl2va.py")
ENTRY = WRAPPER.parents[1] / "minimax_h3.py"
BASE_ARGS = [
    "--model-path", "official-model",
    "--first-frame", "official-input.jpg",
    "--text", "A dog falls asleep",
    "--output", "official-output.mp4",
]
OFFICIAL_SPEC = {"width": 768, "height": 928, "steps": 50, "num_frames": 124, "seed": 42}


class OfficialProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_entry = ENTRY.read_bytes()
        spec = importlib.util.spec_from_file_location("h3_official_policy_test", WRAPPER)
        cls.wrapper = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.wrapper)

    @classmethod
    def tearDownClass(cls):
        if ENTRY.read_bytes() != cls.original_entry:
            raise AssertionError("The official generation script was modified")

    def resolve(self, extra=(), entry=ENTRY):
        with contextlib.redirect_stderr(io.StringIO()):
            return self.wrapper.enforce_official_generation(entry, [*BASE_ARGS, *extra])

    def test_missing_generation_options_resolve_to_explicit_official_spec(self):
        explicit, record = self.resolve()
        self.assertEqual(record["official_generation_spec"], OFFICIAL_SPEC)
        for name, expected in OFFICIAL_SPEC.items():
            self.assertEqual(record["resolved_args"][name], expected)
            flag = "--" + name.replace("_", "-")
            self.assertIn(flag, explicit)
            self.assertEqual(explicit[explicit.index(flag) + 1], str(expected))
        self.assertEqual(record["actual_argv"], [str(ENTRY.resolve()), "fl2va", *explicit])
        self.assertEqual(record["quality_validation"], "not_performed")

    def test_explicit_official_spec_is_accepted(self):
        for equals in (False, True):
            with self.subTest(equals=equals):
                extra = []
                for name, value in OFFICIAL_SPEC.items():
                    flag = "--" + name.replace("_", "-")
                    extra.extend([f"{flag}={value}"] if equals else [flag, str(value)])
                explicit, record = self.resolve(extra)
                self.assertEqual({name: record["resolved_args"][name] for name in OFFICIAL_SPEC}, OFFICIAL_SPEC)
                self.assertEqual(explicit, BASE_ARGS + extra)

    def test_nonofficial_resolution_steps_frames_and_seed_are_rejected(self):
        cases = [
            ["--width", "576", "--height", "384"],
            ["--width=576"], ["--height=384"],
            ["--steps", "10"], ["--steps=20"],
            ["--num-frames", "16"], ["--seed", "43"],
        ]
        for extra in cases:
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                self.resolve(extra)

    def test_abbreviations_and_unknown_flags_cannot_bypass_policy(self):
        for option in ("--wid", "--heigh", "--step", "--num-fram", "--see", "--unknown"):
            with self.subTest(option=option), self.assertRaises(SystemExit) as caught:
                self.resolve([option, "10", "--steps", "50"])
            self.assertEqual(caught.exception.code, 2)

    def test_duplicate_profile_flags_are_always_rejected(self):
        for extra in (
            ["--steps=50", "--steps", "10"],
            ["--width", "768", "--width=576"],
            ["--height=928", "--height", "384"],
            ["--steps", "10", "--steps=50"],
            ["--steps", "50", "--steps=50"],
        ):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                self.resolve(extra)

    def test_changed_official_source_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            changed = Path(directory) / "minimax_h3.py"
            changed.write_text(ENTRY.read_text(encoding="utf-8") + "\n# modified\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                self.resolve(entry=changed)

    def test_validation_imports_no_model_or_gpu_modules(self):
        code = (
            "import runpy, sys; "
            "from pathlib import Path; "
            "scope = runpy.run_path(sys.argv[1], run_name='cpu_policy_probe'); "
            "scope['enforce_official_generation'](Path(sys.argv[2]), sys.argv[3:]); "
            "assert not any(name in sys.modules for name in "
            "('torch', 'diffusers', 'infinilm', 'infinicore'))"
        )
        result = subprocess.run(
            [sys.executable, "-I", "-c", code, str(WRAPPER), str(ENTRY), *BASE_ARGS],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_validate_only_needs_no_build_or_input_files(self):
        result = subprocess.run(
            [sys.executable, str(WRAPPER), "--validate-only", *BASE_ARGS],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        marker, payload = result.stdout.split("\n", 1)
        self.assertEqual(marker, "H3_OFFICIAL_ARGUMENTS_OK")
        record = json.loads(payload)
        self.assertEqual(record["official_generation_spec"], OFFICIAL_SPEC)
        self.assertEqual(record["generation_status"], "not_started_validate_only")

    def test_invalid_profile_rejects_before_build_or_native_loading(self):
        result = subprocess.run(
            [sys.executable, str(WRAPPER), "--build-dir", "missing-build", *BASE_ARGS, "--steps", "10"],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("requires --steps 50", result.stderr)
        self.assertNotIn("manifest.json", result.stderr)

    def test_wrapper_and_official_help_do_not_require_a_build(self):
        for extra in (["--help"], ["--", "--help"]):
            with self.subTest(extra=extra):
                result = subprocess.run([sys.executable, str(WRAPPER), *extra], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("usage:", result.stdout)


if __name__ == "__main__":
    unittest.main()
