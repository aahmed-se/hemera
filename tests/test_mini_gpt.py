"""Exercise the offline starter against either a checkout or the installed wheel."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import hemera as hm
from mini_gpt import train
from mini_gpt.evaluate import validation_loss
from mini_gpt.model import CONFIG, DEMO, TRAIN, VALIDATION, new_model, sample


class StarterTests(unittest.TestCase):
    def test_demo_learns_held_out_patterns(self):
        text = VALIDATION.read_bytes()
        self.assertEqual((TRAIN.stat().st_size, len(text)), (43044, 7043))
        self.assertNotIn(text, TRAIN.read_bytes())
        model = new_model()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 26784)
        self.assertAlmostEqual(validation_loss(model, text), 5.58295, places=4)
        self.assertEqual(hm.load_checkpoint(DEMO, model), 15)
        self.assertAlmostEqual(validation_loss(model, text), 2.94367, places=4)
        self.assertTrue(sample(model, "The model ", 0.8, 4).startswith("The model "))

    def test_only_complete_target_windows(self):
        model = new_model()
        width = CONFIG.context_length
        with self.assertRaises(ValueError):
            validation_loss(model, bytes(width))
        window = bytes(range(width + 1))
        score = validation_loss(model, window)
        self.assertEqual(score, validation_loss(model, window + bytes(width - 1)))

    def test_train_resume_and_protect_existing_run(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            path = Path(tmp, "runs", "test.json")
            args = ["--checkpoint", str(path), "--epochs", "1"]
            train.main(args + ["--validation", str(VALIDATION)])
            saved = path.read_bytes()
            with self.assertRaises(SystemExit):
                train.main(args)
            self.assertEqual(path.read_bytes(), saved)
            train.main(args + ["--resume"])
            self.assertEqual(hm.load_checkpoint(path, new_model()), 2)
            full = Path(tmp, "full.json")
            train.main(["--checkpoint", str(full), "--epochs", "2"])
            self.assertEqual(path.read_bytes(), full.read_bytes())

    def test_reject_bad_input_before_training(self):
        with TemporaryDirectory() as tmp, redirect_stderr(StringIO()):
            short = Path(tmp, "short.txt")
            short.write_bytes(b"hello")
            for args in (["--text", str(short)], ["--temperature", "nan"],
                         ["--checkpoint", str(Path(tmp, "missing.json")), "--resume"],
                         ["--validation", str(TRAIN)],
                         ["--checkpoint", str(DEMO), "--resume"],
                         ["--checkpoint", str(TRAIN), "--resume"],
                         ["--checkpoint", str(VALIDATION), "--resume"]):
                with self.subTest(args=args), self.assertRaises(SystemExit) as error:
                    train.main(args)
                self.assertEqual(error.exception.code, 2)
