import importlib.util
import json
from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
GEMMA_DIR = ROOT / "notebook/gemma4"
TRAINING_DEPENDENCIES = all(importlib.util.find_spec(name) for name in (
    "torch", "transformers", "jiwer", "accelerate",
))


class GemmaNotebookTest(unittest.TestCase):
    def test_notebook_code_compiles_without_saved_outputs(self):
        notebook = json.loads((GEMMA_DIR / "train.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(notebook["nbformat"], 4)
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                self.assertEqual(cell["outputs"], [])
                self.assertIsNone(cell["execution_count"])
                compile("".join(cell["source"]), cell["id"], "exec")

    @unittest.skipUnless(TRAINING_DEPENDENCIES, "Install the notebook training dependencies")
    def test_generation_removes_references_before_left_padding_prompts(self):
        sys.path.insert(0, str(ROOT / "notebook"))
        sys.path.insert(0, str(GEMMA_DIR))
        from audio_training import generation_inputs
        import torch

        batch = {
            "input_ids": torch.tensor([[0, 5, 6, 7, 20, 8], [5, 6, 6, 7, 30, 8]]),
            "attention_mask": torch.tensor([[0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]]),
            "mm_token_type_ids": torch.tensor([[0, 0, 3, 0, 0, 0], [0, 3, 3, 0, 0, 0]]),
            "labels": torch.tensor([[-100, -100, -100, -100, 20, 8], [-100, -100, -100, -100, 30, 8]]),
            "input_features": torch.zeros(2, 48, 128),
        }
        inputs, targets = generation_inputs(batch, pad_id=0)
        self.assertEqual(inputs["input_ids"].tolist(), [[0, 5, 6, 7], [5, 6, 6, 7]])
        self.assertEqual(inputs["attention_mask"].tolist(), [[0, 1, 1, 1], [1, 1, 1, 1]])
        self.assertEqual(inputs["mm_token_type_ids"].tolist(), [[0, 0, 3, 0], [0, 3, 3, 0]])
        self.assertEqual(targets.tolist(), [[20, 8], [30, 8]])
        self.assertIs(inputs["input_features"], batch["input_features"])
        self.assertNotIn("labels", inputs)
        self.assertIn("labels", batch)


if __name__ == "__main__":
    unittest.main()
