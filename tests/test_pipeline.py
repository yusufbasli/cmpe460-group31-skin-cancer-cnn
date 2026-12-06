"""Lightweight unit tests for configs, model factory, dataset pipeline, and saved EDA checks."""

import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image
import torch

from src.config import ExperimentConfig
from src.dataset import DatasetManager, SkinLesionDataset
from src.models import SkinCancerModelFactory

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestPipeline(unittest.TestCase):
    """Fast CPU-only smoke tests that run without downloading full datasets."""

    def test_all_configs_load_validly(self) -> None:
        config_paths = sorted((PROJECT_ROOT / "configs").glob("yusuf_basli_*.json"))
        self.assertEqual(len(config_paths), 4)
        for path in config_paths:
            cfg = ExperimentConfig.from_json(str(path))
            self.assertIn(cfg.model_name, SkinCancerModelFactory.SUPPORTED_MODELS)
            self.assertGreater(cfg.image_size, 0)
            self.assertGreater(cfg.num_classes, 1)

    def test_model_factory_forward_shapes(self) -> None:
        batch = torch.randn(2, 3, 224, 224)
        for model_name in SkinCancerModelFactory.SUPPORTED_MODELS:
            for num_classes in (2, 6):
                model = SkinCancerModelFactory.create_model(
                    model_name=model_name,
                    num_classes=num_classes,
                    pretrained=False,
                    dropout=0.3,
                )
                model.eval()
                with torch.no_grad():
                    logits = model(batch)
                self.assertEqual(tuple(logits.shape), (2, num_classes))
                total, trainable = SkinCancerModelFactory.count_parameters(model)
                self.assertGreater(total, 1_000_000)
                self.assertEqual(total, trainable)

    def test_invalid_model_raises(self) -> None:
        with self.assertRaises(ValueError):
            SkinCancerModelFactory.create_model("unknown_net", num_classes=2, pretrained=False)

    def test_dataset_and_transforms(self) -> None:
        cfg = ExperimentConfig(
            experiment_name="unit_test",
            student_name="Test",
            dataset_name="Synthetic",
            dataset_type="imagefolder",
            data_dir="data/synthetic",
            model_name="densenet121",
            image_size=224,
        )
        train_tf, eval_tf = DatasetManager(cfg).get_transforms()

        with tempfile.TemporaryDirectory() as tmpdir:
            img_path = Path(tmpdir) / "sample.png"
            Image.new("RGB", (300, 200), color=(120, 80, 70)).save(img_path)

            ds_train = SkinLesionDataset([str(img_path)], [1], transform=train_tf)
            ds_eval = SkinLesionDataset([str(img_path)], [1], transform=eval_tf)

            x_train, y_train = ds_train[0]
            x_eval, y_eval = ds_eval[0]
            self.assertEqual(tuple(x_train.shape), (3, 224, 224))
            self.assertEqual(tuple(x_eval.shape), (3, 224, 224))
            self.assertEqual(y_train, 1)
            self.assertEqual(y_eval, 1)

    def test_saved_eda_reports_zero_patient_leakage(self) -> None:
        stats_path = PROJECT_ROOT / "results" / "eda" / "dataset_stats.json"
        if stats_path.exists():
            with open(stats_path, "r", encoding="utf-8") as f:
                stats = json.load(f)
            pad_stats = stats.get("pad_ufes_20", {})
            overlap = pad_stats.get("patient_overlap", {})
            for count in overlap.values():
                self.assertEqual(count, 0)


if __name__ == "__main__":
    unittest.main()
