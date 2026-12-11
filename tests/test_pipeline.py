"""Regression checks for grouping, evaluation, and model serialization."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from dataset import source_id, split_dataset
from plant_disease import ROOT, build_model, classification_metrics, read_image


class SplitTests(unittest.TestCase):
    def test_known_variants(self):
        image_id = "0370bc9b-c0c8-49b5-b999-c44323c45216"
        self.assertEqual(source_id(Path(f"{image_id}___RS_HL 2202_90deg.JPG")), image_id)
        self.assertEqual(source_id(Path("RS_Rust 1761_flipLR.JPG")), "rs_rust 1761")
        self.assertIsNone(source_id(Path("other.JPG")))

    def test_stable_splits_keep_variants_together(self):
        root = Path("dataset")
        names = ["a", "b"]
        groups = [
            [(root / f"{label}_{group}_{item}.jpg", label, str(item)) for item in range(2)]
            for label in range(2)
            for group in range(10)
        ]
        with patch("dataset.inventory", return_value=(names, groups, 0)):
            _, splits, audit = split_dataset(root, 42)
            _, repeated, repeated_audit = split_dataset(root, 42)

        self.assertEqual(splits, repeated)
        self.assertEqual(audit, repeated_audit)
        self.assertEqual(audit["group_counts"], {"train": 16, "validation": 2, "test": 2})
        membership = {path: name for name, samples in splits.items() for path, _ in samples}
        self.assertEqual(len(membership), 40)
        for group in groups:
            self.assertEqual(len({membership[path] for path, _, _ in group}), 1)
        for samples in splits.values():
            self.assertEqual({label for _, label in samples}, {0, 1})


@unittest.skipUnless(importlib.util.find_spec("sklearn"), "scikit-learn required")
class MetricTests(unittest.TestCase):
    def test_class_order_and_macro_f1(self):
        report = classification_metrics([0, 0, 1], [1, 0, 1], ["a", "b"])
        self.assertEqual(report["confusion_matrix"], [[1, 1], [0, 1]])
        self.assertAlmostEqual(report["macro"]["f1-score"], 2 / 3)
        self.assertEqual(report["per_class"]["a"]["support"], 2)


@unittest.skipUnless(importlib.util.find_spec("tensorflow"), "TensorFlow required")
class SerializationTests(unittest.TestCase):
    def test_real_image_scores_survive_checkpoint_reload(self):
        import numpy as np
        import tensorflow as tf
        from tensorflow import keras

        image_path = ROOT / "Plant_Disease_Dataset/test/test/TomatoYellowCurlVirus5.JPG"
        if not image_path.is_file():
            self.skipTest("Local demo JPEG required")
        image = tf.expand_dims(read_image(str(image_path)), 0)
        self.assertEqual(tuple(image.shape), (1, 128, 128, 3))
        keras.utils.set_random_seed(42)
        model = build_model(38)
        loss, _ = model.train_on_batch(image, tf.constant([35]))
        self.assertTrue(np.isfinite(loss))
        scores = model(image, training=False).numpy()
        self.assertEqual(scores.shape, (1, 38))
        self.assertAlmostEqual(float(scores.sum()), 1)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.keras"
            model.save(checkpoint)
            reloaded = keras.models.load_model(checkpoint, compile=False)
            np.testing.assert_allclose(reloaded(image, training=False), scores, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
