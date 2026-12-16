import hashlib
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import graph_construct as gc
import models
import preprocess as pp
import train
import transfer


A = 0xC0000201
B = 0xC0000202
C = 0xC0000203
D = 0xC0000204
SYNTHETIC_IDENTITY = hashlib.sha256(b"synthetic-step62-evidence").hexdigest()


def reference_window(labels=None):
    features = np.zeros((6, 38), dtype="<f4")
    features[:, :2] = np.asarray(
        [[2, 1], [2, 1], [3, 2], [1, 3], [2, 4], [1, 1]], dtype="<f4"
    )
    valid = int(pp.Status.VALID)
    missing = int(pp.Status.MISSING)
    inputs = gc.GraphInputs(
        features,
        np.asarray([101, 102, 103, 104, 105, 106], dtype="<u8"),
        np.asarray([A, A, A, B, D, B], dtype="<u4"),
        np.asarray([B, B, C, A, B, B], dtype="<u4"),
        np.asarray([50000, 50000, 50000, 80, 50000, 0], dtype="<u2"),
        np.asarray([80, 80, 443, 50000, 80, 0], dtype="<u2"),
        np.asarray([6, 6, 6, 17, 17, 1], dtype="u1"),
        np.asarray([valid, valid, valid, valid, valid, missing], dtype="u1"),
        np.asarray([valid, valid, valid, valid, valid, missing], dtype="u1"),
        np.asarray([valid, valid, valid, valid, missing, missing], dtype="u1"),
        (b"7", b"7", b"91.5", b"0", None, None),
        np.asarray([1, 1, 1, 0, 0, 0] if labels is None else labels, dtype="u1"),
    )
    return gc.construct_graph(inputs)


def tensor_reference(labels=None):
    return train.graph_to_tensors(reference_window(labels).graph)


def provenance(path, architecture, seed, updates, **changes):
    values = dict(
        architecture=architecture,
        training_task="SyntheticSource",
        seed=seed,
        completed_updates=updates,
        checkpoint_sha256=transfer.sha256_file(path),
        training_population_identity=SYNTHETIC_IDENTITY,
        graph_sequence_identity=SYNTHETIC_IDENTITY,
        model_implementation_sha256=SYNTHETIC_IDENTITY,
        training_implementation_sha256=SYNTHETIC_IDENTITY,
        initialization_recipe_identity=SYNTHETIC_IDENTITY,
        training_recipe_identity=SYNTHETIC_IDENTITY,
        independent_single_task_history=True,
    )
    values.update(changes)
    return transfer.ReferenceProvenance(**values)


def trained_reference(base, architecture, seed=11, updates=3):
    model = train.create_model(architecture, seed=seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    graph, labels = tensor_reference()
    for _ in range(updates):
        train.one_optimizer_update(model, optimizer, graph, labels)
    path = base / f"{architecture}.pt"
    train.save_checkpoint(
        path, model, optimizer, updates, model_name=architecture, seed=seed
    )
    evidence = provenance(path, architecture, seed, updates)
    return model, transfer.load_verified_reference(path, evidence), path, evidence


def state_equal(left, right):
    return all(torch.equal(left[name], right[name]) for name in left)


class TransferDecompositionAndCheckpointTests(unittest.TestCase):
    def test_exact_parameter_decomposition(self):
        expected = {
            "heterogeneous": (17088, 33, 17121),
            "flat_structural": (18432, 33, 18465),
        }
        for architecture, counts in expected.items():
            with self.subTest(architecture=architecture):
                model = train.create_model(architecture, seed=11)
                layout = transfer.parameter_layout(model, architecture)
                self.assertEqual(
                    (layout.encoder_count, layout.classifier_count, layout.total_count),
                    counts,
                )
                self.assertEqual(layout.group_counts["shared_encoder"], 1248)
                self.assertEqual(layout.group_counts["classifier"], 33)
                self.assertEqual(layout.group_counts["fusion"], 8224)
                branch_count = 1088 if architecture == "heterogeneous" else 1280
                self.assertTrue(all(
                    layout.group_counts[f"relation:{name}"] == branch_count
                    for name, _ in models.RELATIONS
                ))
                self.assertFalse(set(layout.encoder_names) & set(layout.classifier_names))
                self.assertEqual(
                    set(layout.encoder_names) | set(layout.classifier_names),
                    set(dict(model.named_parameters())),
                )

    def test_verified_checkpoint_and_provenance_rejections(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            _, verified, path, evidence = trained_reference(base, "heterogeneous")
            self.assertEqual(verified.provenance, evidence)
            self.assertEqual(verified.state_sha256(), verified.state_sha256())

            with self.assertRaisesRegex(transfer.TransferError, "metadata contradicts"):
                transfer.load_verified_reference(
                    path, provenance(path, "heterogeneous", 12, 3)
                )
            with self.assertRaisesRegex(transfer.TransferError, "final 2,297"):
                transfer.load_verified_reference(path, evidence, production=True)
            with self.assertRaisesRegex(transfer.TransferError, "independent single-task"):
                provenance(
                    path, "heterogeneous", 11, 3,
                    independent_single_task_history=False,
                )
            with self.assertRaisesRegex(transfer.TransferError, "independent single-task"):
                provenance(path, "heterogeneous", 11, 3, adapted_model=True)

            original = path.read_bytes()
            path.write_bytes(original + b"tamper")
            with self.assertRaisesRegex(transfer.TransferError, "SHA-256 mismatch"):
                transfer.load_verified_reference(path, evidence)

    def test_checkpoint_rejects_nonfinite_and_incompatible_state(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            _, _, path, _ = trained_reference(base, "flat_structural")
            payload = torch.load(path, map_location="cpu", weights_only=True)
            first = next(iter(payload["model_state"]))
            payload["model_state"][first] = payload["model_state"][first].clone()
            payload["model_state"][first].view(-1)[0] = float("nan")
            bad = base / "nonfinite.pt"
            torch.save(payload, bad)
            with self.assertRaisesRegex(transfer.TransferError, "nonfinite"):
                transfer.load_verified_reference(
                    bad, provenance(bad, "flat_structural", 11, 3)
                )

            del payload["model_state"][first]
            missing = base / "missing.pt"
            torch.save(payload, missing)
            with self.assertRaisesRegex(transfer.TransferError, "keys are incompatible"):
                transfer.load_verified_reference(
                    missing, provenance(missing, "flat_structural", 11, 3)
                )


class TransferInitializationTests(unittest.TestCase):
    def test_all_arm_initializations_predictions_counts_and_storage(self):
        with tempfile.TemporaryDirectory() as directory:
            for architecture, total in (("heterogeneous", 17121), ("flat_structural", 18465)):
                with self.subTest(architecture=architecture):
                    source, reference, _, _ = trained_reference(Path(directory), architecture)
                    source_before = {name: value.clone() for name, value in source.state_dict().items()}
                    initialized = transfer.initialize_transfer_models(architecture, 11, reference)
                    graph, _ = tensor_reference()
                    predictions = {
                        name: model(graph).detach()
                        for name, model in initialized.arms.items()
                    }
                    untrained = initialized.untrained_reference(graph).detach()
                    self.assertTrue(torch.equal(predictions["scratch"], predictions["frozen_random"]))
                    self.assertTrue(torch.equal(predictions["scratch"], untrained))
                    self.assertTrue(torch.equal(predictions["encoder_only"], predictions["frozen_source"]))
                    self.assertTrue(torch.equal(predictions["full_warm"], source(graph).detach()))
                    self.assertTrue(state_equal(source_before, source.state_dict()))

                    for arm, model in initialized.arms.items():
                        expected = 33 if arm in transfer.FROZEN_ARMS else total
                        self.assertEqual(models.trainable_parameter_count(model), expected)
                    models_all = list(initialized.arms.values()) + [initialized.untrained_reference]
                    for index, left in enumerate(models_all):
                        for right in models_all[index + 1:]:
                            self.assertTrue(all(
                                a.data_ptr() != b.data_ptr()
                                for a, b in zip(left.parameters(), right.parameters())
                            ))

                    named = {name: dict(model.named_parameters()) for name, model in initialized.arms.items()}
                    fresh = initialized.layout.classifier_names
                    for parameter_name in fresh:
                        baseline = named["scratch"][parameter_name]
                        for arm in ("encoder_only", "frozen_source", "frozen_random"):
                            self.assertTrue(torch.equal(baseline, named[arm][parameter_name]))

    def test_frozen_encoder_training_and_optimizer_membership(self):
        with tempfile.TemporaryDirectory() as directory:
            for architecture in transfer.SUPPORTED_ARCHITECTURES:
                with self.subTest(architecture=architecture):
                    _, reference, _, _ = trained_reference(Path(directory), architecture)
                    initialized = transfer.initialize_transfer_models(architecture, 11, reference)
                    model = initialized.arms["frozen_source"]
                    classifier_before = {
                        name: dict(model.named_parameters())[name].detach().clone()
                        for name in initialized.layout.classifier_names
                    }
                    callback_optimizer_ids = []
                    callback_state_sizes = []
                    loaded = []

                    def loader(window_id):
                        loaded.append(window_id)
                        return reference_window()

                    def callback(event, _model, optimizer):
                        callback_optimizer_ids.append(id(optimizer))
                        callback_state_sizes.append((event.update, len(optimizer.state)))

                    result = transfer.train_transfer_arm(
                        model, "frozen_source", (10, 20), loader,
                        updates=3, checkpoint_updates=(0, 1, 3),
                        checkpoint_callback=callback,
                    )
                    self.assertEqual(loaded, [10, 20, 10])
                    self.assertEqual(result.visited_window_ids, (10, 20, 10))
                    self.assertEqual(result.exposure_counts, {10: 2, 20: 1})
                    self.assertEqual(result.cumulative_flow_exposure, 18)
                    self.assertEqual(callback_state_sizes[0], (0, 0))
                    self.assertGreater(callback_state_sizes[-1][1], 0)
                    self.assertEqual(len(set(callback_optimizer_ids)), 1)
                    self.assertEqual(
                        sum(parameter.numel() for group in result.optimizer.param_groups for parameter in group["params"]),
                        33,
                    )
                    self.assertTrue(any(
                        not torch.equal(classifier_before[name], dict(model.named_parameters())[name])
                        for name in initialized.layout.classifier_names
                    ))

    def test_checkpoint_callback_mutation_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            _, reference, _, _ = trained_reference(Path(directory), "heterogeneous")
            initialized = transfer.initialize_transfer_models("heterogeneous", 11, reference)

            def mutate(event, model, _optimizer):
                if event.update == 0:
                    with torch.no_grad():
                        next(model.parameters()).add_(1)

            with self.assertRaisesRegex(transfer.TransferError, "modified model"):
                transfer.train_transfer_arm(
                    initialized.arms["scratch"], "scratch", (1,), lambda _: reference_window(),
                    updates=1, checkpoint_updates=(0, 1), checkpoint_callback=mutate,
                )


class TransferEvaluationAndMetricTests(unittest.TestCase):
    def test_zero_shot_precedes_target_access_and_uses_no_calibration(self):
        with tempfile.TemporaryDirectory() as directory:
            _, reference, _, _ = trained_reference(Path(directory), "heterogeneous")
            initialized = transfer.initialize_transfer_models("heterogeneous", 11, reference)
            results = transfer.evaluate_initial_models(
                initialized, lambda: [tensor_reference()]
            )
            self.assertEqual(
                set(results), set(transfer.TRAINING_ARMS) | {"untrained_reference"}
            )
            self.assertTrue(all(
                not result["target_calibration_performed"]
                and result["selected_1pct_fpr"] is None
                for result in results.values()
            ))

            access_log = []

            def loader(window_id):
                access_log.append(window_id)
                return reference_window()

            checkpoint_log = []

            def callback(event, _model, optimizer):
                checkpoint_log.append((event.update, list(access_log), len(optimizer.state)))

            transfer.train_transfer_arm(
                initialized.arms["scratch"], "scratch", (1,), loader,
                updates=1, checkpoint_updates=(0, 1), checkpoint_callback=callback,
            )
            self.assertEqual(checkpoint_log[0], (0, [], 0))
            self.assertEqual(checkpoint_log[1][0:2], (1, [1]))

    def test_exact_raw_logit_fixed_threshold_near_zero(self):
        class FixedLogits(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("values", torch.tensor([-1e-20, 0.0]))

            def forward(self, _graph):
                return self.values

        graph = models.TensorGraph(
            {"flow": torch.zeros((2, 38), dtype=torch.float32)}, {}
        )
        labels = torch.tensor([0.0, 1.0])
        result = transfer.evaluate_transfer(
            FixedLogits(), [(graph, labels)],
            completed_updates=0, allow_target_calibration=False,
        )
        fixed = result["fixed_threshold"]
        self.assertEqual(fixed["threshold_score"], 0.0)
        self.assertEqual(fixed["confusion_matrix"], [[1, 0], [0, 1]])
        self.assertEqual(fixed["precision"], 1.0)
        self.assertEqual(fixed["recall"], 1.0)
        with self.assertRaisesRegex(transfer.TransferError, "forbidden at update zero"):
            transfer.evaluate_transfer(
                FixedLogits(), [(graph, labels)],
                completed_updates=0, allow_target_calibration=True,
            )
        calibrated = transfer.evaluate_transfer(
            FixedLogits(), [(graph, labels)],
            completed_updates=1, allow_target_calibration=True,
        )
        self.assertTrue(calibrated["target_calibration_performed"])
        self.assertIsNotNone(calibrated["selected_1pct_fpr"])

    def test_transfer_arithmetic_nonuniform_autc_and_boundaries(self):
        curves = {
            "scratch": {0: 0.4, 2: 0.5, 10: 0.7},
            "full_warm": {0: 0.6, 2: 0.65, 10: 0.75},
            "encoder_only": {0: 0.55, 2: 0.60, 10: 0.73},
            "frozen_source": {0: 0.55, 2: 0.58, 10: 0.72},
            "frozen_random": {0: 0.4, 2: 0.45, 10: 0.60},
        }
        exposures = {arm: {0: 0, 2: 12, 10: 60} for arm in curves}
        result = transfer.calculate_transfer_metrics(curves, budget=10, exposure_curves=exposures)
        self.assertAlmostEqual(result["overall_transfer"], 0.05)
        self.assertAlmostEqual(result["encoder_transfer"], 0.03)
        self.assertAlmostEqual(result["classifier_reuse_effect"], 0.02)
        self.assertAlmostEqual(result["frozen_representation_advantage"], 0.12)
        self.assertAlmostEqual(result["zero_shot_advantage"], 0.2)
        expected_autc = 0.2 * (0.2 + 0.15) / 2 + 0.8 * (0.15 + 0.05) / 2
        self.assertAlmostEqual(result["autc"], expected_autc)
        self.assertEqual(result["interpretation"], "positive")
        self.assertEqual(transfer.classify_transfer(0.001), "negligible")
        self.assertEqual(transfer.classify_transfer(-0.001), "negligible")
        self.assertEqual(transfer.classify_transfer(-0.00101), "negative")

        negative = {arm: dict(values) for arm, values in curves.items()}
        negative["full_warm"][10] = 0.69
        negative["encoder_only"][10] = 0.68
        negative_result = transfer.calculate_transfer_metrics(
            negative, budget=10, exposure_curves=exposures
        )
        self.assertAlmostEqual(negative_result["overall_transfer"], -0.01)
        self.assertEqual(negative_result["interpretation"], "negative")

        bad_exposure = {arm: dict(values) for arm, values in exposures.items()}
        bad_exposure["full_warm"][2] = 13
        with self.assertRaisesRegex(transfer.TransferError, "unmatched flow exposure"):
            transfer.calculate_transfer_metrics(curves, budget=10, exposure_curves=bad_exposure)

    def test_architecture_delta_requires_compatible_conditions(self):
        common = {
            "source_task": "A", "target_task": "B", "seed": 11, "budget": 10,
            "updates": [0, 10], "exposures": [0, 20],
        }
        heterogeneous = {**common, "overall_transfer": 0.03}
        structural = {**common, "overall_transfer": 0.01}
        self.assertAlmostEqual(
            transfer.architecture_transfer_delta(heterogeneous, structural), 0.02
        )
        structural["seed"] = 23
        with self.assertRaisesRegex(transfer.TransferError, "not condition-compatible"):
            transfer.architecture_transfer_delta(heterogeneous, structural)


if __name__ == "__main__":
    unittest.main()
