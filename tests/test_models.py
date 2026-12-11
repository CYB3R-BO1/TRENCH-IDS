import csv
import hashlib
import json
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
import task_construct as tc
import train
import validation


A = 0xC0000201
B = 0xC0000202
C = 0xC0000203
D = 0xC0000204


def reference_inputs(labels=None):
    features = np.zeros((6, 38), dtype="<f4")
    features[:, :2] = np.asarray(
        [[2, 1], [2, 1], [3, 2], [1, 3], [2, 4], [1, 1]], dtype="<f4"
    )
    valid = int(pp.Status.VALID)
    missing = int(pp.Status.MISSING)
    return gc.GraphInputs(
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


def tensor_reference(labels=None):
    graph = gc.construct_graph(reference_inputs(labels)).graph
    return train.graph_to_tensors(graph)


def row_with(**changes):
    values = {name: "0" for name in pp.RAW_SCHEMA}
    values.update({
        "FLOW_START_MILLISECONDS": "10000", "FLOW_END_MILLISECONDS": "10010",
        "IPV4_SRC_ADDR": "192.0.2.1", "L4_SRC_PORT": "12345",
        "IPV4_DST_ADDR": "198.51.100.2", "L4_DST_PORT": "443",
        "PROTOCOL": "6", "L7_PROTO": "7.5", "IN_BYTES": "100", "IN_PKTS": "2",
        "OUT_BYTES": "50", "OUT_PKTS": "1", "TCP_FLAGS": "24",
        "CLIENT_TCP_FLAGS": "24", "SERVER_TCP_FLAGS": "16",
        "FLOW_DURATION_MILLISECONDS": "10", "DURATION_IN": "10", "DURATION_OUT": "9",
        "LONGEST_FLOW_PKT": "100", "SHORTEST_FLOW_PKT": "40",
        "MIN_IP_PKT_LEN": "40", "MAX_IP_PKT_LEN": "100",
        "RETRANSMITTED_IN_BYTES": "0", "RETRANSMITTED_IN_PKTS": "0",
        "RETRANSMITTED_OUT_BYTES": "0", "RETRANSMITTED_OUT_PKTS": "0",
        "TCP_WIN_MAX_IN": "1024", "TCP_WIN_MAX_OUT": "2048",
        "SRC_TO_DST_IAT_MIN": "0", "SRC_TO_DST_IAT_MAX": "10",
        "SRC_TO_DST_IAT_AVG": "5", "SRC_TO_DST_IAT_STDDEV": "1",
        "DST_TO_SRC_IAT_MIN": "0", "DST_TO_SRC_IAT_MAX": "9",
        "DST_TO_SRC_IAT_AVG": "4", "DST_TO_SRC_IAT_STDDEV": "1",
        "Label": "0", "Attack": "Benign",
    })
    values.update({key: str(value) for key, value in changes.items()})
    return [values[name] for name in pp.RAW_SCHEMA]


def synthetic_spec(dataset, rows, *, t70=1000, t85=100000):
    strict = {name: 0 for name in pp.PARTITIONS}
    historical = {name: 0 for name in pp.PARTITIONS}
    categories = {
        partition: {category: 0 for category in pp.SUPERVISION_CODES}
        for partition in pp.PARTITIONS
    }
    exclusions = 0
    for row in rows:
        start = int(row[pp.RAW_INDEX["FLOW_START_MILLISECONDS"]])
        end = int(row[pp.RAW_INDEX["FLOW_END_MILLISECONDS"]])
        local = pp.DatasetSpec("", 0, 0, {}, {}, {}, 0, 0, t70=t70, t85=t85)
        historical[pp.historical_partition(start, local)] += 1
        partition = pp.strict_partition(start, end, local)
        if partition in pp.PARTITIONS:
            strict[partition] += 1
            categories[partition][row[pp.RAW_INDEX["Attack"]]] += 1
        else:
            exclusions += 1
    return pp.DatasetSpec(
        pp.sha256_file(dataset), dataset.stat().st_size, len(rows), strict, historical,
        categories, exclusions, 0, t70=t70, t85=t85,
        name="synthetic-validation", encoding_version="F0-test",
    )


def write_validation_rows(base, rows, *, authorized_categories=("Exploits",)):
    dataset = base / "validation.csv"
    with dataset.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(pp.RAW_SCHEMA)
        writer.writerows(rows)
    spec = synthetic_spec(dataset, rows)
    root = base / "validation-root"
    pp.prepare_partition(dataset, "validation", root, spec=spec, chunk_size=3)
    manifest_hash = pp.sha256_file(root / "validation" / "manifest.json")
    authorization = validation.ValidationAuthorization(
        spec, manifest_hash, tuple(authorized_categories)
    )
    return root, authorization


def write_validation_fixture(base):
    rows = []
    for index, category in enumerate(tc.PRIMARY_CATEGORIES, start=1):
        start = index * 10000
        rows.append(row_with(
            FLOW_START_MILLISECONDS=start, FLOW_END_MILLISECONDS=start + 10,
            Label=0, Attack="Benign", IPV4_SRC_ADDR=f"192.0.2.{index}",
        ))
        rows.append(row_with(
            FLOW_START_MILLISECONDS=start + 1, FLOW_END_MILLISECONDS=start + 11,
            Label=1, Attack=category, IPV4_SRC_ADDR=f"198.51.100.{index}",
        ))
    return write_validation_rows(base, rows)


def write_competing_validation_fixture(base):
    windows = (
        (1, ("DoS", "Exploits")),
        (2, ("DoS", "Fuzzers")),
        (3, ("Exploits", "Fuzzers")),
        (4, ("Generic", "Reconnaissance")),
        (5, ("Generic", "Reconnaissance")),
    )
    rows = []
    for window_id, attacks in windows:
        start = window_id * 10000
        rows.append(row_with(
            FLOW_START_MILLISECONDS=start, FLOW_END_MILLISECONDS=start + 10,
            Label=0, Attack="Benign",
        ))
        for category in attacks:
            rows.append(row_with(
                FLOW_START_MILLISECONDS=start, FLOW_END_MILLISECONDS=start + 10,
                Label=1, Attack=category,
            ))
    return write_validation_rows(
        base, rows, authorized_categories=tc.PRIMARY_CATEGORIES
    )


def brute_threshold(labels, scores, fpr_cap):
    labels = np.asarray(labels, dtype="u1")
    scores = np.asarray(scores, dtype=np.float64)
    positives = int(np.count_nonzero(labels == 1))
    negatives = int(np.count_nonzero(labels == 0))
    if positives == 0 or negatives == 0:
        return None
    candidates = np.r_[np.nextafter(scores.max(), np.inf), np.unique(scores)[::-1]]
    feasible = []
    for threshold in candidates:
        detected = scores >= threshold
        recall = np.count_nonzero(detected & (labels == 1)) / positives
        fpr = np.count_nonzero(detected & (labels == 0)) / negatives
        if fpr <= fpr_cap:
            feasible.append((float(recall), float(fpr), float(threshold), int(detected.sum())))
    return max(feasible, key=lambda item: (item[0], -item[1], item[2]))


def rehash_validation(root):
    manifest_path = root / "validation" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for name in manifest["canonical"]["files"]:
        manifest["canonical"]["files"][name] = pp._file_evidence(root / "validation" / name)
    manifest["canonical_sha256"] = pp.sha256_canonical(manifest["canonical"])
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    root_manifest_path = root / "manifest.json"
    root_manifest = json.loads(root_manifest_path.read_text(encoding="utf-8"))
    root_manifest["prepared"]["validation"]["manifest_sha256"] = pp.sha256_file(manifest_path)
    root_manifest_path.write_text(json.dumps(root_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


class ModelArchitectureTests(unittest.TestCase):
    def test_parameter_counts_and_comparable_common_initialization(self):
        built = {name: train.create_model(name, seed=11) for name in models.MODEL_TYPES}
        self.assertEqual(
            {name: models.trainable_parameter_count(model) for name, model in built.items()},
            dict(models.EXPECTED_PARAMETER_COUNTS),
        )
        for candidate in built.values():
            self.assertTrue(torch.equal(built["flat"].flow_encoder.weight, candidate.flow_encoder.weight))
            self.assertTrue(torch.equal(built["flat"].classifier.weight, candidate.classifier.weight))

    def test_shapes_finite_backward_and_single_flow(self):
        graph, labels = tensor_reference()
        for name in models.MODEL_TYPES:
            with self.subTest(name=name):
                model = train.create_model(name)
                logits = model(graph)
                self.assertEqual(tuple(logits.shape), (6,))
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
                loss.backward()
                self.assertTrue(torch.isfinite(logits).all())
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(all(
                    parameter.grad is not None and torch.isfinite(parameter.grad).all()
                    for parameter in model.parameters()
                ))
        one = gc.construct_graph(gc.GraphInputs(*[
            value[:1] if isinstance(value, np.ndarray) else value[:1]
            for value in reference_inputs().__dict__.values()
        ])).graph
        one_graph, _ = train.graph_to_tensors(one)
        self.assertEqual(tuple(train.create_model("heterogeneous")(one_graph).shape), (1,))

    def test_manual_relation_aggregation_role_separation_and_missing_zero(self):
        graph, _ = tensor_reference()
        embeddings = torch.zeros((6, 32), dtype=torch.float32)
        embeddings[:, 0] = torch.tensor([2, 2, 3, 1, 2, 1], dtype=torch.float32)
        branch = models.RelationBranch()
        with torch.no_grad():
            branch.projection.weight.zero_()
            branch.projection.bias.zero_()
            branch.projection.weight[0, 0] = 1.0
        source = branch(graph, embeddings, "source_host", "host")
        destination = branch(graph, embeddings, "destination_host", "host")
        np.testing.assert_allclose(source[:, 0].detach().numpy(), [7 / 3, 7 / 3, 7 / 3, 1, 2, 1])
        np.testing.assert_allclose(destination[:, 0].detach().numpy(), [7 / 4, 7 / 4, 3, 1, 7 / 4, 7 / 4])
        service = branch(graph, embeddings, "service", "service")
        self.assertTrue(torch.equal(service[4:], torch.zeros((2, 32))))
        empty_inputs = reference_inputs()
        empty_inputs = gc.GraphInputs(
            *list(empty_inputs.__dict__.values())[:9],
            np.full(6, int(pp.Status.MISSING), dtype="u1"), (None,) * 6,
            empty_inputs.labels,
        )
        empty_graph, _ = train.graph_to_tensors(gc.construct_graph(empty_inputs).graph)
        self.assertTrue(torch.equal(branch(empty_graph, embeddings, "service", "service"), torch.zeros((6, 32))))

    def test_fixed_structural_statistics_have_no_learned_dependency(self):
        graph, _ = tensor_reference()
        statistics, available = models.StructuralRelationBranch.fixed_statistics(
            graph, "source_host", "host"
        )
        expected = torch.tensor([(2 + 2 + 3) / 3, (2 + 2 + 3) / 3, (2 + 2 + 3) / 3, 1, 2, 1])
        self.assertTrue(torch.allclose(statistics[:, 0], expected))
        self.assertTrue(torch.allclose(statistics[:3, -1], torch.full((3,), math.log1p(3))))
        self.assertTrue(available.all())
        branch = models.StructuralRelationBranch()
        before = statistics.clone()
        with torch.no_grad():
            branch.projection.weight.uniform_(-100, 100)
        after, _ = branch.fixed_statistics(graph, "source_host", "host")
        self.assertTrue(torch.equal(before, after))

    def test_label_invariance_and_numpy_copy_isolation(self):
        graph_a, _ = tensor_reference([1, 1, 1, 0, 0, 0])
        graph_b, _ = tensor_reference([0, 0, 0, 1, 1, 1])
        model = train.create_model("heterogeneous")
        self.assertTrue(torch.equal(model(graph_a), model(graph_b)))
        source = gc.construct_graph(reference_inputs()).graph
        tensor_graph, _ = train.graph_to_tensors(source)
        tensor_graph.flow_features[0, 0] = 999
        self.assertNotEqual(float(source.node_features["flow"][0, 0]), 999)


class TrainingAndMetricsTests(unittest.TestCase):
    def test_optimizer_update_traversal_and_small_learnable_fixture(self):
        features = np.zeros((8, 38), dtype="<f4")
        features[:4, 0] = 0
        features[4:, 0] = 10
        tensor_graph = models.TensorGraph(
            {"flow": torch.from_numpy(features)}, {},
        )
        labels = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.float32)
        model = train.create_model("flat", seed=11)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        initial = torch.nn.functional.binary_cross_entropy_with_logits(model(tensor_graph), labels).item()
        first = train.one_optimizer_update(model, optimizer, tensor_graph, labels)
        self.assertTrue(math.isfinite(first))
        result = train.fixed_budget_training(model, [(tensor_graph, labels), (tensor_graph, labels)], updates=40, learning_rate=0.01)
        final = torch.nn.functional.binary_cross_entropy_with_logits(model(tensor_graph), labels).item()
        self.assertLess(final, initial)
        self.assertEqual(result["graph_indices"], [index % 2 for index in range(40)])

    def test_lazy_loading_exposure_and_checkpoint_optimizer_continuity(self):
        loaded_ids = []

        def loader(window_id):
            loaded_ids.append(window_id)
            labels = [1, 1, 1, 0, 0, 0] if window_id == 10 else [0, 0, 0, 1, 1, 1]
            return gc.construct_graph(reference_inputs(labels))

        evaluation_graph, evaluation_labels = tensor_reference()
        optimizer_ids = []
        optimizer_steps = []

        def checkpoint(update, model, optimizer):
            optimizer_ids.append(id(optimizer))
            steps = [int(state["step"]) for state in optimizer.state.values() if "step" in state]
            optimizer_steps.append(max(steps, default=0))
            before = {name: value.clone() for name, value in model.state_dict().items()}
            train.predict_graphs(model, [(evaluation_graph, evaluation_labels)])
            self.assertTrue(all(
                torch.equal(before[name], value) for name, value in model.state_dict().items()
            ))

        model = train.create_model("flat", seed=11)
        result = train.fixed_budget_training(
            model,
            updates=5,
            window_ids=(10, 20),
            graph_loader=loader,
            checkpoint_updates=(0, 2, 5),
            checkpoint_callback=checkpoint,
        )
        self.assertEqual(loaded_ids, [10, 20, 10, 20, 10])
        self.assertEqual(result["window_ids"], loaded_ids)
        self.assertEqual(result["exposure_counts"], {10: 3, 20: 2})
        self.assertEqual(result["checkpoint_updates"], [0, 2, 5])
        self.assertEqual(len(set(optimizer_ids)), 1)
        self.assertEqual(optimizer_steps, [0, 2, 5])

    def test_evaluation_no_gradients_or_updates(self):
        graph, labels = tensor_reference()
        model = train.create_model("flat")
        before = {name: value.clone() for name, value in model.state_dict().items()}
        metrics = train.evaluate_model(model, [(graph, labels)])
        self.assertEqual(metrics["attack_count"], 3)
        self.assertTrue(all(torch.equal(before[name], value) for name, value in model.state_dict().items()))
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))

    def test_metrics_threshold_ties_and_missing_support(self):
        labels = np.asarray([1, 0, 1, 0], dtype="u1")
        scores = np.asarray([0.9, 0.8, 0.8, 0.1])
        metrics = validation.binary_metrics(labels, scores, threshold=0.5)
        self.assertAlmostEqual(metrics["average_precision"], 5 / 6)
        self.assertAlmostEqual(metrics["auroc"], 0.875)
        self.assertEqual(metrics["confusion_matrix"], [[1, 1], [0, 2]])
        selected = validation.select_threshold(labels, scores, fpr_cap=0.0)
        self.assertEqual(selected["threshold"], 0.9)
        self.assertEqual(selected["recall"], 0.5)
        no_detection = validation.select_threshold(
            np.asarray([1, 0, 0], dtype="u1"), np.asarray([0.1, 0.2, 0.3]), fpr_cap=0.0,
        )
        self.assertEqual(no_detection["detections"], 0)
        self.assertGreater(no_detection["threshold"], 0.3)
        no_positive = validation.binary_metrics(np.zeros(3, dtype="u1"), np.asarray([0.1, 0.2, 0.3]))
        self.assertIsNone(no_positive["average_precision"])
        self.assertIsNone(no_positive["auroc"])
        self.assertFalse(no_positive["support_complete"])

    def test_logit_ranking_avoids_sigmoid_saturation(self):
        labels = np.asarray([0, 1], dtype="u1")
        logits = np.asarray([40.0, 50.0], dtype=np.float64)
        self.assertEqual(validation._stable_sigmoid(logits).tolist(), [1.0, 1.0])
        metrics = validation.binary_metrics(
            labels, logits, threshold=0.5, score_scale="logit"
        )
        self.assertEqual(metrics["average_precision"], 1.0)
        self.assertEqual(metrics["auroc"], 1.0)
        self.assertEqual(metrics["threshold_score"], 0.0)
        self.assertEqual(metrics["score_scale"], "logit")

    def test_optimized_threshold_matches_brute_force_with_ties(self):
        generator = np.random.default_rng(20261210)
        for size in range(2, 40):
            for _ in range(8):
                labels = generator.integers(0, 2, size=size, dtype=np.uint8)
                labels[0], labels[1] = 0, 1
                scores = generator.integers(-4, 5, size=size).astype(np.float64)
                cap = float(generator.choice([0.0, 0.01, 0.25, 0.5, 1.0]))
                expected = brute_threshold(labels, scores, cap)
                actual = validation.select_threshold(
                    labels, scores, fpr_cap=cap, score_scale="logit"
                )
                self.assertEqual(
                    (actual["recall"], actual["false_positive_rate"],
                     actual["threshold"], actual["detections"]),
                    expected,
                )

    def test_checkpoint_roundtrip_reproduces_predictions(self):
        graph, labels = tensor_reference()
        model = train.create_model("host")
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        train.one_optimizer_update(model, optimizer, graph, labels)
        expected = model(graph).detach().clone()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            train.save_checkpoint(path, model, optimizer, 1, model_name="host", seed=11)
            restored = train.create_model("host", seed=99)
            restored_optimizer = torch.optim.Adam(restored.parameters(), lr=0.001)
            metadata = train.load_checkpoint(path, restored, restored_optimizer)
            self.assertEqual(metadata, {"model_name": "host", "seed": 11, "update": 1})
            self.assertTrue(torch.equal(expected, restored(graph).detach()))


class ValidationAdapterTests(unittest.TestCase):
    def test_validation_identity_temporal_membership_and_authorization(self):
        with tempfile.TemporaryDirectory() as directory:
            root, authorization = write_validation_fixture(Path(directory))
            with validation.ValidationGraphAdapter(root, authorization) as adapter:
                windows = adapter.task_windows()
                self.assertEqual(windows.size, 1)
                window = adapter.load_graph(int(windows[0]["window_id"]))
                self.assertEqual(window.graph.flow_labels.tolist(), [0, 1])
                self.assertEqual(window.graph.node_features["flow"].shape, (2, 38))
                with self.assertRaises(validation.ValidationError):
                    adapter.load_graph(999999)
            with self.assertRaises(validation.ValidationError):
                validation.ValidationGraphAdapter(root, authorization, category="DoS")

    def test_substituted_artifacts_and_test_partition_are_rejected(self):
        for target in ("features.npy", "supervision.npy"):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as directory:
                root, authorization = write_validation_fixture(Path(directory))
                path = root / "validation" / target
                array = np.load(path, mmap_mode="r+", allow_pickle=False)
                if target == "features.npy":
                    array[0, 0] += 1
                else:
                    array[0]["label"] = 1
                array.flush()
                array._mmap.close()
                rehash_validation(root)
                with self.assertRaisesRegex(validation.ValidationError, "manifest identity"):
                    validation.ValidationGraphAdapter(root, authorization)
        with tempfile.TemporaryDirectory() as directory:
            root, authorization = write_validation_fixture(Path(directory))
            (root / "test").mkdir()
            with self.assertRaisesRegex(validation.ValidationError, "unauthorized partition"):
                validation.ValidationGraphAdapter(root, authorization)

    def test_temporal_mismatch_rejected_after_consistent_rehash(self):
        with tempfile.TemporaryDirectory() as directory:
            root, authorization = write_validation_fixture(Path(directory))
            path = root / "validation" / "metadata.npy"
            array = np.load(path, mmap_mode="r+", allow_pickle=False)
            array[0]["start_ms"] = 1
            array[0]["end_ms"] = 2
            array.flush()
            array._mmap.close()
            rehash_validation(root)
            new_authorization = validation.ValidationAuthorization(
                authorization.dataset_spec,
                pp.sha256_file(root / "validation" / "manifest.json"),
            )
            with self.assertRaisesRegex(validation.ValidationError, "temporal"):
                validation.ValidationGraphAdapter(root, new_authorization)

    def test_canonical_ordering_is_required_before_window_inventory(self):
        with tempfile.TemporaryDirectory() as directory:
            root, authorization = write_validation_fixture(Path(directory))
            for filename in ("features.npy", "metadata.npy", "supervision.npy", "quality.npy"):
                path = root / "validation" / filename
                array = np.load(path, mmap_mode="r+", allow_pickle=False)
                pair = np.array(array[:2], copy=True)
                array[0] = pair[1]
                array[1] = pair[0]
                array.flush()
                array._mmap.close()
            rehash_validation(root)
            reordered_authorization = validation.ValidationAuthorization(
                authorization.dataset_spec,
                pp.sha256_file(root / "validation" / "manifest.json"),
            )
            with self.assertRaisesRegex(validation.ValidationError, "canonically ordered"):
                validation.ValidationGraphAdapter(root, reordered_authorization)

    def test_competing_category_ownership_and_exact_benign_conservation(self):
        expected = {
            "DoS": {1: [1, 2], 2: [5]},
            "Exploits": {1: [3], 3: [7, 8]},
            "Fuzzers": {2: [4, 6], 3: [9]},
            "Generic": {4: [10, 11], 5: [14]},
            "Reconnaissance": {4: [12], 5: [13, 15]},
        }
        with tempfile.TemporaryDirectory() as directory:
            root, authorization = write_competing_validation_fixture(Path(directory))
            observed_benign = []
            for category, expected_windows in expected.items():
                with validation.ValidationGraphAdapter(root, authorization, category) as adapter:
                    self.assertEqual(
                        adapter.task_windows()["window_id"].tolist(),
                        list(expected_windows),
                    )
                    for window_id, record_numbers in expected_windows.items():
                        graph_window = adapter.load_graph(window_id)
                        self.assertEqual(graph_window.record_numbers.tolist(), record_numbers)
                        observed_benign.extend(
                            int(record_number)
                            for record_number, label in zip(
                                graph_window.record_numbers, graph_window.graph.flow_labels
                            )
                            if int(label) == 0
                        )
            self.assertEqual(sorted(observed_benign), [1, 4, 7, 10, 13])
            self.assertEqual(len(observed_benign), len(set(observed_benign)))


if __name__ == "__main__":
    unittest.main()
