import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import graph_construct as gc
import preprocess as pp
import task_construct as tc


A = 0xC0000201  # 192.0.2.1
B = 0xC0000202  # 192.0.2.2
C = 0xC0000203  # 192.0.2.3
D = 0xC0000204  # 192.0.2.4


def reference_inputs(labels=None):
    features = np.zeros((6, 38), dtype="<f4")
    features[:, :2] = np.asarray(
        [[2, 1], [2, 1], [3, 2], [1, 3], [2, 4], [1, 1]], dtype="<f4",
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


def select_rows(inputs, indices):
    indices = np.asarray(indices, dtype=np.intp)
    return gc.GraphInputs(
        np.array(inputs.flow_features[indices], copy=True),
        np.array(inputs.record_numbers[indices], copy=True),
        np.array(inputs.src_ipv4[indices], copy=True),
        np.array(inputs.dst_ipv4[indices], copy=True),
        np.array(inputs.src_port[indices], copy=True),
        np.array(inputs.dst_port[indices], copy=True),
        np.array(inputs.protocol[indices], copy=True),
        np.array(inputs.src_port_status[indices], copy=True),
        np.array(inputs.dst_port_status[indices], copy=True),
        np.array(inputs.l7_status[indices], copy=True),
        tuple(inputs.l7_identities[int(index)] for index in indices),
        np.array(inputs.labels[indices], copy=True),
    )


def write_scoped_fixture(base, *, bad_member=False, feature_width=38):
    inputs = reference_inputs()
    processed = base / "processed"
    train = processed / "train"
    train.mkdir(parents=True)

    features = np.zeros((6, feature_width), dtype="<f4")
    if feature_width == 38:
        features[:] = inputs.flow_features
    metadata = np.zeros(6, dtype=pp.METADATA_DTYPE)
    supervision = np.zeros(6, dtype=pp.SUPERVISION_DTYPE)
    blob = bytearray()
    for index in range(6):
        metadata[index]["record_number"] = inputs.record_numbers[index]
        metadata[index]["start_ms"] = 120000 + index
        metadata[index]["end_ms"] = 120001 + index
        metadata[index]["src_ipv4"] = inputs.src_ipv4[index]
        metadata[index]["dst_ipv4"] = inputs.dst_ipv4[index]
        metadata[index]["src_port"] = inputs.src_port[index]
        metadata[index]["dst_port"] = inputs.dst_port[index]
        metadata[index]["protocol"] = inputs.protocol[index]
        metadata[index]["src_port_status"] = inputs.src_port_status[index]
        metadata[index]["dst_port_status"] = inputs.dst_port_status[index]
        metadata[index]["l7_status"] = inputs.l7_status[index]
        identity = inputs.l7_identities[index]
        if identity is not None:
            metadata[index]["l7_offset"] = len(blob)
            metadata[index]["l7_length"] = len(identity)
            blob.extend(identity)
        supervision[index]["label"] = inputs.labels[index]
        supervision[index]["attack_code"] = 3 if inputs.labels[index] else 0
    np.save(train / "features.npy", features, allow_pickle=False)
    np.save(train / "metadata.npy", metadata, allow_pickle=False)
    np.save(train / "supervision.npy", supervision, allow_pickle=False)
    np.save(train / "quality.npy", np.zeros(6, dtype=pp.QUALITY_DTYPE), allow_pickle=False)
    (train / "l7_codes.bin").write_bytes(bytes(blob))

    dataset_sha = hashlib.sha256(b"synthetic-graph-dataset").hexdigest()
    preprocessing_sha = hashlib.sha256(b"synthetic-F0-v1").hexdigest()
    file_evidence = {
        name: tc.identity_json(tc.file_identity(train / name))
        for name in (
            "features.npy", "metadata.npy", "supervision.npy", "quality.npy", "l7_codes.bin",
        )
    }
    preprocessing_canonical = {
        "completion_status": "complete",
        "partition": "train",
        "dataset": {
            "path_name": "synthetic.csv", "sha256": dataset_sha,
            "size_bytes": 1, "source_record_count": 6, "ordered_raw_schema": [],
        },
        "configuration": {
            "name": "SYNTHETIC-F0", "encoding_version": tc.F0_ENCODING_VERSION,
            "specification_fingerprint": preprocessing_sha,
            "source_code_fingerprint": hashlib.sha256(b"synthetic-source").hexdigest(),
            "encoded_feature_order": [], "duplicate_policy": "retain",
            "sort_key": ["start_ms", "record_number"],
        },
        "temporal": {"t70": 70000, "t85": 90000, "partition_policy": {}},
        "counts": {"observed_partition_records": 6},
        "storage": {},
        "quality": {},
        "supervision_mapping": {},
        "files": file_evidence,
    }
    preprocessing_wrapper = {
        "canonical": preprocessing_canonical,
        "canonical_sha256": tc.canonical_sha256(preprocessing_canonical),
        "execution": {},
    }
    (train / "manifest.json").write_bytes(tc.canonical_json_bytes(preprocessing_wrapper))

    config = base / "task-configuration"
    category = config / "DoS"
    category.mkdir(parents=True)
    windows = np.zeros(1, dtype=tc.TASK_WINDOW_DTYPE)
    windows[0] = (12, 0, 3, 3)
    members = np.zeros(6, dtype=tc.MEMBER_DTYPE)
    members["row_position"] = np.arange(6, dtype="<u4")
    members["record_number"] = inputs.record_numbers
    if bad_member:
        members[0]["record_number"] = 999
    np.save(category / "windows.npy", windows, allow_pickle=False)
    np.save(category / "members.npy", members, allow_pickle=False)
    canonical = {
        "category": "DoS",
        "files": {
            name: tc.identity_json(tc.file_identity(category / name))
            for name in ("windows.npy", "members.npy")
        },
    }
    wrapper = {"canonical": canonical, "canonical_sha256": tc.canonical_sha256(canonical)}
    (category / "manifest.json").write_bytes(tc.canonical_json_bytes(wrapper))
    task_canonical = {
        "artifact_schema": tc.TASK_SCHEMA_VERSION,
        "task_specification_fingerprint": hashlib.sha256(b"synthetic-task-v1").hexdigest(),
        "dataset": {"name": "SYNTHETIC", "sha256": dataset_sha, "source_records": 6},
        "upstream": {
            "partition": "train", "partition_records": 6,
            "preprocessing_specification_sha256": preprocessing_sha,
            "train_canonical_sha256": preprocessing_wrapper["canonical_sha256"],
            "train_manifest_sha256": tc.sha256_file(train / "manifest.json"),
            "metadata": file_evidence["metadata.npy"],
            "supervision": file_evidence["supervision.npy"],
        },
        "temporal": {}, "allocation": {}, "physical_schema": [], "accounting": {},
        "per_category": {"DoS": {"manifest": "DoS/manifest.json", "canonical_sha256": wrapper["canonical_sha256"]}},
        "inventory": [], "sequences_sha256": hashlib.sha256(b"synthetic-sequences").hexdigest(),
        "verification": {}, "completion_status": "complete",
    }
    task_wrapper = {
        "canonical": task_canonical,
        "canonical_sha256": tc.canonical_sha256(task_canonical),
        "execution": {},
    }
    (config / "manifest.json").write_bytes(tc.canonical_json_bytes(task_wrapper))
    binding = tc.VerifiedConfiguration(
        config.resolve(), task_wrapper["canonical_sha256"],
        "train", 10000, tc.UNIQUE_POLICY,
        (("DoS", wrapper["canonical_sha256"]),), tc._VERIFIED_CONFIGURATION_SEAL,
    )
    return processed, binding


def make_directory_redirect(link, target):
    target.mkdir(parents=True, exist_ok=True)
    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(target, link, target_is_directory=True)
        return
    except OSError as symlink_error:
        if os.name != "nt":
            raise unittest.SkipTest(f"directory symlink creation unavailable: {symlink_error}")
    created = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(link), str(target)],
        capture_output=True, text=True, check=False,
    )
    if created.returncode != 0:
        raise unittest.SkipTest(
            "neither directory symlinks nor Windows junctions are available: "
            + created.stderr.strip()
        )


def remove_directory_redirect(link):
    if not os.path.lexists(str(link)):
        return
    if link.is_symlink():
        link.unlink()
    else:
        os.rmdir(link)


class ReferenceGraphTests(unittest.TestCase):
    def test_complete_approved_reference_fixture(self):
        window = gc.construct_graph(reference_inputs())
        graph = window.graph
        self.assertEqual(
            dict(graph.node_counts),
            {"flow": 6, "host": 4, "host_pair": 5, "port": 5, "protocol": 3, "service": 3},
        )
        self.assertEqual(sum(graph.node_counts.values()), 26)
        self.assertEqual(graph.directed_edge_count, 76)
        self.assertEqual(len(graph.edge_index), 14)
        np.testing.assert_array_equal(graph.flow_labels, [1, 1, 1, 0, 0, 0])
        np.testing.assert_array_equal(window.record_numbers, [101, 102, 103, 104, 105, 106])
        np.testing.assert_array_equal(graph.node_features["flow"], reference_inputs().flow_features)
        for node_type in gc.NODE_TYPES[1:]:
            self.assertEqual(graph.node_features[node_type].dtype, np.dtype("<f4"))
            np.testing.assert_array_equal(
                graph.node_features[node_type],
                np.ones((graph.node_counts[node_type], 1), dtype="<f4"),
            )

        expected_destinations = {
            ("source_host", "host"): [0, 0, 0, 1, 3, 1],
            ("destination_host", "host"): [1, 1, 2, 0, 1, 1],
            ("host_pair", "host_pair"): [0, 0, 1, 2, 3, 4],
            ("source_port", "port"): [0, 0, 0, 3, 4],
            ("destination_port", "port"): [1, 1, 2, 4, 3],
            ("protocol", "protocol"): [0, 0, 0, 1, 1, 2],
            ("service", "service"): [0, 0, 1, 2],
        }
        for (relation, destination_type), expected in expected_destinations.items():
            forward = graph.edge_index[gc.forward_edge_type(relation, destination_type)]
            reverse = graph.edge_index[gc.reverse_edge_type(relation, destination_type)]
            np.testing.assert_array_equal(forward[0], np.arange(len(expected), dtype="<i8"))
            np.testing.assert_array_equal(forward[1], expected)
            np.testing.assert_array_equal(reverse, forward[[1, 0], :])
            self.assertEqual(forward.dtype, np.dtype("<i8"))
            self.assertFalse(forward.flags.writeable)
        self.assertFalse(graph.node_features["flow"].flags.writeable)
        self.assertFalse(graph.flow_labels.flags.writeable)
        self.assertFalse(window.record_numbers.flags.writeable)

    def test_deterministic_repeated_construction_and_duplicate_retention(self):
        first = gc.construct_graph(reference_inputs())
        second = gc.construct_graph(reference_inputs())
        self.assertEqual(first.graph.node_counts["flow"], 6)
        np.testing.assert_array_equal(first.graph.node_features["flow"][0], first.graph.node_features["flow"][1])
        self.assertNotEqual(int(first.record_numbers[0]), int(first.record_numbers[1]))
        for node_type in gc.NODE_TYPES:
            np.testing.assert_array_equal(first.graph.node_features[node_type], second.graph.node_features[node_type])
        for edge_type in first.graph.edge_index:
            np.testing.assert_array_equal(first.graph.edge_index[edge_type], second.graph.edge_index[edge_type])

    def test_single_flow_attack_only_graph(self):
        window = gc.construct_graph(select_rows(reference_inputs(), [0]))
        self.assertEqual(window.graph.node_counts["flow"], 1)
        self.assertEqual(window.graph.directed_edge_count, 14)
        np.testing.assert_array_equal(window.graph.flow_labels, [1])

    def test_empty_port_and_service_relations_are_preserved(self):
        graph = gc.construct_graph(select_rows(reference_inputs(), [5])).graph
        self.assertEqual(graph.node_counts["port"], 0)
        self.assertEqual(graph.node_counts["service"], 0)
        self.assertEqual(graph.directed_edge_count, 8)
        for relation, destination_type in (("source_port", "port"), ("destination_port", "port"), ("service", "service")):
            self.assertEqual(
                graph.edge_index[gc.forward_edge_type(relation, destination_type)].shape,
                (2, 0),
            )
            self.assertEqual(
                graph.edge_index[gc.reverse_edge_type(relation, destination_type)].shape,
                (2, 0),
            )

    def test_exact_l7_bytes_and_protocol_qualified_ports(self):
        inputs = select_rows(reference_inputs(), [0, 1, 2, 3])
        inputs = replace(
            inputs,
            l7_identities=(b"7", b"7.0", b"7", b"0"),
        )
        graph = gc.construct_graph(inputs).graph
        self.assertEqual(graph.node_counts["service"], 3)
        service = graph.edge_index[gc.forward_edge_type("service", "service")]
        np.testing.assert_array_equal(service[1], [0, 1, 0, 2])
        self.assertEqual(graph.node_counts["port"], 5)
        source_ports = graph.edge_index[gc.forward_edge_type("source_port", "port")]
        destination_ports = graph.edge_index[gc.forward_edge_type("destination_port", "port")]
        np.testing.assert_array_equal(source_ports[1], [0, 0, 0, 3])
        np.testing.assert_array_equal(destination_ports[1], [1, 1, 2, 4])

    def test_labels_do_not_change_structure_or_predictive_features(self):
        first = gc.construct_graph(reference_inputs())
        second = gc.construct_graph(reference_inputs([0, 0, 0, 1, 1, 1]))
        for node_type in gc.NODE_TYPES:
            np.testing.assert_array_equal(first.graph.node_features[node_type], second.graph.node_features[node_type])
        for edge_type in first.graph.edge_index:
            np.testing.assert_array_equal(first.graph.edge_index[edge_type], second.graph.edge_index[edge_type])
        self.assertFalse(np.array_equal(first.graph.flow_labels, second.graph.flow_labels))


class ValidationAndLoadingTests(unittest.TestCase):
    def test_invalid_or_inconsistent_inputs_fail_closed(self):
        base = reference_inputs()
        invalid_cases = {
            "feature-width": replace(base, flow_features=np.zeros((6, 37), dtype="<f4")),
            "nonfinite": replace(base, flow_features=np.full((6, 38), np.nan, dtype="<f4")),
            "misaligned": replace(base, labels=np.ones(5, dtype="u1")),
            "nonbinary-label": replace(base, labels=np.asarray([1, 1, 2, 0, 0, 0], dtype="u1")),
            "duplicate-id": replace(base, record_numbers=np.asarray([101, 101, 103, 104, 105, 106], dtype="<u8")),
            "missing-tcp-port": replace(base, src_port_status=np.asarray([1, 0, 0, 0, 0, 1], dtype="u1")),
            "missing-valid-l7": replace(base, l7_identities=(None, b"7", b"91.5", b"0", None, None)),
            "identity-for-missing-l7": replace(base, l7_identities=(b"7", b"7", b"91.5", b"0", b"unknown", None)),
        }
        for name, inputs in invalid_cases.items():
            with self.subTest(name=name), self.assertRaises(gc.GraphInputError):
                gc.construct_graph(inputs)

    def test_task_scoped_loading_and_unauthorized_window_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            processed, binding = write_scoped_fixture(Path(directory))
            with gc.TaskScopedGraphLoader(binding, "DoS", processed) as loader:
                loaded = loader.load_graph(12)
                expected = gc.construct_graph(reference_inputs())
                np.testing.assert_array_equal(loaded.record_numbers, expected.record_numbers)
                for node_type in gc.NODE_TYPES:
                    np.testing.assert_array_equal(
                        loaded.graph.node_features[node_type], expected.graph.node_features[node_type],
                    )
                for edge_type in expected.graph.edge_index:
                    np.testing.assert_array_equal(
                        loaded.graph.edge_index[edge_type], expected.graph.edge_index[edge_type],
                    )
                with self.assertRaises(gc.GraphAccessError):
                    loader.load_graph(13)

    def test_task_scoped_loader_rejects_alignment_and_schema_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            processed, binding = write_scoped_fixture(Path(directory), bad_member=True)
            with gc.TaskScopedGraphLoader(binding, "DoS", processed) as loader:
                with self.assertRaisesRegex(gc.GraphAccessError, "misaligned"):
                    loader.load_graph(12)
        with tempfile.TemporaryDirectory() as directory:
            processed, binding = write_scoped_fixture(Path(directory), feature_width=37)
            with self.assertRaisesRegex(gc.GraphAccessError, "feature schema"):
                gc.TaskScopedGraphLoader(binding, "DoS", processed)

    def test_task_scoped_loader_rejects_substituted_features_and_labels(self):
        substitutions = ("features.npy", "supervision.npy")
        for filename in substitutions:
            with self.subTest(filename=filename), tempfile.TemporaryDirectory() as directory:
                processed, binding = write_scoped_fixture(Path(directory))
                path = processed / "train" / filename
                array = np.load(path, allow_pickle=False)
                replacement = np.array(array, copy=True)
                if filename == "features.npy":
                    replacement[0, 0] += np.float32(1.0)
                else:
                    replacement[0]["label"] = np.uint8(0)
                np.save(path, replacement, allow_pickle=False)
                with self.assertRaisesRegex(gc.GraphAccessError, "identity mismatch"):
                    gc.TaskScopedGraphLoader(binding, "DoS", processed)

    def test_coherently_rehashed_substitute_remains_unbound(self):
        with tempfile.TemporaryDirectory() as directory:
            processed, binding = write_scoped_fixture(Path(directory))
            train = processed / "train"
            features_path = train / "features.npy"
            features = np.load(features_path, allow_pickle=False)
            replacement = np.array(features, copy=True)
            replacement[0, 0] += np.float32(1.0)
            np.save(features_path, replacement, allow_pickle=False)

            manifest_path = train / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["canonical"]["files"]["features.npy"] = tc.identity_json(
                tc.file_identity(features_path)
            )
            manifest["canonical_sha256"] = tc.canonical_sha256(manifest["canonical"])
            manifest_path.write_bytes(tc.canonical_json_bytes(manifest))
            with self.assertRaisesRegex(gc.GraphAccessError, "manifest physical identity"):
                gc.TaskScopedGraphLoader(binding, "DoS", processed)

    def test_redirected_processed_parent_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            processed, binding = write_scoped_fixture(base / "real")
            redirected = base / "redirected-processed"
            make_directory_redirect(redirected, processed)
            try:
                with self.assertRaisesRegex(gc.GraphAccessError, "redirected"):
                    gc.TaskScopedGraphLoader(binding, "DoS", redirected)
            finally:
                remove_directory_redirect(redirected)


if __name__ == "__main__":
    unittest.main()
