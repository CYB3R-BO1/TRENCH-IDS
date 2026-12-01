import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from dataclasses import replace
from fractions import Fraction
from itertools import permutations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import task_construct as tc


def complete_records():
    layout = {
        0: {"DoS": [1], "Exploits": [2], "Benign": [3, 4], "Backdoor": [5]},
        1: {"DoS": [6], "Fuzzers": [7, 8], "Benign": [9]},
        2: {"Exploits": [10], "Fuzzers": [11], "Benign": [12, 13]},
        3: {"DoS": [14, 15], "Exploits": [16], "Benign": [17]},
        4: {"Exploits": [18]}, 5: {"Benign": [19, 20]},
        6: {"Backdoor": [21], "Benign": [22]},
    }
    records = []
    for window_id, groups in layout.items():
        for category, ids in groups.items():
            for record_id in ids:
                start = end = window_id * 10000 + record_id
                if record_id == 1:
                    start, end = 9999, 10001
                elif record_id == 6:
                    start = end = 10000
                records.append((record_id, category, start, end))
    return records


def complete_raw_records():
    """Approved fixture before strict temporal routing (records 23/24 included)."""
    return complete_records() + [
        (23, "DoS", 69999, 70000),
        (24, "Fuzzers", 70000, 70000),
    ]


def negative_records():
    records = []
    for record_id, category, window in [(1, "A", 0), (2, "B", 0), (13, "A", 1), (14, "C", 1)]:
        records.append((record_id, category, window * 10000 + record_id, window * 10000 + record_id))
    for record_id in range(3, 13):
        records.append((record_id, "Benign", record_id, record_id))
    for record_id in range(15, 25):
        records.append((record_id, "Benign", 10000 + record_id, 10000 + record_id))
    return records


def write_processed(
    base: Path, records=None, *, eligible=("DoS", "Exploits", "Fuzzers"),
    category_names=tc.CATEGORY_NAMES, t70=70000, t85=90000,
):
    if records is None:
        records = [row for row in complete_raw_records() if 0 <= row[2] <= row[3] < t70]
    else:
        records = list(records)
    records.sort(key=lambda row: (row[2], row[0]))
    root = base / "processed"
    train = root / "train"
    train.mkdir(parents=True)
    mapping = {name: code for code, name in enumerate(category_names)}
    metadata = np.zeros(len(records), dtype=tc.METADATA_DTYPE)
    supervision = np.zeros(len(records), dtype=tc.SUPERVISION_DTYPE)
    for i, (record_id, category, start, end) in enumerate(records):
        metadata[i]["record_number"] = record_id
        metadata[i]["start_ms"] = start
        metadata[i]["end_ms"] = end
        metadata[i]["src_ipv4"] = 0xC0000201 + (record_id % 10)
        metadata[i]["dst_ipv4"] = 0xC6336401 + (record_id % 10)
        code = mapping[category]
        supervision[i] = (0 if code == 0 else 1, code)
    np.save(train / "metadata.npy", metadata, allow_pickle=False)
    np.save(train / "supervision.npy", supervision, allow_pickle=False)
    dataset_sha = hashlib.sha256(b"synthetic-task-fixture").hexdigest()
    preprocessing_sha = hashlib.sha256(b"synthetic-F0-spec").hexdigest()
    counts = {name: int(np.count_nonzero(supervision["attack_code"] == code)) for code, name in enumerate(category_names)}
    canonical = {
        "partition": "train",
        "configuration": {"encoding_version": tc.F0_ENCODING_VERSION, "specification_fingerprint": preprocessing_sha},
        "dataset": {"name": "SYNTHETIC-UNSW", "sha256": dataset_sha, "source_record_count": max(24, max(r[0] for r in records))},
        "counts": {"observed_partition_records": len(records)},
    }
    wrapper = {"canonical": canonical, "canonical_sha256": tc.canonical_sha256(canonical)}
    (train / "manifest.json").write_bytes(tc.canonical_json_bytes(wrapper))
    train_sha = tc.sha256_file(train / "manifest.json")
    exclusions = {"synthetic": True, "excluded": []}
    (root / "temporal_exclusions.json").write_bytes(tc.canonical_json_bytes(exclusions))
    exclusions_identity = tc.file_identity(root / "temporal_exclusions.json")
    root_manifest = {
        "dataset": {"name": "SYNTHETIC-UNSW", "sha256": dataset_sha},
        "encoding_version": tc.F0_ENCODING_VERSION,
        "prepared": {"train": {"manifest_sha256": train_sha, "status": "prepared"}},
        "deferred": ["validation", "test"],
        "temporal_exclusions": tc.identity_json(exclusions_identity),
        "partition_manifest_authority": tc.PARTITION_MANIFEST_AUTHORITY,
    }
    (root / "manifest.json").write_bytes(tc.canonical_json_bytes(root_manifest))
    spec = tc.TaskSpec(
        dataset_name="SYNTHETIC-UNSW", dataset_sha256=dataset_sha,
        source_records=canonical["dataset"]["source_record_count"], partition_records=len(records),
        category_counts=counts, preprocessing_specification_sha256=preprocessing_sha,
        train_canonical_sha256=wrapper["canonical_sha256"], train_manifest_sha256=train_sha,
        metadata=tc.file_identity(train / "metadata.npy"), supervision=tc.file_identity(train / "supervision.npy"),
        temporal_exclusions=exclusions_identity,
        t70=t70, t85=t85, category_names=tuple(category_names), eligible_categories=tuple(eligible),
        directional_contrasts=tuple(x for x in tc.PRODUCTION_CONTRASTS if x[1] in eligible and x[2] in eligible),
        production=False,
    )
    return root, spec, metadata, supervision


def refresh_input_identities(root: Path, spec: tc.TaskSpec):
    return replace(
        spec,
        metadata=tc.file_identity(root / "train" / "metadata.npy"),
        supervision=tc.file_identity(root / "train" / "supervision.npy"),
    )


def config_path(output: Path, allocation=tc.UNIQUE_POLICY, window_ms=10000):
    return tc.configuration_path(output, "train", window_ms, allocation)


def refresh_output_manifests(config: Path):
    category_hashes = {}
    for directory in sorted(p for p in config.iterdir() if p.is_dir()):
        path = directory / "manifest.json"
        value = json.loads(path.read_text(encoding="utf-8"))
        canonical = value["canonical"]
        for filename in ("members.npy", "windows.npy"):
            array = np.load(directory / filename, allow_pickle=False)
            canonical["files"][filename] = tc.identity_json(tc.file_identity(directory / filename))
            canonical["arrays"][filename] = tc._array_schema(array)
        value["canonical_sha256"] = tc.canonical_sha256(canonical)
        path.write_bytes(tc.canonical_json_bytes(value))
        category_hashes[directory.name] = value["canonical_sha256"]
    sequences_path = config / "sequences.json"
    sequences = json.loads(sequences_path.read_text(encoding="utf-8"))
    for reference in sequences["task_manifest_references"]:
        reference["canonical_sha256"] = category_hashes[reference["category"]]
    sequences_path.write_bytes(tc.canonical_json_bytes(sequences))
    manifest_path = config / "manifest.json"
    value = json.loads(manifest_path.read_text(encoding="utf-8"))
    canonical = value["canonical"]
    for category in canonical["allocation"]["eligible_categories"]:
        canonical["per_category"][category]["canonical_sha256"] = category_hashes[category]
    canonical["sequences_sha256"] = tc.sha256_file(config / "sequences.json")
    canonical["inventory"] = tc._relative_inventory(config, {"manifest.json"})
    value["canonical_sha256"] = tc.canonical_sha256(canonical)
    manifest_path.write_bytes(tc.canonical_json_bytes(value))


def assert_transitive_manifest_consistency(testcase: unittest.TestCase, config: Path):
    manifest = json.loads((config / "manifest.json").read_text(encoding="utf-8"))
    canonical = manifest["canonical"]
    testcase.assertEqual(manifest["canonical_sha256"], tc.canonical_sha256(canonical))
    testcase.assertEqual(canonical["inventory"], tc._relative_inventory(config, {"manifest.json"}))
    sequences_path = config / "sequences.json"
    testcase.assertEqual(canonical["sequences_sha256"], tc.sha256_file(sequences_path))
    sequences = json.loads(sequences_path.read_text(encoding="utf-8"))
    sequence_refs = {entry["category"]: entry["canonical_sha256"] for entry in sequences["task_manifest_references"]}
    for category in canonical["allocation"]["eligible_categories"]:
        category_manifest = json.loads((config / category / "manifest.json").read_text(encoding="utf-8"))
        testcase.assertEqual(category_manifest["canonical_sha256"], tc.canonical_sha256(category_manifest["canonical"]))
        testcase.assertEqual(sequence_refs[category], category_manifest["canonical_sha256"])
        testcase.assertEqual(canonical["per_category"][category]["canonical_sha256"], category_manifest["canonical_sha256"])
        for filename in ("members.npy", "windows.npy"):
            testcase.assertEqual(
                category_manifest["canonical"]["files"][filename],
                tc.identity_json(tc.file_identity(config / category / filename)),
            )


def rewrite_configuration_manifest(config: Path, mutator) -> None:
    path = config / "manifest.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    mutator(value["canonical"])
    value["canonical_sha256"] = tc.canonical_sha256(value["canonical"])
    path.write_bytes(tc.canonical_json_bytes(value))


def all_file_hashes(root: Path):
    return {p.relative_to(root).as_posix(): tc.sha256_file(p) for p in root.rglob("*") if p.is_file()}


def make_directory_redirect(link: Path, target: Path) -> None:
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


def remove_directory_redirect(link: Path) -> None:
    if not os.path.lexists(str(link)):
        return
    if link.is_symlink():
        link.unlink()
    else:
        os.rmdir(link)


class SchemaAndSequenceTests(unittest.TestCase):
    def test_binary_schema_layouts(self):
        self.assertEqual(tc.PHYSICAL_WINDOW_DTYPE.itemsize, 53)
        self.assertEqual(tc.MEMBER_DTYPE.itemsize, 12)
        self.assertEqual(tc.TASK_WINDOW_DTYPE.itemsize, 24)
        self.assertEqual(tc.PHYSICAL_WINDOW_DTYPE.names, ("window_id", "first_row", "category_counts", "benign_owner"))
        self.assertEqual(tc.MEMBER_DTYPE.names, ("row_position", "record_number"))

    def test_production_orders_and_checkpoints(self):
        refs = {name: {"path": f"{name}/manifest.json", "canonical_sha256": "0" * 64} for name in tc.PRIMARY_CATEGORIES}
        value = tc.generate_sequences(tc.PRODUCTION_SPEC, refs, 2297)
        expected = {
            "101": ["Fuzzers", "DoS", "Exploits", "Generic", "Reconnaissance"],
            "227": ["Reconnaissance", "Exploits", "DoS", "Fuzzers", "Generic"],
            "307": ["Generic", "Reconnaissance", "Exploits", "DoS", "Fuzzers"],
            "401": ["DoS", "Generic", "Reconnaissance", "Exploits", "Fuzzers"],
            "503": ["Generic", "Reconnaissance", "Fuzzers", "DoS", "Exploits"],
        }
        self.assertEqual(value["full_orders"], expected)
        self.assertEqual(value["checkpoint_updates"], [0, 23, 230, 575, 1149, 2297])
        self.assertEqual([x["id"] for x in value["directional_contrasts"]], [f"P0{i}" for i in range(1, 7)])

    def test_generic_miniature_order_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, spec, _, _ = write_processed(Path(tmp))
            refs = {name: {"path": f"{name}/manifest.json", "canonical_sha256": "1" * 64} for name in spec.eligible_categories}
            value = tc.generate_sequences(spec, refs, 4)
            self.assertEqual(set(value["full_orders"]["101"]), set(spec.eligible_categories))
            self.assertEqual(value["checkpoint_updates"], [0, 1, 2, 4])

    def test_specification_fingerprint_is_deterministic(self):
        a = tc.task_specification_fingerprint(tc.PRODUCTION_SPEC, 10000, tc.UNIQUE_POLICY)
        b = tc.task_specification_fingerprint(tc.PRODUCTION_SPEC, 10000, tc.UNIQUE_POLICY)
        self.assertEqual(a, b)
        self.assertNotEqual(a, tc.task_specification_fingerprint(tc.PRODUCTION_SPEC, 10000, tc.REPEATED_POLICY))

    def test_side_effect_free_import_and_cli_help(self):
        source = Path(tc.__file__).resolve()
        with tempfile.TemporaryDirectory() as tmp:
            command = [
                sys.executable, "-B", "-c",
                f"import sys; sys.path.insert(0, {str(source.parent)!r}); import task_construct",
            ]
            imported = subprocess.run(command, cwd=tmp, capture_output=True, text=True, check=False)
            self.assertEqual(imported.returncode, 0, imported.stderr)
            self.assertEqual(list(Path(tmp).iterdir()), [])
        helped = subprocess.run(
            [sys.executable, "-B", str(source), "--help"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(helped.returncode, 0, helped.stderr)
        self.assertIn("prepare", helped.stdout)
        self.assertIn("verify", helped.stdout)


class CompleteFixtureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.processed, self.spec, _, _ = write_processed(self.base)
        self.output = self.base / "tasks"

    def tearDown(self):
        self.temp.cleanup()

    def prepare(self, allocation=tc.UNIQUE_POLICY, window_ms=10000):
        return tc.prepare_configuration(self.processed, "train", window_ms, allocation, self.output, self.spec)

    def test_complete_unique_fixture_publication_and_verification(self):
        result = self.prepare()
        self.assertTrue(result["verified"])
        self.assertEqual(result["accounting"]["primary_malicious"], 11)
        self.assertEqual(result["accounting"]["benign_membership_references"], 6)
        self.assertEqual(result["accounting"]["total_membership_references"], 17)
        self.assertEqual(result["accounting"]["task_windows"], 9)
        self.assertEqual(result["accounting"]["mixed_label_task_windows"], 4)

    def test_strict_fixture_derivation_routes_boundary_records(self):
        raw = {record_id: (start, end) for record_id, _, start, end in complete_raw_records()}
        retained = {record_id for record_id, _, start, end in complete_raw_records() if 0 <= start <= end < 70000}
        self.assertEqual(len(retained), 22)
        self.assertNotIn(23, retained)  # Ends exactly at the training cutoff.
        self.assertNotIn(24, retained)  # Starts exactly at the validation boundary.
        self.assertEqual(raw[23], (69999, 70000))
        self.assertEqual(raw[24], (70000, 70000))

    def test_tied_timestamps_and_duplicate_observations_keep_distinct_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            records = [
                (2, "DoS", 100, 100),
                (1, "DoS", 100, 100),
                (3, "Benign", 100, 100),
            ]
            processed, spec, _, _ = write_processed(base, records, eligible=("DoS",))
            output = base / "tasks"
            tc.prepare_configuration(processed, "train", 10000, tc.UNIQUE_POLICY, output, spec)
            binding = tc.verify_and_bind_configuration(processed, "train", 10000, tc.UNIQUE_POLICY, output, spec)
            with tc.TaskMembershipReader(binding, "DoS") as reader:
                self.assertEqual(reader.membership(0)["record_number"].tolist(), [1, 2, 3])

    def test_exact_unique_memberships_reader(self):
        self.prepare()
        binding = tc.verify_and_bind_configuration(
            self.processed, "train", 10000, tc.UNIQUE_POLICY, self.output, self.spec,
        )
        expected = {
            "DoS": {0: [3, 4, 1], 1: [6], 3: [14, 15]},
            "Exploits": {0: [2], 2: [10, 12, 13], 3: [16, 17], 4: [18]},
            "Fuzzers": {1: [7, 8, 9], 2: [11]},
        }
        for category, windows in expected.items():
            reader = tc.TaskMembershipReader(binding, category)
            for window_id, ids in windows.items():
                self.assertEqual(reader.membership(window_id)["record_number"].tolist(), ids)

    def test_physical_inventory_and_owners(self):
        self.prepare()
        physical = np.load(config_path(self.output) / "physical_windows.npy", allow_pickle=False)
        self.assertEqual(physical["window_id"].tolist(), list(range(7)))
        owners = [tc.NO_OWNER if x == tc.NO_OWNER else int(x) for x in physical["benign_owner"]]
        self.assertEqual(owners, [3, 5, 4, 4, 255, 255, 255])
        self.assertEqual(physical["category_counts"].sum(), 22)

    def test_unused_retained_records_are_not_members(self):
        self.prepare()
        members = set()
        for category in self.spec.eligible_categories:
            arr = np.load(config_path(self.output) / category / "members.npy", allow_pickle=False)
            members.update(int(x) for x in arr["record_number"])
        self.assertEqual(set(range(1, 23)) - members, {5, 19, 20, 21, 22})

    def test_internal_window_crossing_is_retained(self):
        self.prepare()
        binding = tc.verify_and_bind_configuration(
            self.processed, "train", 10000, tc.UNIQUE_POLICY, self.output, self.spec,
        )
        reader = tc.TaskMembershipReader(binding, "DoS")
        self.assertIn(1, reader.membership(0)["record_number"].tolist())

    def test_repeated_fixture_exact_multiplicity(self):
        self.prepare(tc.REPEATED_POLICY)
        config = config_path(self.output, tc.REPEATED_POLICY)
        expected = {"DoS": 4, "Exploits": 5, "Fuzzers": 3}
        distinct = set()
        total = 0
        for category, benign_expected in expected.items():
            members = np.load(config / category / "members.npy", allow_pickle=False)
            metadata = np.load(self.processed / "train" / "metadata.npy", allow_pickle=False)
            supervision = np.load(self.processed / "train" / "supervision.npy", allow_pickle=False)
            benign_positions = members["row_position"][supervision["label"][members["row_position"]] == 0]
            self.assertEqual(len(benign_positions), benign_expected)
            distinct.update(int(x) for x in metadata["record_number"][benign_positions])
            total += members.size
        self.assertEqual(distinct, {3, 4, 9, 12, 13, 17})
        self.assertEqual(total, 23)

    def test_all_category_enumeration_permutations(self):
        identities = set()
        for i, order in enumerate(permutations(self.spec.eligible_categories)):
            out = self.base / f"tasks-{i}"
            spec = replace(self.spec, eligible_categories=tuple(order))
            tc.prepare_configuration(self.processed, "train", 10000, tc.UNIQUE_POLICY, out, spec)
            manifest = json.loads((config_path(out) / "manifest.json").read_text())
            physical = np.load(config_path(out) / "physical_windows.npy", allow_pickle=False)
            memberships = tuple(
                (category, tuple(np.load(config_path(out) / category / "members.npy", allow_pickle=False)["record_number"]))
                for category in sorted(spec.eligible_categories)
            )
            identities.add((
                tuple(physical["benign_owner"]), memberships,
                manifest["canonical_sha256"],
            ))
        self.assertEqual(len(identities), 1)

    def test_all_three_resolutions_and_nesting(self):
        metadata = np.load(self.processed / "train" / "metadata.npy", allow_pickle=False)
        supervision = np.load(self.processed / "train" / "supervision.npy", allow_pickle=False)
        # The complete fixture's deliberately small 70-second cutoff is not
        # divisible by 30 seconds.  Use aligned synthetic cutoffs for this
        # resolution-only check; record membership is otherwise unchanged.
        aligned = replace(self.spec, t70=90000, t85=120000)
        results = {
            width: tc.construct_artifacts(metadata, supervision, width, tc.REPEATED_POLICY, aligned)
            for width in (5000, 10000, 30000)
        }
        # At 30 seconds this tiny fixture cannot give every category uniquely
        # owned benign support.  The unique policy must fail closed rather than
        # silently emitting an incomplete task.
        with self.assertRaises(tc.TaskConstructionError):
            tc.construct_artifacts(metadata, supervision, 30000, tc.UNIQUE_POLICY, aligned)
        starts = metadata["start_ms"].astype(np.uint64)
        w5, w10, w30 = starts // 5000, starts // 10000, starts // 30000
        self.assertTrue(np.array_equal(w10, w5 // 2))
        self.assertTrue(np.array_equal(w30, w10 // 3))
        self.assertTrue(np.array_equal(w30, w5 // 6))
        self.assertTrue(all(x.accounting["primary_malicious"] == 11 for x in results.values()))

    def test_unique_30_second_publication_with_complete_support(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            records = [
                (1, "DoS", 1, 1), (2, "Benign", 2, 2),
                (3, "Exploits", 30001, 30001), (4, "Benign", 30002, 30002),
                (5, "Fuzzers", 60001, 60001), (6, "Benign", 60002, 60002),
            ]
            processed, spec, _, _ = write_processed(
                base, records, t70=90000, t85=120000,
            )
            result = tc.prepare_configuration(
                processed, "train", 30000, tc.UNIQUE_POLICY, base / "tasks", spec,
            )
            self.assertTrue(result["verified"])
            self.assertEqual(result["accounting"]["task_windows"], 3)
            self.assertEqual(result["accounting"]["benign_membership_references"], 3)

    def test_counters_reset_across_resolution_runs(self):
        metadata = np.load(self.processed / "train" / "metadata.npy", allow_pickle=False)
        supervision = np.load(self.processed / "train" / "supervision.npy", allow_pickle=False)
        first = tc.construct_artifacts(metadata, supervision, 10000, tc.UNIQUE_POLICY, self.spec)
        tc.construct_artifacts(metadata, supervision, 5000, tc.UNIQUE_POLICY, self.spec)
        again = tc.construct_artifacts(metadata, supervision, 10000, tc.UNIQUE_POLICY, self.spec)
        self.assertEqual(first.ownership_counters, again.ownership_counters)

    def test_equivalent_runs_have_same_canonical_identity(self):
        self.prepare()
        other = self.base / "other-tasks"
        tc.prepare_configuration(self.processed, "train", 10000, tc.UNIQUE_POLICY, other, self.spec)
        a = json.loads((config_path(self.output) / "manifest.json").read_text())
        b = json.loads((config_path(other) / "manifest.json").read_text())
        self.assertEqual(a["canonical_sha256"], b["canonical_sha256"])
        self.assertEqual(a["canonical"], b["canonical"])


class InputIntegrityTests(unittest.TestCase):
    def make(self):
        temp = tempfile.TemporaryDirectory()
        root, spec, _, _ = write_processed(Path(temp.name))
        return temp, root, spec

    def mutate_array(self, root, spec, filename, mutator):
        path = root / "train" / filename
        array = np.load(path, allow_pickle=False)
        array = mutator(array)
        np.save(path, array, allow_pickle=False)
        return refresh_input_identities(root, spec)

    def test_wrong_upstream_hash_rejected(self):
        temp, root, spec = self.make()
        with temp:
            bad = replace(spec, metadata=tc.FileIdentity(spec.metadata.size_bytes, "0" * 64))
            with self.assertRaises(tc.InputIntegrityError): tc.verify_processed_input(root, "train", bad)

    def test_malformed_root_manifest_rejected(self):
        temp, root, spec = self.make()
        with temp:
            (root / "manifest.json").write_text("{")
            with self.assertRaises(tc.InputIntegrityError): tc.verify_processed_input(root, "train", spec)

    def test_inconsistent_deferred_declaration_rejected(self):
        temp, root, spec = self.make()
        with temp:
            value = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
            value["deferred"] = ["test"]
            (root / "manifest.json").write_bytes(tc.canonical_json_bytes(value))
            with self.assertRaisesRegex(tc.InputIntegrityError, "deferred"):
                tc.verify_processed_input(root, "train", spec)

    def test_unregistered_held_out_directory_rejected(self):
        temp, root, spec = self.make()
        with temp:
            (root / "validation").mkdir()
            with self.assertRaisesRegex(tc.InputIntegrityError, "held-out"):
                tc.verify_processed_input(root, "train", spec)

    def test_temporal_exclusion_identity_mismatch_rejected(self):
        temp, root, spec = self.make()
        with temp:
            (root / "temporal_exclusions.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(tc.InputIntegrityError, "temporal"):
                tc.verify_processed_input(root, "train", spec)

    def test_redirected_processed_root_rejected(self):
        temp, root, spec = self.make()
        with temp:
            link = Path(temp.name) / "redirected-processed"
            make_directory_redirect(link, root)
            try:
                with self.assertRaisesRegex(tc.InputIntegrityError, "redirected"):
                    tc.verify_processed_input(link, "train", spec)
            finally:
                remove_directory_redirect(link)

    def test_malformed_train_manifest_rejected(self):
        temp, root, spec = self.make()
        with temp:
            (root / "train" / "manifest.json").write_text("[]")
            spec = replace(spec, train_manifest_sha256=tc.sha256_file(root / "train" / "manifest.json"))
            root_value = json.loads((root / "manifest.json").read_text())
            root_value["prepared"]["train"]["manifest_sha256"] = spec.train_manifest_sha256
            (root / "manifest.json").write_bytes(tc.canonical_json_bytes(root_value))
            with self.assertRaises(tc.InputIntegrityError): tc.verify_processed_input(root, "train", spec)

    def test_wrong_metadata_dtype_rejected(self):
        temp, root, spec = self.make()
        with temp:
            old = np.load(root / "train" / "metadata.npy", allow_pickle=False)
            wrong = np.zeros(old.size, dtype=tc.METADATA_DTYPE.descr[:-1])
            np.save(root / "train" / "metadata.npy", wrong, allow_pickle=False)
            spec = refresh_input_identities(root, spec)
            with self.assertRaises(tc.InputIntegrityError): tc.verify_processed_input(root, "train", spec)

    def test_wrong_supervision_dtype_rejected(self):
        temp, root, spec = self.make()
        with temp:
            wrong = np.zeros(spec.partition_records, dtype=[("label", "<u2"), ("attack_code", "u1")])
            np.save(root / "train" / "supervision.npy", wrong, allow_pickle=False)
            spec = refresh_input_identities(root, spec)
            with self.assertRaises(tc.InputIntegrityError): tc.verify_processed_input(root, "train", spec)

    def test_mismatched_lengths_rejected(self):
        temp, root, spec = self.make()
        with temp:
            arr = np.load(root / "train" / "supervision.npy", allow_pickle=False)[:-1]
            np.save(root / "train" / "supervision.npy", arr, allow_pickle=False)
            spec = refresh_input_identities(root, spec)
            with self.assertRaises(tc.InputIntegrityError): tc.verify_processed_input(root, "train", spec)

    def test_duplicate_record_id_rejected(self):
        temp, root, spec = self.make()
        with temp:
            spec = self.mutate_array(root, spec, "metadata.npy", lambda a: (a.copy()))
            arr = np.load(root / "train" / "metadata.npy", allow_pickle=False); arr[1]["record_number"] = arr[0]["record_number"]; np.save(root / "train" / "metadata.npy", arr, allow_pickle=False)
            spec = refresh_input_identities(root, spec)
            with self.assertRaises(tc.InputIntegrityError): tc.verify_processed_input(root, "train", spec)

    def test_out_of_range_record_id_rejected(self):
        temp, root, spec = self.make()
        with temp:
            arr = np.load(root / "train" / "metadata.npy", allow_pickle=False); arr = arr.copy(); arr[0]["record_number"] = spec.source_records + 1; np.save(root / "train" / "metadata.npy", arr, allow_pickle=False)
            spec = refresh_input_identities(root, spec)
            with self.assertRaises(tc.InputIntegrityError): tc.verify_processed_input(root, "train", spec)

    def test_invalid_binary_label_rejected(self):
        temp, root, spec = self.make()
        with temp:
            arr = np.load(root / "train" / "supervision.npy", allow_pickle=False); arr = arr.copy(); arr[0]["label"] = 2; np.save(root / "train" / "supervision.npy", arr, allow_pickle=False)
            spec = refresh_input_identities(root, spec)
            with self.assertRaises(tc.InputIntegrityError): tc.verify_processed_input(root, "train", spec)

    def test_invalid_attack_code_rejected(self):
        temp, root, spec = self.make()
        with temp:
            arr = np.load(root / "train" / "supervision.npy", allow_pickle=False); arr = arr.copy(); arr[0]["attack_code"] = 10; np.save(root / "train" / "supervision.npy", arr, allow_pickle=False)
            spec = refresh_input_identities(root, spec)
            with self.assertRaises(tc.InputIntegrityError): tc.verify_processed_input(root, "train", spec)

    def test_inconsistent_label_category_rejected(self):
        temp, root, spec = self.make()
        with temp:
            arr = np.load(root / "train" / "supervision.npy", allow_pickle=False); arr = arr.copy(); idx = np.flatnonzero(arr["attack_code"] != 0)[0]; arr[idx]["label"] = 0; np.save(root / "train" / "supervision.npy", arr, allow_pickle=False)
            spec = refresh_input_identities(root, spec)
            with self.assertRaises(tc.InputIntegrityError): tc.verify_processed_input(root, "train", spec)

    def test_negative_timestamp_representation_rejected(self):
        temp, root, spec = self.make()
        with temp:
            wrong_dtype = np.dtype([(name, "<i8" if name == "start_ms" else dtype) if shape == () else (name, dtype, shape) for name, (dtype, offset) in []]) if False else np.dtype([(n, "<i8" if n == "start_ms" else tc.METADATA_DTYPE.fields[n][0]) for n in tc.METADATA_DTYPE.names], align=False)
            arr = np.zeros(spec.partition_records, dtype=wrong_dtype); arr["start_ms"][0] = -1
            np.save(root / "train" / "metadata.npy", arr, allow_pickle=False)
            spec = refresh_input_identities(root, spec)
            with self.assertRaises(tc.InputIntegrityError): tc.verify_processed_input(root, "train", spec)

    def test_boundary_crossing_rejected(self):
        temp, root, spec = self.make()
        with temp:
            arr = np.load(root / "train" / "metadata.npy", allow_pickle=False); arr = arr.copy(); arr[-1]["end_ms"] = spec.t70; np.save(root / "train" / "metadata.npy", arr, allow_pickle=False)
            spec = refresh_input_identities(root, spec)
            with self.assertRaises(tc.InputIntegrityError): tc.verify_processed_input(root, "train", spec)

    def test_unsorted_processed_input_rejected(self):
        temp, root, spec = self.make()
        with temp:
            arr = np.load(root / "train" / "metadata.npy", allow_pickle=False); arr = arr.copy(); arr[[0, 1]] = arr[[1, 0]]; np.save(root / "train" / "metadata.npy", arr, allow_pickle=False)
            spec = refresh_input_identities(root, spec)
            with self.assertRaises(tc.InputIntegrityError): tc.verify_processed_input(root, "train", spec)

    def test_unauthorized_partition_rejected_before_open(self):
        with self.assertRaises(tc.ConfigurationError):
            tc.verify_processed_input(Path("does-not-exist"), "validation", tc.PRODUCTION_SPEC)

    def test_unsupported_resolution_and_policy_rejected(self):
        with self.assertRaises(tc.ConfigurationError): tc._validate_operation("train", 7000, tc.UNIQUE_POLICY, tc.PRODUCTION_SPEC)
        with self.assertRaises(tc.ConfigurationError): tc._validate_operation("train", 10000, "unknown", tc.PRODUCTION_SPEC)

    def test_unapproved_production_repeated_resolutions_rejected_before_input(self):
        for width in (5000, 30000):
            with self.assertRaisesRegex(tc.ConfigurationError, "acceptance reference"):
                tc.prepare_configuration(
                    Path("does-not-exist"), "train", width, tc.REPEATED_POLICY,
                    Path("also-does-not-exist"), tc.PRODUCTION_SPEC,
                )


class AllocationTests(unittest.TestCase):
    def test_priority_chain(self):
        self.assertEqual(tc._fraction_choose(["B", "A"], {"A": 1, "B": 2}, {"A": 2, "B": 4}, {"A": 1, "B": 9}), "A")
        self.assertEqual(tc._fraction_choose(["A", "B"], {"A": 1, "B": 1}, {"A": 3, "B": 3}, {"A": 2, "B": 5}), "B")
        self.assertEqual(tc._fraction_choose(["B", "A"], {"A": 1, "B": 1}, {"A": 3, "B": 3}, {"A": 5, "B": 5}), "A")

    def test_single_and_absent_zero_denominator(self):
        self.assertEqual(tc._fraction_choose(["A"], {"A": 0, "Z": 0}, {"A": 2, "Z": 0}, {"A": 1}), "A")
        self.assertEqual(tc._cross_choose(["A"], {"A": 0, "Z": 0}, {"A": 2, "Z": 0}, {"A": 1}), "A")

    def test_random_cross_comparator_matches_fraction_oracle(self):
        rng = random.Random(11)
        names = ["A", "B", "C", "D"]
        for _ in range(2000):
            den = {n: rng.randint(1, 50) for n in names}
            cnt = {n: rng.randint(0, 50) for n in names}
            attacks = {n: rng.randint(1, 20) for n in names}
            candidates = rng.sample(names, rng.randint(1, len(names)))
            self.assertEqual(tc._cross_choose(candidates, cnt, den, attacks), tc._fraction_choose(candidates, cnt, den, attacks))


class ManifestValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.base = Path(self.temp.name)
        self.processed, self.spec, _, _ = write_processed(self.base); self.output = self.base / "tasks"
        tc.prepare_configuration(self.processed, "train", 10000, tc.UNIQUE_POLICY, self.output, self.spec)
        self.config = config_path(self.output)

    def tearDown(self): self.temp.cleanup()

    def test_rehashed_incorrect_priority_declaration_rejected_semantically(self):
        rewrite_configuration_manifest(
            self.config,
            lambda canonical: canonical["allocation"].update({"unique_priority": ["lexical only"]}),
        )
        with self.assertRaisesRegex(tc.VerificationError, "allocation definition"):
            tc.verify_configuration(self.processed, "train", 10000, tc.UNIQUE_POLICY, self.output, self.spec)

    def test_rehashed_duplicate_inventory_path_rejected(self):
        def duplicate(canonical):
            canonical["inventory"].append(dict(canonical["inventory"][0]))
        rewrite_configuration_manifest(self.config, duplicate)
        with self.assertRaisesRegex(tc.VerificationError, "duplicate path"):
            tc.verify_configuration(self.processed, "train", 10000, tc.UNIQUE_POLICY, self.output, self.spec)

    def test_rehashed_unexpected_canonical_field_rejected(self):
        rewrite_configuration_manifest(
            self.config, lambda canonical: canonical.update({"unexpected": True}),
        )
        with self.assertRaisesRegex(tc.VerificationError, "structure mismatch"):
            tc.verify_configuration(self.processed, "train", 10000, tc.UNIQUE_POLICY, self.output, self.spec)

    def test_independent_verifier_reconciles_injected_acceptance(self):
        acceptance = {
            10000: {tc.UNIQUE_POLICY: {
                "physical_windows": 7, "primary_physical_windows": 5,
                "ownership_awards": 4, "malicious": 11, "benign": 6,
                "memberships": 17, "task_windows": 9, "mixed_windows": 4,
                "attack_only_windows": 5, "binary_payload_bytes": 791,
                "per_category": {
                    "DoS": (3, 1, 2, 4, 2),
                    "Exploits": (4, 2, 2, 4, 3),
                    "Fuzzers": (2, 1, 1, 3, 1),
                },
            }}
        }
        accepted_spec = replace(self.spec, production_acceptance=acceptance)
        # Existing artifacts are scientifically identical and the injected
        # acceptance register is not part of a nonproduction fixture identity.
        self.assertTrue(tc.verify_configuration(
            self.processed, "train", 10000, tc.UNIQUE_POLICY,
            self.output, accepted_spec,
        )["verified"])
        wrong = json.loads(json.dumps(acceptance))
        wrong["10000"][tc.UNIQUE_POLICY]["memberships"] = 18
        # JSON conversion changes integer keys; restore the injected mapping.
        wrong_acceptance = {10000: wrong["10000"]}
        with self.assertRaisesRegex(tc.VerificationError, "acceptance mismatch"):
            tc.verify_configuration(
                self.processed, "train", 10000, tc.UNIQUE_POLICY,
                self.output, replace(self.spec, production_acceptance=wrong_acceptance),
            )


class PublicationAndReaderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.base = Path(self.temp.name)
        self.processed, self.spec, _, _ = write_processed(self.base); self.output = self.base / "tasks"
    def tearDown(self): self.temp.cleanup()

    def test_non_overwriting(self):
        tc.prepare_configuration(self.processed, "train", 10000, tc.UNIQUE_POLICY, self.output, self.spec)
        with self.assertRaises(tc.PublicationError): tc.prepare_configuration(self.processed, "train", 10000, tc.UNIQUE_POLICY, self.output, self.spec)

    def test_existing_lock(self):
        self.output.mkdir(); (self.output / ".prepare-train-w10000-unique-benign-v1.lock").write_text("other")
        with self.assertRaises(tc.PublicationError): tc.prepare_configuration(self.processed, "train", 10000, tc.UNIQUE_POLICY, self.output, self.spec)

    def test_interrupted_staging_detected(self):
        self.output.mkdir(); stale = self.output / ".staging-train-w10000-unique-benign-v1-old"; stale.mkdir()
        with self.assertRaises(tc.PublicationError): tc.prepare_configuration(self.processed, "train", 10000, tc.UNIQUE_POLICY, self.output, self.spec)
        self.assertTrue(stale.exists())

    def test_verification_failure_prevents_publication(self):
        def corrupt(staging):
            arr = np.load(staging / "physical_windows.npy", allow_pickle=False); arr = arr.copy(); arr[0]["benign_owner"] = 4; np.save(staging / "physical_windows.npy", arr, allow_pickle=False)
        with self.assertRaises(tc.TaskConstructionError):
            tc.prepare_configuration(self.processed, "train", 10000, tc.UNIQUE_POLICY, self.output, self.spec, _before_verify_hook=corrupt)
        self.assertFalse(config_path(self.output).exists())
        self.assertFalse(any(self.output.glob(".staging-*")))
        self.assertFalse(any(self.output.glob(".prepare-*.lock")))

    def test_staged_verifier_failure_cleans_owned_state(self):
        with mock.patch.object(tc, "_verify_configuration_core", side_effect=tc.VerificationError("injected staged failure")):
            with self.assertRaisesRegex(tc.VerificationError, "injected staged failure"):
                tc.prepare_configuration(
                    self.processed, "train", 10000, tc.UNIQUE_POLICY,
                    self.output, self.spec,
                )
        self.assertFalse(config_path(self.output).exists())
        self.assertFalse(any(self.output.glob(".staging-*")))
        self.assertFalse(any(self.output.glob(".prepare-*.lock")))

    def test_prepare_does_not_call_fallible_post_publication_verifier(self):
        with mock.patch.object(tc, "verify_configuration", side_effect=tc.VerificationError("must not run after publication")):
            result = tc.prepare_configuration(
                self.processed, "train", 10000, tc.UNIQUE_POLICY,
                self.output, self.spec,
            )
        self.assertTrue(result["verified"])
        self.assertTrue(result["published"])
        self.assertTrue(config_path(self.output).is_dir())

    def test_source_mutation_before_publication_detected(self):
        def mutate():
            path = self.processed / "train" / "metadata.npy"
            arr = np.load(path, allow_pickle=False); arr = arr.copy(); arr[0]["record_number"] += 100; np.save(path, arr, allow_pickle=False)
        with self.assertRaises(tc.InputIntegrityError):
            tc.prepare_configuration(self.processed, "train", 10000, tc.UNIQUE_POLICY, self.output, self.spec, _before_publish_hook=mutate)
        self.assertFalse(config_path(self.output).exists())

    def test_unsafe_destination_rejected(self):
        with self.assertRaises(tc.ConfigurationError):
            tc.prepare_configuration(self.processed, "train", 10000, tc.UNIQUE_POLICY, self.processed / "tasks", self.spec)

    def test_redirected_partition_directory_rejected(self):
        self.output.mkdir()
        link = self.output / "train"
        make_directory_redirect(link, self.base / "outside-partition")
        try:
            with self.assertRaisesRegex(tc.ConfigurationError, "redirected"):
                tc.prepare_configuration(self.processed, "train", 10000, tc.UNIQUE_POLICY, self.output, self.spec)
        finally:
            remove_directory_redirect(link)

    def test_redirected_resolution_directory_rejected(self):
        (self.output / "train").mkdir(parents=True)
        link = self.output / "train" / "w10000"
        make_directory_redirect(link, self.base / "outside-resolution")
        try:
            with self.assertRaisesRegex(tc.ConfigurationError, "redirected"):
                tc.prepare_configuration(self.processed, "train", 10000, tc.UNIQUE_POLICY, self.output, self.spec)
        finally:
            remove_directory_redirect(link)

    def test_redirected_final_destination_rejected(self):
        (self.output / "train" / "w10000").mkdir(parents=True)
        link = config_path(self.output)
        make_directory_redirect(link, self.base / "outside-final")
        try:
            with self.assertRaisesRegex(tc.ConfigurationError, "redirected"):
                tc.prepare_configuration(self.processed, "train", 10000, tc.UNIQUE_POLICY, self.output, self.spec)
        finally:
            remove_directory_redirect(link)

    def test_dangling_partition_redirect_rejected(self):
        self.output.mkdir()
        link = self.output / "train"
        missing = self.base / "missing-target"
        try:
            try:
                os.symlink(missing, link, target_is_directory=True)
            except OSError as symlink_error:
                if os.name != "nt":
                    raise unittest.SkipTest(f"dangling directory symlink unavailable: {symlink_error}")
                created = subprocess.run(
                    ["cmd", "/c", "mklink", "/J", str(link), str(missing)],
                    capture_output=True, text=True, check=False,
                )
                if created.returncode != 0:
                    raise unittest.SkipTest("dangling symlink/junction creation unavailable")
            with self.assertRaisesRegex(tc.ConfigurationError, "redirected"):
                tc.prepare_configuration(self.processed, "train", 10000, tc.UNIQUE_POLICY, self.output, self.spec)
        finally:
            remove_directory_redirect(link)

    def test_prepublication_partition_redirection_is_rechecked(self):
        link = self.output / "train"
        def redirect_after_staged_verification():
            make_directory_redirect(link, self.base / "late-outside")
        try:
            with self.assertRaisesRegex(tc.ConfigurationError, "redirected"):
                tc.prepare_configuration(
                    self.processed, "train", 10000, tc.UNIQUE_POLICY,
                    self.output, self.spec,
                    _before_publish_hook=redirect_after_staged_verification,
                )
        finally:
            remove_directory_redirect(link)
        self.assertFalse(config_path(self.output).exists())
        self.assertFalse(any(self.output.glob(".staging-*")))
        self.assertFalse(any(self.output.glob(".prepare-*.lock")))

    def test_reader_restrictions_and_read_only_results(self):
        tc.prepare_configuration(self.processed, "train", 10000, tc.UNIQUE_POLICY, self.output, self.spec)
        binding = tc.verify_and_bind_configuration(
            self.processed, "train", 10000, tc.UNIQUE_POLICY, self.output, self.spec,
        )
        with self.assertRaises(tc.ConfigurationError): tc.TaskMembershipReader(binding, "Backdoor")
        reader = tc.TaskMembershipReader(binding, "DoS")
        with self.assertRaises(KeyError): reader.membership(999)
        data = reader.membership(0)
        self.assertFalse(data.flags.writeable)
        with self.assertRaises(ValueError): data[0]["record_number"] = 999
        reader.close()

    def test_reader_uses_only_bound_category_artifacts(self):
        tc.prepare_configuration(self.processed, "train", 10000, tc.UNIQUE_POLICY, self.output, self.spec)
        binding = tc.verify_and_bind_configuration(
            self.processed, "train", 10000, tc.UNIQUE_POLICY, self.output, self.spec,
        )
        opened = []
        json_opened = []
        identities = []
        original_load = np.load
        original_safe_json = tc._safe_json
        original_identity = tc.file_identity
        def guarded_load(path, *args, **kwargs):
            opened.append(Path(path).resolve())
            return original_load(path, *args, **kwargs)
        def guarded_json(path, *args, **kwargs):
            json_opened.append(Path(path).resolve())
            return original_safe_json(path, *args, **kwargs)
        def guarded_identity(path, *args, **kwargs):
            identities.append(Path(path).resolve())
            return original_identity(path, *args, **kwargs)
        with mock.patch.object(tc.np, "load", side_effect=guarded_load), \
             mock.patch.object(tc, "_safe_json", side_effect=guarded_json), \
             mock.patch.object(tc, "file_identity", side_effect=guarded_identity):
            with tc.TaskMembershipReader(binding, "DoS") as reader:
                self.assertGreater(reader.task_windows().size, 0)
        self.assertEqual(
            {path.name for path in opened}, {"windows.npy", "members.npy"},
        )
        self.assertTrue(all(path.parent.name == "DoS" for path in opened))
        self.assertEqual({path.name for path in json_opened}, {"manifest.json"})
        self.assertTrue(all(path.parent.name == "DoS" for path in json_opened))
        self.assertEqual({path.name for path in identities}, {"windows.npy", "members.npy"})
        self.assertTrue(all(path.parent.name == "DoS" for path in identities))

    def test_verifier_and_reader_reject_redirected_category_after_binding(self):
        tc.prepare_configuration(self.processed, "train", 10000, tc.UNIQUE_POLICY, self.output, self.spec)
        binding = tc.verify_and_bind_configuration(
            self.processed, "train", 10000, tc.UNIQUE_POLICY, self.output, self.spec,
        )
        category = config_path(self.output) / "DoS"
        target = self.base / "relocated-DoS"
        category.rename(target)
        make_directory_redirect(category, target)
        try:
            with self.assertRaisesRegex(tc.VerificationError, "redirected"):
                tc.verify_configuration(
                    self.processed, "train", 10000, tc.UNIQUE_POLICY,
                    self.output, self.spec,
                )
            with self.assertRaisesRegex(tc.VerificationError, "redirected"):
                tc.TaskMembershipReader(binding, "DoS")
        finally:
            remove_directory_redirect(category)
            target.rename(category)

    def test_verification_is_read_only(self):
        tc.prepare_configuration(self.processed, "train", 10000, tc.UNIQUE_POLICY, self.output, self.spec)
        before = all_file_hashes(config_path(self.output))
        tc.verify_configuration(self.processed, "train", 10000, tc.UNIQUE_POLICY, self.output, self.spec)
        self.assertEqual(before, all_file_hashes(config_path(self.output)))


class BothLabelFailureTests(unittest.TestCase):
    def test_actual_publication_path_rejects_missing_benign_task(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            category_names = list(tc.CATEGORY_NAMES); category_names[3:6] = ["A", "B", "C"]
            processed, spec, _, _ = write_processed(base, negative_records(), eligible=("A", "B", "C"), category_names=tuple(category_names))
            output = base / "tasks"
            with self.assertRaises(tc.TaskConstructionError):
                tc.prepare_configuration(processed, "train", 10000, tc.UNIQUE_POLICY, output, spec)
            self.assertFalse(config_path(output).exists())


class ScientificCorruptionTests(unittest.TestCase):
    def corrupt_and_reject(self, mutator, reason=""):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp); processed, spec, _, _ = write_processed(base); output = base / "tasks"
            tc.prepare_configuration(processed, "train", 10000, tc.UNIQUE_POLICY, output, spec)
            config = config_path(output); mutator(config, processed); refresh_output_manifests(config)
            assert_transitive_manifest_consistency(self, config)
            with self.assertRaisesRegex(tc.VerificationError, reason) as caught:
                tc.verify_configuration(processed, "train", 10000, tc.UNIQUE_POLICY, output, spec)
            self.assertNotIn("fingerprint mismatch", str(caught.exception))
            self.assertNotIn("file inventory mismatch", str(caught.exception))

    def test_wrong_benign_owner(self):
        def m(c, _):
            a=np.load(c/"physical_windows.npy",allow_pickle=False).copy();a[0]["benign_owner"]=4;np.save(c/"physical_windows.npy",a,allow_pickle=False)
        self.corrupt_and_reject(m, "benign ownership mismatch")

    def test_incorrect_physical_category_count(self):
        def m(c, _):
            a=np.load(c/"physical_windows.npy",allow_pickle=False).copy();a[0]["category_counts"][0]+=1;np.save(c/"physical_windows.npy",a,allow_pickle=False)
        self.corrupt_and_reject(m, "physical window scientific inventory mismatch")

    def test_substituted_record_number(self):
        def m(c, _):
            p=c/"DoS"/"members.npy";a=np.load(p,allow_pickle=False).copy();a[0]["record_number"]+=100;np.save(p,a,allow_pickle=False)
        self.corrupt_and_reject(m, "ordered membership mismatch")

    def test_substituted_row_position(self):
        def m(c, _):
            p=c/"DoS"/"members.npy";a=np.load(p,allow_pickle=False).copy();a[0]["row_position"]=a[1]["row_position"];np.save(p,a,allow_pickle=False)
        self.corrupt_and_reject(m, "ordered membership mismatch")

    def test_omitted_eligible_malicious_record(self):
        def m(c, processed):
            p=c/"DoS"/"members.npy";a=np.load(p,allow_pickle=False);sup=np.load(processed/"train"/"supervision.npy",allow_pickle=False)
            malicious = np.flatnonzero(sup["attack_code"][a["row_position"]] == tc.CATEGORY_CODES["DoS"])
            self.assertGreater(malicious.size, 0)
            np.save(p,np.delete(a,int(malicious[0])),allow_pickle=False)
        self.corrupt_and_reject(m, "ordered membership mismatch")

    def test_omitted_benign_record(self):
        def m(c, processed):
            p=c/"DoS"/"members.npy";a=np.load(p,allow_pickle=False);sup=np.load(processed/"train"/"supervision.npy",allow_pickle=False)
            benign = np.flatnonzero(sup["label"][a["row_position"]] == 0)
            self.assertGreater(benign.size, 0)
            np.save(p,np.delete(a,int(benign[0])),allow_pickle=False)
        self.corrupt_and_reject(m, "ordered membership mismatch")

    def test_duplicate_benign_under_unique(self):
        def m(c, processed):
            p=c/"Exploits"/"members.npy";a=np.load(p,allow_pickle=False).copy();sup=np.load(processed/"train"/"supervision.npy",allow_pickle=False);md=np.load(processed/"train"/"metadata.npy",allow_pickle=False);row=int(np.flatnonzero(sup["label"]==0)[0]);a[0]=(row,int(md["record_number"][row]));np.save(p,a,allow_pickle=False)
        self.corrupt_and_reject(m, "ordered membership mismatch")

    def test_included_nondesignated_malicious(self):
        def m(c, processed):
            p=c/"DoS"/"members.npy";a=np.load(p,allow_pickle=False).copy();sup=np.load(processed/"train"/"supervision.npy",allow_pickle=False);md=np.load(processed/"train"/"metadata.npy",allow_pickle=False);row=int(np.flatnonzero(sup["attack_code"]==4)[0]);a[0]=(row,int(md["record_number"][row]));np.save(p,a,allow_pickle=False)
        self.corrupt_and_reject(m, "ordered membership mismatch")

    def test_incorrect_window_id(self):
        def m(c, _):
            p=c/"DoS"/"windows.npy";a=np.load(p,allow_pickle=False).copy();a[0]["window_id"]+=1;np.save(p,a,allow_pickle=False)
        self.corrupt_and_reject(m, "task-window index mismatch")

    def test_incorrect_member_offset(self):
        def m(c, _):
            p=c/"DoS"/"windows.npy";a=np.load(p,allow_pickle=False).copy();a[1]["member_offset"]+=1;np.save(p,a,allow_pickle=False)
        self.corrupt_and_reject(m, "task-window index mismatch")

    def test_incorrect_attack_benign_counts(self):
        def m(c, _):
            p=c/"DoS"/"windows.npy";a=np.load(p,allow_pickle=False).copy();a[0]["attack_count"]+=1;np.save(p,a,allow_pickle=False)
        self.corrupt_and_reject(m, "task-window index mismatch")

    def test_incorrect_membership_ordering(self):
        def m(c, _):
            p=c/"DoS"/"members.npy";a=np.load(p,allow_pickle=False).copy();a[[0,1]]=a[[1,0]];np.save(p,a,allow_pickle=False)
        self.corrupt_and_reject(m, "ordered membership mismatch")

    def test_invalid_sequence_reference_or_order(self):
        def m(c, _):
            p=c/"sequences.json";v=json.loads(p.read_text());v["full_orders"]["101"]=list(reversed(v["full_orders"]["101"]));v["task_manifest_references"][0]["path"]="wrong.json";p.write_bytes(tc.canonical_json_bytes(v))
        self.corrupt_and_reject(m, "sequence catalog")


if __name__ == "__main__":
    unittest.main()
