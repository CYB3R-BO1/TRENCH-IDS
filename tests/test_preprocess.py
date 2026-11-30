import csv
import hashlib
import importlib.util
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src import preprocess as pp


def row_with(**changes):
    values = {name: "0" for name in pp.RAW_SCHEMA}
    values.update({
        "FLOW_START_MILLISECONDS": "100",
        "FLOW_END_MILLISECONDS": "110",
        "IPV4_SRC_ADDR": "192.0.2.1",
        "L4_SRC_PORT": "12345",
        "IPV4_DST_ADDR": "198.51.100.2",
        "L4_DST_PORT": "443",
        "PROTOCOL": "6",
        "L7_PROTO": "7.5",
        "IN_BYTES": "100",
        "IN_PKTS": "2",
        "OUT_BYTES": "50",
        "OUT_PKTS": "1",
        "TCP_FLAGS": "24",
        "CLIENT_TCP_FLAGS": "24",
        "SERVER_TCP_FLAGS": "16",
        "FLOW_DURATION_MILLISECONDS": "10",
        "DURATION_IN": "10",
        "DURATION_OUT": "9",
        "LONGEST_FLOW_PKT": "100",
        "SHORTEST_FLOW_PKT": "40",
        "MIN_IP_PKT_LEN": "40",
        "MAX_IP_PKT_LEN": "100",
        "RETRANSMITTED_IN_BYTES": "0",
        "RETRANSMITTED_IN_PKTS": "0",
        "RETRANSMITTED_OUT_BYTES": "0",
        "RETRANSMITTED_OUT_PKTS": "0",
        "TCP_WIN_MAX_IN": "1024",
        "TCP_WIN_MAX_OUT": "2048",
        "SRC_TO_DST_IAT_MIN": "0",
        "SRC_TO_DST_IAT_MAX": "10",
        "SRC_TO_DST_IAT_AVG": "5",
        "SRC_TO_DST_IAT_STDDEV": "1",
        "DST_TO_SRC_IAT_MIN": "0",
        "DST_TO_SRC_IAT_MAX": "9",
        "DST_TO_SRC_IAT_AVG": "4",
        "DST_TO_SRC_IAT_STDDEV": "1",
        "Label": "0",
        "Attack": "Benign",
    })
    values.update({key: str(value) for key, value in changes.items()})
    return [values[name] for name in pp.RAW_SCHEMA]


def set_field(row, name, value):
    changed = list(row)
    changed[pp.RAW_INDEX[name]] = str(value)
    return changed


def write_csv(path, rows, header=pp.RAW_SCHEMA):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def synthetic_spec(path, rows, t70=1000, t85=2000):
    strict = {partition: 0 for partition in pp.PARTITIONS}
    historical = {partition: 0 for partition in pp.PARTITIONS}
    categories = {
        partition: {category: 0 for category in pp.SUPERVISION_CODES}
        for partition in pp.PARTITIONS
    }
    exclusions = 0
    invalid = 0
    for row in rows:
        start_status, start = pp.parse_integral(row[pp.RAW_INDEX["FLOW_START_MILLISECONDS"]])
        end_status, end = pp.parse_integral(row[pp.RAW_INDEX["FLOW_END_MILLISECONDS"]])
        if start_status != pp.Status.VALID or end_status != pp.Status.VALID or end < start:
            invalid += 1
            continue
        local = pp.DatasetSpec("", 0, 0, {}, {}, {}, 0, 0, t70=t70, t85=t85)
        history = pp.historical_partition(start, local)
        historical[history] += 1
        partition = pp.strict_partition(start, end, local)
        if partition in pp.PARTITIONS:
            strict[partition] += 1
            attack = row[pp.RAW_INDEX["Attack"]]
            if attack not in categories[partition]:
                categories[partition][attack] = 0
            categories[partition][attack] += 1
        else:
            exclusions += 1
    return pp.DatasetSpec(
        sha256=pp.sha256_file(path), size_bytes=path.stat().st_size,
        logical_records=len(rows), strict_counts=strict,
        historical_counts=historical, category_counts=categories,
        boundary_exclusions=exclusions, invalid_timestamps=invalid,
        t70=t70, t85=t85, name="synthetic", encoding_version="F0-test",
    )


def prepare_one(testcase, rows, *, chunk_size=2, partition="train"):
    root = Path(testcase.tempdir.name)
    dataset = root / "input.csv"
    output = root / "output"
    write_csv(dataset, rows)
    spec = synthetic_spec(dataset, rows)
    result = pp.prepare_partition(dataset, partition, output, spec=spec, chunk_size=chunk_size)
    return dataset, output, spec, result


def vector_sha(vector):
    return hashlib.sha256(struct.pack("<38f", *vector)).hexdigest()


def semantic_flags_for(**changes):
    result = pp.prepare_content(
        row_with(**changes), record_number=1, dataset_sha256="fixture",
        require_supervision=True,
    )
    return int(result["quality"]["semantic_flags"]), result


class PreprocessTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tempdir.cleanup()

    def test_01_exact_schema_and_checksum_gating(self):
        path = Path(self.tempdir.name) / "input.csv"
        rows = [row_with()]
        write_csv(path, rows)
        spec = synthetic_spec(path, rows)
        self.assertEqual(pp.verify_dataset_identity(path, spec), spec.sha256)
        bad = pp.DatasetSpec("0" * 64, spec.size_bytes, 1, spec.strict_counts, spec.historical_counts,
                             spec.category_counts, 0, 0, t70=spec.t70, t85=spec.t85)
        with self.assertRaises(pp.IdentityError):
            pp.verify_dataset_identity(path, bad)

    def test_02_strict_csv_structure(self):
        path = Path(self.tempdir.name) / "bad.csv"
        write_csv(path, [row_with()[:-1]])
        spec = pp.DatasetSpec(pp.sha256_file(path), path.stat().st_size, 1,
                              {p: 0 for p in pp.PARTITIONS}, {p: 0 for p in pp.PARTITIONS},
                              {p: {c: 0 for c in pp.SUPERVISION_CODES} for p in pp.PARTITIONS}, 0, 0)
        with self.assertRaises(pp.IdentityError):
            pp.inspect_dataset(path, spec)

    def test_03_immutable_logical_ids(self):
        rows = [row_with(FLOW_START_MILLISECONDS=200, FLOW_END_MILLISECONDS=210),
                row_with(FLOW_START_MILLISECONDS=100, FLOW_END_MILLISECONDS=110)]
        _, output, _, _ = prepare_one(self, rows)
        metadata = np.load(output / "train" / "metadata.npy", allow_pickle=False)
        self.assertEqual(metadata["record_number"].tolist(), [2, 1])

    def test_04_historical_and_strict_temporal_membership(self):
        spec = pp.DatasetSpec("", 0, 0, {}, {}, {}, 0, 0, t70=100, t85=200)
        self.assertEqual(pp.historical_partition(99, spec), "train")
        self.assertEqual(pp.historical_partition(100, spec), "validation")
        self.assertEqual(pp.strict_partition(10, 99, spec), "train")
        self.assertEqual(pp.strict_partition(100, 199, spec), "validation")
        self.assertEqual(pp.strict_partition(200, 250, spec), "test")

    def test_05_exact_cutoff_equality(self):
        spec = pp.DatasetSpec("", 0, 0, {}, {}, {}, 0, 0, t70=100, t85=200)
        self.assertEqual(pp.strict_partition(90, 100, spec), "boundary_exclusion")
        self.assertEqual(pp.strict_partition(100, 100, spec), "validation")
        self.assertEqual(pp.strict_partition(200, 200, spec), "test")

    def test_06_dual_boundary_crossing(self):
        spec = pp.DatasetSpec("", 0, 0, {}, {}, {}, 0, 0, t70=100, t85=200)
        self.assertEqual(pp.strict_partition(90, 200, spec), "boundary_exclusion")
        self.assertEqual(pp.crossed_boundaries(90, 200, spec), ("t70", "t85"))

    def test_07_ordinary_internal_window_crossing_retained(self):
        spec = pp.DatasetSpec("", 0, 0, {}, {}, {}, 0, 0, t70=100_000, t85=200_000)
        self.assertEqual(pp.strict_partition(10_001, 20_001, spec), "train")

    def test_08_negative_and_reversed_timestamps(self):
        spec = pp.DatasetSpec("", 0, 0, {}, {}, {}, 0, 0, t70=100, t85=200)
        self.assertEqual(pp.strict_partition(-1, 5, spec), "invalid")
        self.assertEqual(pp.strict_partition(10, 9, spec), "invalid")
        self.assertEqual(pp.parse_integral("-1")[0], pp.Status.NEGATIVE)

    def test_09_all_basic_domain_statuses(self):
        cases = {
            "0": pp.Status.VALID, "": pp.Status.MISSING, "bad": pp.Status.PARSE_INVALID,
            "NaN": pp.Status.NONFINITE, "-1": pp.Status.NEGATIVE,
            "1.5": pp.Status.NONINTEGRAL, "256": pp.Status.OUT_OF_DOMAIN,
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(pp.parse_integral(raw, maximum=255)[0], expected)

    def test_10_exact_mathematical_integer_parsing(self):
        for raw in ("3", "3.0", "3e0", "+3.000E+0"):
            self.assertEqual(pp.parse_integral(raw), (pp.Status.VALID, 3))
        self.assertEqual(pp.parse_integral(" 3")[0], pp.Status.PARSE_INVALID)
        self.assertEqual(pp.parse_integral("3.1")[0], pp.Status.NONINTEGRAL)

    def test_11_values_beyond_observed_maxima_not_clipped(self):
        row = row_with(IN_BYTES=10**30)
        result = pp.prepare_content(row, record_number=1, dataset_sha256="x", require_supervision=True)
        self.assertEqual(result["features"][0], np.float32(math.log1p(10**30)))

    def test_12_all_256_tcp_masks(self):
        for mask in range(256):
            row = row_with(CLIENT_TCP_FLAGS=mask)
            result = pp.prepare_content(row, record_number=1, dataset_sha256="x", require_supervision=True)
            self.assertEqual(result["features"][4:12].tolist(), [float((mask >> bit) & 1) for bit in range(8)])

    def test_13_invalid_tcp_masks(self):
        for raw in ("-1", "256", "1.5", ""):
            with self.subTest(raw=raw), self.assertRaises(pp.RecordError):
                pp.prepare_content(row_with(CLIENT_TCP_FLAGS=raw), record_number=1,
                                   dataset_sha256="x", require_supervision=True)

    def test_14_missing_applicable_and_nonapplicable_tcp(self):
        with self.assertRaises(pp.RecordError):
            pp.prepare_content(row_with(TCP_WIN_MAX_IN=""), record_number=1,
                               dataset_sha256="x", require_supervision=True)
        udp = row_with(PROTOCOL=17, CLIENT_TCP_FLAGS="", SERVER_TCP_FLAGS="", TCP_WIN_MAX_IN="",
                       TCP_WIN_MAX_OUT="", RETRANSMITTED_IN_BYTES="", RETRANSMITTED_IN_PKTS="",
                       RETRANSMITTED_OUT_BYTES="", RETRANSMITTED_OUT_PKTS="")
        result = pp.prepare_content(udp, record_number=1, dataset_sha256="x", require_supervision=True)
        self.assertTrue(result["content_ready"])

    def test_15_non_tcp_neutral_encoding(self):
        udp = row_with(PROTOCOL=17, CLIENT_TCP_FLAGS=255, SERVER_TCP_FLAGS=255,
                       RETRANSMITTED_IN_BYTES=99, RETRANSMITTED_IN_PKTS=9,
                       RETRANSMITTED_OUT_BYTES=88, RETRANSMITTED_OUT_PKTS=8,
                       TCP_WIN_MAX_IN=999, TCP_WIN_MAX_OUT=999)
        result = pp.prepare_content(udp, record_number=1, dataset_sha256="x", require_supervision=True)
        self.assertTrue(np.all(result["features"][list(pp.TCP_ENCODED_INDICES)] == 0))
        self.assertTrue(result["quality"]["semantic_flags"] & (1 << pp.SEMANTIC_FLAGS["NONZERO_TCP_SPECIFIC_ON_NON_TCP"]))

    def test_16_all_eight_l7_cases(self):
        cases = (("7", pp.Status.VALID), ("999.5", pp.Status.VALID), ("12.5", pp.Status.VALID),
                 ("0", pp.Status.VALID), ("", pp.Status.MISSING), ("bad", pp.Status.PARSE_INVALID),
                 ("NaN", pp.Status.NONFINITE), ("-1", pp.Status.NEGATIVE))
        baseline = None
        for raw, status in cases:
            with self.subTest(raw=raw):
                result = pp.prepare_content(row_with(L7_PROTO=raw), record_number=1,
                                            dataset_sha256="x", require_supervision=True)
                self.assertEqual(result["metadata"]["l7_status"], int(status))
                self.assertTrue(result["content_ready"])
                baseline = result["features"] if baseline is None else baseline
                np.testing.assert_array_equal(result["features"], baseline)

    def test_17_valid_zero_port_distinct_from_unavailable(self):
        tcp = pp.prepare_content(row_with(L4_SRC_PORT=0), record_number=1, dataset_sha256="x", require_supervision=True)
        self.assertEqual(tcp["metadata"]["src_port"], 0)
        self.assertEqual(tcp["metadata"]["src_port_status"], int(pp.Status.VALID))
        non_tcp = pp.prepare_content(row_with(PROTOCOL=1, L4_SRC_PORT=""), record_number=1,
                                     dataset_sha256="x", require_supervision=True)
        self.assertEqual(non_tcp["metadata"]["src_port"], 0)
        self.assertEqual(non_tcp["metadata"]["src_port_status"], int(pp.Status.MISSING))

    def test_18_invalid_mandatory_endpoint_and_protocol(self):
        for row in (row_with(IPV4_SRC_ADDR="999.1.1.1"), row_with(PROTOCOL="bad")):
            with self.assertRaises(pp.RecordError):
                pp.prepare_content(row, record_number=1, dataset_sha256="x", require_supervision=True)

    def test_19_non_tcp_udp_optional_port_availability(self):
        result = pp.prepare_content(row_with(PROTOCOL=1, L4_SRC_PORT="", L4_DST_PORT="bad"),
                                    record_number=1, dataset_sha256="x", require_supervision=True)
        self.assertTrue(result["content_ready"])
        self.assertEqual(result["metadata"]["src_port_status"], int(pp.Status.MISSING))
        self.assertEqual(result["metadata"]["dst_port_status"], int(pp.Status.PARSE_INVALID))

    def test_20_supervision_validation(self):
        for category, code in pp.SUPERVISION_CODES.items():
            label = 0 if category == "Benign" else 1
            self.assertEqual(pp.validate_supervision(str(label), category), (True, label, code))
        self.assertEqual(pp.validate_supervision("1", "Benign")[0], False)
        self.assertEqual(pp.validate_supervision("0", "Exploits")[0], False)

    def test_21_label_free_content_preparation(self):
        class GuardedRow(list):
            def __getitem__(self, key):
                if key in (pp.RAW_INDEX["Label"], pp.RAW_INDEX["Attack"]):
                    raise AssertionError("label-free preparation accessed supervision")
                return super().__getitem__(key)

        row = GuardedRow(row_with(Label="not available", Attack="not available"))
        result = pp.prepare_label_free_content(row, record_number=1, dataset_sha256="x")
        self.assertTrue(result["content_ready"])
        self.assertFalse(result["supervised_ready"])

    def test_22_semantic_flags(self):
        accepted = row_with(FLOW_END_MILLISECONDS=111, FLOW_DURATION_MILLISECONDS=10,
                            OUT_PKTS=0, OUT_BYTES=0, MIN_IP_PKT_LEN=0, SHORTEST_FLOW_PKT=40)
        result = pp.prepare_content(accepted, record_number=1, dataset_sha256="x", require_supervision=True)
        flags = int(result["quality"]["semantic_flags"])
        self.assertTrue(flags & (1 << pp.SEMANTIC_FLAGS["ACCEPTED_DURATION_MINUS_ONE_MS"]))
        self.assertTrue(flags & (1 << pp.SEMANTIC_FLAGS["ACCEPTED_ABSENT_OUTBOUND_MINIMUM_LENGTH"]))
        unexpected = pp.prepare_content(row_with(FLOW_END_MILLISECONDS=120), record_number=1,
                                        dataset_sha256="x", require_supervision=True)
        self.assertTrue(int(unexpected["quality"]["semantic_flags"]) &
                        (1 << pp.SEMANTIC_FLAGS["UNEXPECTED_DURATION_DISCREPANCY"]))

    def test_23_all_four_reference_hashes(self):
        fixtures = [
            ([481,9,750,11,24,24,113,94,112,52,52,94,132,2,172,2,10136,10136,34,8,10,35,10,11], 6,
             "0bc336a174bdba8fccff5341a97a6e2b5b1acf93fcf41d1b90c99c568a505b2f"),
            ([94022,88,2218,30,27,19,1033,1033,1024,40,40,1500,46883,41,781,7,16383,16383,118,11,29,121,35,41], 6,
             "5e13933edf3b1f906328567459bcc71826f3977a765e54652e23f49f3996f4bd"),
            ([130,2,162,2,0,0,0,0,0,65,65,81,0,0,0,0,0,0,0,0,0,0,0,0], 17,
             "d6aed032d947dcfd8e359500ab0e2874d9cd2993442c7c4bdd9af8f57a9531aa"),
            ([168,2,0,0,0,0,0,0,0,84,0,84,0,0,0,0,0,0,0,0,0,0,0,0], 17,
             "b706380379045b35b9cc5db33743f2e1874fbffe94a47e705d6c8020f67195a1"),
        ]
        for raw, protocol, expected in fixtures:
            row = row_with(PROTOCOL=protocol)
            for name, value in zip(pp.CORE_RAW_ORDER, raw):
                row[pp.RAW_INDEX[name]] = str(value)
            row[pp.RAW_INDEX["FLOW_END_MILLISECONDS"]] = str(100 + int(row[pp.RAW_INDEX["FLOW_DURATION_MILLISECONDS"]]))
            result = pp.prepare_content(row, record_number=1, dataset_sha256="x", require_supervision=True)
            self.assertEqual(vector_sha(result["features"]), expected)

    def test_24_exact_38_dimensional_order(self):
        self.assertEqual(len(pp.ENCODED_FEATURE_ORDER), 38)
        self.assertEqual(pp.ENCODED_FEATURE_ORDER[0:4], ("IN_BYTES", "IN_PKTS", "OUT_BYTES", "OUT_PKTS"))
        self.assertEqual(pp.ENCODED_FEATURE_ORDER[-1], "DST_TO_SRC_IAT_STDDEV")

    def test_25_finite_float32_output(self):
        features = pp.prepare_content(row_with(), record_number=1, dataset_sha256="x", require_supervision=True)["features"]
        self.assertEqual(features.dtype, np.dtype("<f4"))
        self.assertEqual(features.shape, (38,))
        self.assertTrue(np.isfinite(features).all())

    def test_26_identity_order_endpoint_timestamp_label_invariance(self):
        base = pp.prepare_content(row_with(), record_number=1, dataset_sha256="a", require_supervision=True)["features"]
        changed = row_with(FLOW_START_MILLISECONDS=200, FLOW_END_MILLISECONDS=210,
                           IPV4_SRC_ADDR="203.0.113.8", IPV4_DST_ADDR="203.0.113.9",
                           Label=1, Attack="Exploits")
        other = pp.prepare_content(changed, record_number=999, dataset_sha256="b", require_supervision=True)["features"]
        np.testing.assert_array_equal(base, other)

    def test_27_excluded_conditional_independence(self):
        base = pp.prepare_content(row_with(), record_number=1, dataset_sha256="x", require_supervision=True)["features"]
        changed = pp.prepare_content(row_with(MIN_TTL=1, MAX_TTL=255, DNS_QUERY_ID="bad",
                                              SRC_TO_DST_SECOND_BYTES="bad"), record_number=1,
                                     dataset_sha256="x", require_supervision=True)["features"]
        np.testing.assert_array_equal(base, changed)

    def test_28_exact_duplicate_retention(self):
        _, output, _, _ = prepare_one(self, [row_with(), row_with()])
        metadata = np.load(output / "train" / "metadata.npy", allow_pickle=False)
        features = np.load(output / "train" / "features.npy", allow_pickle=False)
        self.assertEqual(metadata["record_number"].tolist(), [1, 2])
        np.testing.assert_array_equal(features[0], features[1])

    def test_29_storage_dtype_item_sizes(self):
        self.assertEqual(pp.METADATA_DTYPE.itemsize, 52)
        self.assertEqual(pp.SUPERVISION_DTYPE.itemsize, 2)
        self.assertEqual(pp.QUALITY_DTYPE.itemsize, 28)
        self.assertEqual(38 * np.dtype("<f4").itemsize + 52 + 2 + 28, 234)

    def test_30_utf8_l7_round_trip(self):
        _, output, _, _ = prepare_one(self, [row_with(L7_PROTO="3.50")])
        metadata = np.load(output / "train" / "metadata.npy", allow_pickle=False)
        blob = (output / "train" / "l7_codes.bin").read_bytes()
        offset, length = int(metadata[0]["l7_offset"]), int(metadata[0]["l7_length"])
        self.assertEqual(blob[offset:offset + length].decode("utf-8"), "3.50")

    def test_31_missing_invalid_l7_storage_round_trip(self):
        _, output, _, _ = prepare_one(self, [row_with(L7_PROTO=""), row_with(L7_PROTO="bad")])
        metadata = np.load(output / "train" / "metadata.npy", allow_pickle=False)
        self.assertEqual(metadata["l7_length"].tolist(), [0, 0])
        self.assertEqual(metadata["l7_status"].tolist(), [int(pp.Status.MISSING), int(pp.Status.PARSE_INVALID)])
        self.assertEqual((output / "train" / "l7_codes.bin").read_bytes(), b"")

    def test_32_stable_sorting_with_timestamp_ties(self):
        rows = [row_with(FLOW_START_MILLISECONDS=100, FLOW_END_MILLISECONDS=110),
                row_with(FLOW_START_MILLISECONDS=90, FLOW_END_MILLISECONDS=100),
                row_with(FLOW_START_MILLISECONDS=100, FLOW_END_MILLISECONDS=110)]
        _, output, _, _ = prepare_one(self, rows)
        metadata = np.load(output / "train" / "metadata.npy", allow_pickle=False)
        self.assertEqual(metadata["record_number"].tolist(), [2, 1, 3])

    def test_33_row_alignment_after_sorting(self):
        rows = [row_with(FLOW_START_MILLISECONDS=200, FLOW_END_MILLISECONDS=210, IN_BYTES=10, Attack="Analysis", Label=1),
                row_with(FLOW_START_MILLISECONDS=100, FLOW_END_MILLISECONDS=110, IN_BYTES=20, Attack="Exploits", Label=1)]
        _, output, _, _ = prepare_one(self, rows)
        metadata = np.load(output / "train" / "metadata.npy", allow_pickle=False)
        features = np.load(output / "train" / "features.npy", allow_pickle=False)
        supervision = np.load(output / "train" / "supervision.npy", allow_pickle=False)
        self.assertEqual(metadata["record_number"].tolist(), [2, 1])
        self.assertEqual(features[:, 0].tolist(), [np.float32(math.log1p(20)), np.float32(math.log1p(10))])
        self.assertEqual(supervision["attack_code"].tolist(), [4, 1])

    def test_34_chunk_size_invariance(self):
        root = Path(self.tempdir.name)
        dataset = root / "input.csv"
        rows = [row_with(FLOW_START_MILLISECONDS=value, FLOW_END_MILLISECONDS=value + 10, IN_BYTES=value)
                for value in (300, 100, 200, 150)]
        write_csv(dataset, rows)
        spec = synthetic_spec(dataset, rows)
        outputs = []
        for chunk in (1, 3):
            output = root / f"out-{chunk}"
            pp.prepare_partition(dataset, "train", output, spec=spec, chunk_size=chunk)
            outputs.append(output)
        for name in ("features.npy", "metadata.npy", "supervision.npy", "quality.npy", "l7_codes.bin"):
            self.assertEqual((outputs[0] / "train" / name).read_bytes(), (outputs[1] / "train" / name).read_bytes())

    def test_35_memory_mapped_read_only_loading(self):
        _, output, _, _ = prepare_one(self, [row_with()])
        array = np.load(output / "train" / "features.npy", mmap_mode="r", allow_pickle=False)
        self.assertIsInstance(array, np.memmap)
        self.assertFalse(array.flags.writeable)

    def test_36_manifest_checksums_and_corruption_detection(self):
        _, output, _, _ = prepare_one(self, [row_with()])
        self.assertTrue(pp.verify_prepared_partition(output, "train")["verified"])
        with (output / "train" / "features.npy").open("ab") as handle:
            handle.write(b"corrupt")
        with self.assertRaises(pp.VerificationError):
            pp.verify_prepared_partition(output, "train")

    def test_37_truncated_or_malformed_output_detection(self):
        _, output, _, _ = prepare_one(self, [row_with()])
        (output / "train" / "metadata.npy").write_bytes(b"truncated")
        with self.assertRaises(pp.VerificationError):
            pp.verify_prepared_partition(output, "train")

    def test_38_invalid_requested_input_blocks_publication(self):
        root = Path(self.tempdir.name)
        dataset = root / "input.csv"
        rows = [row_with(IN_BYTES="bad")]
        write_csv(dataset, rows)
        spec = synthetic_spec(dataset, rows)
        output = root / "output"
        with self.assertRaises(pp.RecordError):
            pp.prepare_partition(dataset, "train", output, spec=spec)
        self.assertFalse((output / "train").exists())
        self.assertEqual(list(output.glob(".staging-*")), [])

    def test_39_existing_destination_protection(self):
        _, output, spec, _ = prepare_one(self, [row_with()])
        dataset = Path(self.tempdir.name) / "input.csv"
        with self.assertRaises(pp.PreprocessError):
            pp.prepare_partition(dataset, "train", output, spec=spec)

    def test_40_interrupted_incomplete_staging_detection(self):
        output = Path(self.tempdir.name) / "output"
        (output / ".staging-train-interrupted").mkdir(parents=True)
        with self.assertRaisesRegex(pp.VerificationError, "incomplete staging"):
            pp.verify_prepared_partition(output, "train")

    def test_41_root_partition_manifest_inconsistency(self):
        _, output, _, _ = prepare_one(self, [row_with()])
        root = json.loads((output / "manifest.json").read_text())
        root["prepared"]["train"]["manifest_sha256"] = "0" * 64
        (output / "manifest.json").write_text(json.dumps(root), encoding="utf-8")
        with self.assertRaisesRegex(pp.VerificationError, "root/partition"):
            pp.verify_prepared_partition(output, "train")

    def test_42_no_unauthorized_partition_feature_parsing(self):
        rows = [
            row_with(FLOW_START_MILLISECONDS=100, FLOW_END_MILLISECONDS=110),
            row_with(FLOW_START_MILLISECONDS=1100, FLOW_END_MILLISECONDS=1110, IN_BYTES="malformed"),
            row_with(FLOW_START_MILLISECONDS=2100, FLOW_END_MILLISECONDS=2110, IN_BYTES="malformed"),
            row_with(FLOW_START_MILLISECONDS=990, FLOW_END_MILLISECONDS=1010, IN_BYTES="malformed"),
        ]
        _, output, _, result = prepare_one(self, rows)
        self.assertTrue(result["verified"])
        self.assertEqual(np.load(output / "train" / "features.npy", allow_pickle=False).shape, (1, 38))

    def test_43_cli_help_and_side_effect_free_import(self):
        root = Path(__file__).resolve().parents[1]
        command = [sys.executable, "-B", str(root / "src" / "preprocess.py"), "--help"]
        completed = subprocess.run(command, cwd=root, capture_output=True, text=True, check=False)
        self.assertEqual(completed.returncode, 0)
        self.assertIn("inspect", completed.stdout)
        self.assertIn("prepare", completed.stdout)
        self.assertIn("verify", completed.stdout)

    def test_44_canonical_specification_fingerprint_deterministic(self):
        first = pp.sha256_canonical(pp.specification_document())
        second = pp.sha256_canonical(pp.specification_document())
        self.assertEqual(first, second)

    def test_45_output_safety(self):
        dataset = Path(self.tempdir.name) / "raw.csv"
        dataset.write_text("x", encoding="utf-8")
        with self.assertRaises(pp.PreprocessError):
            pp.validate_output_destination(dataset, dataset, production=False)
        with self.assertRaises(pp.PreprocessError):
            pp.validate_output_destination(dataset, pp.REPO_ROOT / "archive" / "bad", production=False)

    def test_46_uint_representability_prevents_wraparound(self):
        self.assertEqual(pp.parse_integral(str(2**64), maximum=np.iinfo(np.uint64).max)[0], pp.Status.OUT_OF_DOMAIN)
        self.assertEqual(pp.parse_integral("65536", maximum=np.iinfo(np.uint16).max)[0], pp.Status.OUT_OF_DOMAIN)

    def test_47_every_semantic_flag_bit(self):
        cases = {
            "ACCEPTED_DURATION_MINUS_ONE_MS": row_with(FLOW_END_MILLISECONDS=111),
            "ACCEPTED_ABSENT_OUTBOUND_MINIMUM_LENGTH": row_with(OUT_PKTS=0, OUT_BYTES=0, MIN_IP_PKT_LEN=0),
            "UNEXPECTED_DURATION_DISCREPANCY": row_with(FLOW_END_MILLISECONDS=120),
            "DIRECTIONAL_DURATION_EXCEEDS_OVERALL": row_with(DURATION_IN=11),
            "IN_BYTE_PACKET_ZERO_STATUS_INCONSISTENCY": row_with(IN_PKTS=0, IN_BYTES=100),
            "OUT_BYTE_PACKET_ZERO_STATUS_INCONSISTENCY": row_with(OUT_PKTS=0, OUT_BYTES=50),
            "BOTH_PACKET_COUNTERS_ZERO": row_with(IN_PKTS=0, IN_BYTES=0, OUT_PKTS=0, OUT_BYTES=0),
            "PACKET_MINIMUM_MAXIMUM_ORDERING_VIOLATION": row_with(LONGEST_FLOW_PKT=20),
            "UNEXPECTED_MINIMUM_LENGTH_DISCREPANCY": row_with(MIN_IP_PKT_LEN=41),
            "FORWARD_IAT_ORDERING_VIOLATION": row_with(SRC_TO_DST_IAT_MIN=6),
            "REVERSE_IAT_ORDERING_VIOLATION": row_with(DST_TO_SRC_IAT_MIN=5),
            "NONZERO_TCP_SPECIFIC_ON_NON_TCP": row_with(PROTOCOL=17, TCP_WIN_MAX_IN=1),
            "AGGREGATE_TCP_FLAG_OR_INCONSISTENCY": row_with(TCP_FLAGS=0),
            "RETRANSMISSION_COUNT_EXCEEDS_TOTAL": row_with(RETRANSMITTED_IN_PKTS=3),
            "TCP_WINDOW_EXCEEDS_65535": row_with(TCP_WIN_MAX_IN=65536),
            "RETRANSMISSION_ZERO_STATUS_INCONSISTENCY": row_with(RETRANSMITTED_IN_PKTS=1, RETRANSMITTED_IN_BYTES=0),
        }
        for name, row in cases.items():
            with self.subTest(name=name):
                result = pp.prepare_content(row, record_number=1, dataset_sha256="x", require_supervision=True)
                self.assertTrue(int(result["quality"]["semantic_flags"]) & (1 << pp.SEMANTIC_FLAGS[name]))

    def test_48_approved_schema_and_core_positions(self):
        self.assertEqual(len(pp.RAW_SCHEMA), 55)
        selected = tuple(pp.RAW_SCHEMA[position - 1] for position in pp.CORE_RAW_POSITIONS)
        self.assertEqual(selected, pp.CORE_RAW_ORDER)
        self.assertEqual(len(set(pp.RAW_SCHEMA)), 55)

    def test_49_published_partition_missing_root_index_detected(self):
        _, output, _, _ = prepare_one(self, [row_with()])
        (output / "manifest.json").unlink()
        with self.assertRaisesRegex(pp.VerificationError, "root manifest missing"):
            pp.verify_prepared_partition(output, "train")

    def test_50_incoming_retransmitted_bytes_exceed_total(self):
        flags, result = semantic_flags_for(RETRANSMITTED_IN_BYTES=101, RETRANSMITTED_IN_PKTS=1)
        self.assertTrue(flags & (1 << pp.SEMANTIC_FLAGS["RETRANSMISSION_COUNT_EXCEEDS_TOTAL"]))
        self.assertFalse(flags & (1 << pp.SEMANTIC_FLAGS["RETRANSMISSION_ZERO_STATUS_INCONSISTENCY"]))
        self.assertTrue(result["content_ready"])

    def test_51_outgoing_retransmitted_bytes_exceed_total(self):
        flags, result = semantic_flags_for(RETRANSMITTED_OUT_BYTES=51, RETRANSMITTED_OUT_PKTS=1)
        self.assertTrue(flags & (1 << pp.SEMANTIC_FLAGS["RETRANSMISSION_COUNT_EXCEEDS_TOTAL"]))
        self.assertFalse(flags & (1 << pp.SEMANTIC_FLAGS["RETRANSMISSION_ZERO_STATUS_INCONSISTENCY"]))
        self.assertTrue(result["content_ready"])

    def test_52_incoming_retransmitted_packets_exceed_total(self):
        flags, result = semantic_flags_for(RETRANSMITTED_IN_BYTES=1, RETRANSMITTED_IN_PKTS=3)
        self.assertTrue(flags & (1 << pp.SEMANTIC_FLAGS["RETRANSMISSION_COUNT_EXCEEDS_TOTAL"]))
        self.assertFalse(flags & (1 << pp.SEMANTIC_FLAGS["RETRANSMISSION_ZERO_STATUS_INCONSISTENCY"]))
        self.assertTrue(result["content_ready"])

    def test_53_outgoing_retransmitted_packets_exceed_total(self):
        flags, result = semantic_flags_for(RETRANSMITTED_OUT_BYTES=1, RETRANSMITTED_OUT_PKTS=2)
        self.assertTrue(flags & (1 << pp.SEMANTIC_FLAGS["RETRANSMISSION_COUNT_EXCEEDS_TOTAL"]))
        self.assertFalse(flags & (1 << pp.SEMANTIC_FLAGS["RETRANSMISSION_ZERO_STATUS_INCONSISTENCY"]))
        self.assertTrue(result["content_ready"])

    def test_54_multiple_retransmission_total_violations(self):
        flags, result = semantic_flags_for(
            RETRANSMITTED_IN_BYTES=101, RETRANSMITTED_IN_PKTS=3,
            RETRANSMITTED_OUT_BYTES=51, RETRANSMITTED_OUT_PKTS=2,
        )
        self.assertTrue(flags & (1 << pp.SEMANTIC_FLAGS["RETRANSMISSION_COUNT_EXCEEDS_TOTAL"]))
        self.assertTrue(result["content_ready"])

    def test_55_retransmission_values_equal_totals(self):
        flags, result = semantic_flags_for(
            RETRANSMITTED_IN_BYTES=100, RETRANSMITTED_IN_PKTS=2,
            RETRANSMITTED_OUT_BYTES=50, RETRANSMITTED_OUT_PKTS=1,
        )
        self.assertFalse(flags & (1 << pp.SEMANTIC_FLAGS["RETRANSMISSION_COUNT_EXCEEDS_TOTAL"]))
        self.assertTrue(result["content_ready"])

    def test_56_retransmission_values_within_totals(self):
        flags, result = semantic_flags_for(
            RETRANSMITTED_IN_BYTES=10, RETRANSMITTED_IN_PKTS=1,
            RETRANSMITTED_OUT_BYTES=10, RETRANSMITTED_OUT_PKTS=1,
        )
        self.assertFalse(flags & (1 << pp.SEMANTIC_FLAGS["RETRANSMISSION_COUNT_EXCEEDS_TOTAL"]))
        self.assertTrue(result["content_ready"])

    def test_57_bits_13_and_15_are_independent(self):
        bit13 = 1 << pp.SEMANTIC_FLAGS["RETRANSMISSION_COUNT_EXCEEDS_TOTAL"]
        bit15 = 1 << pp.SEMANTIC_FLAGS["RETRANSMISSION_ZERO_STATUS_INCONSISTENCY"]
        exceeds_only, _ = semantic_flags_for(RETRANSMITTED_IN_BYTES=101, RETRANSMITTED_IN_PKTS=1)
        zero_status_only, _ = semantic_flags_for(RETRANSMITTED_IN_BYTES=1, RETRANSMITTED_IN_PKTS=0)
        self.assertTrue(exceeds_only & bit13)
        self.assertFalse(exceeds_only & bit15)
        self.assertFalse(zero_status_only & bit13)
        self.assertTrue(zero_status_only & bit15)

    def test_58_accounting_warning_readiness_and_invalid_applicable_failure(self):
        flags, result = semantic_flags_for(RETRANSMITTED_IN_BYTES=101, RETRANSMITTED_IN_PKTS=1)
        self.assertTrue(flags & (1 << pp.SEMANTIC_FLAGS["RETRANSMISSION_COUNT_EXCEEDS_TOTAL"]))
        self.assertTrue(result["content_ready"])
        self.assertTrue(result["supervised_ready"])
        with self.assertRaises(pp.RecordError):
            pp.prepare_content(row_with(RETRANSMITTED_IN_BYTES=-1), record_number=1,
                               dataset_sha256="fixture", require_supervision=True)

    def test_59_invalid_excluded_operand_does_not_suppress_independent_warning(self):
        flags, result = semantic_flags_for(
            LONGEST_FLOW_PKT="invalid", RETRANSMITTED_IN_BYTES=101,
            RETRANSMITTED_IN_PKTS=1,
        )
        self.assertTrue(flags & (1 << pp.SEMANTIC_FLAGS["RETRANSMISSION_COUNT_EXCEEDS_TOTAL"]))
        self.assertTrue(result["content_ready"])

    def test_60_accepted_conventions_remain_distinct_from_warnings(self):
        flags, _ = semantic_flags_for(
            FLOW_END_MILLISECONDS=111, FLOW_DURATION_MILLISECONDS=10,
            OUT_PKTS=0, OUT_BYTES=0, MIN_IP_PKT_LEN=0, SHORTEST_FLOW_PKT=40,
        )
        self.assertTrue(flags & (1 << pp.SEMANTIC_FLAGS["ACCEPTED_DURATION_MINUS_ONE_MS"]))
        self.assertTrue(flags & (1 << pp.SEMANTIC_FLAGS["ACCEPTED_ABSENT_OUTBOUND_MINIMUM_LENGTH"]))
        self.assertFalse(flags & (1 << pp.SEMANTIC_FLAGS["UNEXPECTED_DURATION_DISCREPANCY"]))
        self.assertFalse(flags & (1 << pp.SEMANTIC_FLAGS["UNEXPECTED_MINIMUM_LENGTH_DISCREPANCY"]))
        self.assertEqual(set(pp.SEMANTIC_FLAGS), set(pp.SEMANTIC_FLAG_DEFINITIONS))
        self.assertEqual(set(pp.SEMANTIC_FLAGS.values()), set(range(16)))


if __name__ == "__main__":
    unittest.main()
