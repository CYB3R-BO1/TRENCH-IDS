"""Approved NF-UNSW-NB15-v3 F0 preprocessing pipeline.

Numerical lexical grammar
-------------------------
Integral measurements accept base-10 decimal strings understood by
``decimal.Decimal`` including exponent notation (for example ``3.0`` and
``3e0``). Empty strings are MISSING. Leading or trailing whitespace is not
accepted. Non-finite Decimal spellings are NONFINITE. Failure precedence is:
MISSING, PARSE_INVALID, NONFINITE, NEGATIVE, NONINTEGRAL, OUT_OF_DOMAIN.

Importing this module performs no dataset or filesystem operation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import ipaddress
import json
import math
import os
import platform
import shutil
import sys
import time
import uuid
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from enum import IntEnum
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np


RAW_SCHEMA: tuple[str, ...] = (
    "FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS", "IPV4_SRC_ADDR",
    "L4_SRC_PORT", "IPV4_DST_ADDR", "L4_DST_PORT", "PROTOCOL", "L7_PROTO",
    "IN_BYTES", "IN_PKTS", "OUT_BYTES", "OUT_PKTS", "TCP_FLAGS",
    "CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS", "FLOW_DURATION_MILLISECONDS",
    "DURATION_IN", "DURATION_OUT", "MIN_TTL", "MAX_TTL", "LONGEST_FLOW_PKT",
    "SHORTEST_FLOW_PKT", "MIN_IP_PKT_LEN", "MAX_IP_PKT_LEN",
    "SRC_TO_DST_SECOND_BYTES", "DST_TO_SRC_SECOND_BYTES",
    "RETRANSMITTED_IN_BYTES", "RETRANSMITTED_IN_PKTS",
    "RETRANSMITTED_OUT_BYTES", "RETRANSMITTED_OUT_PKTS",
    "SRC_TO_DST_AVG_THROUGHPUT", "DST_TO_SRC_AVG_THROUGHPUT",
    "NUM_PKTS_UP_TO_128_BYTES", "NUM_PKTS_128_TO_256_BYTES",
    "NUM_PKTS_256_TO_512_BYTES", "NUM_PKTS_512_TO_1024_BYTES",
    "NUM_PKTS_1024_TO_1514_BYTES", "TCP_WIN_MAX_IN", "TCP_WIN_MAX_OUT",
    "ICMP_TYPE", "ICMP_IPV4_TYPE", "DNS_QUERY_ID", "DNS_QUERY_TYPE",
    "DNS_TTL_ANSWER", "FTP_COMMAND_RET_CODE", "SRC_TO_DST_IAT_MIN",
    "SRC_TO_DST_IAT_MAX", "SRC_TO_DST_IAT_AVG", "SRC_TO_DST_IAT_STDDEV",
    "DST_TO_SRC_IAT_MIN", "DST_TO_SRC_IAT_MAX", "DST_TO_SRC_IAT_AVG",
    "DST_TO_SRC_IAT_STDDEV", "Label", "Attack",
)
RAW_INDEX: Mapping[str, int] = {name: index for index, name in enumerate(RAW_SCHEMA)}

CORE_RAW_ORDER: tuple[str, ...] = (
    "IN_BYTES", "IN_PKTS", "OUT_BYTES", "OUT_PKTS", "CLIENT_TCP_FLAGS",
    "SERVER_TCP_FLAGS", "FLOW_DURATION_MILLISECONDS", "DURATION_IN",
    "DURATION_OUT", "SHORTEST_FLOW_PKT", "MIN_IP_PKT_LEN", "MAX_IP_PKT_LEN",
    "RETRANSMITTED_IN_BYTES", "RETRANSMITTED_IN_PKTS",
    "RETRANSMITTED_OUT_BYTES", "RETRANSMITTED_OUT_PKTS", "TCP_WIN_MAX_IN",
    "TCP_WIN_MAX_OUT", "SRC_TO_DST_IAT_MAX", "SRC_TO_DST_IAT_AVG",
    "SRC_TO_DST_IAT_STDDEV", "DST_TO_SRC_IAT_MAX", "DST_TO_SRC_IAT_AVG",
    "DST_TO_SRC_IAT_STDDEV",
)
CORE_RAW_POSITIONS: tuple[int, ...] = (
    9, 10, 11, 12, 14, 15, 16, 17, 18, 22, 23, 24, 27, 28, 29, 30, 38,
    39, 47, 48, 49, 51, 52, 53,
)
FLAG_NAMES: tuple[str, ...] = ("FIN", "SYN", "RST", "PSH", "ACK", "URG", "ECE", "CWR")
ENCODED_FEATURE_ORDER: tuple[str, ...] = (
    "IN_BYTES", "IN_PKTS", "OUT_BYTES", "OUT_PKTS",
    *(f"CLIENT_TCP_{name}" for name in FLAG_NAMES),
    *(f"SERVER_TCP_{name}" for name in FLAG_NAMES),
    "FLOW_DURATION_MILLISECONDS", "DURATION_IN", "DURATION_OUT",
    "SHORTEST_FLOW_PKT", "MIN_IP_PKT_LEN", "MAX_IP_PKT_LEN",
    "RETRANSMITTED_IN_BYTES", "RETRANSMITTED_IN_PKTS",
    "RETRANSMITTED_OUT_BYTES", "RETRANSMITTED_OUT_PKTS", "TCP_WIN_MAX_IN",
    "TCP_WIN_MAX_OUT", "SRC_TO_DST_IAT_MAX", "SRC_TO_DST_IAT_AVG",
    "SRC_TO_DST_IAT_STDDEV", "DST_TO_SRC_IAT_MAX", "DST_TO_SRC_IAT_AVG",
    "DST_TO_SRC_IAT_STDDEV",
)
NUMERICAL_CORE: frozenset[str] = frozenset(CORE_RAW_ORDER) - {
    "CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS"
}
TCP_NUMERICAL: frozenset[str] = frozenset({
    "RETRANSMITTED_IN_BYTES", "RETRANSMITTED_IN_PKTS",
    "RETRANSMITTED_OUT_BYTES", "RETRANSMITTED_OUT_PKTS",
    "TCP_WIN_MAX_IN", "TCP_WIN_MAX_OUT",
})
TCP_RAW_FIELDS: frozenset[str] = TCP_NUMERICAL | {"CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS"}
TCP_ENCODED_INDICES: tuple[int, ...] = tuple(range(4, 20)) + tuple(range(26, 32))
TCP_CORE_INDICES: tuple[int, ...] = tuple(
    index for index, name in enumerate(CORE_RAW_ORDER) if name in TCP_RAW_FIELDS
)
NON_TCP_APPLICABLE_CORE_INDICES: tuple[int, ...] = tuple(
    index for index, name in enumerate(CORE_RAW_ORDER) if name not in TCP_RAW_FIELDS
)

T70 = 1_424_238_120_000
T85 = 1_424_250_480_000
EXPECTED_RAW_SHA256 = "4ebb97bd74412d566137d95a6fc3ffd8f374f1cf8cfe204d007848e7a668f9b5"
EXPECTED_RAW_SIZE = 577_360_958
EXPECTED_LOGICAL_RECORDS = 2_365_424
DEFAULT_CHUNK_SIZE = 65_536
VERIFICATION_CHUNK_SIZE = 65_536
PARTITIONS = ("train", "validation", "test")
SUPERVISION_CODES: Mapping[str, int] = {
    "Benign": 0, "Analysis": 1, "Backdoor": 2, "DoS": 3, "Exploits": 4,
    "Fuzzers": 5, "Generic": 6, "Reconnaissance": 7, "Shellcode": 8,
    "Worms": 9,
}
EXPECTED_STRICT_COUNTS: Mapping[str, int] = {
    "train": 1_655_479, "validation": 354_582, "test": 355_327,
}
EXPECTED_HISTORICAL_COUNTS: Mapping[str, int] = {
    "train": 1_655_502, "validation": 354_595, "test": 355_327,
}
EXPECTED_CATEGORY_COUNTS: Mapping[str, Mapping[str, int]] = {
    "train": {"Benign": 1_590_327, "Analysis": 646, "Backdoor": 3_253,
              "DoS": 3_231, "Exploits": 21_407, "Fuzzers": 17_591,
              "Generic": 9_234, "Reconnaissance": 8_300, "Shellcode": 1_407,
              "Worms": 83},
    "validation": {"Benign": 323_187, "Analysis": 286, "Backdoor": 146,
                   "DoS": 1_511, "Exploits": 10_518, "Fuzzers": 8_825,
                   "Generic": 5_289, "Reconnaissance": 4_216, "Shellcode": 566,
                   "Worms": 38},
    "test": {"Benign": 324_186, "Analysis": 294, "Backdoor": 1_260,
             "DoS": 1_236, "Exploits": 10_822, "Fuzzers": 7_399,
             "Generic": 5_127, "Reconnaissance": 4_558, "Shellcode": 408,
             "Worms": 37},
}


class Status(IntEnum):
    VALID = 0
    MISSING = 1
    PARSE_INVALID = 2
    NONFINITE = 3
    NEGATIVE = 4
    NONINTEGRAL = 5
    OUT_OF_DOMAIN = 6


SEMANTIC_FLAGS: Mapping[str, int] = {
    "ACCEPTED_DURATION_MINUS_ONE_MS": 0,
    "ACCEPTED_ABSENT_OUTBOUND_MINIMUM_LENGTH": 1,
    "UNEXPECTED_DURATION_DISCREPANCY": 2,
    "DIRECTIONAL_DURATION_EXCEEDS_OVERALL": 3,
    "IN_BYTE_PACKET_ZERO_STATUS_INCONSISTENCY": 4,
    "OUT_BYTE_PACKET_ZERO_STATUS_INCONSISTENCY": 5,
    "BOTH_PACKET_COUNTERS_ZERO": 6,
    "PACKET_MINIMUM_MAXIMUM_ORDERING_VIOLATION": 7,
    "UNEXPECTED_MINIMUM_LENGTH_DISCREPANCY": 8,
    "FORWARD_IAT_ORDERING_VIOLATION": 9,
    "REVERSE_IAT_ORDERING_VIOLATION": 10,
    "NONZERO_TCP_SPECIFIC_ON_NON_TCP": 11,
    "AGGREGATE_TCP_FLAG_OR_INCONSISTENCY": 12,
    "RETRANSMISSION_COUNT_EXCEEDS_TOTAL": 13,
    "TCP_WINDOW_EXCEEDS_65535": 14,
    "RETRANSMISSION_ZERO_STATUS_INCONSISTENCY": 15,
}
SEMANTIC_FLAG_DEFINITIONS: Mapping[str, str] = {
    "ACCEPTED_DURATION_MINUS_ONE_MS": "reported duration minus (end_ms - start_ms) equals -1 ms; accepted observation",
    "ACCEPTED_ABSENT_OUTBOUND_MINIMUM_LENGTH": "MIN_IP_PKT_LEN == 0 and OUT_PKTS == 0 and OUT_BYTES == 0 and SHORTEST_FLOW_PKT > 0; accepted observation",
    "UNEXPECTED_DURATION_DISCREPANCY": "reported duration minus (end_ms - start_ms) is neither 0 nor -1 ms",
    "DIRECTIONAL_DURATION_EXCEEDS_OVERALL": "DURATION_IN or DURATION_OUT exceeds FLOW_DURATION_MILLISECONDS when independently evaluable",
    "IN_BYTE_PACKET_ZERO_STATUS_INCONSISTENCY": "exactly one of IN_BYTES and IN_PKTS is zero",
    "OUT_BYTE_PACKET_ZERO_STATUS_INCONSISTENCY": "exactly one of OUT_BYTES and OUT_PKTS is zero",
    "BOTH_PACKET_COUNTERS_ZERO": "IN_PKTS == 0 and OUT_PKTS == 0",
    "PACKET_MINIMUM_MAXIMUM_ORDERING_VIOLATION": "SHORTEST_FLOW_PKT > LONGEST_FLOW_PKT or MIN_IP_PKT_LEN > MAX_IP_PKT_LEN when independently evaluable",
    "UNEXPECTED_MINIMUM_LENGTH_DISCREPANCY": "SHORTEST_FLOW_PKT != MIN_IP_PKT_LEN and the accepted absent-outbound representation does not apply",
    "FORWARD_IAT_ORDERING_VIOLATION": "any independently evaluable forward comparison MIN > AVG, AVG > MAX, or MIN > MAX is true",
    "REVERSE_IAT_ORDERING_VIOLATION": "any independently evaluable reverse comparison MIN > AVG, AVG > MAX, or MIN > MAX is true",
    "NONZERO_TCP_SPECIFIC_ON_NON_TCP": "a valid TCP-specific raw measurement is nonzero while PROTOCOL != 6",
    "AGGREGATE_TCP_FLAG_OR_INCONSISTENCY": "TCP_FLAGS != (CLIENT_TCP_FLAGS | SERVER_TCP_FLAGS) when all three operands are valid",
    "RETRANSMISSION_COUNT_EXCEEDS_TOTAL": "any independently evaluable directional retransmitted byte or packet measurement exceeds its corresponding byte or packet total",
    "TCP_WINDOW_EXCEEDS_65535": "TCP_WIN_MAX_IN or TCP_WIN_MAX_OUT exceeds 65535 when independently evaluable",
    "RETRANSMISSION_ZERO_STATUS_INCONSISTENCY": "exactly one of directional retransmitted bytes and retransmitted packets is zero",
}

METADATA_DTYPE = np.dtype([
    ("record_number", "<u8"), ("start_ms", "<u8"), ("end_ms", "<u8"),
    ("src_ipv4", "<u4"), ("dst_ipv4", "<u4"),
    ("src_port", "<u2"), ("dst_port", "<u2"), ("protocol", "u1"),
    ("src_port_status", "u1"), ("dst_port_status", "u1"), ("l7_status", "u1"),
    ("l7_offset", "<u8"), ("l7_length", "<u4"),
], align=False)
SUPERVISION_DTYPE = np.dtype([("label", "u1"), ("attack_code", "u1")], align=False)
QUALITY_DTYPE = np.dtype([
    ("core_status", "u1", (24,)), ("semantic_flags", "<u4"),
], align=False)

REPO_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_ROOT = REPO_ROOT / "data" / "processed"
DEFAULT_OUTPUT_ROOT = PROCESSED_ROOT / "NF-UNSW-NB15-v3" / "F0-v1"


class PreprocessError(RuntimeError):
    """Base pipeline error."""


class IdentityError(PreprocessError):
    """Dataset identity or schema mismatch."""


class RecordError(PreprocessError):
    """Invalid requested-partition record."""


class VerificationError(PreprocessError):
    """Prepared artifact verification failure."""


@dataclass(frozen=True)
class DatasetSpec:
    sha256: str
    size_bytes: int
    logical_records: int
    strict_counts: Mapping[str, int]
    historical_counts: Mapping[str, int]
    category_counts: Mapping[str, Mapping[str, int]]
    boundary_exclusions: int
    invalid_timestamps: int
    schema: tuple[str, ...] = RAW_SCHEMA
    t70: int = T70
    t85: int = T85
    name: str = "NF-UNSW-NB15-v3"
    encoding_version: str = "F0-v1"


@dataclass(frozen=True)
class SourceIdentity:
    size_bytes: int
    sha256: str
    mtime_ns: int


PRODUCTION_SPEC = DatasetSpec(
    sha256=EXPECTED_RAW_SHA256,
    size_bytes=EXPECTED_RAW_SIZE,
    logical_records=EXPECTED_LOGICAL_RECORDS,
    strict_counts=EXPECTED_STRICT_COUNTS,
    historical_counts=EXPECTED_HISTORICAL_COUNTS,
    category_counts=EXPECTED_CATEGORY_COUNTS,
    boundary_exclusions=36,
    invalid_timestamps=0,
)


def sha256_file(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256_canonical(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def parse_decimal(raw: str | None) -> tuple[Status, Decimal | None]:
    if raw is None or raw == "":
        return Status.MISSING, None
    if raw.strip() != raw:
        return Status.PARSE_INVALID, None
    try:
        value = Decimal(raw)
    except InvalidOperation:
        return Status.PARSE_INVALID, None
    if not value.is_finite():
        return Status.NONFINITE, None
    if value < 0:
        return Status.NEGATIVE, None
    return Status.VALID, value


def parse_integral(
    raw: str | None,
    *,
    minimum: int = 0,
    maximum: int | None = None,
) -> tuple[Status, int | None]:
    status, decimal_value = parse_decimal(raw)
    if status != Status.VALID:
        return status, None
    assert decimal_value is not None
    if decimal_value != decimal_value.to_integral_value():
        return Status.NONINTEGRAL, None
    value = int(decimal_value)
    if value < minimum or (maximum is not None and value > maximum):
        return Status.OUT_OF_DOMAIN, None
    return Status.VALID, value


def parse_ipv4(raw: str | None) -> tuple[Status, int | None]:
    if raw is None or raw == "":
        return Status.MISSING, None
    if raw.strip() != raw:
        return Status.PARSE_INVALID, None
    try:
        address = ipaddress.ip_address(raw)
    except ValueError:
        return Status.PARSE_INVALID, None
    if address.version != 4:
        return Status.OUT_OF_DOMAIN, None
    value = int(address)
    if not 0 <= value <= np.iinfo(np.uint32).max:
        return Status.OUT_OF_DOMAIN, None
    return Status.VALID, value


def historical_partition(start_ms: int, spec: DatasetSpec = PRODUCTION_SPEC) -> str:
    if start_ms < spec.t70:
        return "train"
    if start_ms < spec.t85:
        return "validation"
    return "test"


def strict_partition(start_ms: int, end_ms: int, spec: DatasetSpec = PRODUCTION_SPEC) -> str:
    if start_ms < 0 or end_ms < start_ms:
        return "invalid"
    if end_ms < spec.t70:
        return "train"
    if spec.t70 <= start_ms <= end_ms < spec.t85:
        return "validation"
    if spec.t85 <= start_ms <= end_ms:
        return "test"
    return "boundary_exclusion"


def crossed_boundaries(start_ms: int, end_ms: int, spec: DatasetSpec = PRODUCTION_SPEC) -> tuple[str, ...]:
    crossed: list[str] = []
    if start_ms < spec.t70 <= end_ms:
        crossed.append("t70")
    if start_ms < spec.t85 <= end_ms:
        crossed.append("t85")
    return tuple(crossed)


def validate_supervision(label_raw: str | None, attack: str | None) -> tuple[bool, int | None, int | None]:
    if label_raw not in ("0", "1") or attack not in SUPERVISION_CODES:
        return False, None, None
    label = int(label_raw)
    assert label is not None and attack is not None
    consistent = (label == 0 and attack == "Benign") or (label == 1 and attack != "Benign")
    if not consistent:
        return False, None, None
    return True, label, SUPERVISION_CODES[attack]


def parse_l7(raw: str | None) -> dict[str, Any]:
    status, value = parse_decimal(raw)
    valid = status == Status.VALID
    return {
        "status": status,
        "available": valid,
        "raw_identity": raw if valid else None,
        "fractional": valid and value != value.to_integral_value(),
        "numeric_zero": valid and value == 0,
    }


def _set_flag(flags: np.uint32, name: str, condition: bool) -> np.uint32:
    if condition:
        return np.uint32(flags | np.uint32(1 << SEMANTIC_FLAGS[name]))
    return flags


def _valid_integral(row: Sequence[str], name: str, *, maximum: int | None = None) -> tuple[Status, int | None]:
    return parse_integral(row[RAW_INDEX[name]], minimum=0, maximum=maximum)


def _log1p_float32(value: int, field_name: str, record_number: int) -> np.float32:
    try:
        transformed = np.float32(math.log1p(value))
    except (OverflowError, ValueError) as error:
        raise RecordError(f"record {record_number}: nonrepresentable transformation for {field_name}") from error
    if not np.isfinite(transformed):
        raise RecordError(f"record {record_number}: nonfinite transformation for {field_name}")
    return transformed


def _semantic_flags(
    row: Sequence[str],
    start_ms: int,
    end_ms: int,
    protocol: int,
    core_statuses: Mapping[str, Status],
    core_values: Mapping[str, int | None],
) -> np.uint32:
    flags = np.uint32(0)
    duration = core_values["FLOW_DURATION_MILLISECONDS"]
    if core_statuses["FLOW_DURATION_MILLISECONDS"] == Status.VALID:
        discrepancy = duration - (end_ms - start_ms)  # type: ignore[operator]
        flags = _set_flag(flags, "ACCEPTED_DURATION_MINUS_ONE_MS", discrepancy == -1)
        flags = _set_flag(flags, "UNEXPECTED_DURATION_DISCREPANCY", discrepancy not in (0, -1))
        for name in ("DURATION_IN", "DURATION_OUT"):
            if core_statuses[name] == Status.VALID:
                flags = _set_flag(flags, "DIRECTIONAL_DURATION_EXCEEDS_OVERALL", core_values[name] > duration)

    for direction, packet_name, byte_name, flag_name in (
        ("IN", "IN_PKTS", "IN_BYTES", "IN_BYTE_PACKET_ZERO_STATUS_INCONSISTENCY"),
        ("OUT", "OUT_PKTS", "OUT_BYTES", "OUT_BYTE_PACKET_ZERO_STATUS_INCONSISTENCY"),
    ):
        del direction
        if core_statuses[packet_name] == core_statuses[byte_name] == Status.VALID:
            flags = _set_flag(flags, flag_name, (core_values[packet_name] == 0) != (core_values[byte_name] == 0))
    if core_statuses["IN_PKTS"] == core_statuses["OUT_PKTS"] == Status.VALID:
        flags = _set_flag(flags, "BOTH_PACKET_COUNTERS_ZERO", core_values["IN_PKTS"] == core_values["OUT_PKTS"] == 0)

    longest_status, longest = _valid_integral(row, "LONGEST_FLOW_PKT")
    if longest_status == Status.VALID and core_statuses["SHORTEST_FLOW_PKT"] == Status.VALID:
        flags = _set_flag(flags, "PACKET_MINIMUM_MAXIMUM_ORDERING_VIOLATION", core_values["SHORTEST_FLOW_PKT"] > longest)
    if core_statuses["MIN_IP_PKT_LEN"] == core_statuses["MAX_IP_PKT_LEN"] == Status.VALID:
        flags = _set_flag(flags, "PACKET_MINIMUM_MAXIMUM_ORDERING_VIOLATION", core_values["MIN_IP_PKT_LEN"] > core_values["MAX_IP_PKT_LEN"])
    needed = ("MIN_IP_PKT_LEN", "OUT_PKTS", "OUT_BYTES", "SHORTEST_FLOW_PKT")
    if all(core_statuses[name] == Status.VALID for name in needed):
        accepted_min = (
            core_values["MIN_IP_PKT_LEN"] == 0
            and core_values["OUT_PKTS"] == 0
            and core_values["OUT_BYTES"] == 0
            and core_values["SHORTEST_FLOW_PKT"] > 0
        )
        mismatch = core_values["SHORTEST_FLOW_PKT"] != core_values["MIN_IP_PKT_LEN"]
        flags = _set_flag(flags, "ACCEPTED_ABSENT_OUTBOUND_MINIMUM_LENGTH", accepted_min)
        flags = _set_flag(flags, "UNEXPECTED_MINIMUM_LENGTH_DISCREPANCY", mismatch and not accepted_min)

    for prefix, flag_name in (
        ("SRC_TO_DST", "FORWARD_IAT_ORDERING_VIOLATION"),
        ("DST_TO_SRC", "REVERSE_IAT_ORDERING_VIOLATION"),
    ):
        min_status, minimum = _valid_integral(row, f"{prefix}_IAT_MIN")
        max_name, avg_name = f"{prefix}_IAT_MAX", f"{prefix}_IAT_AVG"
        violation = False
        if min_status == Status.VALID and core_statuses[avg_name] == Status.VALID:
            violation = violation or minimum > core_values[avg_name]
        if core_statuses[avg_name] == core_statuses[max_name] == Status.VALID:
            violation = violation or core_values[avg_name] > core_values[max_name]
        if min_status == Status.VALID and core_statuses[max_name] == Status.VALID:
            violation = violation or minimum > core_values[max_name]
        flags = _set_flag(flags, flag_name, violation)

    if protocol != 6:
        nonzero = False
        for name in TCP_RAW_FIELDS:
            maximum = 255 if name.endswith("TCP_FLAGS") else None
            status, value = _valid_integral(row, name, maximum=maximum)
            nonzero = nonzero or (status == Status.VALID and value != 0)
        flags = _set_flag(flags, "NONZERO_TCP_SPECIFIC_ON_NON_TCP", nonzero)

    aggregate_status, aggregate = _valid_integral(row, "TCP_FLAGS", maximum=255)
    if aggregate_status == Status.VALID and all(core_statuses[name] == Status.VALID for name in ("CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS")):
        expected = core_values["CLIENT_TCP_FLAGS"] | core_values["SERVER_TCP_FLAGS"]  # type: ignore[operator]
        flags = _set_flag(flags, "AGGREGATE_TCP_FLAG_OR_INCONSISTENCY", aggregate != expected)

    for retrans_name, total_name in (
        ("RETRANSMITTED_IN_BYTES", "IN_BYTES"),
        ("RETRANSMITTED_OUT_BYTES", "OUT_BYTES"),
        ("RETRANSMITTED_IN_PKTS", "IN_PKTS"),
        ("RETRANSMITTED_OUT_PKTS", "OUT_PKTS"),
    ):
        if core_statuses[retrans_name] == core_statuses[total_name] == Status.VALID:
            flags = _set_flag(flags, "RETRANSMISSION_COUNT_EXCEEDS_TOTAL", core_values[retrans_name] > core_values[total_name])
    for name in ("TCP_WIN_MAX_IN", "TCP_WIN_MAX_OUT"):
        if core_statuses[name] == Status.VALID:
            flags = _set_flag(flags, "TCP_WINDOW_EXCEEDS_65535", core_values[name] > 65_535)
    for bytes_name, packets_name in (
        ("RETRANSMITTED_IN_BYTES", "RETRANSMITTED_IN_PKTS"),
        ("RETRANSMITTED_OUT_BYTES", "RETRANSMITTED_OUT_PKTS"),
    ):
        if core_statuses[bytes_name] == core_statuses[packets_name] == Status.VALID:
            flags = _set_flag(
                flags, "RETRANSMISSION_ZERO_STATUS_INCONSISTENCY",
                (core_values[bytes_name] == 0) != (core_values[packets_name] == 0),
            )
    return flags


def prepare_content(
    row: Sequence[str],
    *,
    record_number: int,
    dataset_sha256: str,
    require_supervision: bool,
    spec: DatasetSpec = PRODUCTION_SPEC,
) -> dict[str, Any]:
    if len(row) != len(spec.schema):
        raise RecordError(f"record {record_number}: expected {len(spec.schema)} fields, found {len(row)}")
    start_status, start_ms = _valid_integral(row, "FLOW_START_MILLISECONDS", maximum=np.iinfo(np.uint64).max)
    end_status, end_ms = _valid_integral(row, "FLOW_END_MILLISECONDS", maximum=np.iinfo(np.uint64).max)
    if start_status != Status.VALID or end_status != Status.VALID or end_ms < start_ms:  # type: ignore[operator]
        raise RecordError(f"record {record_number}: invalid timestamp")
    if strict_partition(start_ms, end_ms, spec) not in PARTITIONS:  # type: ignore[arg-type]
        raise RecordError(f"record {record_number}: not temporally eligible")

    src_status, src_ipv4 = parse_ipv4(row[RAW_INDEX["IPV4_SRC_ADDR"]])
    dst_status, dst_ipv4 = parse_ipv4(row[RAW_INDEX["IPV4_DST_ADDR"]])
    protocol_status, protocol = _valid_integral(row, "PROTOCOL", maximum=255)
    if src_status != Status.VALID or dst_status != Status.VALID or protocol_status != Status.VALID:
        raise RecordError(f"record {record_number}: invalid mandatory endpoint or protocol identity")
    src_port_status, src_port = _valid_integral(row, "L4_SRC_PORT", maximum=65_535)
    dst_port_status, dst_port = _valid_integral(row, "L4_DST_PORT", maximum=65_535)
    if protocol in (6, 17) and (src_port_status != Status.VALID or dst_port_status != Status.VALID):
        raise RecordError(f"record {record_number}: invalid mandatory TCP/UDP port")
    stored_src_port = src_port if src_port_status == Status.VALID else 0
    stored_dst_port = dst_port if dst_port_status == Status.VALID else 0

    l7 = parse_l7(row[RAW_INDEX["L7_PROTO"]])
    core_statuses: dict[str, Status] = {}
    core_values: dict[str, int | None] = {}
    for name in CORE_RAW_ORDER:
        maximum = 255 if name in ("CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS") else None
        status, value = _valid_integral(row, name, maximum=maximum)
        core_statuses[name] = status
        core_values[name] = value
    applicable = set(CORE_RAW_ORDER) if protocol == 6 else set(CORE_RAW_ORDER) - set(TCP_RAW_FIELDS)
    failures = [name for name in applicable if core_statuses[name] != Status.VALID]
    if failures:
        details = ", ".join(f"{name}={core_statuses[name].name}" for name in sorted(failures))
        raise RecordError(f"record {record_number}: invalid applicable F0 measurement(s): {details}")

    vector: list[np.float32] = []
    for name in ("IN_BYTES", "IN_PKTS", "OUT_BYTES", "OUT_PKTS"):
        vector.append(_log1p_float32(core_values[name], name, record_number))  # type: ignore[arg-type]
    for name in ("CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS"):
        mask = core_values[name] if protocol == 6 else 0
        vector.extend(np.float32((mask >> bit_index) & 1) for bit_index in range(8))  # type: ignore[operator]
    tail = CORE_RAW_ORDER[6:]
    for name in tail:
        if protocol != 6 and name in TCP_NUMERICAL:
            vector.append(np.float32(0.0))
        else:
            vector.append(_log1p_float32(core_values[name], name, record_number))  # type: ignore[arg-type]
    features = np.asarray(vector, dtype="<f4")
    if features.shape != (38,) or not np.isfinite(features).all():
        raise RecordError(f"record {record_number}: F0 transformation is not finite 38-dimensional Float32")

    if require_supervision:
        supervision_valid, label, attack_code = validate_supervision(
            row[RAW_INDEX["Label"]], row[RAW_INDEX["Attack"]]
        )
        if not supervision_valid:
            raise RecordError(f"record {record_number}: invalid supervision")
    else:
        # Natural-inference content preparation deliberately does not read or
        # interpret either supervisory column.
        supervision_valid, label, attack_code = False, None, None
    semantic_flags = _semantic_flags(row, start_ms, end_ms, protocol, core_statuses, core_values)  # type: ignore[arg-type]
    return {
        "identity": (dataset_sha256, record_number),
        "features": features,
        "metadata": {
            "record_number": record_number, "start_ms": start_ms, "end_ms": end_ms,
            "src_ipv4": src_ipv4, "dst_ipv4": dst_ipv4,
            "src_port": stored_src_port, "dst_port": stored_dst_port,
            "protocol": protocol, "src_port_status": int(src_port_status),
            "dst_port_status": int(dst_port_status), "l7_status": int(l7["status"]),
        },
        "l7_raw": l7["raw_identity"],
        "quality": {
            "core_status": np.asarray([int(core_statuses[name]) for name in CORE_RAW_ORDER], dtype="u1"),
            "semantic_flags": semantic_flags,
        },
        "supervision": {
            "valid": supervision_valid, "label": label, "attack_code": attack_code,
        },
        "content_ready": True,
        "supervised_ready": supervision_valid,
    }


def prepare_label_free_content(
    row: Sequence[str], *, record_number: int, dataset_sha256: str, spec: DatasetSpec = PRODUCTION_SPEC
) -> dict[str, Any]:
    return prepare_content(
        row, record_number=record_number, dataset_sha256=dataset_sha256,
        require_supervision=False, spec=spec,
    )


def capture_source_identity(dataset: Path, spec: DatasetSpec = PRODUCTION_SPEC) -> SourceIdentity:
    dataset = dataset.resolve()
    if not dataset.is_file():
        raise IdentityError(f"dataset does not exist: {dataset}")
    before = dataset.stat()
    if before.st_size != spec.size_bytes:
        raise IdentityError(f"dataset size mismatch: expected {spec.size_bytes}, found {before.st_size}")
    digest = sha256_file(dataset)
    after = dataset.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise IdentityError("dataset size or modification timestamp changed during identity verification")
    if digest != spec.sha256:
        raise IdentityError(f"dataset SHA-256 mismatch: expected {spec.sha256}, found {digest}")
    with dataset.open("r", encoding="utf-8", errors="strict", newline="") as handle:
        reader = csv.reader(handle, strict=True)
        try:
            header = tuple(next(reader))
        except StopIteration as error:
            raise IdentityError("dataset is empty") from error
    if header != spec.schema:
        raise IdentityError("ordered CSV schema mismatch")
    return SourceIdentity(size_bytes=after.st_size, sha256=digest, mtime_ns=after.st_mtime_ns)


def verify_dataset_identity(dataset: Path, spec: DatasetSpec = PRODUCTION_SPEC) -> str:
    return capture_source_identity(dataset, spec).sha256


def _new_counters() -> dict[str, Any]:
    return {
        "source_records": 0,
        "historical": {partition: 0 for partition in PARTITIONS},
        "strict": {partition: 0 for partition in PARTITIONS},
        "categories": {partition: {category: 0 for category in SUPERVISION_CODES} for partition in PARTITIONS},
        "boundary_exclusions": 0,
        "invalid_timestamps": 0,
        "invalid_supervision": 0,
    }


def _check_population_counters(counters: Mapping[str, Any], spec: DatasetSpec) -> None:
    if counters["source_records"] != spec.logical_records:
        raise IdentityError(f"logical record count mismatch: {counters['source_records']} != {spec.logical_records}")
    if counters["historical"] != dict(spec.historical_counts):
        raise IdentityError(f"historical partition counts mismatch: {counters['historical']}")
    if counters["strict"] != dict(spec.strict_counts):
        raise IdentityError(f"strict partition counts mismatch: {counters['strict']}")
    if counters["boundary_exclusions"] != spec.boundary_exclusions:
        raise IdentityError("boundary exclusion count mismatch")
    if counters["invalid_timestamps"] != spec.invalid_timestamps:
        raise IdentityError("invalid timestamp count mismatch")
    if counters["invalid_supervision"] != 0:
        raise IdentityError(f"invalid supervision metadata: {counters['invalid_supervision']} record(s)")
    expected_categories = {partition: dict(spec.category_counts[partition]) for partition in PARTITIONS}
    if counters["categories"] != expected_categories:
        raise IdentityError(f"strict category counts mismatch: {counters['categories']}")


def _update_metadata_counters(
    counters: dict[str, Any], row: Sequence[str], record_number: int, spec: DatasetSpec
) -> tuple[str, int | None, int | None, dict[str, Any] | None]:
    counters["source_records"] += 1
    start_status, start_ms = _valid_integral(row, "FLOW_START_MILLISECONDS", maximum=np.iinfo(np.uint64).max)
    end_status, end_ms = _valid_integral(row, "FLOW_END_MILLISECONDS", maximum=np.iinfo(np.uint64).max)
    if start_status != Status.VALID or end_status != Status.VALID or end_ms < start_ms:  # type: ignore[operator]
        counters["invalid_timestamps"] += 1
        return "invalid", None, None, None
    history = historical_partition(start_ms, spec)  # type: ignore[arg-type]
    counters["historical"][history] += 1
    strict = strict_partition(start_ms, end_ms, spec)  # type: ignore[arg-type]
    if strict in PARTITIONS:
        counters["strict"][strict] += 1
        attack = row[RAW_INDEX["Attack"]]
        if not validate_supervision(row[RAW_INDEX["Label"]], attack)[0]:
            counters["invalid_supervision"] += 1
        if attack in counters["categories"][strict]:
            counters["categories"][strict][attack] += 1
        else:
            counters["categories"][strict][attack] = 1
        return strict, start_ms, end_ms, None
    counters["boundary_exclusions"] += 1
    exclusion = {
        "record_number": record_number, "start_ms": start_ms, "end_ms": end_ms,
        "historical_partition": history,
        "crossed_boundaries": list(crossed_boundaries(start_ms, end_ms, spec)),
        "label": row[RAW_INDEX["Label"]], "attack": row[RAW_INDEX["Attack"]],
        "reason": "completed flow crosses a frozen chronological cutoff",
    }
    return strict, start_ms, end_ms, exclusion


def inspect_dataset(dataset: Path, spec: DatasetSpec = PRODUCTION_SPEC) -> dict[str, Any]:
    digest = verify_dataset_identity(dataset, spec)
    counters = _new_counters()
    with dataset.open("r", encoding="utf-8", errors="strict", newline="") as handle:
        reader = csv.reader(handle, strict=True)
        header = tuple(next(reader))
        if header != spec.schema:
            raise IdentityError("ordered CSV schema mismatch")
        for record_number, row in enumerate(reader, 1):
            if len(row) != len(spec.schema):
                raise IdentityError(f"record {record_number}: row width {len(row)} != {len(spec.schema)}")
            _update_metadata_counters(counters, row, record_number, spec)
    _check_population_counters(counters, spec)
    return {"dataset_sha256": digest, "schema": list(spec.schema), **counters, "feature_content_inspected": False}


def specification_document(spec: DatasetSpec = PRODUCTION_SPEC) -> dict[str, Any]:
    return {
        "dataset": {"name": spec.name, "sha256": spec.sha256, "size_bytes": spec.size_bytes,
                    "logical_records": spec.logical_records, "raw_schema": list(spec.schema)},
        "encoding": {"version": spec.encoding_version, "raw_core_order": list(CORE_RAW_ORDER),
                     "raw_core_positions": list(CORE_RAW_POSITIONS),
                     "encoded_order": list(ENCODED_FEATURE_ORDER),
                     "numerical_transform": "numpy.float32(math.log1p(validated_integer))",
                     "tcp_protocol": 6, "tcp_nonapplicable_encoding": "neutral zero"},
        "temporal": {"t70": spec.t70, "t85": spec.t85,
                     "strict_rules": {"train": "0 <= start <= end < t70",
                                      "validation": "t70 <= start <= end < t85",
                                      "test": "t85 <= start <= end"},
                     "boundary_crossing": "exclude, do not reassign"},
        "expected": {"strict_counts": dict(spec.strict_counts),
                     "historical_counts": dict(spec.historical_counts),
                     "category_counts": {key: dict(value) for key, value in spec.category_counts.items()},
                     "boundary_exclusions": spec.boundary_exclusions,
                     "invalid_timestamps": spec.invalid_timestamps},
        "identity": "(dataset_sha256, one-based logical CSV record number)",
        "duplicates": "retain exact duplicate records with distinct stable IDs",
        "sort_key": ["start_ms", "record_number"],
        "dtypes": {"features": "<f4[38]", "metadata": METADATA_DTYPE.descr,
                   "supervision": SUPERVISION_DTYPE.descr, "quality": QUALITY_DTYPE.descr},
        "statuses": {status.name: int(status) for status in Status},
        "semantic_flags": dict(SEMANTIC_FLAGS),
        "semantic_flag_definitions": dict(SEMANTIC_FLAG_DEFINITIONS),
        "supervision_codes": dict(SUPERVISION_CODES),
        "l7": {"valid_identity": "exact raw UTF-8 bytes", "missing_or_invalid": "length zero, no identity",
               "vocabulary": "none", "graph_representation": "deferred"},
    }


def _path_is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def validate_output_destination(dataset: Path, output_root: Path, *, production: bool) -> None:
    dataset = dataset.resolve()
    output_root = output_root.resolve()
    if output_root == dataset or _path_is_within(dataset, output_root):
        raise PreprocessError("output destination overlaps the raw dataset")
    archive = REPO_ROOT / "archive"
    if _path_is_within(output_root, archive) or output_root == archive:
        raise PreprocessError("output destination overlaps archive")
    if production and not _path_is_within(output_root, PROCESSED_ROOT.resolve()):
        raise PreprocessError(f"production output must be inside {PROCESSED_ROOT}")


def _atomic_write_json(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, indent=2, sort_keys=True, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _file_evidence(path: Path) -> dict[str, Any]:
    return {"size_bytes": path.stat().st_size, "sha256": sha256_file(path)}


def _flush_close(*arrays: np.memmap) -> None:
    for array in arrays:
        array.flush()
    for array in arrays:
        mapping = getattr(array, "_mmap", None)
        if mapping is not None:
            mapping.close()


def _create_memmaps(staging: Path, capacity: int) -> tuple[np.memmap, np.memmap, np.memmap, np.memmap]:
    features = np.lib.format.open_memmap(staging / "features.unsorted.npy", mode="w+", dtype="<f4", shape=(capacity, 38))
    metadata = np.lib.format.open_memmap(staging / "metadata.unsorted.npy", mode="w+", dtype=METADATA_DTYPE, shape=(capacity,))
    supervision = np.lib.format.open_memmap(staging / "supervision.unsorted.npy", mode="w+", dtype=SUPERVISION_DTYPE, shape=(capacity,))
    quality = np.lib.format.open_memmap(staging / "quality.unsorted.npy", mode="w+", dtype=QUALITY_DTYPE, shape=(capacity,))
    return features, metadata, supervision, quality


def _sort_staged_arrays(staging: Path, capacity: int, chunk_size: int) -> None:
    source_features = np.load(staging / "features.unsorted.npy", mmap_mode="r", allow_pickle=False)
    source_metadata = np.load(staging / "metadata.unsorted.npy", mmap_mode="r", allow_pickle=False)
    source_supervision = np.load(staging / "supervision.unsorted.npy", mmap_mode="r", allow_pickle=False)
    source_quality = np.load(staging / "quality.unsorted.npy", mmap_mode="r", allow_pickle=False)
    permutation = np.lexsort((source_metadata["record_number"], source_metadata["start_ms"]))
    targets = (
        np.lib.format.open_memmap(staging / "features.npy", mode="w+", dtype="<f4", shape=(capacity, 38)),
        np.lib.format.open_memmap(staging / "metadata.npy", mode="w+", dtype=METADATA_DTYPE, shape=(capacity,)),
        np.lib.format.open_memmap(staging / "supervision.npy", mode="w+", dtype=SUPERVISION_DTYPE, shape=(capacity,)),
        np.lib.format.open_memmap(staging / "quality.npy", mode="w+", dtype=QUALITY_DTYPE, shape=(capacity,)),
    )
    sources = (source_features, source_metadata, source_supervision, source_quality)
    for begin in range(0, capacity, chunk_size):
        end = min(begin + chunk_size, capacity)
        selected = permutation[begin:end]
        for target, source in zip(targets, sources):
            target[begin:end] = source[selected]
    _flush_close(*targets)
    for source in sources:
        mapping = getattr(source, "_mmap", None)
        if mapping is not None:
            mapping.close()
    for name in ("features.unsorted.npy", "metadata.unsorted.npy", "supervision.unsorted.npy", "quality.unsorted.npy"):
        (staging / name).unlink()


def _partition_manifest(
    staging: Path, dataset: Path, partition: str, spec: DatasetSpec, counters: Mapping[str, Any],
    elapsed_seconds: float, chunk_size: int, source_identity: SourceIdentity,
) -> dict[str, Any]:
    specification = specification_document(spec)
    files = {name: _file_evidence(staging / name) for name in (
        "features.npy", "metadata.npy", "supervision.npy", "quality.npy", "l7_codes.bin"
    )}
    count = spec.strict_counts[partition]
    canonical = {
        "completion_status": "complete", "partition": partition,
        "dataset": {"path_name": dataset.name, "sha256": spec.sha256,
                    "size_bytes": spec.size_bytes, "source_record_count": spec.logical_records,
                    "ordered_raw_schema": list(spec.schema)},
        "configuration": {"name": spec.name, "encoding_version": spec.encoding_version,
                          "specification_fingerprint": sha256_canonical(specification),
                          "source_code_fingerprint": sha256_file(Path(__file__).resolve()),
                          "encoded_feature_order": list(ENCODED_FEATURE_ORDER),
                          "duplicate_policy": "retain", "sort_key": ["start_ms", "record_number"]},
        "temporal": {"t70": spec.t70, "t85": spec.t85, "partition_policy": specification["temporal"]},
        "counts": {"expected_partition_records": count, "observed_partition_records": count,
                   "expected_source_records": spec.logical_records,
                   "observed_source_records": counters["source_records"],
                   "expected_all_strict": dict(spec.strict_counts), "observed_all_strict": counters["strict"],
                   "expected_historical": dict(spec.historical_counts),
                   "observed_historical": counters["historical"],
                   "expected_categories": {key: dict(value) for key, value in spec.category_counts.items()},
                   "observed_categories": counters["categories"],
                   "boundary_exclusions": counters["boundary_exclusions"],
                   "invalid_timestamps": counters["invalid_timestamps"],
                   "invalid_supervision": counters["invalid_supervision"]},
        "storage": {"features": {"shape": [count, 38], "dtype": "<f4", "c_contiguous": True},
                    "metadata": {"shape": [count], "dtype": METADATA_DTYPE.descr, "itemsize": METADATA_DTYPE.itemsize},
                    "supervision": {"shape": [count], "dtype": SUPERVISION_DTYPE.descr, "itemsize": SUPERVISION_DTYPE.itemsize},
                    "quality": {"shape": [count], "dtype": QUALITY_DTYPE.descr, "itemsize": QUALITY_DTYPE.itemsize},
                    "l7": specification["l7"]},
        "quality": {"statuses": specification["statuses"], "semantic_flags": dict(SEMANTIC_FLAGS),
                    "semantic_flag_definitions": dict(SEMANTIC_FLAG_DEFINITIONS)},
        "supervision_mapping": dict(SUPERVISION_CODES), "files": files,
    }
    return {
        "canonical": canonical,
        "canonical_sha256": sha256_canonical(canonical),
        "execution": {"elapsed_seconds": elapsed_seconds, "chunk_size": chunk_size,
                      "python": platform.python_version(), "numpy": np.__version__,
                      "platform": platform.platform(), "source_mtime_ns": source_identity.mtime_ns},
    }


def _read_partition_manifest_metadata(
    manifest_path: Path, partition: str, spec: DatasetSpec
) -> tuple[dict[str, Any], dict[str, Any]]:
    if not manifest_path.is_file():
        raise VerificationError(f"missing partition manifest: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise VerificationError(f"malformed partition manifest: {manifest_path}") from error
    canonical = manifest.get("canonical")
    if not isinstance(canonical, dict) or canonical.get("completion_status") != "complete":
        raise VerificationError("partition manifest is not complete")
    if manifest.get("canonical_sha256") != sha256_canonical(canonical):
        raise VerificationError("canonical manifest fingerprint mismatch")
    if canonical.get("partition") != partition:
        raise VerificationError("partition manifest names the wrong partition")
    dataset = canonical.get("dataset", {})
    if (
        dataset.get("sha256") != spec.sha256
        or dataset.get("size_bytes") != spec.size_bytes
        or dataset.get("source_record_count") != spec.logical_records
        or dataset.get("ordered_raw_schema") != list(spec.schema)
    ):
        raise VerificationError("partition manifest dataset specification mismatch")
    configuration = canonical.get("configuration", {})
    if (
        configuration.get("encoding_version") != spec.encoding_version
        or configuration.get("specification_fingerprint") != sha256_canonical(specification_document(spec))
        or configuration.get("encoded_feature_order") != list(ENCODED_FEATURE_ORDER)
    ):
        raise VerificationError("partition manifest F0 specification mismatch")
    temporal = canonical.get("temporal", {})
    if temporal.get("t70") != spec.t70 or temporal.get("t85") != spec.t85:
        raise VerificationError("partition manifest temporal cutoff mismatch")
    counts = canonical.get("counts", {})
    expected_count = spec.strict_counts[partition]
    if (
        counts.get("expected_partition_records") != expected_count
        or counts.get("observed_partition_records") != expected_count
        or counts.get("expected_source_records") != spec.logical_records
        or counts.get("observed_source_records") != spec.logical_records
        or counts.get("expected_all_strict") != dict(spec.strict_counts)
        or counts.get("observed_all_strict") != dict(spec.strict_counts)
        or counts.get("expected_historical") != dict(spec.historical_counts)
        or counts.get("observed_historical") != dict(spec.historical_counts)
        or counts.get("expected_categories")
        != {key: dict(value) for key, value in spec.category_counts.items()}
        or counts.get("observed_categories")
        != {key: dict(value) for key, value in spec.category_counts.items()}
        or counts.get("boundary_exclusions") != spec.boundary_exclusions
        or counts.get("invalid_timestamps") != spec.invalid_timestamps
        or counts.get("invalid_supervision") != 0
    ):
        raise VerificationError("partition manifest expected-count specification mismatch")
    if canonical.get("supervision_mapping") != dict(SUPERVISION_CODES):
        raise VerificationError("partition manifest supervision mapping mismatch")
    quality = canonical.get("quality", {})
    if (
        quality.get("statuses") != {status.name: int(status) for status in Status}
        or quality.get("semantic_flags") != dict(SEMANTIC_FLAGS)
        or quality.get("semantic_flag_definitions") != dict(SEMANTIC_FLAG_DEFINITIONS)
    ):
        raise VerificationError("partition manifest quality specification mismatch")
    expected_files = {"features.npy", "metadata.npy", "supervision.npy", "quality.npy", "l7_codes.bin"}
    if set(canonical.get("files", {})) != expected_files:
        raise VerificationError("partition manifest file inventory mismatch")
    return manifest, canonical


def _load_compatible_root_state(
    output_root: Path, spec: DatasetSpec, pending_partition: str | None
) -> dict[str, Any] | None:
    root_path = output_root / "manifest.json"
    existing_directories = {partition for partition in PARTITIONS if (output_root / partition).exists()}
    if not root_path.exists():
        if existing_directories:
            raise PreprocessError(f"unregistered existing partition directory/directories: {sorted(existing_directories)}")
        if (output_root / "temporal_exclusions.json").exists():
            raise PreprocessError("unregistered temporal exclusion artifact exists without a root manifest")
        return None
    if not root_path.is_file():
        raise PreprocessError("root manifest path is not a regular file")
    try:
        root = json.loads(root_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise PreprocessError("malformed existing root manifest") from error
    expected_keys = {
        "dataset", "encoding_version", "prepared", "deferred",
        "temporal_exclusions", "partition_manifest_authority",
    }
    if set(root) != expected_keys:
        raise PreprocessError("incompatible or unrelated root manifest structure")
    if root.get("dataset") != {"name": spec.name, "sha256": spec.sha256}:
        raise PreprocessError("existing root manifest dataset identity is incompatible")
    if root.get("encoding_version") != spec.encoding_version:
        raise PreprocessError("existing root manifest encoding version is incompatible")
    prepared = root.get("prepared")
    if not isinstance(prepared, dict) or any(partition not in PARTITIONS for partition in prepared):
        raise PreprocessError("existing root manifest prepared-partition index is invalid")
    if pending_partition is not None and (pending_partition in prepared or pending_partition in existing_directories):
        raise PreprocessError(f"partition already registered or present: {pending_partition}")
    if set(prepared) != existing_directories:
        raise PreprocessError("root manifest and existing partition directories are inconsistent")
    if root.get("deferred") != [partition for partition in PARTITIONS if partition not in prepared]:
        raise PreprocessError("existing root manifest deferred-partition index is stale")
    for registered_partition, entry in prepared.items():
        if not isinstance(entry, dict) or entry.get("status") != "prepared":
            raise PreprocessError(f"invalid root entry for {registered_partition}")
        manifest_path = output_root / registered_partition / "manifest.json"
        if not manifest_path.is_file() or entry.get("manifest_sha256") != sha256_file(manifest_path):
            raise PreprocessError(f"stale root manifest entry for {registered_partition}")
        try:
            _read_partition_manifest_metadata(manifest_path, registered_partition, spec)
        except VerificationError as error:
            raise PreprocessError(f"incompatible registered partition {registered_partition}: {error}") from error
    exclusions_path = output_root / "temporal_exclusions.json"
    evidence = root.get("temporal_exclusions")
    if (
        not exclusions_path.is_file()
        or not isinstance(evidence, dict)
        or exclusions_path.stat().st_size != evidence.get("size_bytes")
        or sha256_file(exclusions_path) != evidence.get("sha256")
    ):
        raise PreprocessError("existing temporal exclusion evidence is inconsistent")
    return root


def _update_root_manifest(
    output_root: Path,
    spec: DatasetSpec,
    partition: str,
    partition_manifest_sha256: str,
    previous_root: Mapping[str, Any] | None,
) -> None:
    exclusions_path = output_root / "temporal_exclusions.json"
    if not exclusions_path.is_file():
        raise PreprocessError("temporal exclusion evidence is missing during root-manifest update")
    prepared = dict(previous_root.get("prepared", {})) if previous_root is not None else {}
    if partition in prepared:
        raise PreprocessError(f"refusing to replace registered partition: {partition}")
    prepared[partition] = {"manifest_sha256": partition_manifest_sha256, "status": "prepared"}
    root = {
        "dataset": {"name": spec.name, "sha256": spec.sha256},
        "encoding_version": spec.encoding_version,
        "prepared": prepared,
        "deferred": [candidate for candidate in PARTITIONS if candidate not in prepared],
        "temporal_exclusions": _file_evidence(exclusions_path),
        "partition_manifest_authority": "each complete partition manifest is authoritative; this root index is verified separately",
    }
    _atomic_write_json(output_root / "manifest.json", root)


def prepare_partition(
    dataset: Path,
    partition: str,
    output_root: Path,
    *,
    spec: DatasetSpec = PRODUCTION_SPEC,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    production_output_safety: bool = False,
    before_publication_hook: Callable[[], None] | None = None,
) -> dict[str, Any]:
    if partition not in PARTITIONS:
        raise PreprocessError(f"unsupported partition: {partition}")
    if chunk_size <= 0:
        raise PreprocessError("chunk size must be positive")
    dataset = dataset.resolve()
    output_root = output_root.resolve()
    validate_output_destination(dataset, output_root, production=production_output_safety)
    initial_source_identity = capture_source_identity(dataset, spec)
    digest = initial_source_identity.sha256
    output_root.mkdir(parents=True, exist_ok=True)
    previous_root = _load_compatible_root_state(output_root, spec, partition)
    final_directory = output_root / partition
    if final_directory.exists():
        raise PreprocessError(f"completed or user-owned destination already exists: {final_directory}")
    lock_path = output_root / ".prepare.lock"
    try:
        lock_handle = lock_path.open("x", encoding="utf-8")
    except FileExistsError as error:
        raise PreprocessError(f"another preparation operation may be active: {lock_path}") from error
    staging = output_root / f".staging-{partition}-{uuid.uuid4().hex}"
    lock_token = uuid.uuid4().hex
    published = False
    open_arrays: tuple[np.memmap, ...] = ()
    started = time.perf_counter()
    try:
        lock_handle.write(f"token={lock_token} pid={os.getpid()} partition={partition}\n")
        lock_handle.flush()
        staging.mkdir()
        capacity = spec.strict_counts[partition]
        features, metadata, supervision, quality = _create_memmaps(staging, capacity)
        open_arrays = (features, metadata, supervision, quality)
        l7_path = staging / "l7_codes.bin"
        counters = _new_counters()
        exclusions: list[dict[str, Any]] = []
        write_index = 0
        with l7_path.open("xb") as l7_handle, dataset.open(
            "r", encoding="utf-8", errors="strict", newline=""
        ) as csv_handle:
            reader = csv.reader(csv_handle, strict=True)
            try:
                header = tuple(next(reader))
            except StopIteration as error:
                raise IdentityError("dataset is empty") from error
            if header != spec.schema:
                raise IdentityError("ordered CSV schema mismatch")
            for record_number, row in enumerate(reader, 1):
                if len(row) != len(spec.schema):
                    raise IdentityError(f"record {record_number}: row width {len(row)} != {len(spec.schema)}")
                routed, _, _, exclusion = _update_metadata_counters(counters, row, record_number, spec)
                if exclusion is not None:
                    exclusions.append(exclusion)
                if routed != partition:
                    continue
                if write_index >= capacity:
                    raise IdentityError(f"partition {partition} exceeds expected capacity {capacity}")
                if record_number > np.iinfo(np.uint64).max:
                    raise IdentityError(f"record number exceeds UInt64 storage: {record_number}")
                try:
                    prepared = prepare_content(
                        row, record_number=record_number, dataset_sha256=digest,
                        require_supervision=True, spec=spec,
                    )
                except RecordError as error:
                    raise RecordError(
                        f"{error}; requested partition coverage before failure: {write_index}/{capacity}"
                    ) from error
                raw_l7 = prepared["l7_raw"]
                if raw_l7 is None:
                    l7_offset, l7_length = 0, 0
                else:
                    encoded_l7 = raw_l7.encode("utf-8", errors="strict")
                    l7_offset = l7_handle.tell()
                    l7_length = len(encoded_l7)
                    if l7_offset > np.iinfo(np.uint64).max or l7_length > np.iinfo(np.uint32).max:
                        raise RecordError(f"record {record_number}: L7 store offset/length overflow")
                    l7_handle.write(encoded_l7)
                features[write_index] = prepared["features"]
                metadata[write_index] = (
                    prepared["metadata"]["record_number"], prepared["metadata"]["start_ms"],
                    prepared["metadata"]["end_ms"], prepared["metadata"]["src_ipv4"],
                    prepared["metadata"]["dst_ipv4"], prepared["metadata"]["src_port"],
                    prepared["metadata"]["dst_port"], prepared["metadata"]["protocol"],
                    prepared["metadata"]["src_port_status"], prepared["metadata"]["dst_port_status"],
                    prepared["metadata"]["l7_status"], l7_offset, l7_length,
                )
                supervision[write_index] = (
                    prepared["supervision"]["label"], prepared["supervision"]["attack_code"]
                )
                quality[write_index] = (
                    prepared["quality"]["core_status"], prepared["quality"]["semantic_flags"]
                )
                write_index += 1
            l7_handle.flush()
            os.fsync(l7_handle.fileno())
        _flush_close(features, metadata, supervision, quality)
        open_arrays = ()
        if write_index != capacity:
            raise IdentityError(f"partition {partition} count {write_index} != expected {capacity}; publication blocked")
        _check_population_counters(counters, spec)
        if len(exclusions) != spec.boundary_exclusions:
            raise IdentityError("unique temporal exclusion inventory mismatch")
        _sort_staged_arrays(staging, capacity, chunk_size)
        elapsed = time.perf_counter() - started
        manifest = _partition_manifest(
            staging, dataset, partition, spec, counters, elapsed, chunk_size,
            initial_source_identity,
        )
        _atomic_write_json(staging / "manifest.json", manifest)
        _verify_partition_directory(staging, partition, spec)
        exclusions_document = {
            "dataset_sha256": spec.sha256, "t70": spec.t70, "t85": spec.t85,
            "count": len(exclusions), "records": exclusions,
        }
        exclusions_path = output_root / "temporal_exclusions.json"
        if previous_root is not None:
            try:
                existing_exclusions = json.loads(exclusions_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as error:
                raise PreprocessError("existing temporal exclusion evidence is malformed") from error
            if existing_exclusions != exclusions_document:
                raise PreprocessError("new temporal exclusion evidence disagrees with the registered evidence")
        if before_publication_hook is not None:
            before_publication_hook()
        final_source_identity = capture_source_identity(dataset, spec)
        if final_source_identity != initial_source_identity:
            raise IdentityError("dataset size, SHA-256, or modification timestamp changed before publication")
        os.replace(staging, final_directory)
        published = True
        if previous_root is None:
            _atomic_write_json(exclusions_path, exclusions_document)
        partition_manifest_sha256 = sha256_file(final_directory / "manifest.json")
        _update_root_manifest(
            output_root, spec, partition, partition_manifest_sha256, previous_root,
        )
        return verify_prepared_partition(output_root, partition, spec=spec)
    finally:
        lock_handle.close()
        for array in open_arrays:
            try:
                array.flush()
                mapping = getattr(array, "_mmap", None)
                if mapping is not None:
                    mapping.close()
            except (OSError, ValueError):
                pass
        if staging.exists():
            shutil.rmtree(staging)
        if lock_path.exists():
            try:
                owned_lock = lock_path.read_text(encoding="utf-8").startswith(f"token={lock_token} ")
            except OSError:
                owned_lock = False
            if owned_lock:
                lock_path.unlink()
        if published and not final_directory.exists():
            raise PreprocessError("publication state became inconsistent")


def _normalize_descr(value: Any) -> Any:
    if isinstance(value, tuple):
        return [_normalize_descr(item) for item in value]
    if isinstance(value, list):
        return [_normalize_descr(item) for item in value]
    return value


def _verify_partition_directory(
    directory: Path, partition: str, spec: DatasetSpec
) -> dict[str, Any]:
    manifest_path = directory / "manifest.json"
    _, canonical = _read_partition_manifest_metadata(manifest_path, partition, spec)
    for name, evidence in canonical["files"].items():
        path = directory / name
        if (
            not path.is_file()
            or path.stat().st_size != evidence.get("size_bytes")
            or sha256_file(path) != evidence.get("sha256")
        ):
            raise VerificationError(f"file fingerprint mismatch: {name}")
    try:
        features = np.load(directory / "features.npy", mmap_mode="r", allow_pickle=False)
        metadata = np.load(directory / "metadata.npy", mmap_mode="r", allow_pickle=False)
        supervision = np.load(directory / "supervision.npy", mmap_mode="r", allow_pickle=False)
        quality = np.load(directory / "quality.npy", mmap_mode="r", allow_pickle=False)
    except Exception as error:
        raise VerificationError("unable to load fixed arrays") from error
    count = spec.strict_counts[partition]
    try:
        if features.shape != (count, 38) or features.dtype != np.dtype("<f4") or not features.flags.c_contiguous:
            raise VerificationError("features layout mismatch")
        if metadata.shape != (count,) or metadata.dtype != METADATA_DTYPE:
            raise VerificationError("metadata layout mismatch")
        if supervision.shape != (count,) or supervision.dtype != SUPERVISION_DTYPE:
            raise VerificationError("supervision layout mismatch")
        if quality.shape != (count,) or quality.dtype != QUALITY_DTYPE:
            raise VerificationError("quality layout mismatch")
        storage = canonical.get("storage", {})
        if (
            storage.get("features") != {"shape": [count, 38], "dtype": "<f4", "c_contiguous": True}
            or storage.get("metadata", {}).get("itemsize") != METADATA_DTYPE.itemsize
            or storage.get("metadata", {}).get("dtype") != _normalize_descr(METADATA_DTYPE.descr)
            or storage.get("supervision", {}).get("itemsize") != SUPERVISION_DTYPE.itemsize
            or storage.get("supervision", {}).get("dtype") != _normalize_descr(SUPERVISION_DTYPE.descr)
            or storage.get("quality", {}).get("itemsize") != QUALITY_DTYPE.itemsize
            or storage.get("quality", {}).get("dtype") != _normalize_descr(QUALITY_DTYPE.descr)
        ):
            raise VerificationError("manifest storage schema mismatch")

        seen_ids = np.zeros(spec.logical_records + 1, dtype=np.bool_)
        actual_categories = np.zeros(len(SUPERVISION_CODES), dtype=np.uint64)
        previous_start: int | None = None
        previous_record: int | None = None
        l7_size = (directory / "l7_codes.bin").stat().st_size
        status_maximum = max(int(status) for status in Status)
        for begin in range(0, count, VERIFICATION_CHUNK_SIZE):
            end = min(begin + VERIFICATION_CHUNK_SIZE, count)
            feature_chunk = features[begin:end]
            metadata_chunk = metadata[begin:end]
            supervision_chunk = supervision[begin:end]
            quality_chunk = quality[begin:end]

            if not np.isfinite(feature_chunk).all() or np.any(feature_chunk < 0):
                raise VerificationError("F0 values must be finite and nonnegative")
            flag_values = feature_chunk[:, 4:20]
            if np.any((flag_values != 0) & (flag_values != 1)):
                raise VerificationError("directional TCP indicators must be binary")

            record_ids = metadata_chunk["record_number"]
            if np.any(record_ids == 0) or np.any(record_ids > spec.logical_records):
                raise VerificationError("record ID outside the source-record domain")
            integer_ids = record_ids.astype(np.int64, copy=False)
            if np.unique(integer_ids).size != integer_ids.size or np.any(seen_ids[integer_ids]):
                raise VerificationError("duplicate record ID in prepared partition")
            seen_ids[integer_ids] = True

            starts = metadata_chunk["start_ms"]
            ends = metadata_chunk["end_ms"]
            if np.any(ends < starts):
                raise VerificationError("stored timestamp order is invalid")
            if partition == "train":
                temporal_valid = ends < spec.t70
            elif partition == "validation":
                temporal_valid = (starts >= spec.t70) & (ends < spec.t85)
            else:
                temporal_valid = starts >= spec.t85
            if not np.all(temporal_valid):
                raise VerificationError("stored record violates exact partition membership")
            if len(starts):
                if previous_start is not None and (
                    int(starts[0]) < previous_start
                    or (int(starts[0]) == previous_start and int(record_ids[0]) <= previous_record)
                ):
                    raise VerificationError("metadata ordering violates (start_ms, record_number)")
                if len(starts) > 1:
                    bad_order = (starts[1:] < starts[:-1]) | (
                        (starts[1:] == starts[:-1]) & (record_ids[1:] <= record_ids[:-1])
                    )
                    if np.any(bad_order):
                        raise VerificationError("metadata ordering violates (start_ms, record_number)")
                previous_start, previous_record = int(starts[-1]), int(record_ids[-1])

            labels = supervision_chunk["label"]
            attack_codes = supervision_chunk["attack_code"]
            if np.any(labels > 1) or np.any(attack_codes >= len(SUPERVISION_CODES)):
                raise VerificationError("supervision value outside the approved domain")
            if np.any((attack_codes == 0) != (labels == 0)):
                raise VerificationError("binary label and attack category are inconsistent")
            actual_categories += np.bincount(attack_codes, minlength=len(SUPERVISION_CODES)).astype(np.uint64)

            port_and_l7_statuses = np.column_stack((
                metadata_chunk["src_port_status"], metadata_chunk["dst_port_status"],
                metadata_chunk["l7_status"],
            ))
            core_statuses = quality_chunk["core_status"]
            if np.any(port_and_l7_statuses > status_maximum) or np.any(core_statuses > status_maximum):
                raise VerificationError("stored validity status outside the approved domain")
            protocols = metadata_chunk["protocol"]
            tcp_rows = protocols == 6
            non_tcp_rows = ~tcp_rows
            if np.any(core_statuses[tcp_rows] != int(Status.VALID)):
                raise VerificationError("TCP record has an invalid applicable core status")
            if np.any(core_statuses[non_tcp_rows][:, NON_TCP_APPLICABLE_CORE_INDICES] != int(Status.VALID)):
                raise VerificationError("non-TCP record has an invalid applicable core status")
            tcp_udp_rows = (protocols == 6) | (protocols == 17)
            if np.any(metadata_chunk["src_port_status"][tcp_udp_rows] != int(Status.VALID)) or np.any(
                metadata_chunk["dst_port_status"][tcp_udp_rows] != int(Status.VALID)
            ):
                raise VerificationError("TCP/UDP record has an invalid mandatory port status")
            if np.any(feature_chunk[non_tcp_rows][:, TCP_ENCODED_INDICES] != 0):
                raise VerificationError("non-TCP record has a non-neutral TCP-specific F0 value")

            offsets = metadata_chunk["l7_offset"]
            lengths = metadata_chunk["l7_length"].astype("<u8")
            if np.any(offsets > l7_size) or np.any(lengths > np.uint64(l7_size) - offsets):
                raise VerificationError("L7 offset/length exceeds byte store")
            valid_l7 = metadata_chunk["l7_status"] == int(Status.VALID)
            if np.any(valid_l7 & (metadata_chunk["l7_length"] == 0)):
                raise VerificationError("valid L7 identity has zero length")
            if np.any((~valid_l7) & ((metadata_chunk["l7_length"] != 0) | (metadata_chunk["l7_offset"] != 0))):
                raise VerificationError("unavailable L7 identity has usable storage coordinates")
            if np.any(quality_chunk["semantic_flags"] & np.uint32(0xFFFF0000)):
                raise VerificationError("reserved semantic flag bit is set")

        expected_categories = np.asarray(
            [spec.category_counts[partition][category] for category in SUPERVISION_CODES],
            dtype=np.uint64,
        )
        if not np.array_equal(actual_categories, expected_categories):
            raise VerificationError("actual supervision category counts do not match the specification")
    finally:
        for array in (features, metadata, supervision, quality):
            mapping = getattr(array, "_mmap", None)
            if mapping is not None:
                mapping.close()
    return {
        "partition": partition,
        "records": count,
        "manifest_sha256": sha256_file(manifest_path),
        "dataset_sha256": canonical.get("dataset", {}).get("sha256"),
        "verified": True,
    }


def verify_prepared_partition(
    output_root: Path, partition: str, *, spec: DatasetSpec = PRODUCTION_SPEC
) -> dict[str, Any]:
    if partition not in PARTITIONS:
        raise VerificationError(f"unsupported partition: {partition}")
    output_root = output_root.resolve()
    final_directory = output_root / partition
    staging = list(output_root.glob(f".staging-{partition}-*")) if output_root.exists() else []
    if not final_directory.is_dir():
        if staging:
            raise VerificationError(f"incomplete staging directory exists for {partition}")
        raise VerificationError(f"prepared partition does not exist: {final_directory}")
    result = _verify_partition_directory(final_directory, partition, spec)
    root_path = output_root / "manifest.json"
    if not root_path.is_file():
        raise VerificationError("root manifest missing; partition may have published before root-index update")
    try:
        root = _load_compatible_root_state(output_root, spec, None)
    except PreprocessError as error:
        raise VerificationError(str(error)) from error
    assert root is not None
    entry = root.get("prepared", {}).get(partition)
    actual_manifest_sha = sha256_file(final_directory / "manifest.json")
    if not isinstance(entry, dict) or entry.get("manifest_sha256") != actual_manifest_sha:
        raise VerificationError("root/partition manifest inconsistency")
    if root.get("dataset", {}).get("sha256") != result.get("dataset_sha256"):
        raise VerificationError("root/partition dataset identity inconsistency")
    exclusions_path = output_root / "temporal_exclusions.json"
    exclusions_evidence = root.get("temporal_exclusions")
    if (
        not exclusions_path.is_file()
        or not isinstance(exclusions_evidence, dict)
        or exclusions_path.stat().st_size != exclusions_evidence.get("size_bytes")
        or sha256_file(exclusions_path) != exclusions_evidence.get("sha256")
    ):
        raise VerificationError("temporal exclusion evidence inconsistency")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="NF-UNSW-NB15-v3 F0 preprocessing")
    subcommands = parser.add_subparsers(dest="command", required=True)
    inspect_parser = subcommands.add_parser("inspect", help="checksum/schema/temporal metadata inspection only")
    inspect_parser.add_argument("--dataset", type=Path, required=True)
    prepare_parser = subcommands.add_parser("prepare", help="prepare exactly one explicit partition")
    prepare_parser.add_argument("--dataset", type=Path, required=True)
    prepare_parser.add_argument("--partition", choices=PARTITIONS, required=True)
    prepare_parser.add_argument("--output", type=Path, required=True)
    verify_parser = subcommands.add_parser("verify", help="verify one existing prepared partition")
    verify_parser.add_argument("--output", type=Path, required=True)
    verify_parser.add_argument("--partition", choices=PARTITIONS, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    try:
        if arguments.command == "inspect":
            result = inspect_dataset(arguments.dataset, PRODUCTION_SPEC)
        elif arguments.command == "prepare":
            result = prepare_partition(
                arguments.dataset, arguments.partition, arguments.output,
                spec=PRODUCTION_SPEC, production_output_safety=True,
            )
        else:
            result = verify_prepared_partition(
                arguments.output, arguments.partition, spec=PRODUCTION_SPEC
            )
    except PreprocessError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
