"""Deterministic UNSW task-artifact construction and independent verification.

The production CLI is deliberately train-only and checksum gated.  Tests inject a
synthetic :class:`TaskSpec` through internal Python interfaces; the CLI never offers
an integrity bypass or arbitrary specification flag.

The task-scoped reader provides logical interface isolation.  It is not an OS
sandbox against another process that can directly open files on disk.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import stat
import sys
import time
import uuid
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np


TASK_SCHEMA_VERSION = "task-v1"
F0_ENCODING_VERSION = "F0-v1"
UNIQUE_POLICY = "unique-benign-v1"
REPEATED_POLICY = "repeated-benign-v1"
SUPPORTED_POLICIES = (UNIQUE_POLICY, REPEATED_POLICY)
SUPPORTED_WINDOWS = (5000, 10000, 30000)
NO_OWNER = 255
PARTITIONS = ("train", "validation", "test")
PARTITION_MANIFEST_AUTHORITY = "each complete partition manifest is authoritative; this root index is verified separately"

CATEGORY_NAMES = (
    "Benign", "Analysis", "Backdoor", "DoS", "Exploits", "Fuzzers",
    "Generic", "Reconnaissance", "Shellcode", "Worms",
)
CATEGORY_CODES = {name: code for code, name in enumerate(CATEGORY_NAMES)}
PRIMARY_CATEGORIES = ("DoS", "Exploits", "Fuzzers", "Generic", "Reconnaissance")

METADATA_DTYPE = np.dtype([
    ("record_number", "<u8"), ("start_ms", "<u8"), ("end_ms", "<u8"),
    ("src_ipv4", "<u4"), ("dst_ipv4", "<u4"), ("src_port", "<u2"),
    ("dst_port", "<u2"), ("protocol", "u1"), ("src_port_status", "u1"),
    ("dst_port_status", "u1"), ("l7_status", "u1"), ("l7_offset", "<u8"),
    ("l7_length", "<u4"),
], align=False)
SUPERVISION_DTYPE = np.dtype([("label", "u1"), ("attack_code", "u1")], align=False)
PHYSICAL_WINDOW_DTYPE = np.dtype([
    ("window_id", "<u8"), ("first_row", "<u4"),
    ("category_counts", "<u4", (10,)), ("benign_owner", "u1"),
], align=False)
MEMBER_DTYPE = np.dtype([("row_position", "<u4"), ("record_number", "<u8")], align=False)
TASK_WINDOW_DTYPE = np.dtype([
    ("window_id", "<u8"), ("member_offset", "<u8"),
    ("attack_count", "<u4"), ("benign_count", "<u4"),
], align=False)

if PHYSICAL_WINDOW_DTYPE.itemsize != 53 or MEMBER_DTYPE.itemsize != 12 or TASK_WINDOW_DTYPE.itemsize != 24:
    raise RuntimeError("task storage dtype layout mismatch")

TRAINING_SEEDS = (11, 23, 37, 53, 71)
ORDER_SEEDS = (101, 227, 307, 401, 503)
CHECKPOINT_FRACTIONS = ((0, 1), (1, 100), (1, 10), (1, 4), (1, 2), (1, 1))
PRODUCTION_CONTRASTS = (
    ("P01", "DoS", "Fuzzers"), ("P02", "Fuzzers", "DoS"),
    ("P03", "Generic", "Exploits"), ("P04", "Exploits", "Generic"),
    ("P05", "Exploits", "Fuzzers"), ("P06", "Fuzzers", "Exploits"),
)

PRODUCTION_CATEGORY_COUNTS = {
    "Benign": 1_590_327, "Analysis": 646, "Backdoor": 3_253,
    "DoS": 3_231, "Exploits": 21_407, "Fuzzers": 17_591,
    "Generic": 9_234, "Reconnaissance": 8_300, "Shellcode": 1_407,
    "Worms": 83,
}
PRODUCTION_ACCEPTANCE = {
    10000: {
        UNIQUE_POLICY: {
            "physical_windows": 6197, "primary_physical_windows": 2327,
            "ownership_awards": 2317, "malicious": 59763, "benign": 615643,
            "memberships": 675406, "task_windows": 8889,
            "mixed_windows": 2317, "attack_only_windows": 6572,
            "binary_payload_bytes": 8_646_649,
            "per_category": {
                "DoS": (1317, 343, 974, 3231, 92474),
                "Exploits": (2297, 599, 1698, 21407, 156569),
                "Fuzzers": (1411, 368, 1043, 17591, 96472),
                "Generic": (1715, 447, 1268, 9234, 120378),
                "Reconnaissance": (2149, 560, 1589, 8300, 149750),
            },
        },
        REPEATED_POLICY: {"benign_appearances": 2_372_781, "malicious": 59_763, "memberships": 2_432_544},
    },
    5000: {UNIQUE_POLICY: {"memberships": 673874, "task_windows": 15072, "mixed_windows": 4596, "attack_only_windows": 10476, "physical_windows": 12275}},
    30000: {UNIQUE_POLICY: {"memberships": 678203, "task_windows": 3553, "mixed_windows": 789, "attack_only_windows": 2764, "physical_windows": 2095}},
}


class TaskConstructionError(RuntimeError):
    """Base class for construction failures."""


class InputIntegrityError(TaskConstructionError):
    """Frozen or synthetic input violates its declared specification."""


class ConfigurationError(TaskConstructionError):
    """Unsupported or unsafe operation configuration."""


class VerificationError(TaskConstructionError):
    """Stored artifacts fail independent scientific verification."""


class PublicationError(TaskConstructionError):
    """Staged publication cannot safely complete."""


@dataclass(frozen=True)
class FileIdentity:
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class TaskSpec:
    dataset_name: str
    dataset_sha256: str
    source_records: int
    partition_records: int
    category_counts: Mapping[str, int]
    preprocessing_specification_sha256: str
    train_canonical_sha256: str
    train_manifest_sha256: str
    metadata: FileIdentity
    supervision: FileIdentity
    temporal_exclusions: FileIdentity
    t70: int
    t85: int
    category_names: tuple[str, ...] = CATEGORY_NAMES
    eligible_categories: tuple[str, ...] = PRIMARY_CATEGORIES
    supported_windows: tuple[int, ...] = SUPPORTED_WINDOWS
    supported_policies: tuple[str, ...] = SUPPORTED_POLICIES
    directional_contrasts: tuple[tuple[str, str, str], ...] = PRODUCTION_CONTRASTS
    production: bool = False
    production_acceptance: Mapping[int, Mapping[str, Any]] | None = None


PRODUCTION_SPEC = TaskSpec(
    dataset_name="NF-UNSW-NB15-v3",
    dataset_sha256="4ebb97bd74412d566137d95a6fc3ffd8f374f1cf8cfe204d007848e7a668f9b5",
    source_records=2_365_424,
    partition_records=1_655_479,
    category_counts=PRODUCTION_CATEGORY_COUNTS,
    preprocessing_specification_sha256="13d7e0590957ce4b5586f5ad514d645c16172e4ee26cbe3f465092b2366260f4",
    train_canonical_sha256="8e1cc4cb0b4098d3ffb53932b42cff794530675d831d7ccd5c0da6e4ef6ecd75",
    train_manifest_sha256="16f583cfb5915f0dc55dfb82ba036029684f7c335abe148c99b8c17b0dfd1c80",
    metadata=FileIdentity(86_085_292, "e08ac3f04616ea419319ba910de9dcbb1e992ae77f24103c606a2ee0ce366524"),
    supervision=FileIdentity(3_311_086, "43b1f7e13d7be206b47fd5bf8d68e4ca1a49afc89ab550b493a66f89677ca7cc"),
    temporal_exclusions=FileIdentity(11_648, "21d0a49ce40c9ef75d95c97f7e1c92ed8e54ac297d540cd517345b1522c22046"),
    t70=1_424_238_120_000,
    t85=1_424_250_480_000,
    production=True,
    production_acceptance=PRODUCTION_ACCEPTANCE,
)


@dataclass
class VerifiedInput:
    metadata: np.ndarray
    supervision: np.ndarray
    identities: dict[str, FileIdentity]
    root_manifest: Mapping[str, Any]
    train_manifest: Mapping[str, Any]

    def close(self) -> None:
        for attribute in ("metadata", "supervision"):
            array = getattr(self, attribute, None)
            mmap = getattr(array, "_mmap", None)
            if mmap is not None:
                mmap.close()
            if hasattr(self, attribute):
                delattr(self, attribute)


_VERIFIED_CONFIGURATION_SEAL = object()


@dataclass(frozen=True)
class VerifiedConfiguration:
    """Trusted orchestration result consumed by the task-scoped reader."""

    configuration_path: Path
    canonical_sha256: str
    partition: str
    window_ms: int
    allocation: str
    category_manifest_refs: tuple[tuple[str, str], ...]
    _seal: object


@dataclass
class CategoryArtifacts:
    windows: np.ndarray
    members: np.ndarray
    malicious: int
    benign: int
    mixed_windows: int
    attack_only_windows: int
    ownership_numerator: int | None
    ownership_denominator: int


@dataclass
class ConstructedArtifacts:
    physical: np.ndarray
    categories: dict[str, CategoryArtifacts]
    denominators: dict[str, int]
    ownership_counters: dict[str, int]
    accounting: dict[str, Any]


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def sha256_file(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def file_identity(path: Path) -> FileIdentity:
    if not path.is_file() or path.is_symlink():
        raise InputIntegrityError(f"required regular file missing: {path}")
    return FileIdentity(path.stat().st_size, sha256_file(path))


def identity_json(value: FileIdentity) -> dict[str, Any]:
    return {"size_bytes": value.size_bytes, "sha256": value.sha256}


def _write_canonical_json(path: Path, value: Any) -> None:
    path.write_bytes(canonical_json_bytes(value))


def _safe_json(path: Path, error_type: type[TaskConstructionError]) -> Mapping[str, Any]:
    if not path.is_file() or path.is_symlink():
        raise error_type(f"missing regular JSON file: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise error_type(f"malformed JSON: {path}") from error
    if not isinstance(value, dict):
        raise error_type(f"JSON root must be an object: {path}")
    return value


def _dtype_description(dtype: np.dtype) -> list[Any]:
    # JSON-native lists make in-memory declarations compare exactly with the
    # same declarations after canonical JSON serialization and reload.
    return json.loads(json.dumps(dtype.descr))


def task_specification_document(spec: TaskSpec, window_ms: int, allocation: str) -> dict[str, Any]:
    eligible = _eligible_categories(spec)
    return {
        "artifact_schema": TASK_SCHEMA_VERSION,
        "dataset": {"name": spec.dataset_name, "sha256": spec.dataset_sha256, "source_records": spec.source_records},
        "preprocessing_specification_sha256": spec.preprocessing_specification_sha256,
        "partition": "train",
        "strict_temporal": {"t70": spec.t70, "t85": spec.t85, "rule": "0 <= start_ms <= end_ms < t70"},
        "window_ms": window_ms,
        "allocation_policy": allocation,
        "eligible_categories": list(eligible),
        "category_mapping": {name: code for code, name in enumerate(spec.category_names)},
        "window_assignment": "start_ms // window_ms; epoch-aligned half-open windows",
        "membership_order": ["window_id", "start_ms", "record_number"],
        "duplicate_policy": "retain distinct stable record IDs",
        "unique_priority": ["exact M/N", "smaller N", "larger current attack count", "ascending raw category name"],
        "no_owner_sentinel": NO_OWNER,
        "production_acceptance": spec.production_acceptance if spec.production else None,
        "schemas": {
            "physical_windows": _dtype_description(PHYSICAL_WINDOW_DTYPE),
            "members": _dtype_description(MEMBER_DTYPE),
            "task_windows": _dtype_description(TASK_WINDOW_DTYPE),
        },
    }


def task_specification_fingerprint(spec: TaskSpec, window_ms: int, allocation: str) -> str:
    return canonical_sha256(task_specification_document(spec, window_ms, allocation))


def _validate_operation(partition: str, window_ms: int, allocation: str, spec: TaskSpec) -> None:
    if partition != "train":
        raise ConfigurationError("only the approved strict train partition is authorized")
    if window_ms not in spec.supported_windows:
        raise ConfigurationError(f"unsupported window width: {window_ms}")
    if allocation not in spec.supported_policies:
        raise ConfigurationError(f"unsupported allocation policy: {allocation}")
    if spec.production and (
        spec.production_acceptance is None
        or allocation not in spec.production_acceptance.get(window_ms, {})
    ):
        raise ConfigurationError("production configuration lacks an approved acceptance reference")
    if spec.t70 % window_ms != 0 or spec.t85 % window_ms != 0:
        raise ConfigurationError("frozen cutoffs are not aligned to the requested window width")
    if len(spec.category_names) != 10 or len(set(spec.category_names)) != 10 or spec.category_names[0] != "Benign":
        raise ConfigurationError("supervision code mapping must contain ten unique names with Benign at code zero")
    if any(not name or Path(name).name != name or "/" in name or "\\" in name for name in spec.category_names):
        raise ConfigurationError("category names must be safe single path components")
    if len(set(spec.eligible_categories)) != len(spec.eligible_categories):
        raise ConfigurationError("eligible category set contains duplicates")
    for category in spec.eligible_categories:
        if category not in spec.category_names or category == "Benign":
            raise ConfigurationError(f"invalid eligible category: {category}")


def _category_codes(spec: TaskSpec) -> dict[str, int]:
    return {name: code for code, name in enumerate(spec.category_names)}


def _eligible_categories(spec: TaskSpec) -> tuple[str, ...]:
    """Return the deterministic raw-label ordering of the configured set."""
    return tuple(sorted(spec.eligible_categories))


def _check_identity(actual: FileIdentity, expected: FileIdentity, label: str) -> None:
    if actual != expected:
        raise InputIntegrityError(f"{label} identity mismatch: {actual} != {expected}")


def _validate_root_manifest(root: Path, spec: TaskSpec) -> Mapping[str, Any]:
    value = _safe_json(root / "manifest.json", InputIntegrityError)
    expected_keys = {
        "dataset", "encoding_version", "prepared", "deferred",
        "temporal_exclusions", "partition_manifest_authority",
    }
    if set(value) != expected_keys:
        raise InputIntegrityError("root manifest structure mismatch")
    dataset = value.get("dataset")
    prepared = value.get("prepared")
    if dataset != {"name": spec.dataset_name, "sha256": spec.dataset_sha256}:
        raise InputIntegrityError("root manifest dataset identity mismatch")
    if not isinstance(prepared, dict) or set(prepared) != {"train"}:
        raise InputIntegrityError("root manifest must register exactly train")
    entry = prepared["train"]
    if not isinstance(entry, dict) or set(entry) != {"status", "manifest_sha256"} or entry.get("status") != "prepared" or entry.get("manifest_sha256") != spec.train_manifest_sha256:
        raise InputIntegrityError("root manifest train reference mismatch")
    if value.get("encoding_version") != F0_ENCODING_VERSION:
        raise InputIntegrityError("root manifest encoding version mismatch")
    if value.get("deferred") != ["validation", "test"]:
        raise InputIntegrityError("root manifest deferred partition declaration mismatch")
    if value.get("temporal_exclusions") != identity_json(spec.temporal_exclusions):
        raise InputIntegrityError("root manifest temporal exclusion reference mismatch")
    if value.get("partition_manifest_authority") != PARTITION_MANIFEST_AUTHORITY:
        raise InputIntegrityError("root manifest authority declaration mismatch")
    return value


def _validate_train_manifest(root: Path, spec: TaskSpec) -> Mapping[str, Any]:
    path = root / "train" / "manifest.json"
    _check_identity(file_identity(path), FileIdentity(path.stat().st_size, spec.train_manifest_sha256), "train manifest")
    value = _safe_json(path, InputIntegrityError)
    canonical = value.get("canonical")
    if not isinstance(canonical, dict) or value.get("canonical_sha256") != spec.train_canonical_sha256:
        raise InputIntegrityError("upstream canonical train fingerprint mismatch")
    if canonical_sha256(canonical) != spec.train_canonical_sha256:
        raise InputIntegrityError("upstream canonical train content mismatch")
    if canonical.get("partition") != "train":
        raise InputIntegrityError("upstream manifest names wrong partition")
    config = canonical.get("configuration", {})
    dataset = canonical.get("dataset", {})
    if config.get("encoding_version") != F0_ENCODING_VERSION or config.get("specification_fingerprint") != spec.preprocessing_specification_sha256:
        raise InputIntegrityError("upstream preprocessing specification mismatch")
    if dataset.get("sha256") != spec.dataset_sha256 or dataset.get("source_record_count") != spec.source_records:
        raise InputIntegrityError("upstream dataset/source count mismatch")
    counts = canonical.get("counts", {})
    observed = counts.get("observed_partition_records", counts.get("expected_partition_records"))
    if observed != spec.partition_records:
        raise InputIntegrityError("upstream partition record count mismatch")
    return value


def _validate_arrays(metadata: np.ndarray, supervision: np.ndarray, spec: TaskSpec) -> None:
    if metadata.dtype != METADATA_DTYPE or metadata.shape != (spec.partition_records,):
        raise InputIntegrityError(f"metadata dtype/shape mismatch: {metadata.dtype} {metadata.shape}")
    if supervision.dtype != SUPERVISION_DTYPE or supervision.shape != (spec.partition_records,):
        raise InputIntegrityError(f"supervision dtype/shape mismatch: {supervision.dtype} {supervision.shape}")
    ids = metadata["record_number"]
    starts = metadata["start_ms"]
    ends = metadata["end_ms"]
    labels = supervision["label"]
    codes = supervision["attack_code"]
    if np.any(ids < 1) or np.any(ids > spec.source_records) or np.unique(ids).size != ids.size:
        raise InputIntegrityError("record numbers must be unique and within source bounds")
    if np.any(labels > 1) or np.any(codes > 9):
        raise InputIntegrityError("invalid label or attack-code domain")
    if np.any((codes == 0) != (labels == 0)):
        raise InputIntegrityError("binary label/category inconsistency")
    if np.any(starts > ends) or np.any(ends >= spec.t70):
        raise InputIntegrityError("record violates strict completed-flow train eligibility")
    if ids.size > 1 and (np.any(starts[1:] < starts[:-1]) or np.any((starts[1:] == starts[:-1]) & (ids[1:] <= ids[:-1]))):
        raise InputIntegrityError("processed rows are not canonically ordered")
    counts = {name: int(np.count_nonzero(codes == code)) for code, name in enumerate(spec.category_names)}
    if counts != dict(spec.category_counts):
        raise InputIntegrityError(f"category counts mismatch: {counts}")


def verify_processed_input(processed_root: Path, partition: str, spec: TaskSpec = PRODUCTION_SPEC) -> VerifiedInput:
    _validate_operation(
        partition, spec.supported_windows[0], spec.supported_policies[0],
        replace(spec, production=False),
    )
    original_root = _lexical_absolute(processed_root)
    _require_unredirected_directory(original_root, "processed root", InputIntegrityError)
    relevant = (
        original_root / "manifest.json", original_root / "temporal_exclusions.json",
        original_root / "train", original_root / "train" / "manifest.json",
        original_root / "train" / "metadata.npy", original_root / "train" / "supervision.npy",
    )
    for path in relevant:
        _reject_redirect_chain(path, InputIntegrityError)
    for held_out in ("validation", "test"):
        path = original_root / held_out
        _reject_redirect_chain(path, InputIntegrityError)
        if os.path.lexists(str(path)):
            raise InputIntegrityError(f"unregistered held-out partition path exists: {held_out}")
    root = original_root.resolve(strict=True)
    root_manifest = _validate_root_manifest(root, spec)
    train_manifest = _validate_train_manifest(root, spec)
    exclusions_path = root / "temporal_exclusions.json"
    exclusions_identity = file_identity(exclusions_path)
    _check_identity(exclusions_identity, spec.temporal_exclusions, "temporal_exclusions.json")
    metadata_path = root / "train" / "metadata.npy"
    supervision_path = root / "train" / "supervision.npy"
    metadata_identity = file_identity(metadata_path)
    supervision_identity = file_identity(supervision_path)
    _check_identity(metadata_identity, spec.metadata, "metadata.npy")
    _check_identity(supervision_identity, spec.supervision, "supervision.npy")
    try:
        metadata = np.load(metadata_path, mmap_mode="r", allow_pickle=False)
        supervision = np.load(supervision_path, mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError) as error:
        raise InputIntegrityError("unable to open upstream arrays safely") from error
    _validate_arrays(metadata, supervision, spec)
    return VerifiedInput(
        metadata, supervision,
        {"train/metadata.npy": metadata_identity, "train/supervision.npy": supervision_identity,
         "train/manifest.json": file_identity(root / "train" / "manifest.json"),
         "temporal_exclusions.json": exclusions_identity},
        root_manifest, train_manifest,
    )


def _recheck_input(processed_root: Path, verified: VerifiedInput, spec: TaskSpec) -> None:
    original_root = _lexical_absolute(processed_root)
    _require_unredirected_directory(original_root, "processed root", InputIntegrityError)
    root = original_root.resolve(strict=True)
    for relative, expected in verified.identities.items():
        path = root / relative
        _reject_redirect_chain(path, InputIntegrityError)
        actual = file_identity(path)
        if actual != expected:
            raise InputIntegrityError(f"upstream input changed before publication: {relative}")
    for held_out in ("validation", "test"):
        if os.path.lexists(str(root / held_out)):
            raise InputIntegrityError(f"held-out partition appeared before publication: {held_out}")
    _validate_root_manifest(root, spec)


def _checked_u32(value: int, label: str) -> int:
    if not 0 <= value <= np.iinfo(np.uint32).max:
        raise TaskConstructionError(f"{label} exceeds UInt32 storage")
    return value


def _physical_inventory(metadata: np.ndarray, supervision: np.ndarray, window_ms: int, allocation: str) -> np.ndarray:
    starts = np.asarray(metadata["start_ms"], dtype=np.uint64)
    window_ids = starts // np.uint64(window_ms)
    change = np.empty(window_ids.size, dtype=bool)
    change[0] = True
    change[1:] = window_ids[1:] != window_ids[:-1]
    first = np.flatnonzero(change)
    lengths = np.diff(np.append(first, window_ids.size))
    if first.size > np.iinfo(np.uint32).max or window_ids.size > np.iinfo(np.uint32).max:
        raise TaskConstructionError("physical inventory exceeds UInt32 row addressing")
    group = np.cumsum(change, dtype=np.uint32) - np.uint32(1)
    counts = np.zeros((first.size, 10), dtype=np.uint32)
    np.add.at(counts, (group, supervision["attack_code"]), 1)
    output = np.empty(first.size, dtype=PHYSICAL_WINDOW_DTYPE)
    output["window_id"] = window_ids[first]
    output["first_row"] = first.astype("<u4")
    output["category_counts"] = counts
    output["benign_owner"] = NO_OWNER
    if np.any(lengths != counts.sum(axis=1, dtype=np.uint64)):
        raise TaskConstructionError("physical category counts do not cover input rows")
    if allocation not in SUPPORTED_POLICIES:
        raise ConfigurationError("unsupported allocation")
    return output


def _fraction_choose(
    candidates: Sequence[str], counters: Mapping[str, int], denominators: Mapping[str, int],
    attacks: Mapping[str, int],
) -> str:
    if not candidates:
        raise TaskConstructionError("ownership requires at least one present candidate")
    return min(candidates, key=lambda name: (
        Fraction(counters[name], denominators[name]), denominators[name],
        -attacks[name], name,
    ))


def _allocate_unique(physical: np.ndarray, eligible: tuple[str, ...], codes: Mapping[str, int]) -> tuple[dict[str, int], dict[str, int]]:
    denominators = {
        name: int(np.count_nonzero(physical["category_counts"][:, codes[name]]))
        for name in eligible
    }
    if any(value == 0 for value in denominators.values()):
        raise TaskConstructionError("eligible category has zero attack-present windows")
    counters = {name: 0 for name in eligible}
    for row in physical:
        benign = int(row["category_counts"][0])
        candidates = [name for name in eligible if int(row["category_counts"][codes[name]]) > 0]
        if benign == 0 or not candidates:
            continue
        owner = _fraction_choose(
            candidates, counters, denominators,
            {name: int(row["category_counts"][codes[name]]) for name in candidates},
        )
        row["benign_owner"] = codes[owner]
        counters[owner] += 1
    return denominators, counters


def _build_category(
    name: str, physical: np.ndarray, metadata: np.ndarray, supervision: np.ndarray,
    allocation: str, denominator: int, ownership_count: int, code: int,
) -> CategoryArtifacts:
    task_rows = np.flatnonzero(physical["category_counts"][:, code] > 0)
    malicious = int(np.sum(physical["category_counts"][task_rows, code], dtype=np.uint64))
    if allocation == UNIQUE_POLICY:
        benign = int(np.sum(physical["category_counts"][task_rows[physical["benign_owner"][task_rows] == code], 0], dtype=np.uint64))
    else:
        benign = int(np.sum(physical["category_counts"][task_rows, 0], dtype=np.uint64))
    capacity = malicious + benign
    windows = np.empty(task_rows.size, dtype=TASK_WINDOW_DTYPE)
    members = np.empty(capacity, dtype=MEMBER_DTYPE)
    cursor = 0
    mixed = 0
    for out_i, physical_i in enumerate(task_rows):
        row = physical[physical_i]
        first = int(row["first_row"])
        length = int(np.sum(row["category_counts"], dtype=np.uint64))
        positions = np.arange(first, first + length, dtype=np.uint64)
        local_codes = supervision["attack_code"][first:first + length]
        include_benign = allocation == REPEATED_POLICY or int(row["benign_owner"]) == code
        mask = local_codes == code
        if include_benign:
            mask = mask | (local_codes == 0)
        selected = positions[mask]
        attack_count = int(np.count_nonzero(local_codes == code))
        benign_count = int(np.count_nonzero(local_codes == 0)) if include_benign else 0
        if selected.size != attack_count + benign_count:
            raise TaskConstructionError("membership capacity disagreement")
        end = cursor + selected.size
        members["row_position"][cursor:end] = selected.astype("<u4")
        members["record_number"][cursor:end] = metadata["record_number"][selected]
        windows[out_i] = (
            int(row["window_id"]), cursor,
            _checked_u32(attack_count, "task-window attack count"),
            _checked_u32(benign_count, "task-window benign count"),
        )
        cursor = end
        mixed += benign_count > 0
    if cursor != capacity:
        raise TaskConstructionError("category membership capacity not filled exactly")
    if malicious == 0 or benign == 0:
        raise TaskConstructionError(f"category {name} lacks complete-task both-label support")
    return CategoryArtifacts(
        windows, members, malicious, benign, mixed, int(task_rows.size - mixed),
        ownership_count if allocation == UNIQUE_POLICY else None, denominator,
    )


def construct_artifacts(
    metadata: np.ndarray, supervision: np.ndarray, window_ms: int, allocation: str,
    spec: TaskSpec,
) -> ConstructedArtifacts:
    _validate_operation("train", window_ms, allocation, spec)
    _validate_arrays(metadata, supervision, spec)
    physical = _physical_inventory(metadata, supervision, window_ms, allocation)
    eligible = _eligible_categories(spec)
    codes = _category_codes(spec)
    if allocation == UNIQUE_POLICY:
        denominators, counters = _allocate_unique(physical, eligible, codes)
    else:
        denominators = {name: int(np.count_nonzero(physical["category_counts"][:, codes[name]])) for name in eligible}
        counters = {name: 0 for name in eligible}
    categories = {
        name: _build_category(name, physical, metadata, supervision, allocation, denominators[name], counters[name], codes[name])
        for name in eligible
    }
    malicious = sum(value.malicious for value in categories.values())
    benign = sum(value.benign for value in categories.values())
    accounting = {
        "physical_windows": int(physical.size),
        "primary_attack_present_physical_windows": int(np.count_nonzero(np.any(physical["category_counts"][:, [codes[x] for x in eligible]] > 0, axis=1))),
        "ownership_awards": int(np.count_nonzero(physical["benign_owner"] != NO_OWNER)),
        "primary_malicious": malicious, "benign_membership_references": benign,
        "total_membership_references": malicious + benign,
        "task_windows": sum(value.windows.size for value in categories.values()),
        "mixed_label_task_windows": sum(value.mixed_windows for value in categories.values()),
        "attack_only_task_windows": sum(value.attack_only_windows for value in categories.values()),
        "distinct_eligible_benign": int(np.sum(physical["category_counts"][np.any(physical["category_counts"][:, [codes[x] for x in eligible]] > 0, axis=1), 0], dtype=np.uint64)),
    }
    if allocation == UNIQUE_POLICY and accounting["distinct_eligible_benign"] != benign:
        raise TaskConstructionError("unique benign conservation failed")
    result = ConstructedArtifacts(physical, categories, denominators, counters, accounting)
    _enforce_production_acceptance(result, window_ms, allocation, spec)
    return result


def _enforce_production_acceptance(
    artifacts: ConstructedArtifacts, window_ms: int, allocation: str, spec: TaskSpec,
) -> None:
    categories = {
        name: (
            int(value.windows.size), value.mixed_windows, value.attack_only_windows,
            value.malicious, value.benign,
        )
        for name, value in artifacts.categories.items()
    }
    payload = artifacts.physical.nbytes + sum(
        value.members.nbytes + value.windows.nbytes for value in artifacts.categories.values()
    )
    _reconcile_acceptance(
        artifacts.accounting, categories, payload, window_ms, allocation, spec,
        TaskConstructionError,
    )


def _reconcile_acceptance(
    accounting: Mapping[str, Any], categories: Mapping[str, tuple[int, int, int, int, int]],
    payload_bytes: int, window_ms: int, allocation: str, spec: TaskSpec,
    error_type: type[TaskConstructionError],
) -> None:
    if spec.production_acceptance is None:
        return
    expected = spec.production_acceptance.get(window_ms, {}).get(allocation)
    if expected is None:
        raise error_type("production acceptance reference is missing")
    aggregate_map = {
        "physical_windows": "physical_windows", "primary_physical_windows": "primary_attack_present_physical_windows",
        "ownership_awards": "ownership_awards", "malicious": "primary_malicious",
        "benign": "benign_membership_references", "benign_appearances": "benign_membership_references",
        "memberships": "total_membership_references", "task_windows": "task_windows",
        "mixed_windows": "mixed_label_task_windows", "attack_only_windows": "attack_only_task_windows",
    }
    for expected_name, actual_name in aggregate_map.items():
        if expected_name in expected and accounting[actual_name] != expected[expected_name]:
            raise error_type(f"production acceptance mismatch for {expected_name}")
    if "binary_payload_bytes" in expected and payload_bytes != expected["binary_payload_bytes"]:
        raise error_type("production binary payload acceptance mismatch")
    for name, values in expected.get("per_category", {}).items():
        if name not in categories or tuple(values) != categories[name]:
            raise error_type(f"production category acceptance mismatch for {name}")


def _ceil_fraction(total: int, numerator: int, denominator: int) -> int:
    return (total * numerator + denominator - 1) // denominator


def _full_order(seed: int, categories: Sequence[str]) -> list[str]:
    return sorted(categories, key=lambda category: (
        hashlib.sha256(f"{seed}:{category}".encode("utf-8")).hexdigest(), category,
    ))


def generate_sequences(spec: TaskSpec, task_manifest_refs: Mapping[str, Mapping[str, str]], reference_budget: int) -> dict[str, Any]:
    categories = list(_eligible_categories(spec))
    orders = {str(seed): _full_order(seed, categories) for seed in ORDER_SEEDS}
    checkpoints = sorted({_ceil_fraction(reference_budget, n, d) for n, d in CHECKPOINT_FRACTIONS})
    contrasts = [
        {"id": ident, "source": source, "target": target}
        for ident, source, target in spec.directional_contrasts
        if source in categories and target in categories
    ]
    return {
        "artifact_schema": TASK_SCHEMA_VERSION,
        "directional_contrasts": contrasts,
        "full_orders": orders,
        "training_seeds": list(TRAINING_SEEDS), "order_seeds": list(ORDER_SEEDS),
        "first_engineering_pilot": {"contrast_id": "P05", "training_seed": 11} if any(x["id"] == "P05" for x in contrasts) else None,
        "task_manifest_references": [
            {"category": category, **task_manifest_refs[category]} for category in categories
        ],
        "provisional_reference_budget_updates": reference_budget,
        "budget_formula": "maximum eligible training task-window count",
        "checkpoint_fractions": [f"{n}/{d}" for n, d in CHECKPOINT_FRACTIONS],
        "checkpoint_updates": checkpoints,
        "reference_schedule": "chronological task windows; cycle from start after exhaustion",
        "authorization": "sequence generation does not authorize training",
    }


def _array_schema(array: np.ndarray) -> dict[str, Any]:
    return {"dtype": _dtype_description(array.dtype), "itemsize": array.dtype.itemsize, "shape": list(array.shape)}


def _category_manifest(
    spec: TaskSpec, partition: str, window_ms: int, allocation: str, name: str,
    value: CategoryArtifacts, directory: Path,
) -> dict[str, Any]:
    file_evidence = {
        filename: identity_json(file_identity(directory / filename))
        for filename in ("members.npy", "windows.npy")
    }
    canonical = {
        "artifact_schema": TASK_SCHEMA_VERSION,
        "dataset": {"name": spec.dataset_name, "sha256": spec.dataset_sha256},
        "upstream": {"preprocessing_specification_sha256": spec.preprocessing_specification_sha256, "train_canonical_sha256": spec.train_canonical_sha256, "train_manifest_sha256": spec.train_manifest_sha256},
        "partition": partition, "window_ms": window_ms, "allocation_policy": allocation,
        "category": name, "category_code": _category_codes(spec)[name],
        "membership_order": ["window_id", "start_ms", "record_number"],
        "arrays": {"members.npy": _array_schema(value.members), "windows.npy": _array_schema(value.windows)},
        "counts": {
            "malicious": value.malicious, "benign": value.benign,
            "total_membership": value.malicious + value.benign,
            "task_windows": int(value.windows.size), "mixed_label_windows": value.mixed_windows,
            "attack_only_windows": value.attack_only_windows, "both_label_support": value.malicious > 0 and value.benign > 0,
            "ownership_numerator": value.ownership_numerator, "ownership_denominator": value.ownership_denominator,
        },
        "files": file_evidence,
    }
    return {"canonical": canonical, "canonical_sha256": canonical_sha256(canonical)}


def _relative_inventory(root: Path, exclude: set[str] | None = None) -> list[dict[str, Any]]:
    excluded = exclude or set()
    output = []
    for path in sorted((p for p in root.rglob("*") if p.is_file()), key=lambda p: p.relative_to(root).as_posix()):
        relative = path.relative_to(root).as_posix()
        if relative in excluded:
            continue
        if path.is_symlink() or relative.startswith("../") or Path(relative).is_absolute():
            raise PublicationError("unsafe inventory path")
        output.append({"path": relative, **identity_json(file_identity(path))})
    return output


def _configuration_manifest(
    spec: TaskSpec, partition: str, window_ms: int, allocation: str,
    artifacts: ConstructedArtifacts, staging: Path, category_manifests: Mapping[str, Mapping[str, Any]],
    elapsed: float,
) -> dict[str, Any]:
    inventory = _relative_inventory(staging, {"manifest.json"})
    canonical = {
        "artifact_schema": TASK_SCHEMA_VERSION,
        "task_specification_fingerprint": task_specification_fingerprint(spec, window_ms, allocation),
        "dataset": {"name": spec.dataset_name, "sha256": spec.dataset_sha256, "source_records": spec.source_records},
        "upstream": {
            "partition": partition, "partition_records": spec.partition_records,
            "preprocessing_specification_sha256": spec.preprocessing_specification_sha256,
            "train_canonical_sha256": spec.train_canonical_sha256,
            "train_manifest_sha256": spec.train_manifest_sha256,
            "metadata": identity_json(spec.metadata), "supervision": identity_json(spec.supervision),
        },
        "temporal": {"t70": spec.t70, "t85": spec.t85, "window_ms": window_ms, "partition_rule": "0 <= start_ms <= end_ms < t70", "internal_window_crossings": "retained"},
        "allocation": {"policy": allocation, "eligible_categories": list(_eligible_categories(spec)), "unique_priority": ["exact M/N", "smaller denominator", "larger current attack count", "ascending raw label"], "no_owner_sentinel": NO_OWNER},
        "physical_schema": _dtype_description(PHYSICAL_WINDOW_DTYPE),
        "accounting": artifacts.accounting,
        "per_category": {
            name: {"manifest": f"{name}/manifest.json", "canonical_sha256": category_manifests[name]["canonical_sha256"]}
            for name in _eligible_categories(spec)
        },
        "inventory": inventory,
        "sequences_sha256": sha256_file(staging / "sequences.json"),
        "verification": {
            "verified": True,
            "scientific_reconstruction": "complete",
            "independent_reconstruction_required": True,
            "checksums_are_not_authentication": True,
        },
        "completion_status": "complete",
    }
    return {
        "canonical": canonical, "canonical_sha256": canonical_sha256(canonical),
        "execution": {"elapsed_seconds": elapsed, "python": sys.version.split()[0], "numpy": np.__version__, "platform": platform.platform()},
    }


def _write_staged_artifacts(
    staging: Path, artifacts: ConstructedArtifacts, spec: TaskSpec,
    partition: str, window_ms: int, allocation: str, elapsed: float,
) -> None:
    np.save(staging / "physical_windows.npy", artifacts.physical, allow_pickle=False)
    category_manifests: dict[str, Mapping[str, Any]] = {}
    task_refs: dict[str, Mapping[str, str]] = {}
    for name in _eligible_categories(spec):
        directory = staging / name
        directory.mkdir()
        value = artifacts.categories[name]
        np.save(directory / "windows.npy", value.windows, allow_pickle=False)
        np.save(directory / "members.npy", value.members, allow_pickle=False)
        manifest = _category_manifest(spec, partition, window_ms, allocation, name, value, directory)
        _write_canonical_json(directory / "manifest.json", manifest)
        category_manifests[name] = manifest
        task_refs[name] = {"path": f"{name}/manifest.json", "canonical_sha256": manifest["canonical_sha256"]}
    reference_budget = max(int(value.windows.size) for value in artifacts.categories.values())
    sequences = generate_sequences(spec, task_refs, reference_budget)
    _write_canonical_json(staging / "sequences.json", sequences)
    manifest = _configuration_manifest(spec, partition, window_ms, allocation, artifacts, staging, category_manifests, elapsed)
    _write_canonical_json(staging / "manifest.json", manifest)


def configuration_path(output_root: Path, partition: str, window_ms: int, allocation: str) -> Path:
    return output_root / partition / f"w{window_ms}" / allocation


def _lexical_absolute(path: Path) -> Path:
    return path if path.is_absolute() else Path.cwd() / path


def _is_path_redirect(path: Path) -> bool:
    if not os.path.lexists(str(path)):
        return False
    try:
        info = os.lstat(path)
    except OSError as error:
        raise ConfigurationError(f"cannot inspect path component: {path}") from error
    attributes = getattr(info, "st_file_attributes", 0)
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    return stat.S_ISLNK(info.st_mode) or bool(attributes & reparse_flag)


def _reject_redirect_chain(path: Path, error_type: type[TaskConstructionError] = ConfigurationError) -> None:
    current = _lexical_absolute(path)
    while True:
        try:
            redirected = _is_path_redirect(current)
        except ConfigurationError as error:
            raise error_type(str(error)) from error
        if redirected:
            raise error_type(f"redirected path component is not allowed: {current}")
        if current.parent == current:
            break
        current = current.parent


def _require_unredirected_directory(path: Path, label: str, error_type: type[TaskConstructionError]) -> None:
    _reject_redirect_chain(path, error_type)
    if not path.is_dir():
        raise error_type(f"{label} must be an existing directory: {path}")


def _require_unredirected_file(path: Path, label: str, error_type: type[TaskConstructionError]) -> None:
    _reject_redirect_chain(path, error_type)
    if not path.is_file():
        raise error_type(f"{label} must be an existing regular file: {path}")


def _validate_destination(processed_root: Path, output_root: Path, spec: TaskSpec) -> None:
    _reject_redirect_chain(output_root)
    processed = processed_root.resolve()
    output = output_root.resolve()
    if output == processed or processed in output.parents or output in processed.parents:
        raise ConfigurationError("task output may not overlap preprocessing input")
    source_root = Path(__file__).resolve().parent.parent
    forbidden = [source_root / "src", source_root / "archive", source_root / "evidence", source_root / "data" / "UNSW"]
    if any(output == p.resolve() or p.resolve() in output.parents or output in p.resolve().parents for p in forbidden):
        raise ConfigurationError("task output overlaps protected repository content")
    if spec.production:
        approved = (source_root / "data" / "tasks" / "NF-UNSW-NB15-v3" / "F0-v1" / TASK_SCHEMA_VERSION).resolve()
        if output != approved:
            raise ConfigurationError(f"production output root must be the approved task directory: {approved}")


def _validate_configuration_destination(
    processed_root: Path, output_root: Path, partition: str,
    window_ms: int, allocation: str, spec: TaskSpec,
) -> Path:
    _validate_destination(processed_root, output_root, spec)
    final = configuration_path(output_root, partition, window_ms, allocation)
    _reject_redirect_chain(final)
    output_absolute = _lexical_absolute(output_root)
    final_absolute = _lexical_absolute(final)
    try:
        final_absolute.relative_to(output_absolute)
    except ValueError as error:
        raise ConfigurationError("configuration destination escapes output root") from error
    return final


def _cross_choose(candidates: Sequence[str], counters: Mapping[str, int], denominators: Mapping[str, int], attacks: Mapping[str, int]) -> str:
    def less(a: str, b: str) -> bool:
        left = counters[a] * denominators[b]
        right = counters[b] * denominators[a]
        if left != right:
            return left < right
        if denominators[a] != denominators[b]:
            return denominators[a] < denominators[b]
        if attacks[a] != attacks[b]:
            return attacks[a] > attacks[b]
        return a < b
    best = candidates[0]
    for candidate in candidates[1:]:
        if less(candidate, best):
            best = candidate
    return best


def _independent_physical(metadata: np.ndarray, supervision: np.ndarray, window_ms: int) -> list[tuple[int, int, tuple[int, ...]]]:
    result: list[tuple[int, int, tuple[int, ...]]] = []
    row = 0
    while row < metadata.size:
        window_id = int(metadata["start_ms"][row]) // window_ms
        first = row
        counts = [0] * 10
        while row < metadata.size and int(metadata["start_ms"][row]) // window_ms == window_id:
            counts[int(supervision["attack_code"][row])] += 1
            row += 1
        result.append((window_id, first, tuple(counts)))
    return result


def _verify_manifest_wrapper(path: Path) -> Mapping[str, Any]:
    value = _safe_json(path, VerificationError)
    canonical = value.get("canonical")
    if not isinstance(canonical, dict) or value.get("canonical_sha256") != canonical_sha256(canonical):
        raise VerificationError(f"canonical manifest fingerprint mismatch: {path}")
    return value


def _verify_file_inventory(config: Path, canonical: Mapping[str, Any]) -> None:
    for directory, child_directories, files in os.walk(config, followlinks=False):
        base = Path(directory)
        for name in [*child_directories, *files]:
            if _is_path_redirect(base / name):
                raise VerificationError("configuration contains a redirected path")
    inventory = canonical.get("inventory")
    if not isinstance(inventory, list):
        raise VerificationError("configuration inventory missing")
    declared: dict[str, Mapping[str, Any]] = {}
    for entry in inventory:
        if not isinstance(entry, dict) or set(entry) != {"path", "size_bytes", "sha256"}:
            raise VerificationError("configuration inventory contains a malformed entry")
        relative = entry.get("path")
        if (
            not isinstance(relative, str) or not relative
            or relative in declared or Path(relative).is_absolute()
            or ".." in Path(relative).parts or "\\" in relative
        ):
            raise VerificationError("configuration inventory contains an unsafe or duplicate path")
        if not isinstance(entry.get("size_bytes"), int) or entry["size_bytes"] < 0:
            raise VerificationError("configuration inventory contains an invalid size")
        digest = entry.get("sha256")
        if not isinstance(digest, str) or len(digest) != 64:
            raise VerificationError("configuration inventory contains an invalid digest")
        declared[relative] = entry
    actual = {entry["path"]: entry for entry in _relative_inventory(config, {"manifest.json"})}
    if declared != actual:
        raise VerificationError("configuration file inventory mismatch")
    expected_paths = {"physical_windows.npy", "sequences.json"}
    for category in canonical.get("allocation", {}).get("eligible_categories", []):
        expected_paths.update({f"{category}/manifest.json", f"{category}/members.npy", f"{category}/windows.npy"})
    if set(actual) != expected_paths:
        raise VerificationError("configuration contains missing or unexpected files")


def _independent_expected_sequences(spec: TaskSpec, refs: Mapping[str, Mapping[str, str]], budget: int) -> dict[str, Any]:
    categories = list(_eligible_categories(spec))
    orders = {}
    for seed in ORDER_SEEDS:
        orders[str(seed)] = sorted(categories, key=lambda name: (hashlib.sha256((str(seed) + ":" + name).encode()).hexdigest(), name))
    checkpoints = []
    for numerator, denominator in CHECKPOINT_FRACTIONS:
        value = (budget * numerator + denominator - 1) // denominator
        if value not in checkpoints:
            checkpoints.append(value)
    contrasts = [{"id": i, "source": s, "target": t} for i, s, t in spec.directional_contrasts if s in categories and t in categories]
    return {
        "artifact_schema": TASK_SCHEMA_VERSION, "directional_contrasts": contrasts,
        "full_orders": orders, "training_seeds": list(TRAINING_SEEDS), "order_seeds": list(ORDER_SEEDS),
        "first_engineering_pilot": {"contrast_id": "P05", "training_seed": 11} if any(x["id"] == "P05" for x in contrasts) else None,
        "task_manifest_references": [{"category": name, **refs[name]} for name in categories],
        "provisional_reference_budget_updates": budget,
        "budget_formula": "maximum eligible training task-window count",
        "checkpoint_fractions": [f"{n}/{d}" for n, d in CHECKPOINT_FRACTIONS],
        "checkpoint_updates": checkpoints,
        "reference_schedule": "chronological task windows; cycle from start after exhaustion",
        "authorization": "sequence generation does not authorize training",
    }


def _verify_configuration_content(
    verified: VerifiedInput, config: Path, partition: str, window_ms: int,
    allocation: str, spec: TaskSpec,
) -> dict[str, Any]:
    _require_unredirected_directory(config, "complete configuration", VerificationError)
    manifest = _verify_manifest_wrapper(config / "manifest.json")
    if set(manifest) != {"canonical", "canonical_sha256", "execution"}:
        raise VerificationError("configuration manifest wrapper structure mismatch")
    canonical = manifest["canonical"]
    expected_canonical_keys = {
        "artifact_schema", "task_specification_fingerprint", "dataset", "upstream",
        "temporal", "allocation", "physical_schema", "accounting", "per_category",
        "inventory", "sequences_sha256", "verification", "completion_status",
    }
    if set(canonical) != expected_canonical_keys:
        raise VerificationError("configuration canonical manifest structure mismatch")
    if canonical.get("completion_status") != "complete":
        raise VerificationError("configuration is incomplete")
    if canonical.get("artifact_schema") != TASK_SCHEMA_VERSION or canonical.get("task_specification_fingerprint") != task_specification_fingerprint(spec, window_ms, allocation):
        raise VerificationError("configuration specification identity mismatch")
    if canonical.get("dataset") != {"name": spec.dataset_name, "sha256": spec.dataset_sha256, "source_records": spec.source_records}:
        raise VerificationError("configuration dataset identity mismatch")
    upstream = canonical.get("upstream", {})
    expected_upstream = {
        "partition": partition, "partition_records": spec.partition_records,
        "preprocessing_specification_sha256": spec.preprocessing_specification_sha256,
        "train_canonical_sha256": spec.train_canonical_sha256,
        "train_manifest_sha256": spec.train_manifest_sha256,
        "metadata": identity_json(spec.metadata), "supervision": identity_json(spec.supervision),
    }
    if upstream != expected_upstream:
        raise VerificationError("configuration upstream identity mismatch")
    if canonical.get("temporal") != {"t70": spec.t70, "t85": spec.t85, "window_ms": window_ms, "partition_rule": "0 <= start_ms <= end_ms < t70", "internal_window_crossings": "retained"}:
        raise VerificationError("configuration temporal definition mismatch")
    allocation_definition = canonical.get("allocation", {})
    expected_allocation = {
        "policy": allocation,
        "eligible_categories": list(_eligible_categories(spec)),
        "unique_priority": [
            "exact M/N", "smaller denominator",
            "larger current attack count", "ascending raw label",
        ],
        "no_owner_sentinel": NO_OWNER,
    }
    if allocation_definition != expected_allocation:
        raise VerificationError("configuration allocation definition mismatch")
    if canonical.get("physical_schema") != _dtype_description(PHYSICAL_WINDOW_DTYPE):
        raise VerificationError("configuration physical schema declaration mismatch")
    if canonical.get("verification") != {
        "verified": True, "scientific_reconstruction": "complete",
        "independent_reconstruction_required": True,
        "checksums_are_not_authentication": True,
    }:
        raise VerificationError("configuration verification declaration mismatch")
    _verify_file_inventory(config, canonical)
    physical = np.load(config / "physical_windows.npy", allow_pickle=False)
    if physical.dtype != PHYSICAL_WINDOW_DTYPE or physical.ndim != 1:
        raise VerificationError("physical inventory schema mismatch")
    expected_physical = _independent_physical(verified.metadata, verified.supervision, window_ms)
    if len(expected_physical) != physical.size:
        raise VerificationError("physical window count mismatch")
    eligible = _eligible_categories(spec)
    codes = {name: _category_codes(spec)[name] for name in eligible}
    denominators = {name: sum(counts[codes[name]] > 0 for _, _, counts in expected_physical) for name in eligible}
    counters = {name: 0 for name in eligible}
    expected_owners: list[int] = []
    for i, (window_id, first, counts) in enumerate(expected_physical):
        stored = physical[i]
        if int(stored["window_id"]) != window_id or int(stored["first_row"]) != first or tuple(int(x) for x in stored["category_counts"]) != counts:
            raise VerificationError("physical window scientific inventory mismatch")
        candidates = [name for name in eligible if counts[codes[name]] > 0]
        owner = NO_OWNER
        if allocation == UNIQUE_POLICY and counts[0] > 0 and candidates:
            selected = _cross_choose(candidates, counters, denominators, {name: counts[codes[name]] for name in candidates})
            owner = codes[selected]
            counters[selected] += 1
        if int(stored["benign_owner"]) != owner:
            raise VerificationError("benign ownership mismatch")
        expected_owners.append(owner)
    all_unique_benign_positions: set[int] = set()
    expected_accounting = {
        "physical_windows": len(expected_physical),
        "primary_attack_present_physical_windows": sum(any(counts[codes[n]] > 0 for n in eligible) for _, _, counts in expected_physical),
        "ownership_awards": sum(x != NO_OWNER for x in expected_owners),
        "primary_malicious": 0, "benign_membership_references": 0,
        "total_membership_references": 0, "task_windows": 0,
        "mixed_label_task_windows": 0, "attack_only_task_windows": 0,
        "distinct_eligible_benign": sum(counts[0] for _, _, counts in expected_physical if any(counts[codes[n]] > 0 for n in eligible)),
    }
    refs: dict[str, Mapping[str, str]] = {}
    acceptance_categories: dict[str, tuple[int, int, int, int, int]] = {}
    binary_payload_bytes = int(physical.nbytes)
    max_windows = 0
    for name in eligible:
        category_dir = config / name
        _require_unredirected_directory(category_dir, "category artifact directory", VerificationError)
        category_manifest = _verify_manifest_wrapper(category_dir / "manifest.json")
        if set(category_manifest) != {"canonical", "canonical_sha256"}:
            raise VerificationError("category manifest wrapper structure mismatch")
        cc = category_manifest["canonical"]
        expected_category_keys = {
            "artifact_schema", "dataset", "upstream", "partition", "window_ms",
            "allocation_policy", "category", "category_code", "membership_order",
            "arrays", "counts", "files",
        }
        if set(cc) != expected_category_keys:
            raise VerificationError("category canonical manifest structure mismatch")
        if cc.get("category") != name or cc.get("allocation_policy") != allocation or cc.get("window_ms") != window_ms:
            raise VerificationError("category manifest identity mismatch")
        if cc.get("artifact_schema") != TASK_SCHEMA_VERSION or cc.get("upstream") != {
            "preprocessing_specification_sha256": spec.preprocessing_specification_sha256,
            "train_canonical_sha256": spec.train_canonical_sha256,
            "train_manifest_sha256": spec.train_manifest_sha256,
        }:
            raise VerificationError("category manifest schema/upstream mismatch")
        for filename in ("members.npy", "windows.npy"):
            evidence = cc.get("files", {}).get(filename)
            if evidence != identity_json(file_identity(category_dir / filename)):
                raise VerificationError("category file evidence mismatch")
        members = np.load(category_dir / "members.npy", allow_pickle=False)
        windows = np.load(category_dir / "windows.npy", allow_pickle=False)
        binary_payload_bytes += int(members.nbytes + windows.nbytes)
        if members.dtype != MEMBER_DTYPE or windows.dtype != TASK_WINDOW_DTYPE:
            raise VerificationError("category array schema mismatch")
        if cc.get("arrays") != {"members.npy": _array_schema(members), "windows.npy": _array_schema(windows)}:
            raise VerificationError("category manifest array declaration mismatch")
        if cc.get("dataset") != {"name": spec.dataset_name, "sha256": spec.dataset_sha256} or cc.get("partition") != partition:
            raise VerificationError("category manifest dataset/partition mismatch")
        if cc.get("category_code") != codes[name] or cc.get("membership_order") != ["window_id", "start_ms", "record_number"]:
            raise VerificationError("category manifest identity/order mismatch")
        expected_positions: list[int] = []
        expected_window_rows: list[tuple[int, int, int, int]] = []
        cursor = 0
        mixed = 0
        malicious = 0
        benign = 0
        for i, (window_id, first, counts) in enumerate(expected_physical):
            attack_count = counts[codes[name]]
            if attack_count == 0:
                continue
            length = sum(counts)
            include_benign = allocation == REPEATED_POLICY or expected_owners[i] == codes[name]
            positions = [
                row for row in range(first, first + length)
                if int(verified.supervision["attack_code"][row]) == codes[name]
                or (include_benign and int(verified.supervision["attack_code"][row]) == 0)
            ]
            benign_count = counts[0] if include_benign else 0
            expected_window_rows.append((window_id, cursor, attack_count, benign_count))
            expected_positions.extend(positions)
            if allocation == UNIQUE_POLICY:
                for row in positions:
                    if int(verified.supervision["attack_code"][row]) == 0:
                        if row in all_unique_benign_positions:
                            raise VerificationError("duplicate benign membership under unique allocation")
                        all_unique_benign_positions.add(row)
            cursor += len(positions)
            malicious += attack_count
            benign += benign_count
            mixed += benign_count > 0
        expected_window_array = np.array(expected_window_rows, dtype=TASK_WINDOW_DTYPE)
        expected_member_array = np.empty(len(expected_positions), dtype=MEMBER_DTYPE)
        expected_member_array["row_position"] = np.asarray(expected_positions, dtype="<u4")
        expected_member_array["record_number"] = verified.metadata["record_number"][expected_positions]
        if not np.array_equal(windows, expected_window_array):
            raise VerificationError(f"task-window index mismatch for {name}")
        if not np.array_equal(members, expected_member_array):
            raise VerificationError(f"ordered membership mismatch for {name}")
        if members.size and np.any(verified.metadata["record_number"][members["row_position"]] != members["record_number"]):
            raise VerificationError("row-position/record-number identity mismatch")
        manifest_counts = cc.get("counts", {})
        expected_counts = {
            "malicious": malicious, "benign": benign, "total_membership": malicious + benign,
            "task_windows": len(expected_window_rows), "mixed_label_windows": mixed,
            "attack_only_windows": len(expected_window_rows) - mixed, "both_label_support": malicious > 0 and benign > 0,
            "ownership_numerator": counters[name] if allocation == UNIQUE_POLICY else None,
            "ownership_denominator": denominators[name],
        }
        if manifest_counts != expected_counts or not expected_counts["both_label_support"]:
            raise VerificationError("category manifest counts/both-label support mismatch")
        if set(cc.get("files", {})) != {"members.npy", "windows.npy"}:
            raise VerificationError("category manifest file declaration mismatch")
        acceptance_categories[name] = (
            len(expected_window_rows), mixed, len(expected_window_rows) - mixed,
            malicious, benign,
        )
        expected_accounting["primary_malicious"] += malicious
        expected_accounting["benign_membership_references"] += benign
        expected_accounting["task_windows"] += len(expected_window_rows)
        expected_accounting["mixed_label_task_windows"] += mixed
        expected_accounting["attack_only_task_windows"] += len(expected_window_rows) - mixed
        max_windows = max(max_windows, len(expected_window_rows))
        refs[name] = {"path": f"{name}/manifest.json", "canonical_sha256": category_manifest["canonical_sha256"]}
    expected_category_refs = {
        name: {"manifest": f"{name}/manifest.json", "canonical_sha256": refs[name]["canonical_sha256"]}
        for name in eligible
    }
    if canonical.get("per_category") != expected_category_refs:
        raise VerificationError("configuration category references mismatch")
    expected_accounting["total_membership_references"] = expected_accounting["primary_malicious"] + expected_accounting["benign_membership_references"]
    if canonical.get("accounting") != expected_accounting:
        raise VerificationError("configuration population accounting mismatch")
    _reconcile_acceptance(
        expected_accounting, acceptance_categories, binary_payload_bytes,
        window_ms, allocation, spec, VerificationError,
    )
    sequences = _safe_json(config / "sequences.json", VerificationError)
    expected_sequences = _independent_expected_sequences(spec, refs, max_windows)
    if sequences != expected_sequences or canonical.get("sequences_sha256") != sha256_file(config / "sequences.json"):
        raise VerificationError("sequence catalog or task references mismatch")
    return {
        "verified": True, "configuration_canonical_sha256": manifest["canonical_sha256"],
        "physical_windows": len(expected_physical), "accounting": expected_accounting,
        "ownership_counters": counters, "scientific_reconstruction": "complete",
    }


def _verify_configuration_core(
    processed_root: Path, partition: str, window_ms: int, allocation: str,
    config: Path, spec: TaskSpec,
) -> dict[str, Any]:
    _validate_operation(partition, window_ms, allocation, spec)
    _reject_redirect_chain(config, VerificationError)
    verified = verify_processed_input(processed_root, partition, spec)
    try:
        return _verify_configuration_content(
            verified, config, partition, window_ms, allocation, spec,
        )
    finally:
        verified.close()


def verify_configuration(
    processed_root: Path, partition: str, window_ms: int, allocation: str,
    output_root: Path, spec: TaskSpec = PRODUCTION_SPEC,
) -> dict[str, Any]:
    _validate_operation(partition, window_ms, allocation, spec)
    _reject_redirect_chain(output_root, VerificationError)
    config = configuration_path(output_root, partition, window_ms, allocation)
    _reject_redirect_chain(config, VerificationError)
    return _verify_configuration_core(
        processed_root, partition, window_ms, allocation, config, spec,
    )


def verify_and_bind_configuration(
    processed_root: Path, partition: str, window_ms: int, allocation: str,
    output_root: Path, spec: TaskSpec = PRODUCTION_SPEC,
) -> VerifiedConfiguration:
    result = verify_configuration(
        processed_root, partition, window_ms, allocation, output_root, spec,
    )
    config = configuration_path(output_root, partition, window_ms, allocation)
    manifest = _verify_manifest_wrapper(config / "manifest.json")
    if manifest["canonical_sha256"] != result["configuration_canonical_sha256"]:
        raise VerificationError("configuration identity changed while creating reader binding")
    references = tuple(
        (name, manifest["canonical"]["per_category"][name]["canonical_sha256"])
        for name in _eligible_categories(spec)
    )
    return VerifiedConfiguration(
        config.resolve(strict=True), result["configuration_canonical_sha256"],
        partition, window_ms, allocation, references,
        _VERIFIED_CONFIGURATION_SEAL,
    )


def _clean_owned_staging(staging: Path | None) -> None:
    if (
        staging is not None and staging.exists() and staging.is_dir()
        and not _is_path_redirect(staging)
    ):
        shutil.rmtree(staging)


def prepare_configuration(
    processed_root: Path, partition: str, window_ms: int, allocation: str,
    output_root: Path, spec: TaskSpec = PRODUCTION_SPEC,
    *, _before_verify_hook: Callable[[Path], None] | None = None,
    _before_publish_hook: Callable[[], None] | None = None,
) -> dict[str, Any]:
    _validate_operation(partition, window_ms, allocation, spec)
    final = _validate_configuration_destination(
        processed_root, output_root, partition, window_ms, allocation, spec,
    )
    verified = verify_processed_input(processed_root, partition, spec)
    try:
        return _prepare_configuration_verified(
            processed_root, partition, window_ms, allocation, output_root,
            spec, verified, _before_verify_hook, _before_publish_hook,
        )
    finally:
        verified.close()


def _prepare_configuration_verified(
    processed_root: Path, partition: str, window_ms: int, allocation: str,
    output_root: Path, spec: TaskSpec, verified: VerifiedInput,
    before_verify_hook: Callable[[Path], None] | None,
    before_publish_hook: Callable[[], None] | None,
) -> dict[str, Any]:
    output_root.mkdir(parents=True, exist_ok=True)
    final = _validate_configuration_destination(
        processed_root, output_root, partition, window_ms, allocation, spec,
    )
    lock = output_root / f".prepare-{partition}-w{window_ms}-{allocation}.lock"
    staging_prefix = f".staging-{partition}-w{window_ms}-{allocation}-"
    if final.exists():
        raise PublicationError("complete destination already exists")
    token = uuid.uuid4().hex
    try:
        handle = lock.open("x", encoding="utf-8")
    except FileExistsError as error:
        raise PublicationError("configuration preparation lock already exists") from error
    staging: Path | None = None
    try:
        handle.write(token)
        handle.flush()
        handle.close()
        if final.exists():
            raise PublicationError("destination appeared after lock acquisition")
        stale = [p for p in output_root.iterdir() if p.name.startswith(staging_prefix)]
        if stale:
            raise PublicationError("interrupted or stale staging directory detected")
        staging = output_root / f"{staging_prefix}{uuid.uuid4().hex}"
        staging.mkdir()
        started = time.perf_counter()
        artifacts = construct_artifacts(verified.metadata, verified.supervision, window_ms, allocation, spec)
        _write_staged_artifacts(staging, artifacts, spec, partition, window_ms, allocation, time.perf_counter() - started)
        if before_verify_hook is not None:
            before_verify_hook(staging)
        verification = _verify_configuration_core(
            processed_root, partition, window_ms, allocation, staging, spec,
        )
        if not verification.get("verified"):
            raise VerificationError("staged verification did not succeed")
        verified.close()
        if before_publish_hook is not None:
            before_publish_hook()
        _recheck_input(processed_root, verified, spec)
        final = _validate_configuration_destination(
            processed_root, output_root, partition, window_ms, allocation, spec,
        )
        final.parent.mkdir(parents=True, exist_ok=True)
        final = _validate_configuration_destination(
            processed_root, output_root, partition, window_ms, allocation, spec,
        )
        if final.exists():
            raise PublicationError("destination appeared before publication")
        os.replace(staging, final)
        staging = None
        return {**verification, "published": True}
    finally:
        _clean_owned_staging(staging)
        try:
            if lock.is_file() and not _is_path_redirect(lock) and lock.read_text(encoding="utf-8") == token:
                lock.unlink()
        except OSError:
            pass


class TaskMembershipReader:
    """Read one authorized task after researcher-level verification.

    The binding is a logical trust handoff, not an OS sandbox.  This reader does
    not reopen upstream supervision, the physical inventory, or other tasks.
    """

    def __init__(self, binding: VerifiedConfiguration, category: str) -> None:
        if not isinstance(binding, VerifiedConfiguration) or binding._seal is not _VERIFIED_CONFIGURATION_SEAL:
            raise ConfigurationError("reader requires a trusted verified-configuration binding")
        references = dict(binding.category_manifest_refs)
        if category not in references:
            raise ConfigurationError("reader category is not permitted")
        directory = binding.configuration_path / category
        _require_unredirected_directory(directory, "authorized category directory", VerificationError)
        manifest = _verify_manifest_wrapper(directory / "manifest.json")
        if manifest["canonical_sha256"] != references[category]:
            raise VerificationError("authorized category manifest identity changed")
        canonical = manifest["canonical"]
        if canonical.get("category") != category:
            raise VerificationError("authorized category manifest names another task")
        for filename in ("windows.npy", "members.npy"):
            path = directory / filename
            _require_unredirected_file(path, f"authorized {filename}", VerificationError)
            if canonical.get("files", {}).get(filename) != identity_json(file_identity(path)):
                raise VerificationError("authorized category artifact identity changed")
        self._windows = np.load(directory / "windows.npy", mmap_mode="r", allow_pickle=False)
        self._members = np.load(directory / "members.npy", mmap_mode="r", allow_pickle=False)
        if self._windows.dtype != TASK_WINDOW_DTYPE or self._members.dtype != MEMBER_DTYPE:
            self.close()
            raise VerificationError("authorized category array schema changed")
        self.category = category

    def close(self) -> None:
        """Release the reader's read-only memory maps (not the published files)."""
        for attribute in ("_windows", "_members"):
            array = getattr(self, attribute, None)
            mmap = getattr(array, "_mmap", None)
            if mmap is not None:
                mmap.close()
            if hasattr(self, attribute):
                delattr(self, attribute)

    def __enter__(self) -> "TaskMembershipReader":
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()

    def task_windows(self) -> np.ndarray:
        result = np.array(self._windows, copy=True)
        result.flags.writeable = False
        return result

    def membership(self, window_id: int) -> np.ndarray:
        matches = np.flatnonzero(self._windows["window_id"] == window_id)
        if matches.size != 1:
            raise KeyError(f"task window is not available for {self.category}: {window_id}")
        row = self._windows[int(matches[0])]
        start = int(row["member_offset"])
        length = int(row["attack_count"]) + int(row["benign_count"])
        result = np.array(self._members[start:start + length], copy=True)
        result.flags.writeable = False
        return result


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    for name in ("prepare", "verify"):
        command = sub.add_parser(name)
        command.add_argument("--processed-root", type=Path, required=True)
        command.add_argument("--partition", required=True)
        command.add_argument("--window-ms", type=int, required=True)
        command.add_argument("--allocation", required=True)
        command.add_argument("--output-root", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.operation == "prepare":
            result = prepare_configuration(args.processed_root, args.partition, args.window_ms, args.allocation, args.output_root, PRODUCTION_SPEC)
        else:
            result = verify_configuration(args.processed_root, args.partition, args.window_ms, args.allocation, args.output_root, PRODUCTION_SPEC)
    except TaskConstructionError as error:
        print(json.dumps({"ok": False, "error": str(error)}, sort_keys=True), file=sys.stderr)
        return 1
    print(json.dumps({"ok": True, **result}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
