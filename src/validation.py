"""Evaluator-side metrics and isolated validation graph preparation.

The adapter is deliberately separate from training.  It binds one independently
prepared validation partition to an expected manifest identity, reconstructs the
approved validation-only benign allocation, and exposes one authorized category.
It never treats validation as training and never opens a test partition.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

import graph_construct as gc
import preprocess as pp
import task_construct as tc


VALIDATION_WINDOW_MS = 10_000
INITIAL_DEVELOPMENT_CATEGORY = "Exploits"


class ValidationError(RuntimeError):
    """Validation evidence or authorization violates the approved contract."""


@dataclass(frozen=True)
class ValidationAuthorization:
    dataset_spec: pp.DatasetSpec
    partition_manifest_sha256: str
    authorized_categories: tuple[str, ...] = (INITIAL_DEVELOPMENT_CATEGORY,)

    def __post_init__(self) -> None:
        if len(self.partition_manifest_sha256) != 64:
            raise ValueError("validation manifest identity must be a SHA-256 hex digest")
        if not self.authorized_categories or any(
            name not in tc.PRIMARY_CATEGORIES for name in self.authorized_categories
        ):
            raise ValueError("validation authorization contains an unsupported category")


def _binary_arrays(labels: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=np.float64)
    if labels.ndim != 1 or scores.ndim != 1 or labels.shape != scores.shape or labels.size == 0:
        raise ValueError("labels and scores must be aligned nonempty vectors")
    if np.any((labels != 0) & (labels != 1)):
        raise ValueError("labels must be binary")
    if not np.all(np.isfinite(scores)):
        raise ValueError("scores must be finite")
    return labels.astype(np.uint8, copy=False), scores


def _stable_sigmoid(logits: np.ndarray) -> np.ndarray:
    probabilities = np.empty_like(logits, dtype=np.float64)
    nonnegative = logits >= 0
    probabilities[nonnegative] = 1.0 / (1.0 + np.exp(-logits[nonnegative]))
    exponential = np.exp(logits[~nonnegative])
    probabilities[~nonnegative] = exponential / (1.0 + exponential)
    return probabilities


def binary_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    *,
    threshold: float = 0.5,
    score_scale: str = "probability",
) -> dict[str, Any]:
    """Pool binary metrics while preserving raw-score ranking information.

    ``threshold`` is always a probability threshold.  Ranking metrics consume
    the supplied finite scores directly; logit scores are never passed through
    sigmoid before AP or AUROC calculation.
    """

    labels, scores = _binary_arrays(labels, scores)
    if score_scale == "probability":
        if not np.all((scores >= 0.0) & (scores <= 1.0)):
            raise ValueError("probability scores must lie in [0, 1]")
        probabilities = scores
        threshold_score = float(threshold)
    elif score_scale == "logit":
        probabilities = _stable_sigmoid(scores)
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("probability threshold must lie in [0, 1]")
        if threshold == 0.0:
            threshold_score = -math.inf
        elif threshold == 1.0:
            threshold_score = math.inf
        else:
            threshold_score = float(math.log(threshold / (1.0 - threshold)))
    else:
        raise ValueError("score_scale must be 'probability' or 'logit'")
    predictions = probabilities >= threshold
    positive = labels == 1
    negative = ~positive
    tp = int(np.count_nonzero(predictions & positive))
    fp = int(np.count_nonzero(predictions & negative))
    tn = int(np.count_nonzero(~predictions & negative))
    fn = int(np.count_nonzero(~predictions & positive))
    positive_count = int(np.count_nonzero(positive))
    negative_count = int(np.count_nonzero(negative))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / positive_count if positive_count else None
    false_positive_rate = fp / negative_count if negative_count else None
    f1 = 2.0 * precision * recall / (precision + recall) if recall is not None and precision + recall else 0.0
    both_classes = positive_count > 0 and negative_count > 0
    return {
        "threshold_probability": float(threshold),
        "threshold_score": threshold_score,
        "score_scale": score_scale,
        "average_precision": float(average_precision_score(labels, scores)) if positive_count else None,
        "auroc": float(roc_auc_score(labels, scores)) if both_classes else None,
        "precision": float(precision),
        "recall": None if recall is None else float(recall),
        "f1": float(f1) if recall is not None else None,
        "false_positive_rate": None if false_positive_rate is None else float(false_positive_rate),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "benign_count": negative_count,
        "attack_count": positive_count,
        "attack_prevalence": positive_count / labels.size,
        "support_complete": both_classes,
    }


def select_threshold(
    labels: np.ndarray,
    scores: np.ndarray,
    *,
    fpr_cap: float = 0.01,
    score_scale: str = "probability",
) -> dict[str, Any]:
    """Select a raw-score threshold in O(N log N), keeping ties together."""

    labels, scores = _binary_arrays(labels, scores)
    if score_scale not in ("probability", "logit"):
        raise ValueError("score_scale must be 'probability' or 'logit'")
    if score_scale == "probability" and not np.all((scores >= 0.0) & (scores <= 1.0)):
        raise ValueError("probability scores must lie in [0, 1]")
    if not 0.0 <= fpr_cap <= 1.0:
        raise ValueError("fpr_cap must lie in [0, 1]")
    positives = int(np.count_nonzero(labels == 1))
    negatives = int(np.count_nonzero(labels == 0))
    if positives == 0 or negatives == 0:
        return {
            "threshold": None, "recall": None, "false_positive_rate": None,
            "detections": 0, "support_complete": False, "score_scale": score_scale,
        }

    order = np.argsort(-scores, kind="stable")
    ordered_scores = scores[order]
    ordered_labels = labels[order]
    group_start = np.r_[True, ordered_scores[1:] != ordered_scores[:-1]]
    starts = np.flatnonzero(group_start)
    group_sizes = np.diff(np.r_[starts, scores.size])
    group_true = np.add.reduceat((ordered_labels == 1).astype(np.int64), starts)
    group_false = group_sizes - group_true
    cumulative_true = np.cumsum(group_true)
    cumulative_false = np.cumsum(group_false)

    no_detection = float(np.nextafter(float(ordered_scores[0]), np.inf))
    best = (0.0, 0.0, no_detection, 0)
    for index, threshold in enumerate(ordered_scores[starts]):
        recall = float(cumulative_true[index] / positives)
        fpr = float(cumulative_false[index] / negatives)
        if fpr <= fpr_cap:
            candidate = (recall, fpr, float(threshold), int(cumulative_true[index] + cumulative_false[index]))
            if (candidate[0], -candidate[1], candidate[2]) > (best[0], -best[1], best[2]):
                best = candidate
    recall, fpr, threshold, detections = best
    return {
        "threshold": threshold, "recall": recall, "false_positive_rate": fpr,
        "detections": detections, "support_complete": True, "score_scale": score_scale,
    }


def _identity_matches(path: Path, evidence: Mapping[str, Any]) -> bool:
    return (
        isinstance(evidence, Mapping)
        and set(evidence) == {"size_bytes", "sha256"}
        and path.stat().st_size == evidence["size_bytes"]
        and pp.sha256_file(path) == evidence["sha256"]
    )


class ValidationGraphAdapter:
    """Trusted evaluator interface for one authorized validation category."""

    def __init__(
        self,
        validation_root: Path,
        authorization: ValidationAuthorization,
        category: str = INITIAL_DEVELOPMENT_CATEGORY,
    ) -> None:
        if category not in authorization.authorized_categories:
            raise ValidationError(f"validation category is not authorized: {category}")
        self._features: np.ndarray | None = None
        self._metadata: np.ndarray | None = None
        self._supervision: np.ndarray | None = None
        self._l7_handle = None
        self._artifact: tc.CategoryArtifacts | None = None
        self.category = category
        try:
            root = Path(validation_root)
            partition = root / "validation"
            for path, label in ((root, "validation root"), (partition, "validation partition")):
                tc._require_unredirected_directory(path, label, ValidationError)
            if (root / "test").exists() or (root / "train").exists():
                raise ValidationError("separate validation root contains an unauthorized partition")
            try:
                root_manifest = pp._load_compatible_root_state(
                    root, authorization.dataset_spec, pending_partition=None
                )
            except pp.PreprocessError as error:
                raise ValidationError(f"invalid validation root state: {error}") from error
            if root_manifest is None:
                raise ValidationError("validation root manifest is missing")
            if set(root_manifest["prepared"]) != {"validation"} or root_manifest["deferred"] != ["train", "test"]:
                raise ValidationError("validation root preparation/deferred declaration is incompatible")

            manifest_path = partition / "manifest.json"
            tc._require_unredirected_file(manifest_path, "validation manifest", ValidationError)
            if pp.sha256_file(manifest_path) != authorization.partition_manifest_sha256:
                raise ValidationError("authorized validation manifest identity mismatch")
            try:
                _, canonical = pp._read_partition_manifest_metadata(
                    manifest_path, "validation", authorization.dataset_spec
                )
            except pp.PreprocessError as error:
                raise ValidationError(str(error)) from error

            paths = {
                name: partition / name
                for name in ("features.npy", "metadata.npy", "supervision.npy", "quality.npy", "l7_codes.bin")
            }
            for name, path in paths.items():
                tc._require_unredirected_file(path, f"validation {name}", ValidationError)
                if not _identity_matches(path, canonical["files"][name]):
                    raise ValidationError(f"validation artifact identity mismatch: {name}")

            self._features = np.load(paths["features.npy"], mmap_mode="r", allow_pickle=False)
            self._metadata = np.load(paths["metadata.npy"], mmap_mode="r", allow_pickle=False)
            self._supervision = np.load(paths["supervision.npy"], mmap_mode="r", allow_pickle=False)
            expected_count = authorization.dataset_spec.strict_counts["validation"]
            if (
                self._features.dtype != np.dtype("<f4")
                or self._features.shape != (expected_count, 38)
                or self._metadata.dtype != pp.METADATA_DTYPE
                or self._metadata.shape != (expected_count,)
                or self._supervision.dtype != pp.SUPERVISION_DTYPE
                or self._supervision.shape != (expected_count,)
            ):
                raise ValidationError("validation array schema or expected row count mismatch")
            if not np.all(np.isfinite(self._features)):
                raise ValidationError("validation feature array contains a nonfinite value")
            starts = self._metadata["start_ms"]
            ends = self._metadata["end_ms"]
            spec = authorization.dataset_spec
            if np.any(starts < spec.t70) or np.any(starts > ends) or np.any(ends >= spec.t85):
                raise ValidationError("validation rows violate strict temporal membership")
            if np.unique(self._metadata["record_number"]).size != expected_count:
                raise ValidationError("validation record identities are not unique")
            if expected_count > 1:
                previous_start = starts[:-1]
                next_start = starts[1:]
                previous_record = self._metadata["record_number"][:-1]
                next_record = self._metadata["record_number"][1:]
                if np.any(next_start < previous_start) or np.any(
                    (next_start == previous_start) & (next_record <= previous_record)
                ):
                    raise ValidationError(
                        "validation rows are not canonically ordered by (start_ms, record_number)"
                    )
            labels = self._supervision["label"]
            codes = self._supervision["attack_code"]
            if np.any((labels != 0) & (labels != 1)) or np.any(codes >= len(tc.CATEGORY_NAMES)):
                raise ValidationError("validation supervision domain is invalid")
            if np.any((codes == 0) != (labels == 0)):
                raise ValidationError("validation binary/category supervision is inconsistent")

            physical = tc._physical_inventory(
                self._metadata, self._supervision, VALIDATION_WINDOW_MS, tc.UNIQUE_POLICY
            )
            codes_by_name = {name: index for index, name in enumerate(tc.CATEGORY_NAMES)}
            denominators, counters = tc._allocate_unique(
                physical, tc.PRIMARY_CATEGORIES, codes_by_name
            )
            artifacts = {
                name: tc._build_category(
                    name, physical, self._metadata, self._supervision,
                    tc.UNIQUE_POLICY, denominators[name], counters[name], codes_by_name[name],
                )
                for name in tc.PRIMARY_CATEGORIES
            }
            for name, artifact in artifacts.items():
                expected_malicious = int(np.count_nonzero(codes == codes_by_name[name]))
                if artifact.malicious != expected_malicious or artifact.malicious == 0 or artifact.benign == 0:
                    raise ValidationError(f"validation category support reconciliation failed: {name}")
            benign_positions: list[np.ndarray] = []
            for artifact in artifacts.values():
                positions = artifact.members["row_position"].astype(np.intp)
                benign_positions.append(positions[labels[positions] == 0])
            combined_benign = np.concatenate(benign_positions)
            if np.unique(combined_benign).size != combined_benign.size:
                raise ValidationError("validation benign ownership is not unique")
            primary_codes = np.asarray(
                [codes_by_name[name] for name in tc.PRIMARY_CATEGORIES], dtype=np.intp
            )
            primary_windows = np.any(
                physical["category_counts"][:, primary_codes] > 0, axis=1
            )
            eligible_benign: list[np.ndarray] = []
            for physical_row in physical[primary_windows]:
                first = int(physical_row["first_row"])
                length = int(np.sum(physical_row["category_counts"], dtype=np.uint64))
                positions = np.arange(first, first + length, dtype=np.intp)
                eligible_benign.append(positions[labels[positions] == 0])
            expected_benign = (
                np.concatenate(eligible_benign)
                if eligible_benign else np.empty(0, dtype=np.intp)
            )
            if not np.array_equal(np.sort(combined_benign), expected_benign):
                raise ValidationError(
                    "validation benign conservation does not exactly cover primary attack-present windows"
                )
            self._artifact = artifacts[category]
            self._l7_handle = paths["l7_codes.bin"].open("rb")
            self._l7_size = paths["l7_codes.bin"].stat().st_size
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        for name in ("_features", "_metadata", "_supervision"):
            array = getattr(self, name, None)
            mmap = getattr(array, "_mmap", None)
            if mmap is not None:
                mmap.close()
            setattr(self, name, None)
        if self._l7_handle is not None:
            self._l7_handle.close()
            self._l7_handle = None
        self._artifact = None

    def __enter__(self) -> "ValidationGraphAdapter":
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.close()

    def task_windows(self) -> np.ndarray:
        if self._artifact is None:
            raise ValidationError("validation adapter is closed")
        result = np.array(self._artifact.windows, copy=True)
        result.flags.writeable = False
        return result

    def _l7_identity(self, row: np.void) -> bytes | None:
        if int(row["l7_status"]) != int(pp.Status.VALID):
            if int(row["l7_offset"]) != 0 or int(row["l7_length"]) != 0:
                raise ValidationError("unavailable validation L7 metadata has stored bytes")
            return None
        offset = int(row["l7_offset"])
        length = int(row["l7_length"])
        if length <= 0 or offset + length > self._l7_size:
            raise ValidationError("validation L7 identity bounds are invalid")
        assert self._l7_handle is not None
        self._l7_handle.seek(offset)
        value = self._l7_handle.read(length)
        if len(value) != length:
            raise ValidationError("validation L7 identity is truncated")
        value.decode("utf-8", errors="strict")
        return value

    def load_graph(self, window_id: int) -> gc.GraphWindow:
        if self._artifact is None or self._metadata is None or self._features is None or self._supervision is None:
            raise ValidationError("validation adapter is closed")
        matches = np.flatnonzero(self._artifact.windows["window_id"] == window_id)
        if matches.size != 1:
            raise ValidationError(f"unauthorized validation task window: {window_id}")
        window = self._artifact.windows[int(matches[0])]
        start = int(window["member_offset"])
        length = int(window["attack_count"]) + int(window["benign_count"])
        members = self._artifact.members[start:start + length]
        positions = members["row_position"].astype(np.intp)
        metadata = np.array(self._metadata[positions], copy=True)
        if not np.array_equal(metadata["record_number"], members["record_number"]):
            raise ValidationError("validation membership and metadata identities are misaligned")
        if np.any(metadata["start_ms"] // np.uint64(VALIDATION_WINDOW_MS) != np.uint64(window_id)):
            raise ValidationError("validation membership crosses physical windows")
        inputs = gc.GraphInputs(
            np.array(self._features[positions], dtype="<f4", copy=True),
            np.array(metadata["record_number"], dtype="<u8", copy=True),
            np.array(metadata["src_ipv4"], dtype="<u4", copy=True),
            np.array(metadata["dst_ipv4"], dtype="<u4", copy=True),
            np.array(metadata["src_port"], dtype="<u2", copy=True),
            np.array(metadata["dst_port"], dtype="<u2", copy=True),
            np.array(metadata["protocol"], dtype="u1", copy=True),
            np.array(metadata["src_port_status"], dtype="u1", copy=True),
            np.array(metadata["dst_port_status"], dtype="u1", copy=True),
            np.array(metadata["l7_status"], dtype="u1", copy=True),
            tuple(self._l7_identity(row) for row in metadata),
            np.array(self._supervision[positions]["label"], dtype="u1", copy=True),
        )
        return gc.construct_graph(inputs)
