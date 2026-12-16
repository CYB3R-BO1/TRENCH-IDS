"""Minimal directional-transfer utilities for the frozen Phase 5 models.

This module deliberately contains no production entry point.  Trusted
orchestration supplies checkpoint provenance, task-scoped lazy graph loaders,
and authorized evaluation graphs.  The learner receives only graph tensors.
"""

from __future__ import annotations

import copy
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import torch
from torch import nn

import graph_construct as gc
import models
import train
import validation


SUPPORTED_ARCHITECTURES = ("heterogeneous", "flat_structural")
TRAINING_ARMS = (
    "scratch", "full_warm", "encoder_only", "frozen_source", "frozen_random"
)
FROZEN_ARMS = frozenset(("frozen_source", "frozen_random"))
PRODUCTION_UPDATES = 2_297
PRODUCTION_CHECKPOINTS = (0, 23, 230, 575, 1_149, 2_297)
APPROVED_MODEL_SHA256 = (
    "93ced030f98740985819b3436fa93f6faaa1304090af93a4d744c89db73d4e12"
)
APPROVED_TRAIN_SHA256 = (
    "5c4efb70d584596870a7183fa18c49f045ccea4c06de3101b4ce367fa7239421"
)
INITIALIZATION_RECIPE_IDENTITY = hashlib.sha256(
    b"phase5-group-specific-initialization-v1"
).hexdigest()
TRAINING_RECIPE_IDENTITY = hashlib.sha256(
    b"phase5-adam-0.001-bce-mean-float32-one-graph-v1"
).hexdigest()

EXPECTED_LAYOUTS: Mapping[str, Mapping[str, int]] = MappingProxyType({
    "heterogeneous": MappingProxyType({
        "shared_encoder": 1_248,
        **{f"relation:{name}": 1_088 for name, _ in models.RELATIONS},
        "fusion": 8_224,
        "classifier": 33,
    }),
    "flat_structural": MappingProxyType({
        "shared_encoder": 1_248,
        **{f"relation:{name}": 1_280 for name, _ in models.RELATIONS},
        "fusion": 8_224,
        "classifier": 33,
    }),
})


class TransferError(RuntimeError):
    """Transfer configuration, provenance, or accounting is invalid."""


def _is_sha256(value: str) -> bool:
    return len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class ReferenceProvenance:
    """Trusted experiment evidence expected for a reusable source checkpoint."""

    architecture: str
    training_task: str
    seed: int
    completed_updates: int
    checkpoint_sha256: str
    training_population_identity: str
    graph_sequence_identity: str
    model_implementation_sha256: str
    training_implementation_sha256: str
    initialization_recipe_identity: str
    training_recipe_identity: str
    independent_single_task_history: bool
    adapted_model: bool = False

    def __post_init__(self) -> None:
        if self.architecture not in SUPPORTED_ARCHITECTURES:
            raise TransferError(f"unsupported source architecture: {self.architecture}")
        if not self.training_task or self.seed < 0 or self.completed_updates < 0:
            raise TransferError("source task, seed, and completed update count are required")
        hash_fields = (
            self.checkpoint_sha256,
            self.training_population_identity,
            self.graph_sequence_identity,
            self.model_implementation_sha256,
            self.training_implementation_sha256,
            self.initialization_recipe_identity,
            self.training_recipe_identity,
        )
        if not all(_is_sha256(value) for value in hash_fields):
            raise TransferError("reference provenance contains a malformed SHA-256 identity")
        if not self.independent_single_task_history or self.adapted_model:
            raise TransferError("source reference must have independent single-task training history")


class VerifiedReference:
    """Hash- and schema-verified source weights, copied on every access."""

    def __init__(self, provenance: ReferenceProvenance, state: Mapping[str, torch.Tensor]):
        self.provenance = provenance
        self._state = MappingProxyType({
            name: tensor.detach().cpu().clone() for name, tensor in state.items()
        })

    def state_copy(self) -> dict[str, torch.Tensor]:
        return {name: tensor.clone() for name, tensor in self._state.items()}

    def state_sha256(self) -> str:
        digest = hashlib.sha256()
        for name in sorted(self._state):
            tensor = self._state[name].contiguous()
            digest.update(name.encode("utf-8"))
            digest.update(str(tensor.dtype).encode("ascii"))
            digest.update(np.asarray(tensor.shape, dtype="<i8").tobytes())
            digest.update(tensor.numpy().tobytes())
        return digest.hexdigest()


@dataclass(frozen=True)
class ParameterLayout:
    architecture: str
    group_counts: Mapping[str, int]
    encoder_names: tuple[str, ...]
    classifier_names: tuple[str, ...]
    encoder_count: int
    classifier_count: int
    total_count: int


def parameter_layout(model: nn.Module, architecture: str) -> ParameterLayout:
    """Resolve ownership through the frozen model ``parameter_groups`` interface."""

    if architecture not in SUPPORTED_ARCHITECTURES:
        raise TransferError(f"unsupported transfer architecture: {architecture}")
    if not hasattr(model, "parameter_groups"):
        raise TransferError("model does not expose parameter groups")
    groups: Mapping[str, nn.Module] = model.parameter_groups()  # type: ignore[assignment]
    if set(groups) != set(EXPECTED_LAYOUTS[architecture]):
        raise TransferError("model parameter-group declaration is incompatible")

    named = dict(model.named_parameters())
    name_by_id = {id(parameter): name for name, parameter in named.items()}
    owned: dict[str, str] = {}
    group_counts: dict[str, int] = {}
    group_names: dict[str, list[str]] = {}
    for group_name, module in groups.items():
        names: list[str] = []
        for parameter in module.parameters():
            name = name_by_id.get(id(parameter))
            if name is None:
                raise TransferError(f"parameter group {group_name} owns an unknown parameter")
            if name in owned:
                raise TransferError(
                    f"parameter {name} is shared by {owned[name]} and {group_name}"
                )
            owned[name] = group_name
            names.append(name)
        group_names[group_name] = names
        group_counts[group_name] = sum(named[name].numel() for name in names)

    if set(owned) != set(named):
        raise TransferError("parameter groups do not collectively cover the model")
    if group_counts != dict(EXPECTED_LAYOUTS[architecture]):
        raise TransferError(
            f"parameter decomposition mismatch: {group_counts} != {dict(EXPECTED_LAYOUTS[architecture])}"
        )
    classifier_names = tuple(group_names["classifier"])
    encoder_names = tuple(name for name in named if name not in classifier_names)
    encoder_count = sum(named[name].numel() for name in encoder_names)
    classifier_count = sum(named[name].numel() for name in classifier_names)
    total = encoder_count + classifier_count
    if total != models.EXPECTED_PARAMETER_COUNTS[architecture]:
        raise TransferError("model total parameter count is incompatible")
    return ParameterLayout(
        architecture,
        MappingProxyType(group_counts),
        encoder_names,
        classifier_names,
        encoder_count,
        classifier_count,
        total,
    )


def load_verified_reference(
    path: Path,
    expected: ReferenceProvenance,
    *,
    production: bool = False,
) -> VerifiedReference:
    """Verify checkpoint bytes, trusted provenance, schema, and model tensors."""

    checkpoint = Path(path)
    if not checkpoint.is_file() or checkpoint.is_symlink():
        raise TransferError("reference checkpoint must be an ordinary file")
    if sha256_file(checkpoint) != expected.checkpoint_sha256:
        raise TransferError("reference checkpoint SHA-256 mismatch")
    if production:
        if expected.completed_updates != PRODUCTION_UPDATES:
            raise TransferError("production source must be the final 2,297-update checkpoint")
        approved = (
            expected.model_implementation_sha256 == APPROVED_MODEL_SHA256
            and expected.training_implementation_sha256 == APPROVED_TRAIN_SHA256
            and expected.initialization_recipe_identity == INITIALIZATION_RECIPE_IDENTITY
            and expected.training_recipe_identity == TRAINING_RECIPE_IDENTITY
        )
        if not approved:
            raise TransferError("production source provenance is not the approved Phase 5 identity")

    try:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except Exception as error:
        raise TransferError("reference checkpoint cannot be safely deserialized") from error
    required = {"model_name", "seed", "update", "model_state", "optimizer_state"}
    if not isinstance(payload, dict) or set(payload) != required:
        raise TransferError("reference checkpoint schema mismatch")
    if (
        payload["model_name"] != expected.architecture
        or payload["seed"] != expected.seed
        or payload["update"] != expected.completed_updates
    ):
        raise TransferError("reference checkpoint metadata contradicts trusted provenance")
    if not isinstance(payload["optimizer_state"], dict):
        raise TransferError("reference checkpoint optimizer evidence is malformed")

    canonical = train.create_model(expected.architecture, seed=expected.seed, device="cpu")
    canonical_state = canonical.state_dict()
    state = payload["model_state"]
    if not isinstance(state, Mapping) or set(state) != set(canonical_state):
        raise TransferError("reference model parameter keys are incompatible")
    for name, expected_tensor in canonical_state.items():
        candidate = state[name]
        if not isinstance(candidate, torch.Tensor):
            raise TransferError(f"reference value {name} is not a tensor")
        if candidate.shape != expected_tensor.shape or candidate.dtype != expected_tensor.dtype:
            raise TransferError(f"reference tensor {name} has an incompatible shape or dtype")
        if candidate.is_floating_point() and not torch.isfinite(candidate).all():
            raise TransferError(f"reference tensor {name} contains a nonfinite value")
    try:
        canonical.load_state_dict(state, strict=True)
    except RuntimeError as error:
        raise TransferError("reference model state is incompatible") from error
    verified = VerifiedReference(expected, canonical.state_dict())
    del canonical, payload
    return verified


@dataclass(frozen=True)
class TransferInitialization:
    architecture: str
    seed: int
    arms: Mapping[str, nn.Module]
    untrained_reference: nn.Module
    layout: ParameterLayout


def _load_encoder(
    model: nn.Module, reference_state: Mapping[str, torch.Tensor], layout: ParameterLayout
) -> None:
    state = model.state_dict()
    for name in layout.encoder_names:
        state[name] = reference_state[name].detach().clone()
    model.load_state_dict(state, strict=True)


def _freeze_encoder(model: nn.Module, layout: ParameterLayout) -> None:
    named = dict(model.named_parameters())
    for name in layout.encoder_names:
        named[name].requires_grad_(False)
        named[name].grad = None
    for name in layout.classifier_names:
        named[name].requires_grad_(True)


def initialize_transfer_models(
    architecture: str,
    seed: int,
    reference: VerifiedReference,
    *,
    device: str | torch.device = "cpu",
) -> TransferInitialization:
    """Create independent canonical models and apply the five approved initializations."""

    if reference.provenance.architecture != architecture or reference.provenance.seed != seed:
        raise TransferError("source reference architecture or seed is incompatible")
    arms = {
        name: train.create_model(architecture, seed=seed, device=device)
        for name in TRAINING_ARMS
    }
    untrained = train.create_model(architecture, seed=seed, device=device)
    layout = parameter_layout(arms["scratch"], architecture)
    source_state = reference.state_copy()
    arms["full_warm"].load_state_dict(source_state, strict=True)
    for name in ("encoder_only", "frozen_source"):
        _load_encoder(arms[name], source_state, layout)
    for name in FROZEN_ARMS:
        _freeze_encoder(arms[name], layout)
    for name in set(TRAINING_ARMS) - FROZEN_ARMS:
        for parameter in arms[name].parameters():
            parameter.requires_grad_(True)

    all_models = (*arms.values(), untrained)
    for index, left in enumerate(all_models):
        for right in all_models[index + 1:]:
            for left_parameter, right_parameter in zip(left.parameters(), right.parameters()):
                if left_parameter.data_ptr() == right_parameter.data_ptr():
                    raise TransferError("transfer models unexpectedly share mutable parameter storage")
    return TransferInitialization(
        architecture,
        seed,
        MappingProxyType(arms),
        untrained,
        layout,
    )


def create_transfer_optimizer(
    model: nn.Module, *, learning_rate: float = 0.001, weight_decay: float = 0.0
) -> torch.optim.Adam:
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters:
        raise TransferError("transfer arm has no trainable parameters")
    optimizer = torch.optim.Adam(parameters, lr=learning_rate, weight_decay=weight_decay)
    if optimizer.state:
        raise TransferError("fresh transfer optimizer unexpectedly has state")
    return optimizer


def _tensor_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().clone() for name, value in model.state_dict().items()}


def _gradient_state(model: nn.Module) -> dict[str, torch.Tensor | None]:
    return {
        name: None if parameter.grad is None else parameter.grad.detach().clone()
        for name, parameter in model.named_parameters()
    }


def _nested_equal(left: Any, right: Any) -> bool:
    if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
        return torch.equal(left, right)
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return set(left) == set(right) and all(_nested_equal(left[key], right[key]) for key in left)
    if isinstance(left, (tuple, list)) and isinstance(right, type(left)):
        return len(left) == len(right) and all(_nested_equal(a, b) for a, b in zip(left, right))
    return left == right


@dataclass(frozen=True)
class CheckpointEvent:
    update: int
    cumulative_flow_exposure: int
    exposure_counts: Mapping[int, int]


@dataclass(frozen=True)
class TransferRunResult:
    arm: str
    updates: int
    losses: tuple[float, ...]
    visited_window_ids: tuple[int, ...]
    cumulative_flow_exposure: int
    exposure_counts: Mapping[int, int]
    checkpoint_events: tuple[CheckpointEvent, ...]
    optimizer: torch.optim.Optimizer


def train_transfer_arm(
    model: nn.Module,
    arm: str,
    window_ids: Sequence[int],
    graph_loader: Callable[[int], gc.GraphWindow | gc.HeterogeneousGraph],
    *,
    updates: int,
    checkpoint_updates: Sequence[int],
    checkpoint_callback: Callable[[CheckpointEvent, nn.Module, torch.optim.Optimizer], None] | None = None,
    device: str | torch.device = "cpu",
) -> TransferRunResult:
    """Train one arm lazily with one continuous trainable-only Adam optimizer."""

    if arm not in TRAINING_ARMS:
        raise TransferError(f"unknown transfer arm: {arm}")
    if updates < 0:
        raise TransferError("update budget cannot be negative")
    identifiers = tuple(int(value) for value in window_ids)
    if not identifiers or identifiers != tuple(sorted(set(identifiers))):
        raise TransferError("window IDs must be a nonempty canonical increasing sequence")
    requested = tuple(sorted(set(int(value) for value in checkpoint_updates)))
    if not requested or requested[0] != 0 or any(value < 0 or value > updates for value in requested):
        raise TransferError("checkpoints must include zero and lie within the update budget")
    optimizer = create_transfer_optimizer(model)
    layout = parameter_layout(model, next(
        name for name, model_type in models.MODEL_TYPES.items() if isinstance(model, model_type)
    ))
    frozen_before = {
        name: dict(model.named_parameters())[name].detach().clone()
        for name in layout.encoder_names
    } if arm in FROZEN_ARMS else {}

    traversal = train.chronological_cycle(identifiers)
    exposure = {identifier: 0 for identifier in identifiers}
    cumulative_flows = 0
    losses: list[float] = []
    visited: list[int] = []
    events: list[CheckpointEvent] = []

    def checkpoint(update: int) -> None:
        if update not in requested:
            return
        event = CheckpointEvent(update, cumulative_flows, MappingProxyType(dict(exposure)))
        if checkpoint_callback is not None:
            model_before = _tensor_state(model)
            gradients_before = _gradient_state(model)
            optimizer_before = copy.deepcopy(optimizer.state_dict())
            checkpoint_callback(event, model, optimizer)
            if not _nested_equal(model_before, model.state_dict()):
                raise TransferError("checkpoint callback modified model parameters")
            if not _nested_equal(gradients_before, _gradient_state(model)):
                raise TransferError("checkpoint callback modified training gradients")
            if not _nested_equal(optimizer_before, optimizer.state_dict()):
                raise TransferError("checkpoint callback modified optimizer state")
        events.append(event)

    checkpoint(0)
    for completed in range(1, updates + 1):
        window_id = int(next(traversal))
        loaded = graph_loader(window_id)
        numpy_graph = loaded.graph if isinstance(loaded, gc.GraphWindow) else loaded
        if not isinstance(numpy_graph, gc.HeterogeneousGraph):
            raise TransferError("lazy loader must return GraphWindow or HeterogeneousGraph")
        tensor_graph, labels = train.graph_to_tensors(numpy_graph, device=device)
        flow_count = int(labels.numel())
        try:
            loss = train.one_optimizer_update(model, optimizer, tensor_graph, labels)
        finally:
            del tensor_graph, labels, numpy_graph, loaded
        if not math.isfinite(loss):
            raise TransferError("transfer loss is nonfinite")
        losses.append(loss)
        visited.append(window_id)
        exposure[window_id] += 1
        cumulative_flows += flow_count
        checkpoint(completed)

    if arm in FROZEN_ARMS:
        named = dict(model.named_parameters())
        for name, initial in frozen_before.items():
            if named[name].grad is not None or not torch.equal(named[name].detach(), initial):
                raise TransferError("frozen encoder changed or received a gradient")
    return TransferRunResult(
        arm,
        updates,
        tuple(losses),
        tuple(visited),
        cumulative_flows,
        MappingProxyType(dict(exposure)),
        tuple(events),
        optimizer,
    )


def _exact_logit_fixed_metrics(labels: np.ndarray, logits: np.ndarray) -> dict[str, Any]:
    """Return existing metrics with exact ``logit >= 0`` fixed-threshold counts."""

    result = validation.binary_metrics(
        labels, logits, threshold=0.5, score_scale="logit"
    )
    labels = np.asarray(labels, dtype=np.uint8)
    predictions = np.asarray(logits, dtype=np.float64) >= 0.0
    positive = labels == 1
    negative = ~positive
    tp = int(np.count_nonzero(predictions & positive))
    fp = int(np.count_nonzero(predictions & negative))
    tn = int(np.count_nonzero(~predictions & negative))
    fn = int(np.count_nonzero(~predictions & positive))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else None
    fpr = fp / (fp + tn) if fp + tn else None
    f1 = 2 * precision * recall / (precision + recall) if recall is not None and precision + recall else 0.0
    result.update({
        "threshold_score": 0.0,
        "precision": float(precision),
        "recall": None if recall is None else float(recall),
        "f1": None if recall is None else float(f1),
        "false_positive_rate": None if fpr is None else float(fpr),
        "confusion_matrix": [[tn, fp], [fn, tp]],
    })
    return result


def evaluate_transfer(
    model: nn.Module,
    graphs: Iterable[tuple[models.TensorGraph, torch.Tensor]],
    *,
    completed_updates: int,
    allow_target_calibration: bool,
) -> dict[str, Any]:
    if completed_updates < 0:
        raise TransferError("completed update count cannot be negative")
    if completed_updates == 0 and allow_target_calibration:
        raise TransferError("target-dependent calibration is forbidden at update zero")
    logits, labels = train.predict_graphs(model, graphs)
    fixed = _exact_logit_fixed_metrics(labels, logits)
    calibrated = (
        validation.select_threshold(labels, logits, fpr_cap=0.01, score_scale="logit")
        if allow_target_calibration else None
    )
    return {
        "completed_updates": completed_updates,
        "fixed_threshold": fixed,
        "selected_1pct_fpr": calibrated,
        "target_calibration_performed": bool(allow_target_calibration),
    }


def evaluate_initial_models(
    initialized: TransferInitialization,
    graph_factory: Callable[[], Iterable[tuple[models.TensorGraph, torch.Tensor]]],
) -> dict[str, dict[str, Any]]:
    """Evaluate all initial arms and the untrained reference without calibration."""

    candidates = dict(initialized.arms)
    candidates["untrained_reference"] = initialized.untrained_reference
    return {
        name: evaluate_transfer(
            model, graph_factory(), completed_updates=0, allow_target_calibration=False
        )
        for name, model in candidates.items()
    }


def classify_transfer(value: float) -> str:
    if value > 0.001:
        return "positive"
    if value < -0.001:
        return "negative"
    return "negligible"


def calculate_transfer_metrics(
    ap_curves: Mapping[str, Mapping[int, float]],
    *,
    budget: int,
    exposure_curves: Mapping[str, Mapping[int, int]] | None = None,
) -> dict[str, Any]:
    """Calculate matched paired transfer quantities and nonuniform-checkpoint AUTC."""

    if budget <= 0 or set(ap_curves) != set(TRAINING_ARMS):
        raise TransferError("transfer curves must contain exactly the five training arms")
    update_sets = {tuple(sorted(curve)) for curve in ap_curves.values()}
    if len(update_sets) != 1:
        raise TransferError("transfer curves do not share matched update counts")
    updates = next(iter(update_sets))
    if not updates or updates[0] != 0 or updates[-1] != budget:
        raise TransferError("transfer curves must span update zero through the full budget")
    if any(not math.isfinite(float(ap_curves[arm][update])) for arm in TRAINING_ARMS for update in updates):
        raise TransferError("transfer curve contains a nonfinite AP value")
    if exposure_curves is not None:
        if set(exposure_curves) != set(TRAINING_ARMS):
            raise TransferError("exposure curves do not cover all training arms")
        reference = dict(exposure_curves["scratch"])
        if tuple(sorted(reference)) != updates or any(dict(curve) != reference for curve in exposure_curves.values()):
            raise TransferError("paired transfer curves have unmatched flow exposure")

    final = budget
    scratch = float(ap_curves["scratch"][final])
    full = float(ap_curves["full_warm"][final])
    encoder = float(ap_curves["encoder_only"][final])
    frozen_source = float(ap_curves["frozen_source"][final])
    frozen_random = float(ap_curves["frozen_random"][final])
    overall = full - scratch
    encoder_transfer = encoder - scratch
    head = full - encoder
    if not math.isclose(overall, encoder_transfer + head, rel_tol=0.0, abs_tol=1e-12):
        raise TransferError("transfer decomposition identity failed")
    advantages = [
        float(ap_curves["full_warm"][update]) - float(ap_curves["scratch"][update])
        for update in updates
    ]
    autc = 0.0
    for left, right, y_left, y_right in zip(updates, updates[1:], advantages, advantages[1:]):
        autc += ((right - left) / budget) * (y_left + y_right) / 2.0
    return {
        "updates": list(updates),
        "overall_transfer": overall,
        "encoder_transfer": encoder_transfer,
        "classifier_reuse_effect": head,
        "frozen_representation_advantage": frozen_source - frozen_random,
        "zero_shot_advantage": (
            float(ap_curves["full_warm"][0]) - float(ap_curves["scratch"][0])
        ),
        "autc": autc,
        "interpretation": classify_transfer(overall),
        "decomposition_identity": True,
    }


def architecture_transfer_delta(
    heterogeneous: Mapping[str, Any], structural: Mapping[str, Any]
) -> float:
    required = ("source_task", "target_task", "seed", "budget", "updates", "exposures")
    if any(heterogeneous.get(key) != structural.get(key) for key in required):
        raise TransferError("architecture transfer results are not condition-compatible")
    return float(heterogeneous["overall_transfer"]) - float(structural["overall_transfer"])
