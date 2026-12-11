"""Shared deterministic training utilities for task-scoped TRENCH-IDS graphs."""

from __future__ import annotations

import hashlib
import random
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

import numpy as np
import torch
from torch import nn

import graph_construct as gc
import models


DEFAULT_SEED = 11
DEFAULT_UPDATES = 2_297
CHECKPOINT_UPDATES = (0, 23, 230, 575, 1_149, 2_297)


def initialize_seed(seed: int = DEFAULT_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _group_seed(seed: int, name: str) -> int:
    digest = hashlib.sha256(f"{seed}:{name}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2**63 - 1)


def reset_comparable_parameters(model: nn.Module, seed: int = DEFAULT_SEED) -> None:
    """Reset each identifiable group from a group-specific deterministic stream."""

    if not hasattr(model, "parameter_groups"):
        raise TypeError("model does not expose identifiable parameter groups")
    groups: Mapping[str, nn.Module] = model.parameter_groups()  # type: ignore[assignment]
    seen: set[int] = set()
    for name, module in groups.items():
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(_group_seed(seed, name))
            for child in module.modules():
                if id(child) in seen:
                    continue
                reset = getattr(child, "reset_parameters", None)
                if callable(reset):
                    reset()
                    seen.add(id(child))


def create_model(name: str, seed: int = DEFAULT_SEED, device: str | torch.device = "cpu") -> nn.Module:
    try:
        model = models.MODEL_TYPES[name]()
    except KeyError as error:
        raise ValueError(f"unknown model architecture: {name}") from error
    reset_comparable_parameters(model, seed)
    expected = models.EXPECTED_PARAMETER_COUNTS[name]
    observed = models.trainable_parameter_count(model)
    if observed != expected:
        raise RuntimeError(f"parameter-count mismatch for {name}: {observed} != {expected}")
    return model.to(device)


def graph_to_tensors(
    graph: gc.HeterogeneousGraph, device: str | torch.device = "cpu"
) -> tuple[models.TensorGraph, torch.Tensor]:
    """Copy a learner graph and return predictive tensors separately from labels."""

    node_features = {
        name: torch.from_numpy(np.array(value, copy=True)).to(device=device, dtype=torch.float32)
        for name, value in graph.node_features.items()
    }
    edge_index = {
        edge_type: torch.from_numpy(np.array(value, copy=True)).to(device=device, dtype=torch.int64)
        for edge_type, value in graph.edge_index.items()
    }
    labels = torch.from_numpy(np.array(graph.flow_labels, copy=True)).to(
        device=device, dtype=torch.float32
    )
    return models.TensorGraph(node_features, edge_index), labels


def one_optimizer_update(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    graph: models.TensorGraph,
    labels: torch.Tensor,
    criterion: nn.Module | None = None,
) -> float:
    if criterion is None:
        criterion = nn.BCEWithLogitsLoss(reduction="mean")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(graph)
    if logits.shape != labels.shape:
        raise ValueError("model logits and labels are not aligned")
    loss = criterion(logits, labels.to(dtype=torch.float32))
    if not torch.isfinite(loss):
        raise FloatingPointError("training loss is nonfinite")
    loss.backward()
    optimizer.step()
    return float(loss.detach().cpu())


def chronological_cycle(graphs: Sequence[Any]) -> Iterator[Any]:
    if not graphs:
        raise ValueError("training traversal requires at least one graph")
    while True:
        yield from graphs


def fixed_budget_training(
    model: nn.Module,
    graphs: Sequence[tuple[models.TensorGraph, torch.Tensor]] | None = None,
    updates: int = DEFAULT_UPDATES,
    *,
    learning_rate: float = 0.001,
    weight_decay: float = 0.0,
    window_ids: Sequence[int] | None = None,
    graph_loader: Callable[[int], gc.GraphWindow | gc.HeterogeneousGraph] | None = None,
    device: str | torch.device = "cpu",
    checkpoint_updates: Sequence[int] = (),
    checkpoint_callback: Callable[[int, nn.Module, torch.optim.Optimizer], None] | None = None,
) -> dict[str, Any]:
    if updates < 0:
        raise ValueError("update budget cannot be negative")
    lazy = window_ids is not None or graph_loader is not None
    if lazy:
        if graphs is not None or window_ids is None or graph_loader is None:
            raise ValueError("lazy training requires window_ids and graph_loader without eager graphs")
        if not window_ids or len(set(window_ids)) != len(window_ids):
            raise ValueError("authorized window IDs must be a nonempty deterministic unique sequence")
        traversal = chronological_cycle(window_ids)
    else:
        if graphs is None:
            raise ValueError("eager training requires a graph sequence")
        traversal = chronological_cycle(graphs)
    requested_checkpoints = tuple(sorted(set(int(value) for value in checkpoint_updates)))
    if any(value < 0 or value > updates for value in requested_checkpoints):
        raise ValueError("checkpoint update is outside the fixed training budget")
    if requested_checkpoints and checkpoint_callback is None:
        raise ValueError("checkpoint updates require a callback")

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    losses: list[float] = []
    visited: list[int] = []
    checkpoint_events: list[int] = []
    exposure_counts = {int(window_id): 0 for window_id in window_ids} if lazy else {}

    def checkpoint(completed_updates: int) -> None:
        if completed_updates in requested_checkpoints:
            assert checkpoint_callback is not None
            checkpoint_callback(completed_updates, model, optimizer)
            checkpoint_events.append(completed_updates)

    checkpoint(0)
    for update in range(updates):
        if lazy:
            window_id = int(next(traversal))
            loaded = graph_loader(window_id)  # type: ignore[misc]
            numpy_graph = loaded.graph if isinstance(loaded, gc.GraphWindow) else loaded
            if not isinstance(numpy_graph, gc.HeterogeneousGraph):
                raise TypeError("lazy graph loader must return GraphWindow or HeterogeneousGraph")
            graph, labels = graph_to_tensors(numpy_graph, device=device)
            try:
                losses.append(one_optimizer_update(model, optimizer, graph, labels))
            finally:
                del labels, graph, numpy_graph, loaded
            visited.append(window_id)
            exposure_counts[window_id] += 1
        else:
            graph_index = update % len(graphs)  # type: ignore[arg-type]
            graph, labels = next(traversal)
            losses.append(one_optimizer_update(model, optimizer, graph, labels))
            visited.append(graph_index)
        checkpoint(update + 1)
    return {
        "updates": updates,
        "losses": losses,
        "graph_indices": visited if not lazy else [],
        "window_ids": visited if lazy else [],
        "exposure_counts": exposure_counts,
        "checkpoint_updates": checkpoint_events,
        "optimizer": optimizer,
    }


def predict_graphs(
    model: nn.Module,
    graphs: Iterable[tuple[models.TensorGraph, torch.Tensor]],
) -> tuple[np.ndarray, np.ndarray]:
    was_training = model.training
    logits: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for graph, graph_labels in graphs:
            output = model(graph)
            if output.shape != graph_labels.shape:
                raise ValueError("evaluation logits and labels are not aligned")
            logits.append(output.detach().cpu().numpy().astype(np.float64, copy=False))
            labels.append(graph_labels.detach().cpu().numpy().astype(np.uint8, copy=False))
    model.train(was_training)
    if not logits:
        raise ValueError("evaluation requires at least one graph")
    return np.concatenate(logits), np.concatenate(labels)


def evaluate_model(
    model: nn.Module,
    graphs: Iterable[tuple[models.TensorGraph, torch.Tensor]],
    threshold: float = 0.5,
) -> dict[str, Any]:
    logits, labels = predict_graphs(model, graphs)
    from validation import binary_metrics

    return binary_metrics(labels, logits, threshold=threshold, score_scale="logit")


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    update: int,
    *,
    model_name: str,
    seed: int,
) -> None:
    payload = {
        "model_name": model_name,
        "seed": int(seed),
        "update": int(update),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
    }
    torch.save(payload, Path(path))


def load_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    *,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    payload = torch.load(Path(path), map_location=map_location, weights_only=True)
    required = {"model_name", "seed", "update", "model_state", "optimizer_state"}
    if not isinstance(payload, dict) or set(payload) != required:
        raise ValueError("checkpoint schema mismatch")
    model.load_state_dict(payload["model_state"], strict=True)
    if optimizer is not None:
        optimizer.load_state_dict(payload["optimizer_state"])
    return {key: payload[key] for key in ("model_name", "seed", "update")}
