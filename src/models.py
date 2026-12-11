"""Lightweight binary flow classifiers for one task-scoped graph at a time.

The models consume only learner-facing graph tensors.  Labels, stable record
identities, and the structural identities used to build a graph are deliberately
outside every forward signature.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
from torch import nn

import graph_construct as gc


FLOW_DIM = 38
HIDDEN_DIM = 32
RELATIONS: tuple[tuple[str, str], ...] = tuple(gc.FORWARD_RELATIONS)
HOST_RELATIONS: tuple[tuple[str, str], ...] = RELATIONS[:2]


@dataclass(frozen=True)
class TensorGraph:
    """Predictive graph tensors without supervision or raw identities."""

    node_features: Mapping[str, torch.Tensor]
    edge_index: Mapping[gc.EdgeType, torch.Tensor]

    @property
    def flow_features(self) -> torch.Tensor:
        return self.node_features["flow"]


def _validate_flow_features(graph: TensorGraph) -> torch.Tensor:
    features = graph.flow_features
    if features.dtype != torch.float32 or features.ndim != 2 or features.shape[1] != FLOW_DIM:
        raise ValueError("flow features must be Float32 with shape (N, 38)")
    if features.shape[0] == 0:
        raise ValueError("a graph must contain at least one flow")
    if not torch.isfinite(features).all():
        raise ValueError("flow features contain a nonfinite value")
    return features


def _relation_edges(
    graph: TensorGraph, relation: str, destination_type: str, flow_count: int
) -> tuple[torch.Tensor, torch.Tensor, int]:
    forward_key = gc.forward_edge_type(relation, destination_type)
    reverse_key = gc.reverse_edge_type(relation, destination_type)
    if forward_key not in graph.edge_index or reverse_key not in graph.edge_index:
        raise ValueError(f"missing forward or reverse edge type for {relation}")
    forward = graph.edge_index[forward_key]
    reverse = graph.edge_index[reverse_key]
    if (
        forward.dtype != torch.int64
        or reverse.dtype != torch.int64
        or forward.ndim != 2
        or reverse.ndim != 2
        or forward.shape[0] != 2
        or reverse.shape != forward.shape
    ):
        raise ValueError(f"{relation} edge indices must be Int64 with shape (2, E)")
    if not torch.equal(reverse, forward[[1, 0], :]):
        raise ValueError(f"{relation} reverse edges do not swap the forward rows")
    node_features = graph.node_features.get(destination_type)
    if node_features is None or node_features.ndim != 2:
        raise ValueError(f"missing node features for {destination_type}")
    entity_count = int(node_features.shape[0])
    if forward.numel():
        if (
            int(forward[0].min()) < 0
            or int(forward[0].max()) >= flow_count
            or int(forward[1].min()) < 0
            or int(forward[1].max()) >= entity_count
        ):
            raise ValueError(f"{relation} edge index is out of bounds")
        if torch.unique(forward[0]).numel() != forward.shape[1]:
            raise ValueError(f"{relation} assigns a flow more than once")
    return forward, reverse, entity_count


def relation_mean_statistics(
    graph: TensorGraph,
    flow_values: torch.Tensor,
    relation: str,
    destination_type: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return entity means, entity degrees, and reverse edges for one relation."""

    flow_count = int(flow_values.shape[0])
    forward, reverse, entity_count = _relation_edges(
        graph, relation, destination_type, flow_count
    )
    width = int(flow_values.shape[1])
    means = flow_values.new_zeros((entity_count, width))
    degrees = flow_values.new_zeros((entity_count, 1))
    if forward.shape[1]:
        means.index_add_(0, forward[1], flow_values[forward[0]])
        degrees.index_add_(
            0,
            forward[1],
            torch.ones((forward.shape[1], 1), dtype=flow_values.dtype, device=flow_values.device),
        )
        means = means / degrees.clamp_min(1.0)
    return means, degrees, reverse


class RelationBranch(nn.Module):
    """Learned relation branch over encoded flow representations."""

    def __init__(self, hidden_dim: int = HIDDEN_DIM) -> None:
        super().__init__()
        self.projection = nn.Linear(hidden_dim + 1, hidden_dim)

    def forward(
        self, graph: TensorGraph, flow_embeddings: torch.Tensor,
        relation: str, destination_type: str,
    ) -> torch.Tensor:
        means, degrees, reverse = relation_mean_statistics(
            graph, flow_embeddings, relation, destination_type
        )
        output = flow_embeddings.new_zeros(flow_embeddings.shape)
        if reverse.shape[1]:
            transformed = torch.relu(
                self.projection(torch.cat((means, torch.log1p(degrees)), dim=1))
            )
            output[reverse[1]] = transformed[reverse[0]]
        return output


class StructuralRelationBranch(nn.Module):
    """Per-flow projection of fixed graph-local F0 statistics."""

    def __init__(self, hidden_dim: int = HIDDEN_DIM) -> None:
        super().__init__()
        self.projection = nn.Linear(FLOW_DIM + 1, hidden_dim)

    @staticmethod
    def fixed_statistics(
        graph: TensorGraph, relation: str, destination_type: str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        features = _validate_flow_features(graph)
        means, degrees, reverse = relation_mean_statistics(
            graph, features, relation, destination_type
        )
        output = features.new_zeros((features.shape[0], FLOW_DIM + 1))
        available = torch.zeros(features.shape[0], dtype=torch.bool, device=features.device)
        if reverse.shape[1]:
            entity_statistics = torch.cat((means, torch.log1p(degrees)), dim=1)
            output[reverse[1]] = entity_statistics[reverse[0]]
            available[reverse[1]] = True
        return output, available

    def forward(
        self, graph: TensorGraph, relation: str, destination_type: str
    ) -> torch.Tensor:
        statistics, available = self.fixed_statistics(graph, relation, destination_type)
        output = statistics.new_zeros((statistics.shape[0], HIDDEN_DIM))
        if available.any():
            output[available] = torch.relu(self.projection(statistics[available]))
        return output


class _BaseFlowModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.flow_encoder = nn.Linear(FLOW_DIM, HIDDEN_DIM)
        self.classifier = nn.Linear(HIDDEN_DIM, 1)

    def encode(self, graph: TensorGraph) -> torch.Tensor:
        return torch.relu(self.flow_encoder(_validate_flow_features(graph)))

    def parameter_groups(self) -> Mapping[str, nn.Module]:
        return {"shared_encoder": self.flow_encoder, "classifier": self.classifier}


class FlatMLP(_BaseFlowModel):
    def __init__(self) -> None:
        super().__init__()
        self.hidden_projection = nn.Linear(HIDDEN_DIM, HIDDEN_DIM)

    def forward(self, graph: TensorGraph) -> torch.Tensor:
        hidden = torch.relu(self.hidden_projection(self.encode(graph)))
        return self.classifier(hidden).squeeze(-1)

    def parameter_groups(self) -> Mapping[str, nn.Module]:
        return {
            "shared_encoder": self.flow_encoder,
            "hidden_projection": self.hidden_projection,
            "classifier": self.classifier,
        }


class _RelationModel(_BaseFlowModel):
    relations: tuple[tuple[str, str], ...]

    def __init__(self, relations: tuple[tuple[str, str], ...]) -> None:
        super().__init__()
        self.relations = relations
        self.relation_branches = nn.ModuleDict(
            {name: RelationBranch() for name, _ in relations}
        )
        self.fusion = nn.Linear(HIDDEN_DIM * (1 + len(relations)), HIDDEN_DIM)

    def forward_with_relations(
        self, graph: TensorGraph
    ) -> tuple[torch.Tensor, Mapping[str, torch.Tensor]]:
        base = self.encode(graph)
        branches = {
            name: self.relation_branches[name](graph, base, name, destination)
            for name, destination in self.relations
        }
        fused = torch.relu(self.fusion(torch.cat((base, *branches.values()), dim=1)))
        return self.classifier(fused).squeeze(-1), branches

    def forward(self, graph: TensorGraph) -> torch.Tensor:
        return self.forward_with_relations(graph)[0]

    def parameter_groups(self) -> Mapping[str, nn.Module]:
        groups: dict[str, nn.Module] = {"shared_encoder": self.flow_encoder}
        groups.update({f"relation:{name}": branch for name, branch in self.relation_branches.items()})
        groups.update({"fusion": self.fusion, "classifier": self.classifier})
        return groups


class HostAwareGNN(_RelationModel):
    def __init__(self) -> None:
        super().__init__(HOST_RELATIONS)


class HeterogeneousGNN(_RelationModel):
    def __init__(self) -> None:
        super().__init__(RELATIONS)


class FlatStructuralMLP(_BaseFlowModel):
    def __init__(self) -> None:
        super().__init__()
        self.relation_branches = nn.ModuleDict(
            {name: StructuralRelationBranch() for name, _ in RELATIONS}
        )
        self.fusion = nn.Linear(HIDDEN_DIM * (1 + len(RELATIONS)), HIDDEN_DIM)

    def forward_with_relations(
        self, graph: TensorGraph
    ) -> tuple[torch.Tensor, Mapping[str, torch.Tensor]]:
        base = self.encode(graph)
        branches = {
            name: self.relation_branches[name](graph, name, destination)
            for name, destination in RELATIONS
        }
        fused = torch.relu(self.fusion(torch.cat((base, *branches.values()), dim=1)))
        return self.classifier(fused).squeeze(-1), branches

    def forward(self, graph: TensorGraph) -> torch.Tensor:
        return self.forward_with_relations(graph)[0]

    def parameter_groups(self) -> Mapping[str, nn.Module]:
        groups: dict[str, nn.Module] = {"shared_encoder": self.flow_encoder}
        groups.update({f"relation:{name}": branch for name, branch in self.relation_branches.items()})
        groups.update({"fusion": self.fusion, "classifier": self.classifier})
        return groups


MODEL_TYPES: Mapping[str, type[nn.Module]] = {
    "flat": FlatMLP,
    "host": HostAwareGNN,
    "heterogeneous": HeterogeneousGNN,
    "flat_structural": FlatStructuralMLP,
}


EXPECTED_PARAMETER_COUNTS: Mapping[str, int] = {
    "flat": 2_337,
    "host": 6_561,
    "heterogeneous": 17_121,
    "flat_structural": 18_465,
}


def trainable_parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
