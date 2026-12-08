"""Lazy heterogeneous graph construction for one authorized task window.

Trusted orchestration uses :class:`task_construct.TaskMembershipReader` to
select a single task window and loads only the aligned preprocessing rows for
that membership.  The resulting learner-facing graph contains predictive node
features, typed edge indices, and binary flow labels.  Structural identities
and unrestricted upstream arrays are intentionally not exposed by the graph.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import numpy as np

import preprocess as pp
import task_construct as tc


FLOW_FEATURE_DIM = 38
VALID_STATUS = int(pp.Status.VALID)
STATUS_VALUES = frozenset(int(value) for value in pp.Status)
TCP_PROTOCOL = 6
UDP_PROTOCOL = 17
PORT_PROTOCOLS = frozenset((TCP_PROTOCOL, UDP_PROTOCOL))

NODE_TYPES = ("flow", "host", "host_pair", "port", "protocol", "service")
FORWARD_RELATIONS = (
    ("source_host", "host"),
    ("destination_host", "host"),
    ("host_pair", "host_pair"),
    ("source_port", "port"),
    ("destination_port", "port"),
    ("protocol", "protocol"),
    ("service", "service"),
)

EdgeType = tuple[str, str, str]


class GraphConstructionError(RuntimeError):
    """Base error for graph construction and scoped loading."""


class GraphInputError(GraphConstructionError):
    """Aligned graph input is malformed or violates the approved contract."""


class GraphAccessError(GraphConstructionError):
    """A task window or upstream artifact is unavailable or unauthorized."""


@dataclass(frozen=True)
class GraphInputs:
    """Trusted, task-scoped rows used to construct one graph.

    L7 identities are exact UTF-8 byte strings from ``l7_codes.bin``.  ``None``
    denotes unavailable service information and never creates a service node.
    """

    flow_features: np.ndarray
    record_numbers: np.ndarray
    src_ipv4: np.ndarray
    dst_ipv4: np.ndarray
    src_port: np.ndarray
    dst_port: np.ndarray
    protocol: np.ndarray
    src_port_status: np.ndarray
    dst_port_status: np.ndarray
    l7_status: np.ndarray
    l7_identities: tuple[bytes | None, ...]
    labels: np.ndarray


@dataclass(frozen=True)
class HeterogeneousGraph:
    """Learner-facing graph without raw structural identities or stable IDs."""

    node_features: Mapping[str, np.ndarray]
    edge_index: Mapping[EdgeType, np.ndarray]
    flow_labels: np.ndarray

    @property
    def node_counts(self) -> Mapping[str, int]:
        return MappingProxyType(
            {name: int(self.node_features[name].shape[0]) for name in NODE_TYPES}
        )

    @property
    def directed_edge_count(self) -> int:
        return sum(int(edges.shape[1]) for edges in self.edge_index.values())


@dataclass(frozen=True)
class GraphWindow:
    """Trusted graph result with nonpredictive stable IDs for verification."""

    graph: HeterogeneousGraph
    record_numbers: np.ndarray


def forward_edge_type(relation: str, destination_type: str) -> EdgeType:
    return ("flow", relation, destination_type)


def reverse_edge_type(relation: str, destination_type: str) -> EdgeType:
    return (destination_type, f"reverse_{relation}", "flow")


def _readonly(array: np.ndarray) -> np.ndarray:
    result = np.ascontiguousarray(array)
    result.flags.writeable = False
    return result


def _validate_vector(name: str, value: np.ndarray, dtype: np.dtype, size: int) -> None:
    if not isinstance(value, np.ndarray) or value.ndim != 1 or value.shape != (size,):
        raise GraphInputError(f"{name} must have shape ({size},)")
    if value.dtype != dtype:
        raise GraphInputError(f"{name} dtype must be {dtype}, got {value.dtype}")


def _validate_inputs(inputs: GraphInputs) -> int:
    features = inputs.flow_features
    if (
        not isinstance(features, np.ndarray)
        or features.ndim != 2
        or features.shape[1:] != (FLOW_FEATURE_DIM,)
        or features.dtype != np.dtype("<f4")
    ):
        raise GraphInputError("flow_features must be a little-endian Float32 (N, 38) array")
    if not np.all(np.isfinite(features)):
        raise GraphInputError("flow_features contains a nonfinite value")
    size = int(features.shape[0])
    if size == 0:
        raise GraphInputError("an authorized task window must contain at least one flow")

    vectors = (
        ("record_numbers", inputs.record_numbers, np.dtype("<u8")),
        ("src_ipv4", inputs.src_ipv4, np.dtype("<u4")),
        ("dst_ipv4", inputs.dst_ipv4, np.dtype("<u4")),
        ("src_port", inputs.src_port, np.dtype("<u2")),
        ("dst_port", inputs.dst_port, np.dtype("<u2")),
        ("protocol", inputs.protocol, np.dtype("u1")),
        ("src_port_status", inputs.src_port_status, np.dtype("u1")),
        ("dst_port_status", inputs.dst_port_status, np.dtype("u1")),
        ("l7_status", inputs.l7_status, np.dtype("u1")),
        ("labels", inputs.labels, np.dtype("u1")),
    )
    for name, value, dtype in vectors:
        _validate_vector(name, value, dtype, size)

    if np.unique(inputs.record_numbers).size != size:
        raise GraphInputError("stable record numbers must be unique within a task window")
    if np.any((inputs.labels != 0) & (inputs.labels != 1)):
        raise GraphInputError("flow labels must be binary")
    for name, statuses in (
        ("src_port_status", inputs.src_port_status),
        ("dst_port_status", inputs.dst_port_status),
        ("l7_status", inputs.l7_status),
    ):
        if any(int(value) not in STATUS_VALUES for value in statuses):
            raise GraphInputError(f"{name} contains an unknown status code")
    if len(inputs.l7_identities) != size:
        raise GraphInputError("l7_identities length is not aligned with the flow rows")

    for index in range(size):
        protocol = int(inputs.protocol[index])
        if protocol in PORT_PROTOCOLS and (
            int(inputs.src_port_status[index]) != VALID_STATUS
            or int(inputs.dst_port_status[index]) != VALID_STATUS
        ):
            raise GraphInputError(
                f"flow {index} has invalid mandatory TCP/UDP port metadata"
            )
        identity = inputs.l7_identities[index]
        l7_valid = int(inputs.l7_status[index]) == VALID_STATUS
        if l7_valid:
            if not isinstance(identity, bytes) or not identity:
                raise GraphInputError(f"flow {index} has no exact valid L7 identity")
            try:
                identity.decode("utf-8", errors="strict")
            except UnicodeDecodeError as error:
                raise GraphInputError(f"flow {index} has invalid UTF-8 L7 identity") from error
        elif identity is not None:
            raise GraphInputError(f"flow {index} exposes an unavailable L7 identity")
    return size


def _append_edge(
    relation_edges: dict[str, tuple[list[int], list[int]]],
    relation: str,
    flow_index: int,
    destination_index: int,
) -> None:
    sources, destinations = relation_edges[relation]
    sources.append(flow_index)
    destinations.append(destination_index)


def _edge_array(sources: list[int], destinations: list[int]) -> np.ndarray:
    if not sources:
        return _readonly(np.empty((2, 0), dtype="<i8"))
    return _readonly(np.asarray((sources, destinations), dtype="<i8"))


def construct_graph(inputs: GraphInputs) -> GraphWindow:
    """Construct one deterministic graph from trusted canonical flow rows."""

    size = _validate_inputs(inputs)
    host_nodes: dict[int, int] = {}
    host_pair_nodes: dict[tuple[int, int], int] = {}
    port_nodes: dict[tuple[int, int], int] = {}
    protocol_nodes: dict[int, int] = {}
    service_nodes: dict[bytes, int] = {}
    relation_edges = {name: ([], []) for name, _ in FORWARD_RELATIONS}

    def index_for(mapping: dict, identity: object) -> int:
        existing = mapping.get(identity)
        if existing is not None:
            return existing
        index = len(mapping)
        mapping[identity] = index
        return index

    for flow_index in range(size):
        source = int(inputs.src_ipv4[flow_index])
        destination = int(inputs.dst_ipv4[flow_index])
        protocol = int(inputs.protocol[flow_index])

        source_host = index_for(host_nodes, source)
        destination_host = index_for(host_nodes, destination)
        _append_edge(relation_edges, "source_host", flow_index, source_host)
        _append_edge(relation_edges, "destination_host", flow_index, destination_host)
        _append_edge(
            relation_edges, "host_pair", flow_index,
            index_for(host_pair_nodes, (source, destination)),
        )

        if protocol in PORT_PROTOCOLS:
            source_port = index_for(port_nodes, (protocol, int(inputs.src_port[flow_index])))
            destination_port = index_for(port_nodes, (protocol, int(inputs.dst_port[flow_index])))
            _append_edge(relation_edges, "source_port", flow_index, source_port)
            _append_edge(relation_edges, "destination_port", flow_index, destination_port)

        _append_edge(
            relation_edges, "protocol", flow_index,
            index_for(protocol_nodes, protocol),
        )
        identity = inputs.l7_identities[flow_index]
        if identity is not None:
            _append_edge(
                relation_edges, "service", flow_index,
                index_for(service_nodes, identity),
            )

    counts = {
        "flow": size,
        "host": len(host_nodes),
        "host_pair": len(host_pair_nodes),
        "port": len(port_nodes),
        "protocol": len(protocol_nodes),
        "service": len(service_nodes),
    }
    node_features: dict[str, np.ndarray] = {
        "flow": _readonly(np.array(inputs.flow_features, dtype="<f4", copy=True)),
    }
    for node_type in NODE_TYPES[1:]:
        node_features[node_type] = _readonly(
            np.ones((counts[node_type], 1), dtype="<f4")
        )

    edges: dict[EdgeType, np.ndarray] = {}
    forward_total = 0
    for relation, destination_type in FORWARD_RELATIONS:
        forward = _edge_array(*relation_edges[relation])
        reverse = _readonly(np.ascontiguousarray(forward[[1, 0], :]))
        edges[forward_edge_type(relation, destination_type)] = forward
        edges[reverse_edge_type(relation, destination_type)] = reverse
        forward_total += int(forward.shape[1])

    tcp_udp = int(np.count_nonzero(np.isin(inputs.protocol, tuple(PORT_PROTOCOLS))))
    valid_service = sum(identity is not None for identity in inputs.l7_identities)
    expected_forward = 4 * size + 2 * tcp_udp + valid_service
    if forward_total != expected_forward:
        raise GraphConstructionError(
            f"edge conservation failure: observed {forward_total}, expected {expected_forward}"
        )

    graph = HeterogeneousGraph(
        MappingProxyType(node_features),
        MappingProxyType(edges),
        _readonly(np.array(inputs.labels, dtype="u1", copy=True)),
    )
    if len(graph.edge_index) != 14 or graph.directed_edge_count != 2 * expected_forward:
        raise GraphConstructionError("directed edge-type or edge-count invariant failed")
    return GraphWindow(
        graph,
        _readonly(np.array(inputs.record_numbers, dtype="<u8", copy=True)),
    )


def _bound_preprocessing_paths(
    binding: tc.VerifiedConfiguration,
    processed_root: Path,
) -> dict[str, Path]:
    """Verify the task binding -> partition manifest -> consumed-file chain."""

    try:
        tc._require_unredirected_directory(
            binding.configuration_path, "verified task configuration", GraphAccessError,
        )
        configuration_manifest_path = binding.configuration_path / "manifest.json"
        tc._require_unredirected_file(
            configuration_manifest_path, "task configuration manifest", GraphAccessError,
        )
        configuration_manifest = tc._verify_manifest_wrapper(configuration_manifest_path)
    except tc.TaskConstructionError as error:
        raise GraphAccessError(str(error)) from error
    if configuration_manifest.get("canonical_sha256") != binding.canonical_sha256:
        raise GraphAccessError("verified task configuration identity changed")
    configuration = configuration_manifest.get("canonical")
    if not isinstance(configuration, dict):
        raise GraphAccessError("task configuration canonical content is missing")
    upstream = configuration.get("upstream")
    expected_upstream_keys = {
        "partition", "partition_records", "preprocessing_specification_sha256",
        "train_canonical_sha256", "train_manifest_sha256", "metadata", "supervision",
    }
    if not isinstance(upstream, dict) or set(upstream) != expected_upstream_keys:
        raise GraphAccessError("task configuration upstream declaration is malformed")
    if upstream.get("partition") != binding.partition:
        raise GraphAccessError("task configuration names another preprocessing partition")
    partition_records = upstream.get("partition_records")
    if not isinstance(partition_records, int) or partition_records <= 0:
        raise GraphAccessError("task configuration has an invalid partition record count")
    dataset = configuration.get("dataset")
    if not isinstance(dataset, dict) or set(dataset) != {"name", "sha256", "source_records"}:
        raise GraphAccessError("task configuration dataset declaration is malformed")

    root = Path(processed_root)
    partition = root / binding.partition
    try:
        tc._require_unredirected_directory(root, "processed root", GraphAccessError)
        tc._require_unredirected_directory(partition, "processed partition", GraphAccessError)
        manifest_path = partition / "manifest.json"
        tc._require_unredirected_file(
            manifest_path, "authoritative preprocessing manifest", GraphAccessError,
        )
    except tc.TaskConstructionError as error:
        raise GraphAccessError(str(error)) from error

    manifest_identity = tc.file_identity(manifest_path)
    if manifest_identity.sha256 != upstream["train_manifest_sha256"]:
        raise GraphAccessError("preprocessing manifest physical identity mismatch")
    try:
        manifest = tc._verify_manifest_wrapper(manifest_path)
    except tc.TaskConstructionError as error:
        raise GraphAccessError(str(error)) from error
    if set(manifest) != {"canonical", "canonical_sha256", "execution"}:
        raise GraphAccessError("preprocessing manifest wrapper structure mismatch")
    if manifest["canonical_sha256"] != upstream["train_canonical_sha256"]:
        raise GraphAccessError("preprocessing manifest canonical identity mismatch")
    canonical = manifest["canonical"]
    expected_canonical_keys = {
        "completion_status", "partition", "dataset", "configuration", "temporal",
        "counts", "storage", "quality", "supervision_mapping", "files",
    }
    if set(canonical) != expected_canonical_keys or canonical.get("completion_status") != "complete":
        raise GraphAccessError("preprocessing canonical manifest structure mismatch")
    if canonical.get("partition") != binding.partition:
        raise GraphAccessError("preprocessing manifest names another partition")
    preprocessing_configuration = canonical.get("configuration")
    if (
        not isinstance(preprocessing_configuration, dict)
        or preprocessing_configuration.get("specification_fingerprint")
        != upstream["preprocessing_specification_sha256"]
        or preprocessing_configuration.get("encoding_version") != tc.F0_ENCODING_VERSION
    ):
        raise GraphAccessError("preprocessing specification identity mismatch")
    preprocessing_dataset = canonical.get("dataset")
    if (
        not isinstance(preprocessing_dataset, dict)
        or preprocessing_dataset.get("sha256") != dataset["sha256"]
        or preprocessing_dataset.get("source_record_count") != dataset["source_records"]
    ):
        raise GraphAccessError("preprocessing dataset identity mismatch")
    counts = canonical.get("counts")
    if not isinstance(counts, dict) or counts.get("observed_partition_records") != partition_records:
        raise GraphAccessError("preprocessing partition record count mismatch")

    declared_files = canonical.get("files")
    expected_files = {
        "features.npy", "metadata.npy", "supervision.npy", "quality.npy", "l7_codes.bin",
    }
    if not isinstance(declared_files, dict) or set(declared_files) != expected_files:
        raise GraphAccessError("preprocessing manifest file inventory mismatch")
    for name in expected_files:
        evidence = declared_files[name]
        if (
            not isinstance(evidence, dict)
            or set(evidence) != {"size_bytes", "sha256"}
            or not isinstance(evidence.get("size_bytes"), int)
            or evidence["size_bytes"] < 0
            or not isinstance(evidence.get("sha256"), str)
            or len(evidence["sha256"]) != 64
        ):
            raise GraphAccessError(f"preprocessing manifest has malformed identity for {name}")
    if declared_files["metadata.npy"] != upstream["metadata"]:
        raise GraphAccessError("task and preprocessing metadata identities disagree")
    if declared_files["supervision.npy"] != upstream["supervision"]:
        raise GraphAccessError("task and preprocessing supervision identities disagree")

    consumed = {
        "features": partition / "features.npy",
        "metadata": partition / "metadata.npy",
        "supervision": partition / "supervision.npy",
        "l7": partition / "l7_codes.bin",
    }
    manifest_names = {
        "features": "features.npy", "metadata": "metadata.npy",
        "supervision": "supervision.npy", "l7": "l7_codes.bin",
    }
    for logical_name, path in consumed.items():
        try:
            tc._require_unredirected_file(
                path, f"processed {logical_name}", GraphAccessError,
            )
        except tc.TaskConstructionError as error:
            raise GraphAccessError(str(error)) from error
        if tc.identity_json(tc.file_identity(path)) != declared_files[manifest_names[logical_name]]:
            raise GraphAccessError(f"processed {logical_name} identity mismatch")
    return consumed


class TaskScopedGraphLoader:
    """Trusted orchestration interface for one verified task category.

    Construction remains lazy: only a requested authorized task window is
    copied from the read-only preprocessing memory maps.  The interface is a
    logical access boundary, not an operating-system sandbox.
    """

    def __init__(
        self,
        binding: tc.VerifiedConfiguration,
        category: str,
        processed_root: Path,
    ) -> None:
        self._reader: tc.TaskMembershipReader | None = None
        self._features: np.ndarray | None = None
        self._metadata: np.ndarray | None = None
        self._supervision: np.ndarray | None = None
        self._l7_handle = None
        try:
            self._reader = tc.TaskMembershipReader(binding, category)
            self._window_ms = int(binding.window_ms)
            paths = _bound_preprocessing_paths(binding, Path(processed_root))
            self._features = np.load(paths["features"], mmap_mode="r", allow_pickle=False)
            self._metadata = np.load(paths["metadata"], mmap_mode="r", allow_pickle=False)
            self._supervision = np.load(paths["supervision"], mmap_mode="r", allow_pickle=False)
            if (
                self._features.dtype != np.dtype("<f4")
                or self._features.ndim != 2
                or self._features.shape[1:] != (FLOW_FEATURE_DIM,)
            ):
                raise GraphAccessError("processed feature schema mismatch")
            if self._metadata.dtype != pp.METADATA_DTYPE or self._metadata.ndim != 1:
                raise GraphAccessError("processed metadata schema mismatch")
            if self._supervision.dtype != pp.SUPERVISION_DTYPE or self._supervision.ndim != 1:
                raise GraphAccessError("processed supervision schema mismatch")
            if not (
                self._features.shape[0]
                == self._metadata.shape[0]
                == self._supervision.shape[0]
            ):
                raise GraphAccessError("processed arrays are not row-aligned")
            self._l7_handle = paths["l7"].open("rb")
            self._l7_size = paths["l7"].stat().st_size
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        if self._reader is not None:
            self._reader.close()
            self._reader = None
        for attribute in ("_features", "_metadata", "_supervision"):
            array = getattr(self, attribute, None)
            mmap = getattr(array, "_mmap", None)
            if mmap is not None:
                mmap.close()
            setattr(self, attribute, None)
        if self._l7_handle is not None:
            self._l7_handle.close()
            self._l7_handle = None

    def __enter__(self) -> "TaskScopedGraphLoader":
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.close()

    def _read_l7(self, row: np.void, flow_index: int) -> bytes | None:
        status = int(row["l7_status"])
        offset = int(row["l7_offset"])
        length = int(row["l7_length"])
        if status != VALID_STATUS:
            if offset != 0 or length != 0:
                raise GraphAccessError(
                    f"flow {flow_index} has storage for unavailable L7 metadata"
                )
            return None
        if length <= 0 or offset < 0 or offset + length > self._l7_size:
            raise GraphAccessError(f"flow {flow_index} has invalid L7 byte bounds")
        assert self._l7_handle is not None
        self._l7_handle.seek(offset)
        identity = self._l7_handle.read(length)
        if len(identity) != length:
            raise GraphAccessError(f"flow {flow_index} has truncated L7 identity")
        try:
            identity.decode("utf-8", errors="strict")
        except UnicodeDecodeError as error:
            raise GraphAccessError(f"flow {flow_index} has invalid UTF-8 L7 identity") from error
        return identity

    def load_graph(self, window_id: int) -> GraphWindow:
        """Load and construct one authorized task window, or fail closed."""

        if self._reader is None or self._metadata is None:
            raise GraphAccessError("task-scoped loader is closed")
        try:
            members = self._reader.membership(window_id)
        except KeyError as error:
            raise GraphAccessError(str(error)) from error
        positions_u64 = members["row_position"].astype("<u8", copy=False)
        if positions_u64.size == 0 or np.any(positions_u64 >= self._metadata.shape[0]):
            raise GraphAccessError("task membership contains an invalid row position")
        positions = positions_u64.astype(np.intp, copy=False)
        if np.unique(positions).size != positions.size:
            raise GraphAccessError("task membership repeats a processed row")

        metadata = np.array(self._metadata[positions], copy=True)
        if not np.array_equal(metadata["record_number"], members["record_number"]):
            raise GraphAccessError("task membership record identity is misaligned")
        observed_windows = metadata["start_ms"] // np.uint64(self._window_ms)
        if np.any(observed_windows != np.uint64(window_id)):
            raise GraphAccessError("task membership contains a row from another physical window")

        assert self._features is not None and self._supervision is not None
        features = np.array(self._features[positions], dtype="<f4", copy=True)
        labels = np.array(self._supervision[positions]["label"], dtype="u1", copy=True)
        l7_identities = tuple(
            self._read_l7(metadata[index], index) for index in range(metadata.shape[0])
        )
        inputs = GraphInputs(
            features,
            np.array(metadata["record_number"], dtype="<u8", copy=True),
            np.array(metadata["src_ipv4"], dtype="<u4", copy=True),
            np.array(metadata["dst_ipv4"], dtype="<u4", copy=True),
            np.array(metadata["src_port"], dtype="<u2", copy=True),
            np.array(metadata["dst_port"], dtype="<u2", copy=True),
            np.array(metadata["protocol"], dtype="u1", copy=True),
            np.array(metadata["src_port_status"], dtype="u1", copy=True),
            np.array(metadata["dst_port_status"], dtype="u1", copy=True),
            np.array(metadata["l7_status"], dtype="u1", copy=True),
            l7_identities,
            labels,
        )
        return construct_graph(inputs)
