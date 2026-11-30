"""Reproduce the approved Phase 1 Step 1.6 inspection.

Run from any directory with Python 3.10+ (standard library only):

    python evidence/phase-1/step16_inspect.py \
      --output <new-output.json>

The dataset and archived manifests default to repository-relative locations and
may be overridden explicitly. The output path is required and must not already
exist. The program opens all research inputs read-only and creates only the
requested JSON output.
"""

import argparse
import csv
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import math
import os
import random
import time
from array import array
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
EXPECTED_DATASET_SHA256 = "4ebb97bd74412d566137d95a6fc3ffd8f374f1cf8cfe204d007848e7a668f9b5"
EXPECTED_DATASET_SIZE = 577360958
ORIGINAL_SCRIPT_SHA256 = "4bcf0d932f3cd4404222444e4087acaa631173d81cd02be01b67fbf9ae67304d"
ORIGINAL_RESULTS_SHA256 = "158f68a6d62868e2e97fc90f398175abadf38755018fc1ce4837ec329aeaf689"

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--dataset", type=Path,
    default=REPO_ROOT / "data/UNSW/data/NF-UNSW-NB15-v3.csv",
    help="verified raw NF-UNSW-NB15-v3 CSV (default: repository data path)",
)
parser.add_argument(
    "--graph-manifest", type=Path,
    default=REPO_ROOT / "archive/step-1/outputs/unsw_window_sweep/split_manifest.json",
    help="authoritative graph split manifest",
)
parser.add_argument(
    "--screen-manifest", type=Path,
    default=REPO_ROOT / "archive/step-1/outputs/unsw_full/split_manifest.json",
    help="historical similarity-screening split manifest",
)
parser.add_argument(
    "--output", type=Path, required=True,
    help="new JSON output path; existing files are never overwritten",
)
args = parser.parse_args()

DATASET = args.dataset.resolve()
GRAPH_MANIFEST = args.graph_manifest.resolve()
SCREEN_MANIFEST = args.screen_manifest.resolve()
OUTPUT = args.output.resolve()
if OUTPUT.exists():
    raise FileExistsError(f"Refusing to overwrite existing output: {OUTPUT}")
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

EXPECTED_HEADER = [
    "FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS", "IPV4_SRC_ADDR", "L4_SRC_PORT",
    "IPV4_DST_ADDR", "L4_DST_PORT", "PROTOCOL", "L7_PROTO", "IN_BYTES", "IN_PKTS",
    "OUT_BYTES", "OUT_PKTS", "TCP_FLAGS", "CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS",
    "FLOW_DURATION_MILLISECONDS", "DURATION_IN", "DURATION_OUT", "MIN_TTL", "MAX_TTL",
    "LONGEST_FLOW_PKT", "SHORTEST_FLOW_PKT", "MIN_IP_PKT_LEN", "MAX_IP_PKT_LEN",
    "SRC_TO_DST_SECOND_BYTES", "DST_TO_SRC_SECOND_BYTES", "RETRANSMITTED_IN_BYTES",
    "RETRANSMITTED_IN_PKTS", "RETRANSMITTED_OUT_BYTES", "RETRANSMITTED_OUT_PKTS",
    "SRC_TO_DST_AVG_THROUGHPUT", "DST_TO_SRC_AVG_THROUGHPUT",
    "NUM_PKTS_UP_TO_128_BYTES", "NUM_PKTS_128_TO_256_BYTES", "NUM_PKTS_256_TO_512_BYTES",
    "NUM_PKTS_512_TO_1024_BYTES", "NUM_PKTS_1024_TO_1514_BYTES", "TCP_WIN_MAX_IN",
    "TCP_WIN_MAX_OUT", "ICMP_TYPE", "ICMP_IPV4_TYPE", "DNS_QUERY_ID", "DNS_QUERY_TYPE",
    "DNS_TTL_ANSWER", "FTP_COMMAND_RET_CODE", "SRC_TO_DST_IAT_MIN", "SRC_TO_DST_IAT_MAX",
    "SRC_TO_DST_IAT_AVG", "SRC_TO_DST_IAT_STDDEV", "DST_TO_SRC_IAT_MIN",
    "DST_TO_SRC_IAT_MAX", "DST_TO_SRC_IAT_AVG", "DST_TO_SRC_IAT_STDDEV", "Label", "Attack",
]
IDX = {name: i for i, name in enumerate(EXPECTED_HEADER)}
CATEGORIES = [
    "Benign", "Analysis", "Backdoor", "DoS", "Exploits", "Fuzzers", "Generic",
    "Reconnaissance", "Shellcode", "Worms",
]

NUMERIC_FEATURES = [
    "IN_BYTES", "IN_PKTS", "OUT_BYTES", "OUT_PKTS", "FLOW_DURATION_MILLISECONDS",
    "DURATION_IN", "DURATION_OUT", "MIN_TTL", "MAX_TTL", "LONGEST_FLOW_PKT",
    "SHORTEST_FLOW_PKT", "MIN_IP_PKT_LEN", "MAX_IP_PKT_LEN", "SRC_TO_DST_SECOND_BYTES",
    "DST_TO_SRC_SECOND_BYTES", "RETRANSMITTED_IN_BYTES", "RETRANSMITTED_IN_PKTS",
    "RETRANSMITTED_OUT_BYTES", "RETRANSMITTED_OUT_PKTS", "SRC_TO_DST_AVG_THROUGHPUT",
    "DST_TO_SRC_AVG_THROUGHPUT", "NUM_PKTS_UP_TO_128_BYTES", "NUM_PKTS_128_TO_256_BYTES",
    "NUM_PKTS_256_TO_512_BYTES", "NUM_PKTS_512_TO_1024_BYTES",
    "NUM_PKTS_1024_TO_1514_BYTES", "TCP_WIN_MAX_IN", "TCP_WIN_MAX_OUT", "DNS_TTL_ANSWER",
    "SRC_TO_DST_IAT_MIN", "SRC_TO_DST_IAT_MAX", "SRC_TO_DST_IAT_AVG",
    "SRC_TO_DST_IAT_STDDEV", "DST_TO_SRC_IAT_MIN", "DST_TO_SRC_IAT_MAX",
    "DST_TO_SRC_IAT_AVG", "DST_TO_SRC_IAT_STDDEV",
]

BEHAVIOR_FEATURES = [
    "IN_BYTES", "OUT_BYTES", "IN_PKTS", "OUT_PKTS", "FLOW_DURATION_MILLISECONDS",
    "SRC_TO_DST_IAT_AVG", "SRC_TO_DST_IAT_STDDEV", "DST_TO_SRC_IAT_AVG",
    "DST_TO_SRC_IAT_STDDEV", "MIN_IP_PKT_LEN", "MAX_IP_PKT_LEN", "MIN_TTL", "MAX_TTL",
]

INTEGER_FEATURES = {
    "IN_BYTES", "IN_PKTS", "OUT_BYTES", "OUT_PKTS", "FLOW_DURATION_MILLISECONDS",
    "DURATION_IN", "DURATION_OUT", "MIN_TTL", "MAX_TTL", "LONGEST_FLOW_PKT",
    "SHORTEST_FLOW_PKT", "MIN_IP_PKT_LEN", "MAX_IP_PKT_LEN", "RETRANSMITTED_IN_BYTES",
    "RETRANSMITTED_IN_PKTS", "RETRANSMITTED_OUT_BYTES", "RETRANSMITTED_OUT_PKTS",
    "SRC_TO_DST_AVG_THROUGHPUT", "DST_TO_SRC_AVG_THROUGHPUT",
    "NUM_PKTS_UP_TO_128_BYTES", "NUM_PKTS_128_TO_256_BYTES", "NUM_PKTS_256_TO_512_BYTES",
    "NUM_PKTS_512_TO_1024_BYTES", "NUM_PKTS_1024_TO_1514_BYTES", "TCP_WIN_MAX_IN",
    "TCP_WIN_MAX_OUT", "ICMP_TYPE", "ICMP_IPV4_TYPE", "DNS_QUERY_ID", "DNS_QUERY_TYPE",
    "DNS_TTL_ANSWER", "FTP_COMMAND_RET_CODE", "TCP_FLAGS", "CLIENT_TCP_FLAGS",
    "SERVER_TCP_FLAGS",
}


def parse_int(raw):
    if raw == "":
        return None, "empty"
    try:
        return int(raw), "ok"
    except ValueError:
        return None, "invalid"


def parse_float(raw):
    if raw == "":
        return None, "empty"
    try:
        value = float(raw)
    except ValueError:
        return None, "invalid"
    if not math.isfinite(value):
        return None, "nonfinite"
    return value, "ok"


class OnlineStats:
    __slots__ = ("valid", "empty", "invalid", "nonfinite", "zero", "negative", "integral",
                 "fractional", "mean", "m2", "minimum", "maximum")

    def __init__(self):
        self.valid = self.empty = self.invalid = self.nonfinite = 0
        self.zero = self.negative = self.integral = self.fractional = 0
        self.mean = self.m2 = 0.0
        self.minimum = self.maximum = None

    def add_raw(self, raw):
        value, status = parse_float(raw)
        if status != "ok":
            setattr(self, status, getattr(self, status) + 1)
            return math.nan
        self.add_value(value)
        return value

    def add_value(self, value):
        self.valid += 1
        if value == 0:
            self.zero += 1
        if value < 0:
            self.negative += 1
        if value.is_integer():
            self.integral += 1
        else:
            self.fractional += 1
        if self.minimum is None or value < self.minimum:
            self.minimum = value
        if self.maximum is None or value > self.maximum:
            self.maximum = value
        delta = value - self.mean
        self.mean += delta / self.valid
        self.m2 += delta * (value - self.mean)

    def result(self):
        return {
            "valid": self.valid, "empty": self.empty, "parse_failure": self.invalid,
            "nonfinite": self.nonfinite, "zero": self.zero,
            "zero_pct_valid": pct(self.zero, self.valid), "negative": self.negative,
            "minimum": clean(self.minimum), "maximum": clean(self.maximum),
            "mean": clean(self.mean if self.valid else None),
            "population_std": clean(math.sqrt(self.m2 / self.valid) if self.valid else None),
            "integral": self.integral, "fractional": self.fractional,
        }


class CheckStats:
    __slots__ = ("eligible", "match", "undefined", "invalid", "abs_sum", "max_abs",
                 "min_signed", "max_signed", "informative_eligible", "informative_match")

    def __init__(self):
        self.eligible = self.match = self.undefined = self.invalid = 0
        self.abs_sum = self.max_abs = 0.0
        self.min_signed = self.max_signed = None
        self.informative_eligible = self.informative_match = 0

    def add(self, observed, predicted, matched, informative=False):
        self.eligible += 1
        self.match += int(matched)
        residual = observed - predicted
        absolute = abs(residual)
        self.abs_sum += absolute
        self.max_abs = max(self.max_abs, absolute)
        self.min_signed = residual if self.min_signed is None else min(self.min_signed, residual)
        self.max_signed = residual if self.max_signed is None else max(self.max_signed, residual)
        if informative:
            self.informative_eligible += 1
            self.informative_match += int(matched)

    def result(self):
        return {
            "eligible": self.eligible, "match": self.match, "match_pct": pct(self.match, self.eligible),
            "undefined": self.undefined, "invalid": self.invalid,
            "mean_abs_residual": clean(self.abs_sum / self.eligible if self.eligible else None),
            "max_abs_residual": clean(self.max_abs if self.eligible else None),
            "min_signed_residual": clean(self.min_signed), "max_signed_residual": clean(self.max_signed),
            "informative_eligible": self.informative_eligible,
            "informative_match": self.informative_match,
            "informative_match_pct": pct(self.informative_match, self.informative_eligible),
        }


class BoundedCounter:
    def __init__(self, cap):
        self.cap = cap
        self.counts = Counter()
        self.dropped_new_key_observations = 0

    def add(self, key, n=1):
        if key in self.counts or len(self.counts) < self.cap:
            self.counts[key] += n
        else:
            self.dropped_new_key_observations += n

    @property
    def exact(self):
        return self.dropped_new_key_observations == 0

    def summary(self, top=20, include_all_limit=200):
        ordered = self.counts.most_common(None if len(self.counts) <= include_all_limit else top)
        return {
            "cardinality": len(self.counts) if self.exact else None,
            "tracked_cardinality": len(self.counts), "exact": self.exact,
            "dropped_new_key_observations": self.dropped_new_key_observations,
            "frequencies": ordered,
            "frequencies_complete": self.exact and len(self.counts) <= include_all_limit,
        }


class ColumnReservoir:
    def __init__(self, features, capacity, seed):
        self.features = features
        self.capacity = capacity
        self.rng = random.Random(seed)
        self.seen = 0
        self.columns = {name: array("d") for name in features}

    def consider(self, values):
        self.seen += 1
        if self.seen <= self.capacity:
            for name in self.features:
                self.columns[name].append(values.get(name, math.nan))
            return
        slot = self.rng.randrange(self.seen)
        if slot < self.capacity:
            for name in self.features:
                self.columns[name][slot] = values.get(name, math.nan)

    def q(self, name):
        values = sorted(value for value in self.columns[name] if math.isfinite(value))
        return quantile_result(values, approximate=self.seen > self.capacity)


class HostAssociation:
    def __init__(self, cap=200000):
        self.cap = cap
        self.data = {}
        self.dropped_new_key_observations = 0

    def add(self, host, label):
        if host not in self.data:
            if len(self.data) >= self.cap:
                self.dropped_new_key_observations += 1
                return
            self.data[host] = [0, 0, 0, 0]
        item = self.data[host]
        item[0] += 1
        if label == "0":
            item[1] += 1
        elif label == "1":
            item[2] += 1
        else:
            item[3] += 1

    def result(self, denominator, top=10):
        ordered = sorted(self.data.items(), key=lambda pair: (-pair[1][0], pair[0]))[:top]
        attack_ordered = sorted(
            ((host, counts) for host, counts in self.data.items() if counts[2] > 0),
            key=lambda pair: (-pair[1][2], -pair[1][0], pair[0]),
        )[:top]

        def summarized(rank, counts):
            return {
                "host_rank": rank,
                "support": counts[0], "share_pct": pct(counts[0], denominator),
                "benign": counts[1], "attack": counts[2], "unexpected_label": counts[3],
                "attack_pct": pct(counts[2], counts[1] + counts[2]),
            }

        return {
            "cardinality": len(self.data) if not self.dropped_new_key_observations else None,
            "tracked_cardinality": len(self.data),
            "exact": self.dropped_new_key_observations == 0,
            "dropped_new_key_observations": self.dropped_new_key_observations,
            "top": [summarized(rank, counts) for rank, (_, counts) in enumerate(ordered, 1)],
            "attack_associated_host_count": sum(counts[2] > 0 for counts in self.data.values()),
            "attack_support_total": sum(counts[2] for counts in self.data.values()),
            "top_by_attack_support": [summarized(rank, counts) for rank, (_, counts) in enumerate(attack_ordered, 1)],
        }


def clean(value):
    if value is None:
        return None
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        if value == 0:
            return 0.0
        return float(f"{value:.12g}")
    return value


def pct(numerator, denominator):
    return clean(100.0 * numerator / denominator) if denominator else None


def quantile(values, probability):
    if not values:
        return None
    position = (len(values) - 1) * probability
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return values[low]
    weight = position - low
    return values[low] * (1.0 - weight) + values[high] * weight


def quantile_result(values, approximate=True):
    return {
        "sample_n": len(values), "approximate": approximate,
        "p1": clean(quantile(values, 0.01)), "p25": clean(quantile(values, 0.25)),
        "p50": clean(quantile(values, 0.50)), "p75": clean(quantile(values, 0.75)),
        "p95": clean(quantile(values, 0.95)), "p99": clean(quantile(values, 0.99)),
    }


def split_name(start, t70, t85):
    if start < t70:
        return "train"
    if start < t85:
        return "val"
    return "test"


def top_counter(counter, n=5):
    return counter.most_common(n)


def peak_working_set_bytes():
    if os.name != "nt":
        return None
    class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
            ("PrivateUsage", ctypes.c_size_t),
        ]
    counters = PROCESS_MEMORY_COUNTERS_EX()
    counters.cb = ctypes.sizeof(counters)
    handle = ctypes.windll.kernel32.GetCurrentProcess()
    get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
    get_memory.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    get_memory.restype = ctypes.c_int
    ok = get_memory(handle, ctypes.byref(counters), counters.cb)
    return int(counters.PeakWorkingSetSize) if ok else None


def file_sha256(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def portable_path(path):
    try:
        return path.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.name


def add_protocol_field(q10, protocol, field, raw):
    value, status = parse_int(raw)
    key = (protocol, field)
    q10[key]["records"] += 1
    if status != "ok":
        q10[key]["invalid"] += 1
    elif value == 0:
        q10[key]["zero"] += 1
    else:
        q10[key]["nonzero"] += 1


script_started = time.perf_counter()
dataset_stat = DATASET.stat()
if dataset_stat.st_size != EXPECTED_DATASET_SIZE:
    raise RuntimeError(
        f"Dataset size mismatch: expected {EXPECTED_DATASET_SIZE}, got {dataset_stat.st_size}"
    )
dataset_sha256 = file_sha256(DATASET)
if dataset_sha256 != EXPECTED_DATASET_SHA256:
    raise RuntimeError(
        f"Dataset SHA-256 mismatch: expected {EXPECTED_DATASET_SHA256}, got {dataset_sha256}"
    )
with GRAPH_MANIFEST.open("r", encoding="utf-8", errors="strict") as handle:
    graph_manifest = json.load(handle)
with SCREEN_MANIFEST.open("r", encoding="utf-8", errors="strict") as handle:
    screen_manifest = json.load(handle)
graph_t70 = int(graph_manifest["cuts"]["t70"])
graph_t85 = int(graph_manifest["cuts"]["t85"])
screen_t70 = int(screen_manifest["cuts"]["t70"])
screen_t85 = int(screen_manifest["cuts"]["t85"])

# Full-dataset integrity and temporal metadata state.
logical_records = 0
width_counts = Counter()
csv_errors = []
timestamp_status = Counter()
negative_start = negative_end = end_before_start = adjacent_start_inversions = 0
previous_start = None
graph_split_counts = Counter()
full_labels = Counter()
full_attacks = Counter()
graph_split_labels = defaultdict(Counter)
graph_split_attacks = defaultdict(Counter)
screen_split_counts = Counter()
membership_matrix = Counter()
boundary_crossings = Counter()
archived_train_exclusions = Counter()
old_train_outside_graph = Counter()

# Conservative population state.
conservative_count = 0
conservative_labels = Counter()
conservative_attacks = Counter()
numeric_stats = {name: OnlineStats() for name in NUMERIC_FEATURES}
behavior_stats = {cat: {name: OnlineStats() for name in BEHAVIOR_FEATURES} for cat in CATEGORIES}
pooled_reservoir = ColumnReservoir(NUMERIC_FEATURES, 16384, 11)
category_reservoirs = {cat: ColumnReservoir(NUMERIC_FEATURES, 4096, 11) for cat in CATEGORIES}

categorical = {
    "src_ip": BoundedCounter(200000), "dst_ip": BoundedCounter(200000),
    "src_port": BoundedCounter(100000), "dst_port": BoundedCounter(100000),
    "protocol": BoundedCounter(100000), "l7_raw": BoundedCounter(100000),
    "tcp_flags": BoundedCounter(100000), "client_tcp_flags": BoundedCounter(100000),
    "server_tcp_flags": BoundedCounter(100000), "icmp_type": BoundedCounter(100000),
    "icmp_ipv4_type": BoundedCounter(100000), "dns_query_type": BoundedCounter(100000),
    "ftp_code": BoundedCounter(100000),
}
categorical_empty = Counter()
categorical_invalid = Counter()
port_domain_violations = Counter()
category_counters = {
    cat: {"protocol": Counter(), "src_port": Counter(), "dst_port": Counter(), "l7": Counter()}
    for cat in CATEGORIES
}
src_hosts = HostAssociation()
dst_hosts = HostAssociation()

# Q01.
q01_bins = Counter()
q01_invalid = 0
q01_zero_reported = q01_zero_derived = 0
q01_direction_exceeds = Counter()
q01_examples = []

# Q02/Q03.
q02 = defaultdict(CheckStats)
q02_zero_duration = Counter()
q02_informative_records = 0
q02_undefined_raw = {name: Counter() for name in (
    "SRC_TO_DST_SECOND_BYTES", "DST_TO_SRC_SECOND_BYTES"
)}
q02_records_with_any_undefined_raw = 0
q03 = defaultdict(CheckStats)
q03_zero_or_negative_denominator = Counter()

# Q04.
q04_nonzero_type_by_protocol = Counter()
q04_nonzero_ipv4_by_protocol = Counter()
q04_relation = Counter()
q04_ranges = Counter()

# Q05.
q05_relation = Counter()
q05_discrepancy = OnlineStats()
q05_discrepancy_values = BoundedCounter(10000)
q05_by_protocol = defaultdict(Counter)
q05_assoc = defaultdict(Counter)

# Q06.
l7_numeric_values = set()
q06 = Counter()
l7_protocol_pairs = Counter()
l7_dport_pairs = Counter()

# Q07.
q07 = {direction: Counter() for direction in ("src_to_dst", "dst_to_src")}

# Q08.
q08 = Counter()
q08_masks = {name: Counter() for name in ("combined", "client", "server")}
q08_bits = {name: Counter() for name in ("combined", "client", "server")}

# Q09.
q09 = Counter()

# Q10.
q10 = defaultdict(Counter)
q10_fields = [
    "TCP_WIN_MAX_IN", "TCP_WIN_MAX_OUT", "TCP_FLAGS", "CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS",
    "RETRANSMITTED_IN_BYTES", "RETRANSMITTED_IN_PKTS", "RETRANSMITTED_OUT_BYTES",
    "RETRANSMITTED_OUT_PKTS", "ICMP_TYPE", "ICMP_IPV4_TYPE", "DNS_QUERY_ID",
    "DNS_QUERY_TYPE", "DNS_TTL_ANSWER", "FTP_COMMAND_RET_CODE",
]

# Q11.
q11 = defaultdict(Counter)

scan_started = time.perf_counter()
scan_complete = False
with DATASET.open("r", encoding="utf-8", errors="strict", newline="") as handle:
    reader = csv.reader(handle, strict=True)
    header = next(reader)
    if header != EXPECTED_HEADER:
        raise RuntimeError("Header changed after preflight")
    try:
        for row in reader:
            logical_records += 1
            width_counts[len(row)] += 1
            if len(row) != len(EXPECTED_HEADER):
                continue

            start, start_status = parse_int(row[IDX["FLOW_START_MILLISECONDS"]])
            end, end_status = parse_int(row[IDX["FLOW_END_MILLISECONDS"]])
            timestamp_status["start_" + start_status] += 1
            timestamp_status["end_" + end_status] += 1
            if start_status == "ok":
                if start < 0:
                    negative_start += 1
                if previous_start is not None and start < previous_start:
                    adjacent_start_inversions += 1
                previous_start = start
            if end_status == "ok" and end < 0:
                negative_end += 1
            if start_status == "ok" and end_status == "ok" and end < start:
                end_before_start += 1

            label = row[IDX["Label"]]
            attack = row[IDX["Attack"]]
            full_labels[label] += 1
            full_attacks[attack] += 1

            if start_status == "ok" and start >= 0:
                graph_split = split_name(start, graph_t70, graph_t85)
                screen_split = split_name(start, screen_t70, screen_t85)
                graph_split_counts[graph_split] += 1
                graph_split_labels[graph_split][label] += 1
                graph_split_attacks[graph_split][attack] += 1
                screen_split_counts[screen_split] += 1
                membership_matrix[(graph_split, screen_split)] += 1
                if screen_split == "train" and graph_split != "train":
                    old_train_outside_graph[(label, attack)] += 1

            if start_status == "ok" and end_status == "ok" and start >= 0 and end >= 0:
                for name, cutoff in (("graph_t70", graph_t70), ("graph_t85", graph_t85),
                                     ("screen_t70", screen_t70), ("screen_t85", screen_t85)):
                    if start < cutoff <= end:
                        boundary_crossings[name] += 1

            archived_train = start_status == "ok" and start >= 0 and start < graph_t70
            conservative = False
            if archived_train:
                if end_status != "ok":
                    archived_train_exclusions["missing_or_invalid_end"] += 1
                elif end < 0:
                    archived_train_exclusions["negative_end"] += 1
                elif end < start:
                    archived_train_exclusions["end_before_start"] += 1
                elif end >= graph_t70:
                    archived_train_exclusions["crosses_or_reaches_graph_t70"] += 1
                else:
                    conservative = True
                    archived_train_exclusions["included_conservative"] += 1

            if not conservative:
                continue

            conservative_count += 1
            conservative_labels[label] += 1
            conservative_attacks[attack] += 1
            if attack not in category_reservoirs:
                continue

            parsed_numeric = {}
            for name in NUMERIC_FEATURES:
                value = numeric_stats[name].add_raw(row[IDX[name]])
                parsed_numeric[name] = value
                if name in BEHAVIOR_FEATURES:
                    behavior_stats[attack][name].add_raw(row[IDX[name]])
            pooled_reservoir.consider(parsed_numeric)
            category_reservoirs[attack].consider(parsed_numeric)

            any_undefined_rate = False
            for rate_name in q02_undefined_raw:
                raw_rate = row[IDX[rate_name]]
                _, rate_status = parse_float(raw_rate)
                if rate_status != "ok":
                    q02_undefined_raw[rate_name][raw_rate] += 1
                    any_undefined_rate = True
            q02_records_with_any_undefined_raw += int(any_undefined_rate)

            protocol_raw = row[IDX["PROTOCOL"]]
            sport_raw = row[IDX["L4_SRC_PORT"]]
            dport_raw = row[IDX["L4_DST_PORT"]]
            l7_raw = row[IDX["L7_PROTO"]]
            categorical_values = {
                "src_ip": row[IDX["IPV4_SRC_ADDR"]], "dst_ip": row[IDX["IPV4_DST_ADDR"]],
                "src_port": sport_raw, "dst_port": dport_raw, "protocol": protocol_raw,
                "l7_raw": l7_raw, "tcp_flags": row[IDX["TCP_FLAGS"]],
                "client_tcp_flags": row[IDX["CLIENT_TCP_FLAGS"]],
                "server_tcp_flags": row[IDX["SERVER_TCP_FLAGS"]],
                "icmp_type": row[IDX["ICMP_TYPE"]], "icmp_ipv4_type": row[IDX["ICMP_IPV4_TYPE"]],
                "dns_query_type": row[IDX["DNS_QUERY_TYPE"]],
                "ftp_code": row[IDX["FTP_COMMAND_RET_CODE"]],
            }
            for name, raw in categorical_values.items():
                if raw == "":
                    categorical_empty[name] += 1
                categorical[name].add(raw)
            for port_name, raw in (("src_port", sport_raw), ("dst_port", dport_raw)):
                port, status = parse_int(raw)
                if status != "ok":
                    categorical_invalid[port_name] += 1
                elif not 0 <= port <= 65535:
                    port_domain_violations[port_name] += 1
            category_counters[attack]["protocol"][protocol_raw] += 1
            category_counters[attack]["src_port"][sport_raw] += 1
            category_counters[attack]["dst_port"][dport_raw] += 1
            category_counters[attack]["l7"][l7_raw] += 1
            src_hosts.add(categorical_values["src_ip"], label)
            dst_hosts.add(categorical_values["dst_ip"], label)

            try:
                l7_decimal = Decimal(l7_raw)
            except (InvalidOperation, ValueError):
                q06["invalid"] += 1
            else:
                if not l7_decimal.is_finite():
                    q06["nonfinite"] += 1
                else:
                    l7_numeric_values.add(l7_decimal.normalize())
                    q06["valid"] += 1
                    if l7_decimal == 0:
                        q06["zero"] += 1
                    if l7_decimal != l7_decimal.to_integral_value():
                        q06["fractional"] += 1
                    l7_protocol_pairs[(l7_raw, protocol_raw)] += 1
                    l7_dport_pairs[(l7_raw, dport_raw)] += 1

            int_values = {}
            for name in INTEGER_FEATURES:
                int_values[name] = parse_int(row[IDX[name]])

            # Q01 duration consistency.
            reported_duration, rd_status = int_values["FLOW_DURATION_MILLISECONDS"]
            derived_duration = end - start
            if rd_status == "ok":
                difference = reported_duration - derived_duration
                if difference == 0:
                    q01_bins["exact"] += 1
                elif difference == 1:
                    q01_bins["plus_1_ms"] += 1
                elif difference == -1:
                    q01_bins["minus_1_ms"] += 1
                elif abs(difference) <= 10:
                    q01_bins["abs_2_to_10_ms"] += 1
                else:
                    q01_bins["abs_gt_10_ms"] += 1
                    q01_bins["gt10_positive"] += int(difference > 0)
                    q01_bins["gt10_negative"] += int(difference < 0)
                q01_zero_reported += int(reported_duration == 0)
                q01_zero_derived += int(derived_duration == 0)
                if difference and len(q01_examples) < 5:
                    q01_examples.append({"reported": reported_duration, "derived": derived_duration,
                                         "difference": difference})
                for name in ("DURATION_IN", "DURATION_OUT"):
                    directional, status = int_values[name]
                    if status != "ok":
                        q01_direction_exceeds[name + "_invalid"] += 1
                    elif directional > reported_duration:
                        q01_direction_exceeds[name + "_exceeds"] += 1
            else:
                q01_invalid += 1

            in_bytes, in_status = int_values["IN_BYTES"]
            out_bytes, out_status = int_values["OUT_BYTES"]
            informative = in_status == out_status == "ok" and in_bytes != out_bytes
            q02_informative_records += int(informative)
            duration_sources = {
                "reported": (reported_duration, rd_status),
                "timestamp": (derived_duration, "ok"),
            }
            rate_outputs = {
                "src_rate": parsed_numeric["SRC_TO_DST_SECOND_BYTES"],
                "dst_rate": parsed_numeric["DST_TO_SRC_SECOND_BYTES"],
            }
            byte_sources = {"in_bytes": (in_bytes, in_status), "out_bytes": (out_bytes, out_status)}
            for duration_name, (duration, duration_status) in duration_sources.items():
                if duration_status == "ok" and duration == 0:
                    q02_zero_duration[duration_name] += 1
                for rate_name, observed in rate_outputs.items():
                    for byte_name, (byte_count, byte_status) in byte_sources.items():
                        for scale_name, scale in (("per_ms", 1), ("per_second", 1000)):
                            key = "|".join((rate_name, byte_name, duration_name, scale_name))
                            stats = q02[key]
                            if not math.isfinite(observed) or byte_status != "ok" or duration_status != "ok":
                                stats.invalid += 1
                            elif duration <= 0:
                                stats.undefined += 1
                            else:
                                predicted = scale * byte_count / duration
                                stats.add(observed, predicted,
                                          math.isclose(observed, predicted, rel_tol=1e-9, abs_tol=1e-9),
                                          informative)

            throughput_outputs = {
                "src_throughput": int_values["SRC_TO_DST_AVG_THROUGHPUT"],
                "dst_throughput": int_values["DST_TO_SRC_AVG_THROUGHPUT"],
            }
            for duration_name, (duration, duration_status) in duration_sources.items():
                for denominator_name, plus_one in (("D", 0), ("D_plus_1", 1)):
                    denominator = duration + plus_one if duration_status == "ok" else None
                    if duration_status == "ok" and denominator <= 0:
                        q03_zero_or_negative_denominator[
                            duration_name + "|" + denominator_name
                        ] += 1
                for output_name, (observed, observed_status) in throughput_outputs.items():
                    for byte_name, (byte_count, byte_status) in byte_sources.items():
                        for denominator_name, plus_one in (("D", 0), ("D_plus_1", 1)):
                            key = "|".join((output_name, byte_name, duration_name, denominator_name))
                            stats = q03[key]
                            denominator = duration + plus_one if duration_status == "ok" else None
                            if observed_status != "ok" or byte_status != "ok" or duration_status != "ok":
                                stats.invalid += 1
                            elif denominator <= 0:
                                stats.undefined += 1
                            else:
                                predicted = (8000 * byte_count) // denominator
                                stats.add(observed, predicted, observed == predicted, informative)

            # Q04 ICMP applicability and relation.
            protocol, protocol_status = parse_int(protocol_raw)
            icmp_type, icmp_status = int_values["ICMP_TYPE"]
            icmp_v4, icmp_v4_status = int_values["ICMP_IPV4_TYPE"]
            if icmp_status == "ok" and icmp_type != 0:
                q04_nonzero_type_by_protocol[protocol_raw] += 1
            if icmp_v4_status == "ok" and icmp_v4 != 0:
                q04_nonzero_ipv4_by_protocol[protocol_raw] += 1
            if icmp_status == icmp_v4_status == "ok":
                q04_relation["eligible"] += 1
                q04_relation["match"] += int(icmp_v4 == icmp_type // 256)
                q04_relation["violation"] += int(icmp_v4 != icmp_type // 256)
                q04_ranges["icmp_type_outside_0_65535"] += int(not 0 <= icmp_type <= 65535)
                q04_ranges["icmp_ipv4_type_outside_0_255"] += int(not 0 <= icmp_v4 <= 255)
                q04_ranges["protocol_1_records"] += int(protocol_status == "ok" and protocol == 1)
            else:
                q04_relation["invalid"] += 1

            # Q05 packet histogram.
            hist_names = ["NUM_PKTS_UP_TO_128_BYTES", "NUM_PKTS_128_TO_256_BYTES",
                          "NUM_PKTS_256_TO_512_BYTES", "NUM_PKTS_512_TO_1024_BYTES",
                          "NUM_PKTS_1024_TO_1514_BYTES"]
            hist_values = [int_values[name] for name in hist_names]
            in_pkts, in_pkts_status = int_values["IN_PKTS"]
            out_pkts, out_pkts_status = int_values["OUT_PKTS"]
            if all(status == "ok" for _, status in hist_values) and in_pkts_status == out_pkts_status == "ok":
                hist_total = sum(value for value, _ in hist_values)
                packet_total = in_pkts + out_pkts
                discrepancy = hist_total - packet_total
                relation = "equal" if discrepancy == 0 else "smaller" if discrepancy < 0 else "larger"
                q05_relation[relation] += 1
                q05_by_protocol[protocol_raw][relation] += 1
                q05_discrepancy.add_value(float(discrepancy))
                q05_discrepancy_values.add(str(discrepancy))
                group = "equal" if discrepancy == 0 else "mismatch"
                q05_assoc[group]["records"] += 1
                max_ip, max_ip_status = int_values["MAX_IP_PKT_LEN"]
                if max_ip_status == "ok" and max_ip > 1514:
                    q05_assoc[group]["max_ip_gt_1514"] += 1
                retrans_names = ["RETRANSMITTED_IN_BYTES", "RETRANSMITTED_IN_PKTS",
                                   "RETRANSMITTED_OUT_BYTES", "RETRANSMITTED_OUT_PKTS"]
                retrans_values = [int_values[name] for name in retrans_names]
                if all(status == "ok" for _, status in retrans_values):
                    q05_assoc[group]["any_retrans_nonzero"] += int(any(value != 0 for value, _ in retrans_values))
            else:
                q05_relation["invalid"] += 1

            # Q07 IAT constraints and candidate interval relation.
            direction_specs = {
                "src_to_dst": ("SRC_TO_DST_IAT_MIN", "SRC_TO_DST_IAT_AVG", "SRC_TO_DST_IAT_MAX",
                               "SRC_TO_DST_IAT_STDDEV", "IN_PKTS", "DURATION_IN"),
                "dst_to_src": ("DST_TO_SRC_IAT_MIN", "DST_TO_SRC_IAT_AVG", "DST_TO_SRC_IAT_MAX",
                               "DST_TO_SRC_IAT_STDDEV", "OUT_PKTS", "DURATION_OUT"),
            }
            for direction, (min_name, avg_name, max_name, std_name, pkt_name, duration_name) in direction_specs.items():
                counts = q07[direction]
                values = [parsed_numeric[min_name], parsed_numeric[avg_name],
                          parsed_numeric[max_name], parsed_numeric[std_name]]
                packet_count, packet_status = int_values[pkt_name]
                directional_duration, directional_status = int_values[duration_name]
                if all(math.isfinite(value) for value in values):
                    minimum, average, maximum, stddev = values
                    counts["eligible"] += 1
                    counts["ordered"] += int(minimum <= average <= maximum)
                    counts["order_violation"] += int(not minimum <= average <= maximum)
                    counts["std_nonnegative"] += int(stddev >= 0)
                    counts["negative_std"] += int(stddev < 0)
                    if packet_status == "ok":
                        group = "packets_0" if packet_count == 0 else "packets_1" if packet_count == 1 else "packets_ge_2"
                        pattern = "all_iat_zero" if all(value == 0 for value in values) else "any_iat_nonzero"
                        counts[group + "|" + pattern] += 1
                    else:
                        counts["packet_count_invalid"] += 1
                    if packet_status == directional_status == "ok" and packet_count >= 2 and directional_duration >= 0:
                        intervals = packet_count - 1
                        counts["interval_relation_eligible"] += 1
                        floor_candidate = directional_duration // intervals
                        half_up_candidate = (2 * directional_duration + intervals) // (2 * intervals)
                        counts["avg_equals_floor_duration_over_nminus1"] += int(average == floor_candidate)
                        counts["avg_equals_half_up_duration_over_nminus1"] += int(average == half_up_candidate)
                        counts["avg_within_half_unit_of_ratio"] += int(abs(average - directional_duration / intervals) <= 0.5 + 1e-12)
                else:
                    counts["invalid"] += 1

            # Q08 TCP flags.
            combined, combined_status = int_values["TCP_FLAGS"]
            client, client_status = int_values["CLIENT_TCP_FLAGS"]
            server, server_status = int_values["SERVER_TCP_FLAGS"]
            if combined_status == client_status == server_status == "ok":
                q08["eligible"] += 1
                q08["or_match"] += int(combined == (client | server))
                q08["or_violation"] += int(combined != (client | server))
                for name, value in (("combined", combined), ("client", client), ("server", server)):
                    q08_masks[name][str(value)] += 1
                    q08[name + "_outside_0_255"] += int(not 0 <= value <= 255)
                    for bit in range(8):
                        q08_bits[name][str(bit)] += int(bool(value & (1 << bit)))
                if protocol_status == "ok" and protocol != 6 and combined != 0:
                    q08["nonzero_combined_non_tcp"] += 1
            else:
                q08["invalid"] += 1

            # Q09 packet lengths.
            longest, longest_status = int_values["LONGEST_FLOW_PKT"]
            shortest, shortest_status = int_values["SHORTEST_FLOW_PKT"]
            min_ip, min_ip_status = int_values["MIN_IP_PKT_LEN"]
            max_ip, max_ip_status = int_values["MAX_IP_PKT_LEN"]
            if longest_status == max_ip_status == "ok":
                q09["longest_max_eligible"] += 1
                q09["longest_equals_max_ip"] += int(longest == max_ip)
            else:
                q09["longest_max_invalid"] += 1
            if shortest_status == min_ip_status == "ok":
                q09["shortest_min_eligible"] += 1
                q09["shortest_equals_min_ip"] += int(shortest == min_ip)
            else:
                q09["shortest_min_invalid"] += 1
            if longest_status == shortest_status == "ok":
                q09["flow_length_order_eligible"] += 1
                q09["flow_length_order_violation"] += int(shortest > longest)
            if min_ip_status == max_ip_status == "ok":
                q09["ip_length_order_eligible"] += 1
                q09["ip_length_order_violation"] += int(min_ip > max_ip)
            for name, (value, status) in (("longest", (longest, longest_status)),
                                          ("shortest", (shortest, shortest_status)),
                                          ("min_ip", (min_ip, min_ip_status)),
                                          ("max_ip", (max_ip, max_ip_status))):
                if status == "ok":
                    q09[name + "_zero"] += int(value == 0)
                    q09[name + "_negative"] += int(value < 0)
                    q09[name + "_gt_1514"] += int(value > 1514)
                    q09[name + "_gt_65535"] += int(value > 65535)

            # Q10 applicability by protocol.
            for field in q10_fields:
                add_protocol_field(q10, protocol_raw, field, row[IDX[field]])

            # Q11 retransmissions versus directional totals.
            comparisons = [
                ("in_bytes", "RETRANSMITTED_IN_BYTES", "IN_BYTES"),
                ("in_pkts", "RETRANSMITTED_IN_PKTS", "IN_PKTS"),
                ("out_bytes", "RETRANSMITTED_OUT_BYTES", "OUT_BYTES"),
                ("out_pkts", "RETRANSMITTED_OUT_PKTS", "OUT_PKTS"),
            ]
            for key, retrans_name, total_name in comparisons:
                retrans, retrans_status = int_values[retrans_name]
                total, total_status = int_values[total_name]
                counts = q11[key]
                if retrans_status == total_status == "ok":
                    counts["eligible"] += 1
                    counts["zero"] += int(retrans == 0)
                    counts["negative"] += int(retrans < 0)
                    counts["exceeds_total"] += int(retrans > total)
                    counts["nonzero_tcp"] += int(retrans != 0 and protocol_status == "ok" and protocol == 6)
                    counts["nonzero_non_tcp"] += int(retrans != 0 and (protocol_status != "ok" or protocol != 6))
                else:
                    counts["invalid"] += 1
        scan_complete = True
    except csv.Error as exc:
        csv_errors.append({"line": reader.line_num, "message": str(exc)})

scan_runtime = time.perf_counter() - scan_started

# Prepare compact results.
numerical_summary = []
for name in NUMERIC_FEATURES:
    item = {"feature": name}
    item.update(numeric_stats[name].result())
    item.update(pooled_reservoir.q(name))
    numerical_summary.append(item)

category_summary = []
for cat in CATEGORIES:
    item = {
        "category": cat, "support": conservative_attacks[cat],
        "reservoir_seen": category_reservoirs[cat].seen,
        "reservoir_retained": len(category_reservoirs[cat].columns[NUMERIC_FEATURES[0]]),
        "features": {},
        "top_protocol": top_counter(category_counters[cat]["protocol"], 5),
        "top_src_port": top_counter(category_counters[cat]["src_port"], 5),
        "top_dst_port": top_counter(category_counters[cat]["dst_port"], 5),
        "top_l7": top_counter(category_counters[cat]["l7"], 5),
    }
    for name in BEHAVIOR_FEATURES:
        stats = behavior_stats[cat][name]
        q = category_reservoirs[cat].q(name)
        item["features"][name] = {
            "valid": stats.valid, "zero": stats.zero, "zero_pct": pct(stats.zero, stats.valid),
            "sample_n": q["sample_n"], "approximate": q["approximate"],
            "p25": q["p25"], "p50": q["p50"], "p75": q["p75"],
        }
    category_summary.append(item)

categorical_summary = {name: counter.summary() for name, counter in categorical.items()}
for name in categorical_summary:
    categorical_summary[name]["empty"] = categorical_empty[name]
    categorical_summary[name]["invalid"] = categorical_invalid[name]
for endpoint_name in ("src_ip", "dst_ip"):
    summary = categorical_summary[endpoint_name]
    summary["frequencies"] = [
        (rank, count) for rank, (_, count) in enumerate(summary["frequencies"], 1)
    ]
    summary["frequency_key"] = "within-table rank (1-based)"
categorical_summary["port_domain_violations"] = dict(port_domain_violations)

l7_associations = []
for l7_code, support in categorical["l7_raw"].counts.most_common():
    proto = Counter({p: n for (code, p), n in l7_protocol_pairs.items() if code == l7_code})
    dport = Counter({p: n for (code, p), n in l7_dport_pairs.items() if code == l7_code})
    l7_associations.append({"l7_raw": l7_code, "support": support,
                            "top_protocol": proto.most_common(3), "top_dst_port": dport.most_common(3)})

q10_rows = []
for (protocol, field), counts in sorted(q10.items(), key=lambda item: (item[0][0], item[0][1])):
    q10_rows.append({"protocol": protocol, "field": field, **dict(counts),
                     "nonzero_pct": pct(counts["nonzero"], counts["records"])})

post_scan_dataset_stat = DATASET.stat()
post_scan_dataset_sha256 = file_sha256(DATASET)
if (post_scan_dataset_stat.st_size != dataset_stat.st_size or
        post_scan_dataset_stat.st_mtime_ns != dataset_stat.st_mtime_ns or
        post_scan_dataset_sha256 != dataset_sha256):
    raise RuntimeError("Raw dataset identity changed during inspection")

results = {
    "provenance": {
        "dataset_name": "NF-UNSW-NB15-v3",
        "publisher": "University of Queensland",
        "doi": "10.48610/6e0eda1",
        "source": "https://staff.itee.uq.edu.au/marius/NIDS_datasets/",
        "dataset_path": portable_path(DATASET),
        "dataset_size_bytes": dataset_stat.st_size,
        "dataset_last_write_utc": datetime.fromtimestamp(
            dataset_stat.st_mtime, tz=timezone.utc
        ).isoformat(),
        "dataset_sha256": dataset_sha256,
        "post_scan_dataset_sha256": post_scan_dataset_sha256,
        "post_scan_size_and_mtime_unchanged": True,
        "graph_manifest": portable_path(GRAPH_MANIFEST),
        "screen_manifest": portable_path(SCREEN_MANIFEST),
        "original_step16_script_sha256": ORIGINAL_SCRIPT_SHA256,
        "original_step16_results_sha256": ORIGINAL_RESULTS_SHA256,
    },
    "configuration": {
        "dataset": portable_path(DATASET), "graph_t70": graph_t70, "graph_t85": graph_t85,
        "screen_t70": screen_t70, "screen_t85": screen_t85,
        "conservative_rule": "valid nonnegative integer timestamps and start <= end < graph_t70",
        "pooled_reservoir": {"algorithm": "uniform Algorithm R", "seed": 11, "capacity": 16384,
                             "seen": pooled_reservoir.seen},
        "category_reservoir": {"algorithm": "uniform Algorithm R", "seed": 11,
                               "capacity_per_category": 4096},
        "quantiles": "linear interpolation over independently sampled finite values",
        "float_formula_tolerance": {"rel_tol": 1e-9, "abs_tol": 1e-9},
        "information_access": (
            "Full-dataset processing is limited to CSV integrity, labels, timestamps, "
            "split membership, and boundary overlap; feature statistics execute only "
            "after the conservative-population guard."
        ),
    },
    "integrity": {
        "scan_complete": scan_complete, "logical_records": logical_records,
        "record_widths": dict(width_counts), "csv_errors": csv_errors,
        "full_labels": dict(full_labels), "full_attacks": dict(full_attacks),
    },
    "temporal": {
        "timestamp_status": dict(timestamp_status), "negative_start": negative_start,
        "negative_end": negative_end, "end_before_start": end_before_start,
        "adjacent_start_inversions": adjacent_start_inversions,
        "graph_split_counts": dict(graph_split_counts),
        "graph_split_labels": {k: dict(v) for k, v in graph_split_labels.items()},
        "graph_split_attacks": {k: dict(v) for k, v in graph_split_attacks.items()},
        "screen_split_counts": dict(screen_split_counts),
        "membership_matrix_graph_by_screen": [
            {"graph": g, "screen": s, "count": n} for (g, s), n in sorted(membership_matrix.items())
        ],
        "boundary_crossings": dict(boundary_crossings),
        "old_screen_train_outside_graph_train": {
            "total": sum(old_train_outside_graph.values()),
            "label_attack": [{"label": label, "attack": attack, "count": n}
                             for (label, attack), n in sorted(old_train_outside_graph.items())],
        },
    },
    "conservative": {
        "count": conservative_count, "labels": dict(conservative_labels),
        "attacks": dict(conservative_attacks),
        "archived_start_train_count": graph_split_counts["train"],
        "archived_train_exclusions": dict(archived_train_exclusions),
    },
    "numerical_summary": numerical_summary,
    "categorical_summary": categorical_summary,
    "q01": {
        "eligible": sum(q01_bins[key] for key in ("exact", "plus_1_ms", "minus_1_ms",
                                                    "abs_2_to_10_ms", "abs_gt_10_ms")),
        "invalid": q01_invalid, "bins": dict(q01_bins), "zero_reported": q01_zero_reported,
        "zero_timestamp_derived": q01_zero_derived, "directional_exceeds": dict(q01_direction_exceeds),
        "examples": q01_examples,
    },
    "q02": {
        "zero_duration": dict(q02_zero_duration), "in_bytes_differs_out_bytes": q02_informative_records,
        "undefined_raw_representations": {
            name: dict(counter) for name, counter in q02_undefined_raw.items()
        },
        "records_with_any_undefined_directional_rate": q02_records_with_any_undefined_raw,
        "candidates": {key: value.result() for key, value in sorted(q02.items())},
    },
    "q03": {
        "zero_or_negative_denominator_records": dict(q03_zero_or_negative_denominator),
        "candidates": {key: value.result() for key, value in sorted(q03.items())},
    },
    "q04": {
        "nonzero_icmp_type_by_protocol": dict(q04_nonzero_type_by_protocol),
        "nonzero_icmp_ipv4_type_by_protocol": dict(q04_nonzero_ipv4_by_protocol),
        "relation": dict(q04_relation), "ranges": dict(q04_ranges),
    },
    "q05": {
        "relation": dict(q05_relation), "discrepancy": q05_discrepancy.result(),
        "common_discrepancies": q05_discrepancy_values.summary(top=20),
        "by_protocol": {key: dict(value) for key, value in q05_by_protocol.items()},
        "associations": {key: dict(value) for key, value in q05_assoc.items()},
    },
    "q06": {
        **dict(q06), "raw_cardinality": len(categorical["l7_raw"].counts),
        "raw_cardinality_exact": categorical["l7_raw"].exact,
        "numeric_equivalent_cardinality": len(l7_numeric_values),
        "exact_raw_frequencies": categorical["l7_raw"].counts.most_common(),
        "associations": l7_associations,
    },
    "q07": {key: dict(value) for key, value in q07.items()},
    "q08": {
        "counts": dict(q08),
        "distinct_masks": {key: len(value) for key, value in q08_masks.items()},
        "mask_frequencies": {key: value.most_common() for key, value in q08_masks.items()},
        "bit_set_counts_0_to_7": {key: dict(value) for key, value in q08_bits.items()},
    },
    "q09": dict(q09),
    "q10": q10_rows,
    "q11": {key: dict(value) for key, value in q11.items()},
    "category_summary": category_summary,
    "q12": {
        "source_hosts": src_hosts.result(conservative_count),
        "destination_hosts": dst_hosts.result(conservative_count),
        "category_dominant_structural": [
            {"category": cat,
             "top_dst_port": top_counter(category_counters[cat]["dst_port"], 5),
             "top_protocol": top_counter(category_counters[cat]["protocol"], 5),
             "top_l7": top_counter(category_counters[cat]["l7"], 5)}
            for cat in CATEGORIES
        ],
        "ttl_by_category": [
            {"category": cat, "min_ttl": category_reservoirs[cat].q("MIN_TTL"),
             "max_ttl": category_reservoirs[cat].q("MAX_TTL")}
            for cat in CATEGORIES
        ],
    },
    "resources": {
        "scan_runtime_seconds": clean(scan_runtime),
        "peak_working_set_bytes": peak_working_set_bytes(),
    },
    "audit_notes": {
        "original_method_preserved": True,
        "portable_changes": [
            "repository-relative defaults with explicit path arguments",
            "required non-overwriting output path",
            "pre-scan dataset checksum verification",
            "sanitized repository-relative paths in JSON",
        ],
        "auxiliary_reporting_corrections": [
            "Q03 zero/nonpositive denominator records counted once per record and denominator",
            "exact quantiles marked non-approximate when a category reservoir retains all records",
            "narrow undefined-rate spellings and attack-associated host support incorporated",
        ],
        "scientific_algorithm_changes": [],
        "limitations": [
            "quantiles are approximate whenever the relevant reservoir sampled its population",
            "Endpoint frequency and association tables use independent 1-based within-table ranks, not IP addresses or hashes; cross-table host identity linkage is intentionally omitted.",
            "formula agreement is empirical and does not prove exporter implementation",
            "historical L7 names and several exporter semantics remain unresolved without a verified codebook",
            "the historical information-exposure audit remains incomplete and is deferred to Phase 2",
        ],
    },
}
results["resources"]["total_script_runtime_before_json_seconds"] = clean(time.perf_counter() - script_started)
OUTPUT.write_text(json.dumps(results, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
print(json.dumps({
    "output": str(OUTPUT), "scan_complete": scan_complete, "logical_records": logical_records,
    "conservative_count": conservative_count, "scan_runtime_seconds": scan_runtime,
    "peak_working_set_bytes": results["resources"]["peak_working_set_bytes"],
    "output_bytes": OUTPUT.stat().st_size,
}, indent=2))
