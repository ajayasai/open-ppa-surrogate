"""Parse Yosys bit-level JSON into a hardware-aware Simple Operator Graph (SOG).

Key design choices reflecting real Static Timing Analysis (STA):
- Separates combinational timing arcs from sequential elements (DFFs act as timing
  startpoints on Q and timing endpoints on D/EN/SRST, breaking sequential feedback loops).
- Excludes clock nets from data-path GNN message passing so high-fanout clock trees do
  not distort topological depth or structural convolutions.
- Computes both unweighted logic-level depth and operator-weighted forward/backward delay
  profiles, closely mirroring MasterRTL / RTL-Timer representations.
"""

from __future__ import annotations

import json
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

NODE_TYPES: tuple[str, ...] = (
    "PI",         # 0: Primary input bit
    "PO",         # 1: Primary output bit
    "DFF",        # 2: Sequential element ($_DFF_*, $_SDFF_*, $_DFFE_*, $_DLATCH_*, $dff*)
    "NOT_BUF",    # 3: Inverter / buffer ($_NOT_, $_BUF_)
    "AND_NAND",   # 4: AND / NAND / ANDNOT
    "OR_NOR",     # 5: OR / NOR / ORNOT
    "XOR_XNOR",   # 6: XOR / XNOR
    "MUX",        # 7: 2:1 or multi-way mux ($_MUX_, $_NMUX_, $_MUX4_, etc.)
    "AOI_OAI",    # 8: Complex static CMOS gates ($_AOI3_, $_OAI3_, $_AOI4_, $_OAI4_)
    "ARITH_MEM",  # 9: Unmapped coarse arithmetic or memory ($mem*, $add, $mul)
    "OTHER",      # 10: Fallback primitive / blackbox
)
NODE_TYPE_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(NODE_TYPES)}

# Approximate relative delay & area equivalents (normalized to 2-input NAND/AND = 1.0)
OP_DELAY_WEIGHT: dict[str, float] = {
    "PI": 0.0,
    "PO": 0.0,
    "DFF": 0.0,       # clk-to-q + setup handled as constant offset at endpoints
    "NOT_BUF": 0.55,
    "AND_NAND": 1.00,
    "OR_NOR": 1.05,
    "XOR_XNOR": 1.75,
    "MUX": 1.60,
    "AOI_OAI": 1.35,
    "ARITH_MEM": 3.50,
    "OTHER": 1.25,
}

OP_AREA_WEIGHT: dict[str, float] = {
    "PI": 0.0,
    "PO": 0.0,
    "DFF": 4.50,      # flip-flops dominate area & clock power relative to 2-input gates
    "NOT_BUF": 0.65,
    "AND_NAND": 1.00,
    "OR_NOR": 1.00,
    "XOR_XNOR": 2.25,
    "MUX": 2.10,
    "AOI_OAI": 1.50,
    "ARITH_MEM": 6.00,
    "OTHER": 1.50,
}

SEQ_CLOCK_PINS: frozenset[str] = frozenset({"C", "CLK", "G", "EN_CLK"})

# Per-node feature layout:
# 11 one-hot node types + 16 continuous structural/timing/activity/glitch features = 27 dims
NODE_FEATURE_DIM: int = len(NODE_TYPES) + 16


def classify_yosys_cell(cell_type: str) -> str:
    """Map a Yosys cell type string to a canonical bit-level SOG operator class."""
    t = cell_type.upper()
    if any(tok in t for tok in ("DFF", "DLATCH", "LATCH", "FF_")):
        return "DFF"
    if t in ("$_NOT_", "$_BUF_", "$NOT", "$BUF") or "INV" in t or "BUF" in t:
        return "NOT_BUF"
    if "AOI" in t or "OAI" in t:
        return "AOI_OAI"
    if "MUX" in t:
        return "MUX"
    if "XNOR" in t or "XOR" in t:
        return "XOR_XNOR"
    if "NAND" in t or "AND" in t:
        return "AND_NAND"
    if "NOR" in t or "OR" in t:
        return "OR_NOR"
    if any(tok in t for tok in ("$MEM", "$ADD", "$SUB", "$MUL", "$DIV", "$MOD", "$ALU", "FA", "HA")):
        return "ARITH_MEM"
    return "OTHER"


@dataclass
class SOGGraph:
    """Bit-level Simple Operator Graph representation of an RTL design."""

    module_name: str
    node_names: list[str]
    node_type_ids: np.ndarray            # shape [N], int64
    edge_index: np.ndarray               # shape [2, E], int64 (directed combinational data edges)
    node_features: np.ndarray            # shape [N, 23], float32
    fanin: np.ndarray                    # shape [N], int32
    fanout: np.ndarray                   # shape [N], int32
    fwd_depth: np.ndarray                # shape [N], float32 (unweighted gate depth from startpoints)
    bwd_depth: np.ndarray                # shape [N], float32 (unweighted distance to endpoints)
    weighted_fwd_delay: np.ndarray       # shape [N], float32 (op-weighted arrival proxy)
    weighted_bwd_delay: np.ndarray       # shape [N], float32 (op-weighted required-distance proxy)
    is_endpoint: np.ndarray              # shape [N], bool (PO or DFF receiving data)
    is_startpoint: np.ndarray            # shape [N], bool (PI or DFF driving data)
    signal_prob: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    toggle_rate: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    glitch_skew: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    clock_nets: set[int] = field(default_factory=set)
    const_input_count: int = 0
    had_comb_cycle: bool = False

    @property
    def num_nodes(self) -> int:
        return int(self.node_type_ids.shape[0])

    @property
    def num_edges(self) -> int:
        return int(self.edge_index.shape[1])

    def to_dict(self) -> dict[str, Any]:
        """Serialize tensor arrays cleanly for caching (.npz / .pt)."""
        return {
            "module_name": self.module_name,
            "node_type_ids": self.node_type_ids,
            "edge_index": self.edge_index,
            "node_features": self.node_features,
            "fanin": self.fanin,
            "fanout": self.fanout,
            "fwd_depth": self.fwd_depth,
            "bwd_depth": self.bwd_depth,
            "weighted_fwd_delay": self.weighted_fwd_delay,
            "weighted_bwd_delay": self.weighted_bwd_delay,
            "is_endpoint": self.is_endpoint,
            "is_startpoint": self.is_startpoint,
            "const_input_count": self.const_input_count,
            "had_comb_cycle": self.had_comb_cycle,
        }

    def to_networkx(self):
        """Optional export to NetworkX DiGraph for visualization or custom analysis."""
        import networkx as nx  # Lazy import so core package works without networkx

        g = nx.DiGraph(module_name=self.module_name)
        for i, name in enumerate(self.node_names):
            g.add_node(
                i,
                name=name,
                op_type=NODE_TYPES[int(self.node_type_ids[i])],
                fwd_depth=float(self.fwd_depth[i]),
                bwd_depth=float(self.bwd_depth[i]),
                weighted_fwd_delay=float(self.weighted_fwd_delay[i]),
                fanout=int(self.fanout[i]),
            )
        if self.num_edges > 0:
            srcs = self.edge_index[0].tolist()
            dsts = self.edge_index[1].tolist()
            g.add_edges_from(zip(srcs, dsts))
        return g


def _select_top_module(yosys_data: dict[str, Any], top_module: Optional[str] = None) -> tuple[str, dict[str, Any]]:
    modules = yosys_data.get("modules", {})
    if not modules:
        raise ValueError("Yosys JSON contains no 'modules' entries.")
    if top_module is not None:
        if top_module not in modules:
            raise KeyError(f"Top module '{top_module}' not found. Available: {list(modules.keys())}")
        return top_module, modules[top_module]
    for name, mod in modules.items():
        attrs = mod.get("attributes", {})
        if str(attrs.get("top", "")).strip("0") == "1" or attrs.get("top") == 1:
            return name, mod
    # Fallback: largest module by cell count
    best_name = max(modules.keys(), key=lambda k: len(modules[k].get("cells", {})))
    return best_name, modules[best_name]


def _is_real_net(bit: Any) -> bool:
    return isinstance(bit, int)


def _infer_port_direction(port_name: str, cell_type: str, port_dirs: dict[str, str]) -> str:
    if port_name in port_dirs:
        return port_dirs[port_name]
    p = port_name.upper()
    if p in ("Y", "Q", "O", "OUT", "CO", "S", "QN"):
        return "output"
    return "input"


def build_sog_from_yosys_json(
    yosys_data: dict[str, Any],
    top_module: Optional[str] = None,
) -> SOGGraph:
    """Construct a bit-level SOGGraph from parsed Yosys JSON."""
    mod_name, mod = _select_top_module(yosys_data, top_module)
    ports = mod.get("ports", {})
    cells = mod.get("cells", {})

    node_names: list[str] = []
    node_type_ids_list: list[int] = []

    # net_id -> list of driver node indices; net_id -> list of sink node indices
    net_drivers: dict[int, list[int]] = defaultdict(list)
    net_sinks: dict[int, list[int]] = defaultdict(list)
    clock_nets: set[int] = set()
    const_input_count = 0

    def add_node(name: str, type_name: str) -> int:
        idx = len(node_names)
        node_names.append(name)
        node_type_ids_list.append(NODE_TYPE_TO_ID[type_name])
        return idx

    # 1. Pre-scan sequential cells to identify clock nets
    for cell_data in cells.values():
        op_class = classify_yosys_cell(cell_data.get("type", ""))
        if op_class == "DFF":
            conns = cell_data.get("connections", {})
            for pin_name, bits in conns.items():
                if pin_name.upper() in SEQ_CLOCK_PINS:
                    for b in bits:
                        if _is_real_net(b):
                            clock_nets.add(b)

    # 2. Add Primary Input / Output bit nodes (skip pure clock PI from combinational data graph)
    for port_name, port_data in ports.items():
        direction = port_data.get("direction", "input")
        bits = port_data.get("bits", [])
        for bit_idx, net in enumerate(bits):
            if not _is_real_net(net):
                continue
            bit_label = f"{port_name}[{bit_idx}]" if len(bits) > 1 else port_name
            if direction == "input":
                if net in clock_nets:
                    continue
                nid = add_node(f"PI:{bit_label}", "PI")
                net_drivers[net].append(nid)
            elif direction == "output":
                nid = add_node(f"PO:{bit_label}", "PO")
                net_sinks[net].append(nid)
            elif direction == "inout":
                nid_in = add_node(f"PI:{bit_label}", "PI")
                nid_out = add_node(f"PO:{bit_label}", "PO")
                net_drivers[net].append(nid_in)
                net_sinks[net].append(nid_out)

    # 3. Add Cell nodes
    for cell_name, cell_data in cells.items():
        cell_type = cell_data.get("type", "OTHER")
        op_class = classify_yosys_cell(cell_type)
        nid = add_node(cell_name, op_class)
        port_dirs = cell_data.get("port_directions", {})
        conns = cell_data.get("connections", {})

        for pin_name, bits in conns.items():
            direction = _infer_port_direction(pin_name, cell_type, port_dirs)
            if op_class == "DFF" and pin_name.upper() in SEQ_CLOCK_PINS:
                continue
            for b in bits:
                if not _is_real_net(b):
                    if direction == "input":
                        const_input_count += 1
                    continue
                if b in clock_nets:
                    continue
                if direction == "output":
                    net_drivers[b].append(nid)
                elif direction == "input":
                    net_sinks[b].append(nid)
                else:
                    net_drivers[b].append(nid)
                    net_sinks[b].append(nid)

    num_nodes = len(node_names)
    node_type_ids = np.asarray(node_type_ids_list, dtype=np.int64)

    # 4. Build directed edges (deduplicated)
    edge_set: set[tuple[int, int]] = set()
    for net, drivers in net_drivers.items():
        sinks = net_sinks.get(net)
        if not sinks:
            continue
        for u in drivers:
            for v in sinks:
                if u != v:
                    edge_set.add((u, v))

    if edge_set:
        edges_sorted = sorted(edge_set)
        edge_index = np.asarray(edges_sorted, dtype=np.int64).T  # shape [2, E]
    else:
        edge_index = np.zeros((2, 0), dtype=np.int64)

    # 5. Compute fanin / fanout
    fanin = np.zeros(num_nodes, dtype=np.int32)
    fanout = np.zeros(num_nodes, dtype=np.int32)
    adj_fwd: list[list[int]] = [[] for _ in range(num_nodes)]
    adj_bwd: list[list[int]] = [[] for _ in range(num_nodes)]

    if edge_index.shape[1] > 0:
        for u, v in zip(edge_index[0].tolist(), edge_index[1].tolist()):
            fanout[u] += 1
            fanin[v] += 1
            adj_fwd[u].append(v)
            adj_bwd[v].append(u)

    # 6. STA-style combinational timing DAG propagation (cut at DFF boundaries!)
    # DFFs act as launch startpoints (depth=0 out of Q) and capture endpoints (depth recorded at D),
    # without propagating arrival time through D -> Q.
    dff_id = NODE_TYPE_TO_ID["DFF"]
    pi_id = NODE_TYPE_TO_ID["PI"]
    po_id = NODE_TYPE_TO_ID["PO"]

    is_dff = node_type_ids == dff_id
    is_pi = node_type_ids == pi_id
    is_po = node_type_ids == po_id
    is_comb = ~(is_dff | is_pi | is_po)

    op_delay = np.array(
        [OP_DELAY_WEIGHT[NODE_TYPES[int(tid)]] for tid in node_type_ids],
        dtype=np.float32,
    )

    # Build combinational DAG adjacency where outgoing edges from PO are ignored and
    # DFFs do not propagate incoming paths to their outgoing paths.
    # For topological sort, only combinational nodes + startpoints contribute internal dependencies.
    comb_indeg = np.zeros(num_nodes, dtype=np.int32)
    for u in range(num_nodes):
        if is_po[u]:
            continue
        for v in adj_fwd[u]:
            if is_comb[v]:
                comb_indeg[v] += 1

    # Seed queue with all startpoints (PI + DFF) and any zero-indegree combinational nodes
    fwd_depth = np.zeros(num_nodes, dtype=np.float32)
    weighted_fwd = np.zeros(num_nodes, dtype=np.float32)
    queue: deque[int] = deque()

    for u in range(num_nodes):
        if is_pi[u] or is_dff[u]:
            queue.append(u)
        elif is_comb[u] and comb_indeg[u] == 0:
            fwd_depth[u] = 1.0
            weighted_fwd[u] = op_delay[u]
            queue.append(u)

    visited_comb = 0
    total_comb = int(np.sum(is_comb))
    topo_order: list[int] = []

    while queue:
        u = queue.popleft()
        topo_order.append(u)
        if is_comb[u]:
            visited_comb += 1

        # Launch delay from u: startpoints launch at 0, comb nodes launch their own arrival
        u_depth = 0.0 if (is_pi[u] or is_dff[u]) else float(fwd_depth[u])
        u_wdelay = 0.0 if (is_pi[u] or is_dff[u]) else float(weighted_fwd[u])

        for v in adj_fwd[u]:
            if is_comb[v]:
                cand_d = u_depth + 1.0
                # Include mild fanout loading penalty on driver u (0.04 * log2(1 + fanout))
                load_pen = 0.04 * float(np.log2(1.0 + max(fanout[u], 1)))
                cand_w = u_wdelay + float(op_delay[v]) + load_pen
                if cand_d > fwd_depth[v]:
                    fwd_depth[v] = cand_d
                if cand_w > weighted_fwd[v]:
                    weighted_fwd[v] = cand_w
                comb_indeg[v] -= 1
                if comb_indeg[v] == 0:
                    queue.append(v)
            elif is_po[v] or is_dff[v]:
                # Capture arrival at endpoint (PO or DFF D-pin)
                if u_depth > fwd_depth[v]:
                    fwd_depth[v] = u_depth
                if u_wdelay > weighted_fwd[v]:
                    weighted_fwd[v] = u_wdelay

    had_comb_cycle = visited_comb < total_comb

    # Backward propagation (distance to nearest capture endpoint PO / DFF)
    bwd_depth = np.zeros(num_nodes, dtype=np.float32)
    weighted_bwd = np.zeros(num_nodes, dtype=np.float32)

    # Reverse topological pass over combinational nodes
    comb_outdeg = np.zeros(num_nodes, dtype=np.int32)
    for u in range(num_nodes):
        if is_comb[u]:
            for v in adj_fwd[u]:
                if is_comb[v]:
                    comb_outdeg[u] += 1

    bwd_q: deque[int] = deque()
    for u in range(num_nodes):
        if is_po[u] or is_dff[u]:
            bwd_q.append(u)
        elif is_comb[u] and comb_outdeg[u] == 0:
            # Comb node driving only endpoints or dangling
            bwd_depth[u] = 1.0
            weighted_bwd[u] = op_delay[u]
            bwd_q.append(u)

    while bwd_q:
        v = bwd_q.popleft()
        v_depth = 0.0 if (is_po[v] or is_dff[v]) else float(bwd_depth[v])
        v_wdelay = 0.0 if (is_po[v] or is_dff[v]) else float(weighted_bwd[v])

        for u in adj_bwd[v]:
            if is_comb[u]:
                cand_d = v_depth + 1.0
                load_pen = 0.04 * float(np.log2(1.0 + max(fanout[u], 1)))
                cand_w = v_wdelay + float(op_delay[u]) + load_pen
                if cand_d > bwd_depth[u]:
                    bwd_depth[u] = cand_d
                if cand_w > weighted_bwd[u]:
                    weighted_bwd[u] = cand_w
                comb_outdeg[u] -= 1
                if comb_outdeg[u] == 0:
                    bwd_q.append(u)
            elif is_pi[u] or is_dff[u]:
                if v_depth > bwd_depth[u]:
                    bwd_depth[u] = v_depth
                if v_wdelay > weighted_bwd[u]:
                    weighted_bwd[u] = v_wdelay

    is_startpoint = is_pi | (is_dff & (fanout > 0))
    is_endpoint = is_po | (is_dff & (fanin > 0))

    # 6b. Vectorless Probabilistic Switching-Activity (Parker-McCluskey) & Glitch-Skew Propagation
    # Models why XOR/MUX cones burn high dynamic power while deep AND/OR cones collapse p1 -> 0/1,
    # and why unbalanced input arrival depths create glitch switching power.
    signal_prob = np.full(num_nodes, 0.5, dtype=np.float32)
    toggle_rate = np.full(num_nodes, 0.25, dtype=np.float32)
    glitch_skew = np.zeros(num_nodes, dtype=np.float32)

    not_id = NODE_TYPE_TO_ID["NOT_BUF"]
    and_id = NODE_TYPE_TO_ID["AND_NAND"]
    or_id = NODE_TYPE_TO_ID["OR_NOR"]
    xor_id = NODE_TYPE_TO_ID["XOR_XNOR"]
    mux_id = NODE_TYPE_TO_ID["MUX"]
    aoi_id = NODE_TYPE_TO_ID["AOI_OAI"]

    for u in topo_order:
        if is_pi[u]:
            signal_prob[u] = 0.5
            toggle_rate[u] = 0.5
            continue
        if is_dff[u]:
            # Registers toggle at moderate data activity (~0.25) relative to free-running PIs
            signal_prob[u] = 0.5
            toggle_rate[u] = 0.25
            continue
        preds = adj_bwd[u]
        if not preds:
            continue

        in_p = [float(signal_prob[p]) for p in preds]
        in_depths = [0.0 if (is_pi[p] or is_dff[p]) else float(fwd_depth[p]) for p in preds]
        if len(in_depths) >= 2:
            glitch_skew[u] = float(max(in_depths) - min(in_depths))

        tid = int(node_type_ids[u])
        if tid == not_id:
            p1 = 1.0 - in_p[0]
        elif tid == and_id:
            p1 = 1.0
            for pv in in_p:
                p1 *= pv
        elif tid == or_id:
            p0 = 1.0
            for pv in in_p:
                p0 *= (1.0 - pv)
            p1 = 1.0 - p0
        elif tid == xor_id:
            p1 = in_p[0]
            for pv in in_p[1:]:
                p1 = p1 * (1.0 - pv) + (1.0 - p1) * pv
        elif tid == mux_id and len(in_p) >= 2:
            p1 = 0.5 * in_p[0] + 0.5 * in_p[1]
        elif tid == aoi_id:
            # Approximate compound AND-OR-INV output probability
            p1 = float(np.clip(1.0 - 0.5 * float(np.mean(in_p)), 0.05, 0.95))
        else:
            p1 = float(np.mean(in_p))

        p1 = float(np.clip(p1, 1e-4, 1.0 - 1e-4))
        signal_prob[u] = p1
        # Static zero-delay switching probability alpha = 2*p1*(1-p1), boosted mildly by glitch skew
        base_alpha = 2.0 * p1 * (1.0 - p1)
        toggle_rate[u] = float(base_alpha * (1.0 + 0.08 * min(float(glitch_skew[u]), 10.0)))

    # 7. Assemble 27-dim per-node feature matrix for GNN models
    node_features = np.zeros((num_nodes, NODE_FEATURE_DIM), dtype=np.float32)
    if num_nodes > 0:
        node_features[np.arange(num_nodes), node_type_ids] = 1.0
        max_depth = max(float(np.max(fwd_depth)), 1.0)
        max_wdelay = max(float(np.max(weighted_fwd)), 1.0)

        # 2-hop fanout load proxy (sum of neighbor fanouts)
        two_hop_fanout = np.zeros(num_nodes, dtype=np.float32)
        for u in range(num_nodes):
            if adj_fwd[u]:
                two_hop_fanout[u] = float(sum(fanout[v] for v in adj_fwd[u]))

        path_sum_d = fwd_depth + bwd_depth
        # Subtract 1 for combinational nodes so node itself isn't double counted
        path_through_node = np.where(is_comb, np.maximum(path_sum_d - 1.0, 0.0), path_sum_d)
        criticality = np.clip(path_through_node / max_depth, 0.0, 1.5)

        area_w_arr = np.array([OP_AREA_WEIGHT[NODE_TYPES[int(tid)]] for tid in node_type_ids], dtype=np.float32)
        node_dyn_pwr = toggle_rate * (1.0 + fanout.astype(np.float32)) * np.maximum(area_w_arr, 0.5)

        cont = np.column_stack(
            [
                np.log1p(fanin.astype(np.float32)),
                np.log1p(fanout.astype(np.float32)),
                np.log1p(two_hop_fanout),
                np.log1p(fwd_depth),
                np.log1p(bwd_depth),
                fwd_depth / max_depth,
                bwd_depth / max_depth,
                np.log1p(weighted_fwd),
                weighted_fwd / max_wdelay,
                criticality,
                is_startpoint.astype(np.float32),
                is_endpoint.astype(np.float32),
                signal_prob,
                toggle_rate,
                np.log1p(glitch_skew),
                np.log1p(node_dyn_pwr),
            ]
        )
        node_features[:, len(NODE_TYPES) :] = cont

    return SOGGraph(
        module_name=mod_name,
        node_names=node_names,
        node_type_ids=node_type_ids,
        edge_index=edge_index,
        node_features=node_features,
        fanin=fanin,
        fanout=fanout,
        fwd_depth=fwd_depth,
        bwd_depth=bwd_depth,
        weighted_fwd_delay=weighted_fwd,
        weighted_bwd_delay=weighted_bwd,
        is_endpoint=is_endpoint,
        is_startpoint=is_startpoint,
        signal_prob=signal_prob,
        toggle_rate=toggle_rate,
        glitch_skew=glitch_skew,
        clock_nets=clock_nets,
        const_input_count=const_input_count,
        had_comb_cycle=had_comb_cycle,
    )


def load_sog_json(json_path: str | Path, top_module: Optional[str] = None) -> SOGGraph:
    """Load a Yosys JSON file from disk and build a SOGGraph."""
    with Path(json_path).open("r", encoding="utf-8") as f:
        data = json.load(f)
    return build_sog_from_yosys_json(data, top_module=top_module)
