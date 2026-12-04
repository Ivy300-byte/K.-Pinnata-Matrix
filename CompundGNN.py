import re
from difflib import SequenceMatcher
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.nn import GraphConv, to_hetero
import networkx as nx
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# 1. Load Both HeteroData Topologies
# ---------------------------------------------------------
physio_data = torch.load('/kaggle/input/datasets/ifeeumeh/graphdata/physiological_heterodata.pt', weights_only=False)
cam_hetero = torch.load('/kaggle/working/automated_diagram_tensors/hetero_base_topology.pt', weights_only=False)

master_graph = HeteroData()
if hasattr(physio_data, 'state_vars'):
    master_graph.state_vars = physio_data.state_vars

# ---------------------------------------------------------
# 2. Zero-Hardcoding Entity Resolution (Shared Boundary Contraction)
# ---------------------------------------------------------
def normalize_token(label: str) -> str:
    cleaned = re.sub(r'[^a-z0-9]', '', str(label).lower())
    return cleaned.translate(str.maketrans({'z': '2', 'o': '0'}))

def is_same_entity(label_a: str, label_b: str, threshold: float = 0.80) -> bool:
    ca, cb = normalize_token(label_a), normalize_token(label_b)
    if not ca or not cb:
        return False
    return SequenceMatcher(None, ca, cb).ratio() >= threshold

physio_types = list(physio_data.node_types)

cam_node_map = {}
kept_cam_indices = {nt: [] for nt in cam_hetero.node_types}
kept_cam_names = {nt: [] for nt in cam_hetero.node_types}
contracted_log = []

for cam_nt in cam_hetero.node_types:
    store = cam_hetero[cam_nt]
    names_list = list(getattr(store, 'names', getattr(store, 'node_names', [])))
    num_nodes = store.num_nodes if store.num_nodes is not None else len(names_list)

    for idx in range(num_nodes):
        label = names_list[idx] if idx in range(len(names_list)) else f"{cam_nt}_{idx}"
        matched_p_type = next((p for p in physio_types if is_same_entity(p, label)), None)

        if matched_p_type is not None:
            cam_node_map[(cam_nt, idx)] = (matched_p_type, 0)
            contracted_log.append((f"{cam_nt}:{label}", matched_p_type))
        else:
            new_idx = len(kept_cam_indices[cam_nt])
            kept_cam_indices[cam_nt].append(idx)
            kept_cam_names[cam_nt].append(label)
            cam_node_map[(cam_nt, idx)] = (cam_nt, new_idx)

print("Shared Junction Nodes Contracted:", contracted_log)

# ---------------------------------------------------------
# 3. Populate Exact Nodes (Zero Added Nodes)
# ---------------------------------------------------------
for p_type in physio_types:
    p_store = physio_data[p_type]
    master_graph[p_type].num_nodes = p_store.num_nodes
    for key, val in p_store.items():
        if key != 'num_nodes':
            master_graph[p_type][key] = val
    if not hasattr(master_graph[p_type], 'x') or master_graph[p_type].x is None:
        master_graph[p_type].x = torch.ones((p_store.num_nodes, 1), dtype=torch.float)

for cam_nt in cam_hetero.node_types:
    indices = kept_cam_indices[cam_nt]
    if not indices:
        continue
    c_store = cam_hetero[cam_nt]
    master_graph[cam_nt].num_nodes = len(indices)
    master_graph[cam_nt].names = kept_cam_names[cam_nt]

    idx_tensor = torch.tensor(indices, dtype=torch.long)
    for key, val in c_store.items():
        if key in ('num_nodes', 'names', 'node_names'):
            continue
        if torch.is_tensor(val) and val.size(0) == c_store.num_nodes:
            master_graph[cam_nt][key] = val[idx_tensor]
        else:
            master_graph[cam_nt][key] = val

    if not hasattr(master_graph[cam_nt], 'x') or master_graph[cam_nt].x is None:
        master_graph[cam_nt].x = torch.ones((len(indices), 1), dtype=torch.float)

# ---------------------------------------------------------
# 4. Populate Exact Edges & Preserve Both Weight Structures
# ---------------------------------------------------------
for edge_type in physio_data.edge_types:
    p_estore = physio_data[edge_type]
    for key, val in p_estore.items():
        master_graph[edge_type][key] = val

grouped_edges = {}
grouped_attrs = {}

for edge_type in cam_hetero.edge_types:
    src_nt, rel, dst_nt = edge_type
    c_estore = cam_hetero[edge_type]
    e_index = c_estore.edge_index

    tensor_keys = [
        k for k, v in c_estore.items()
        if k != 'edge_index' and torch.is_tensor(v) and v.size(0) == e_index.size(1)
    ]

    for e_i in range(e_index.size(1)):
        u_old, v_old = int(e_index[0, e_i]), int(e_index[1, e_i])
        new_src_nt, u_new = cam_node_map[(src_nt, u_old)]
        new_dst_nt, v_new = cam_node_map[(dst_nt, v_old)]

        if new_src_nt == new_dst_nt and u_new == v_new:
            continue

        new_rel = (new_src_nt, rel, new_dst_nt)
        grouped_edges.setdefault(new_rel, []).append([u_new, v_new])

        for k in tensor_keys:
            grouped_attrs.setdefault((new_rel, k), []).append(c_estore[k][e_i])

for new_rel, pairs in grouped_edges.items():
    master_graph[new_rel].edge_index = torch.tensor(pairs, dtype=torch.long).t().contiguous()
    for (r_key, attr_name), vals in grouped_attrs.items():
        if r_key == new_rel:
            master_graph[new_rel][attr_name] = torch.stack(vals)

# ---------------------------------------------------------
# 5. Let Natural Topology Dictate the GNN via to_hetero()
# ---------------------------------------------------------
class NaturalFlowGNN(nn.Module):
    def __init__(self, hidden_channels: int = 32, num_layers: int = 2):
        super().__init__()
        self.layers = nn.ModuleList([
            GraphConv((-1, -1), hidden_channels) for _ in range(num_layers)
        ])

    def forward(self, x, edge_index, edge_weight=None):
        for conv in self.layers:
            x = F.silu(conv(x, edge_index, edge_weight=edge_weight))
        return x

def extract_natural_edge_flows(graph: HeteroData):
    edge_weight_dict = {}
    for et in graph.edge_types:
        store = graph[et]
        if hasattr(store, 'edge_weight') and store.edge_weight is not None:
            edge_weight_dict[et] = store.edge_weight.view(-1)
        elif hasattr(store, 'edge_attr') and store.edge_attr is not None:
            attr = store.edge_attr
            edge_weight_dict[et] = attr.view(-1) if attr.numel() == store.edge_index.size(1) else attr.mean(dim=-1)
    return edge_weight_dict

# Build GNN automatically from the exact merged metadata
base_gnn = NaturalFlowGNN(hidden_channels=32, num_layers=2)
model = to_hetero(base_gnn, master_graph.metadata(), aggr='sum')

# Execute forward pass driven strictly by existing slopes & passageways
edge_flows = extract_natural_edge_flows(master_graph)
node_embeddings = model(master_graph.x_dict, master_graph.edge_index_dict, edge_weight=edge_flows)

print("\n✅ Forward pass complete! Output embedding shapes per node type:")
for nt, emb in node_embeddings.items():
    print(f"  {nt}: {tuple(emb.shape)}")

# ---------------------------------------------------------
# 6. Visualize the Unified Slope & Passageway Topology
# ---------------------------------------------------------
G = nx.DiGraph()

for p_type in physio_types:
    G.add_node(f"{p_type}:0", domain="Physiological", label=p_type)

for cam_nt in cam_hetero.node_types:
    if cam_nt in master_graph.node_types:
        for idx, name in enumerate(master_graph[cam_nt].names):
            G.add_node(f"{cam_nt}:{idx}", domain=f"CAM:{cam_nt}", label=name)

physio_edge_set = set(physio_data.edge_types)
for et in master_graph.edge_types:
    src_t, rel, dst_t = et
    e_idx = master_graph[et].edge_index
    kind = "physics" if et in physio_edge_set else "cam"
    for i in range(e_idx.size(1)):
        G.add_edge(f"{src_t}:{int(e_idx[0, i])}", f"{dst_t}:{int(e_idx[1, i])}", kind=kind)

pos = nx.spring_layout(G, k=0.45, iterations=120, seed=42)
plt.figure(figsize=(16, 12))

node_styles = {
    "Physiological": ("#ff7f0e", "s", 900),
    "CAM:compound":  ("#1f77b4", "o", 380),
    "CAM:process":   ("#2ca02c", "d", 480),
}

for domain, (color, shape, size) in node_styles.items():
    nodelist = [n for n, d in G.nodes(data=True) if d["domain"] == domain]
    if nodelist:
        nx.draw_networkx_nodes(G, pos, nodelist=nodelist, node_color=color, node_shape=shape, node_size=size, label=domain)

nx.draw_networkx_edges(
    G, pos,
    edgelist=[(u, v) for u, v, d in G.edges(data=True) if d["kind"] == "physics"],
    edge_color="#ff7f0e", width=2.2, label="Physics Slope Edge (Dynamic)"
)
nx.draw_networkx_edges(
    G, pos,
    edgelist=[(u, v) for u, v, d in G.edges(data=True) if d["kind"] == "cam"],
    edge_color="#1f77b4", width=1.2, alpha=0.75, label="CAM Passageway Edge (Schematic)"
)

nx.draw_networkx_labels(G, pos, labels=nx.get_node_attributes(G, 'label'), font_size=8, font_weight="bold")
plt.title("Merged Physiological & CAM Hetero-Topologies (Topology-Driven GNN)", fontsize=14)
plt.legend(scatterpoints=1)
plt.axis("off")
plt.tight_layout()
plt.show()
