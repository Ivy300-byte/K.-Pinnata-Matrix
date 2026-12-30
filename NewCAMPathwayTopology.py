import os
import warnings
import easyocr
import numpy as np
from PIL import Image
from sklearn.neighbors import NearestNeighbors
import torch
from torch_geometric.data import Data, HeteroData

# Mute core PyTorch script versioning logs to keep terminal clean
warnings.filterwarnings("ignore", category=FutureWarning)

# ==============================================================================
# 1. CONFIGURATION & PATHS
# ==============================================================================
INPUT_DIR = "/kaggle/input/datasets/ifeeumeh/cam-diagrams"
OUTPUT_DIR = "/kaggle/working/automated_diagram_tensors"
os.makedirs(OUTPUT_DIR, exist_ok=True)

UNIFIED_OUT_PATH = os.path.join(OUTPUT_DIR, "unified_diagram_topology.pt")
HETERO_OUT_PATH = os.path.join(OUTPUT_DIR, "hetero_base_topology.pt")

VALID_EXTENSIONS = (".png", ".jpg", ".jpeg")

# Unified CAM pathway structural tracking signatures
TARGET_KEYWORDS = [
    "coz",
    "oaa",
    "malate",
    "storage",
    "vacuole",
    "chos",
    "pep",
    "pyr _",
    "accoa",
    "citrate",
    "suc",
    "atp (maintenance)",
    "pyr",
    "opo3-2",
    "light",
    "dark",
    "phosphoenolpyruvate (pep)",
    "amp",
    "ppck",
    "hzo",
    "ppdk-rp",
    "atp",
    "ppdk",
    "pepc",
    "c `",
    "pyruvate",
    "oxaloacetate (oaa)",
    "nadh",
    "nadph",
    "nadp-me",
    "ho",
    "mdh",
    "nad+",
    "ho_",
    "nadp+",
    "oh",
    "almt",
    "(s)",
    "malic acid",
    "tdt",
    "gz0",
    "pyr_",
    "ala",
    "tcac",
    "cbbc",
    "2-og+",
    "glu",
    "tp",
    "transport to vein",
    "2-og",
    "asp",
    "citrate-",
]

# ==============================================================================
# 2. BATCH OCR NODE GATHERING
# ==============================================================================
diagram_files = [
    os.path.join(root, f)
    for root, _, files in os.walk(INPUT_DIR)
    for f in files
    if f.lower().endswith(VALID_EXTENSIONS)
]

if not diagram_files:
    print(f"⚠️ Pipeline Alert: No diagrams located in {INPUT_DIR}.")
    raise SystemExit(1)

print(f"Located {len(diagram_files)} raw diagrams. Building unified topology...")
reader = easyocr.Reader(["en"], gpu=torch.cuda.is_available())

master_node_names = []
master_node_coords = []
master_edge_list = []
name_to_global_idx = {}

for img_path in diagram_files:
    file_name = os.path.basename(img_path)
    print(f"Processing Text Layer from: {file_name}")

    try:
        pil_img = Image.open(img_path).convert("L")
        img_matrix = np.array(pil_img, dtype=np.uint8)

        ocr_results = reader.readtext(img_matrix)
        local_nodes = []

        for bbox, raw_text, confidence in ocr_results:
            clean_text = raw_text.strip()

            if len(clean_text) > 1 and confidence > 0.4:
                tl_x, tl_y = bbox[0][0], bbox[0][1]
                br_x, br_y = bbox[2][0], bbox[2][1]

                cx = (tl_x + br_x) / 2.0
                cy = (tl_y + br_y) / 2.0

                if clean_text not in name_to_global_idx:
                    name_to_global_idx[clean_text] = len(master_node_names)
                    master_node_names.append(clean_text)
                    master_node_coords.append([cx, cy])

                local_nodes.append(name_to_global_idx[clean_text])

        # Record diagram layout sequence relationships
        if len(local_nodes) >= 2:
            for idx in range(len(local_nodes) - 1):
                u, v = local_nodes[idx], local_nodes[idx + 1]
                master_edge_list.append([u, v])
                master_edge_list.append([v, u])

    except Exception as e:
        print(f"❌ Error bypass on {file_name}: {e}")
        continue

if not master_node_names:
    print("⚠️ Pipeline Alert: No valid OCR text nodes extracted from diagrams.")
    raise SystemExit(1)

# ==============================================================================
# 3. HOMOGENEOUS TOPOLOGY COMPILATION (KNN + SEQUENTIAL EDGES)
# ==============================================================================
master_data = Data()
master_data.x = torch.tensor(master_node_coords, dtype=torch.float)
master_data.node_names = master_node_names

base_edges = (
    torch.tensor(master_edge_list, dtype=torch.long).t().contiguous()
    if master_edge_list
    else torch.empty((2, 0), dtype=torch.long)
)

coords_np = np.array(master_node_coords)
k_neighbors = min(4, len(coords_np))
knn_src, knn_dst = [], []

if len(coords_np) >= 2:
    nbrs = NearestNeighbors(n_neighbors=k_neighbors, algorithm="auto").fit(
        coords_np
    )
    _, indices = nbrs.kneighbors(coords_np)

    for i in range(len(coords_np)):
        for neighbor_idx in indices[i]:
            if i != neighbor_idx:
                knn_src.extend([i, neighbor_idx])
                knn_dst.extend([neighbor_idx, i])

knn_edges = torch.tensor([knn_src, knn_dst], dtype=torch.long)

if base_edges.shape[1] > 0 and knn_edges.shape[1] > 0:
    master_data.edge_index = torch.cat([base_edges, knn_edges], dim=1)
elif knn_edges.shape[1] > 0:
    master_data.edge_index = knn_edges
else:
    master_data.edge_index = base_edges

if master_data.edge_index.shape[1] > 0:
    master_data.edge_index = torch.unique(master_data.edge_index, dim=1)

torch.save(master_data, UNIFIED_OUT_PATH)
print(f"\n🏆 Master Network Topology Saved to: {UNIFIED_OUT_PATH}")

# ==============================================================================
# 4. HETEROGENEOUS GRAPH CONVERSION (WITH EDGE REMAPPING)
# ==============================================================================
hetero_data = HeteroData()

compound_indices = []
process_indices = []
global_to_local = {}  # Maps global_idx -> (node_type, local_idx)

for idx, name in enumerate(master_data.node_names):
    clean_name = name.lower()
    if any(keyword in clean_name for keyword in TARGET_KEYWORDS):
        global_to_local[idx] = ("process", len(process_indices))
        process_indices.append(idx)
    else:
        global_to_local[idx] = ("compound", len(compound_indices))
        compound_indices.append(idx)

# Assign node features and names
hetero_data["compound"].x = master_data.x[compound_indices]
hetero_data["compound"].names = [
    master_data.node_names[i] for i in compound_indices
]

hetero_data["process"].x = master_data.x[process_indices]
hetero_data["process"].names = [
    master_data.node_names[i] for i in process_indices
]

# Remap global edge_index into typed heterogeneous edges so connections are preserved
typed_edges = {}
if master_data.edge_index.shape[1] > 0:
    src_nodes = master_data.edge_index[0].tolist()
    dst_nodes = master_data.edge_index[1].tolist()

    for u_global, v_global in zip(src_nodes, dst_nodes):
        u_type, u_local = global_to_local[u_global]
        v_type, v_local = global_to_local[v_global]

        edge_triplet = (u_type, "interacts", v_type)
        if edge_triplet not in typed_edges:
            typed_edges[edge_triplet] = [[], []]

        typed_edges[edge_triplet][0].append(u_local)
        typed_edges[edge_triplet][1].append(v_local)

for edge_triplet, (src_list, dst_list) in typed_edges.items():
    hetero_data[edge_triplet].edge_index = torch.tensor(
        [src_list, dst_list], dtype=torch.long
    )

torch.save(hetero_data, HETERO_OUT_PATH)

# ==============================================================================
# 5. VERIFICATION SUMMARY
# ==============================================================================
print("\n🏆 Converted Multi-Layer Heterogeneous Base Created!")
print(hetero_data)
print(f"Total Unique Global Nodes Recorded: {len(master_data.node_names)}")
print(f"💾 Saved heterogeneous graph directly to: {HETERO_OUT_PATH}")
