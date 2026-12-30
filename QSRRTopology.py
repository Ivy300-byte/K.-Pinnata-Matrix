import re, cv2, torch, networkx as nx, matplotlib.pyplot as plt
from torch_geometric.data import HeteroData

# 1. OCR SCHEMA EXTRACTION (QGeoGNN Fig. 2a & 2b)
def extract_qgeognn_schema(image_path: str) -> dict:
    img = cv2.imread(image_path)
    try:
        import easyocr
        text = " ".join(easyocr.Reader(["en"], gpu=torch.cuda.is_available()).readtext(img, detail=0))
    except ImportError:
        import pytesseract
        text = pytesseract.image_to_string(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))

    match = lambda items: [i for i in items if re.search(re.escape(i), text, re.I)] or items
    return {
        "atom_feats": match(["Atomic number", "Explicit valence", "Formal charge", "Implicit valence",
                             "Hybridization", "Aromaticity", "Degree", "Connected hydrogens", "Chiral tag"]),
        "bond_feats": match(["Bond direction", "Bond type", "Whether in the ring or not"]),
        "graph_h":    match(["Bond length", "Bond angle"]),
        "desc_5":     match(["TPSA", "RPSA", "RASA", "MEDC", "MATS"]),
        "exp":        match(["Proportion"]),
        "outputs":    match(["y90", "ypred", "y10"]),
    }

# 2. MORDRED ABSTRACT ENCODING -> PROPERTY HUB TOPOLOGY (Szucs et al., Sec. 2.3)
# Abstract numerical encodings of molecular structure mapped to macroscopic RPLC properties
MORDRED_FAMILIES = [
    ("functional_group",  "nAcid, nBase",                                  "Acidic/basic group counts"),
    ("physicochemical",   "SLogP, FilterItLogS, RASA",                     "Wildman-Crippen logP & aqueous solubility"),
    ("atom_type",         "AMID_N, AMID_h, NaaN, NssO",                    "Atomic/substructural environments (e.g., aromatic aaN)"),
    ("autocorrelation",   "AATSC, ATSC, MATS, GATS",                       "Atomic property distribution across molecular graph"),
    ("surface_area",      "PEOE_VSA, EState_VSA, TPSA, RPSA",              "Surface contributions by partial charge / E-state"),
    ("bcut_eigenvalue",   "BCUT (Z, charge, polarizability)",              "Burden matrix eigenvalues weighted by atomic props"),
    ("ring_chi_topology", "n6aHRing, n10FaRing, nSpiro, nBondsT, Xc-4dv, MEDC", "Ring systems, branching & graph connectivity"),
]
HUBS = ["Hydrophobicity_Solubility", "Ionization_State", "Polarity_Electronic", "Steric_Ring_Topology"]

# Directed message-passing routes: (mordred_family_idx, property_hub_idx)
FAM_TO_HUB = [
    (0, 1),          # functional_group  -> Ionization_State
    (1, 0),          # physicochemical   -> Hydrophobicity_Solubility
    (2, 1), (2, 2),  # atom_type         -> Ionization_State & Polarity_Electronic
    (3, 2),          # autocorrelation   -> Polarity_Electronic
    (4, 2),          # surface_area      -> Polarity_Electronic
    (5, 2), (5, 3),  # bcut_eigenvalue   -> Polarity_Electronic & Steric_Ring_Topology
    (6, 3),          # ring_chi_topology -> Steric_Ring_Topology
]
# Graph H explicit descriptors -> Mordred families: RASA(1), MATS(3), TPSA/RPSA(4), MEDC(6)
GH_TO_FAM = [(0, 1), (0, 3), (0, 4), (0, 6)]

# 3. PYTORCH GEOMETRIC HETERODATA TOPOLOGICAL SCHEMA
def build_hetero_schema(schema: dict) -> HeteroData:
    data = HeteroData()
    data["atom"].x           = torch.arange(len(schema["atom_feats"])).unsqueeze(1).float()
    data["bond_node"].x      = torch.zeros((1, 1))
    data["mordred_family"].x = torch.arange(len(MORDRED_FAMILIES)).unsqueeze(1).float()
    data["property_hub"].x   = torch.arange(len(HUBS)).unsqueeze(1).float()
    data["exp_setting"].x    = torch.zeros((1, 2))  # [Proportion, Mobile_Phase_pH]
    data["readout"].x        = torch.zeros((1, len(schema["outputs"])))

    # Attach semantic metadata (abstract structural encoding descriptions)
    data["mordred_family"].names         = [f[0] for f in MORDRED_FAMILIES]
    data["mordred_family"].descriptors   = [f[1] for f in MORDRED_FAMILIES]
    data["mordred_family"].encoding_role = [f[2] for f in MORDRED_FAMILIES]
    data["property_hub"].names           = HUBS

    # Intra-graph & QGeoGNN bridge edges
    z = torch.tensor([[0], [0]], dtype=torch.long)
    data["atom", "bond", "atom"].edge_index                 = z
    data["bond_node", "bond_angle", "bond_node"].edge_index = z
    data["bond_node", "updates_edge", "atom"].edge_index    = z

    # Information flow: Graph G/H -> Mordred Families -> Property Hubs -> Exp Settings & Readout
    f_idx, h_idx = torch.arange(len(MORDRED_FAMILIES)), torch.arange(len(HUBS))
    data["bond_node", "supplies_3d_desc", "mordred_family"].edge_index   = torch.tensor(list(zip(*GH_TO_FAM)))
    data["atom", "encodes_structure", "mordred_family"].edge_index       = torch.stack([torch.zeros_like(f_idx), f_idx])
    data["mordred_family", "aggregates_to", "property_hub"].edge_index   = torch.tensor(list(zip(*FAM_TO_HUB)))
    data["property_hub", "modulated_by", "exp_setting"].edge_index       = torch.stack([h_idx, torch.zeros_like(h_idx)])

    data["atom", "pools_to", "readout"].edge_index          = z
    data["property_hub", "informs", "readout"].edge_index   = torch.stack([h_idx, torch.zeros_like(h_idx)])
    data["exp_setting", "conditions", "readout"].edge_index = z
    return data

# 4. NETWORKX TOPOLOGICAL LAYOUT
def plot_topology(save_path: str = "heterognn_topology.png"):
    G = nx.DiGraph()
    fam_nodes = [(f"Fam_{name}", f"{name.replace('_', ' ').title()}\n[{desc}]") for name, desc, _ in MORDRED_FAMILIES]
    layers = [
        (0, [("Graph_G", "Graph G\n(Atom–Bond)"), ("Graph_H", "Graph H\n(Bond–Angle)")]),
        (1, fam_nodes),
        (2, [(f"Hub_{h}", h.replace("_", "\n")) for h in HUBS] + [("Exp_Cond", "Exp Settings\n(Proportion, pH)")]),
        (3, [("Readout", "Quantile Head\n[y10, ypred, y90]")])
    ]
    for lyr, items in layers:
        for nid, lbl in items:
            G.add_node(nid, layer=lyr, label=lbl)

    fam_names = [f[0] for f in MORDRED_FAMILIES]
    edges = [
        ("Graph_H", "Graph_G", "updates"),
        *[("Graph_G", f"Fam_{n}", "encodes") for n in fam_names],
        ("Graph_H", "Fam_physicochemical", "RASA"), ("Graph_H", "Fam_autocorrelation", "MATS"),
        ("Graph_H", "Fam_surface_area", "TPSA/RPSA"), ("Graph_H", "Fam_ring_chi_topology", "MEDC"),
        *[(f"Fam_{fam_names[u]}", f"Hub_{HUBS[v]}", "maps_to") for u, v in FAM_TO_HUB],
        *[(f"Hub_{h}", "Exp_Cond", "pH/eluent") for h in HUBS],
        ("Graph_G", "Readout", "pools"), ("Exp_Cond", "Readout", "conditions"),
        *[(f"Hub_{h}", "Readout", "informs") for h in HUBS]
    ]
    for u, v, rel in edges:
        G.add_edge(u, v, relation=rel)

    pos = nx.multipartite_layout(G, subset_key="layer", align="vertical", scale=2.5)
    plt.figure(figsize=(18, 10))
    nx.draw(G, pos, with_labels=True, labels=nx.get_node_attributes(G, "label"),
            node_size=3200, node_color="#F1F3F4", edgecolors="#1A73E8", font_size=7, font_weight="bold", arrows=True)
    nx.draw_networkx_edge_labels(G, pos, edge_labels=nx.get_edge_attributes(G, "relation"), font_size=6.5, font_color="#D93025")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

if __name__ == "__main__":
    schema = extract_qgeognn_schema("/kaggle/input/datasets/ifeeumeh/figure2/IMG_2024.jpeg")
    hetero = build_hetero_schema(schema)
    print(hetero)

    # Save the HeteroData topological schema to disk
    pt_save_path = "/kaggle/working/topology.pt"
    torch.save(hetero, pt_save_path)
    print(f"Saved HeteroData topology to {pt_save_path}")

    # Plot and save the NetworkX diagram
    plot_topology("/kaggle/working/heterognn_topology.png")
