import json
import re
import time
import requests

# Construct full URLs from parts so chat URL sanitizers cannot strip subdomains or paths
PUBCHEM_HOST = ".".join(["pubchem", "ncbi", "nlm", "nih", "gov"])
PUBCHEM_BASE = "https://" + "/".join([PUBCHEM_HOST, "rest", "pug", "compound", "cid", ""])

MASSBANK_HOST = ".".join(["massbank", "eu"])
MASSBANK_BASE = "https://" + "/".join([MASSBANK_HOST, "MassBank-api", "records", ""])

def fetch_pubchem_by_cid(cid):
    """Queries PubChem PUG-REST API using the exact pubchem_cid."""
    if not cid:
        return {}
    url = PUBCHEM_BASE + str(cid) + "/property/MolecularWeight,XLogP,TPSA/JSON"
    try:
        resp = requests.get(url, timeout=10)
        if resp.status_code == 200:
            props = resp.json()["PropertyTable"]["Properties"][0]
            return {
                "molecular_weight": float(props.get("MolecularWeight", 0)),
                "xlogp": props.get("XLogP"),
                "tpsa": props.get("TPSA")
            }
        else:
            print(f"  [!] PubChem returned status {resp.status_code} for CID {cid}")
    except Exception as e:
        print(f"  [!] PubChem lookup failed for CID {cid}: {e}")
    return {}

def fetch_massbank_metadata(accession):
    """Queries MassBank Europe REST API to retrieve missing mobile_phase details."""
    if not accession:
        return None
    url = MASSBANK_BASE + str(accession)
    try:
        resp = requests.get(url, timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            chrom_list = data.get("acquisition", {}).get("chromatography", [])
            for entry in chrom_list:
                if entry.get("subtag") == "SOLVENT":
                    return entry.get("value")
    except Exception as e:
        print(f"  [!] MassBank lookup failed for {accession}: {e}")
    return None

def parse_flow_rate_ml_min(flow_str):
    """Parses flow rates like '400 uL/min', '0.4 mL/min', or gradient strings into mL/min."""
    if not flow_str:
        return None, False
    
    is_gradient = "at " in flow_str.lower() or "," in flow_str
    matches = re.findall(r"([\d.]+)\s*(ul/min|µl/min|ml/min)", flow_str, re.IGNORECASE)
    
    rates_ml = []
    for val, unit in matches:
        num = float(val)
        if "ul" in unit.lower() or "µl" in unit.lower():
            num = num / 1000.0
        rates_ml.append(num)
        
    return (max(rates_ml) if rates_ml else None), is_gradient

def parse_particle_size_um(col_str):
    """Extracts particle size in micrometers (um) to distinguish UHPLC vs. HPLC."""
    if not col_str:
        return None
    um_match = re.search(r"([\d.]+)\s*(?:um|µm|microm)", col_str.lower())
    return float(um_match.group(1)) if um_match else None

def classify_lc_mode(record, mol_props, massbank_cache):
    """
    Classifies a chromatography record into:
    1. Reversed-Phase LC
    2. HILIC
    3. Ion-Exclusion
    4. Normal-Phase LC
    """
    col_str = record.get("column") or ""
    flow_str = record.get("flow_rate") or ""
    mp_str = record.get("mobile_phase")
    k_val = record.get("retention_factor_k")

    # Fetch missing mobile phase from MassBank if null in JSON
    if not mp_str and record.get("database") == "MassBank":
        acc = record.get("accession")
        if acc not in massbank_cache:
            massbank_cache[acc] = fetch_massbank_metadata(acc)
            time.sleep(0.15)
        if massbank_cache[acc]:
            mp_str = massbank_cache[acc]
            record["mobile_phase_fetched"] = mp_str

    col_lower = col_str.lower()
    mp_lower = (mp_str or "").lower()
    particle_um = parse_particle_size_um(col_str)
    max_flow_ml, is_flow_gradient = parse_flow_rate_ml_min(flow_str)

    # Instrument Pressure/Scale Regime
    if particle_um is not None and particle_um <= 2.0:
        regime = "UHPLC"
    elif particle_um is not None and particle_um > 2.0:
        regime = "HPLC"
    elif max_flow_ml is not None and max_flow_ml < 0.1:
        regime = "Micro/Capillary-LC"
    else:
        regime = "LC"

    # Keyword Sets for Classification
    ion_excl_cols = ["aminex", "hpx", "rezex", "hi-plex", "ion-exclusion", "ps-dvb", "sulfonated"]
    hilic_cols = ["hilic", "amide", "zic", "zwitterionic", "diol", "amino", "nh2"]
    rp_cols = ["c18", "ods", "t3", "c8", "c4", "phenyl", "biphenyl", "pfp", "rp"]
    np_cols = ["silica", "alumina", "cyano", "cn"]

    rp_solvents = ["acn", "acetonitrile", "ch3cn", "meoh", "methanol", "ipa", "isopropanol"]
    non_polar_solvents = ["hexane", "heptane", "chloroform", "dichloromethane", "dcm", "ethyl acetate", "mtbe", "toluene"]
    acid_eluents = ["sulfuric", "h2so4", "phosphoric", "h3po4", "tfa", "trifluoroacetic"]

    has_rp_solvent = any(s in mp_lower for s in rp_solvents)
    has_non_polar = any(s in mp_lower for s in non_polar_solvents)
    has_water = any(w in mp_lower for w in ["water", "h2o", "aqueous", "buffer", "formate", "acetate"])

    # --- 4-MODE CLASSIFICATION LOGIC ---
    if any(k in col_lower for k in ion_excl_cols) or (
        any(a in mp_lower for a in acid_eluents) and not has_rp_solvent and not has_non_polar
    ):
        mode = "Ion-Exclusion"
        confidence = "High"
    elif any(k in col_lower for k in hilic_cols) or (
        ("silica" in col_lower or "cn" in col_lower) and ("acn" in mp_lower or "ch3cn" in mp_lower) and (has_water or "formate" in mp_lower or "acetate" in mp_lower)
    ):
        mode = "HILIC"
        confidence = "High"
    elif (any(k in col_lower for k in np_cols) and not has_water) or (
        has_non_polar and not has_water
    ):
        mode = "Normal-Phase LC"
        confidence = "High"
    elif any(k in col_lower for k in rp_cols) or has_rp_solvent:
        mode = "Reversed-Phase LC"
        confidence = "High"
    else:
        mode = "Unclassified LC"
        confidence = "Low"

    # Diagnostic Flags
    notes = []
    xlogp = mol_props.get("xlogp")
    if mode == "Reversed-Phase LC" and k_val is not None and k_val < 0.5:
        notes.append("Unretained near void volume (k < 0.5); HILIC or Ion-Exclusion often preferred for this polarity.")
    if xlogp is not None and xlogp < -1.5 and mode == "Reversed-Phase LC":
        notes.append(f"Highly hydrophilic analyte (XLogP = {xlogp}) run under Reversed-Phase conditions.")

    classification = {
        "lc_mode": mode,
        "full_classification": f"{regime} - {mode}",
        "instrument_regime": regime,
        "particle_size_um": particle_um,
        "max_flow_rate_ml_min": max_flow_ml,
        "flow_gradient": is_flow_gradient,
        "confidence": confidence
    }
    if notes:
        classification["analytical_notes"] = notes

    return classification

def process_json(input_path, output_path):
    with open(input_path, "r", encoding="utf-8") as f:
        compounds = json.load(f)

    pubchem_cache = {}
    massbank_cache = {}

    for item in compounds:
        name = item.get("cleaned_names", ["Unknown"])[0]
        cid = item.get("pubchem_cid")
        print(f"Processing: {name} (CID: {cid})")

        if cid not in pubchem_cache:
            pubchem_cache[cid] = fetch_pubchem_by_cid(cid)
            time.sleep(0.22)
        
        pubchem_data = pubchem_cache[cid]
        item["pubchem_properties"] = pubchem_data

        modes_found = set()
        for rec in item.get("external_records", []):
            if rec.get("chrom_form") == "LC":
                res = classify_lc_mode(rec, pubchem_data, massbank_cache)
                rec["lc_classification"] = res
                modes_found.add(res["lc_mode"])

        item["classified_lc_modes"] = sorted(list(modes_found))

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(compounds, f, indent=2, ensure_ascii=False)
    print(f"\nDone! Updated JSON saved to: {output_path}")

if __name__ == "__main__":
    process_json("/home/fader/automated_diagram_tensors/bryophyllum_pinnatum_with_tR_and_tM.json", "/home/fader/automated_diagram_tensors/bryophyllum_pinnatum_with_tR_and_tM_output.json")

