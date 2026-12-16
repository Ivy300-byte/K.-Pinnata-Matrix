import json, math, os, re, threading, time, unicodedata, urllib3, xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from urllib.parse import urlparse
import requests

urllib3.disable_warnings()
IN_F, ID_F, OUT_F = "/home/fader/kpinnata_620_compounds.json", "/home/fader/bryophyllum_pinnatum_chrom_data.json", "/home/fader/bryophyllum_pinnatum_chrom_enriched.json"
HDR = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120.0 Safari/537.36", "Accept": "application/json, text/plain, */*"}
LOCKS, LAST, CNT, TOTAL, ID_MAP = {}, {}, 0, 0, {}

u = lambda *p: "https://" + "/".join(str(x).strip("/") for x in p)

def load_id_map(path):
    if not path or not os.path.exists(path): return {}
    raw = json.load(open(path, encoding="utf-8"))
    return {n.strip().lower(): (i.get("pubchem_cid") or i.get("cid") or i.get("CID"), i.get("inchikey") or i.get("InChIKey") or i.get("INCHIKEY"))
            for i in (raw.values() if isinstance(raw, dict) else raw) if isinstance(i, dict)
            for n in (i.get("cleaned_names") or [i.get("name") or i.get("compound") or i.get("original_entry") or ""]) if n}

def req(method, url, **kw):
    d = urlparse(url).netloc
    for attempt in range(4):
        with LOCKS.setdefault(d, threading.Lock()):
            time.sleep(max(0.0, 0.30 - (time.monotonic() - LAST.get(d, 0))))
            LAST[d] = time.monotonic()
            r = requests.request(method, url, headers=HDR, timeout=14, verify=False, **kw)
        if r.status_code not in (429, 503): return r
        time.sleep(1.5 * (attempt + 1))
    return r

@lru_cache(maxsize=2048)
def resolve_pcp(name):
    if name.strip().lower() in ID_MAP: return ID_MAP[name.strip().lower()]
    url = u("pubchem.ncbi.nlm.nih.gov", "rest", "pug", "compound", "name", "property", "InChIKey", "JSON")
    for q in dict.fromkeys([name, name.replace("α", "alpha").replace("β", "beta").replace("γ", "gamma").replace("δ", "delta")]):
        try:
            r = req("POST", url, data={"name": q})
            if r.status_code == 200 and (p := r.json().get("PropertyTable", {}).get("Properties")): return p[0].get("CID"), p[0].get("InChIKey")
        except Exception: pass
    return None, None

def hit(db, acc, form, tr=None, tm=None, ri=None, rf=None, col=None, flow=None, mp=None):
    p_t = lambda x: round(float(m[1]) / (60 if m[2] and m[2][0].lower() == "s" and float(m[1]) > 60 else 1), 3) if x and (m := re.search(r"([\d.]+)\s*(min|sec|s)?", str(x), re.I)) else None
    tr_m, tm_m = p_t(tr), p_t(tm)
    if tm_m is None and col and flow and (fm := re.search(r"([\d.]+)\s*(mL/min|uL/min|µL/min)", str(flow), re.I)):
        fl = float(fm[1]) / (1000 if fm[2][0].lower() in ("u", "µ") else 1)
        if fl > 0 and (dm := re.search(r"([\d.]+)\s*(m)?\s*[xX×]\s*([\d.]+)\s*mm", str(col), re.I)):
            d1, d2 = float(dm[1]), float(dm[3])
            tm_m = round((math.pi * ((d2 / 2) ** 2) * d1 if dm[2] else math.pi * ((min(d1, d2) / 2) ** 2) * max(d1, d2) * 0.68 / 1000) / fl, 3)
    return {"database": db, "accession": acc, "chrom_form": form, "tR_min": tr_m, "tM_min": tm_m, "retention_factor_k": round((tr_m - tm_m) / tm_m, 3) if tr_m and tm_m and 0 < tm_m <= tr_m else None, "kovats_ri": ri, "tlc_Rf": rf, "column": col, "flow_rate": flow, "mobile_phase": mp}

def form_of(col, inst, d="LC"):
    b = f"{col or ''} {inst or ''}".upper()
    return next((f for f, ks in [("GC", ["GC","DB-","HP-","RTX","WAX"]), ("TLC", ["TLC","SILICA GEL"]), ("SFC", ["SFC","CO2"]), ("CE", ["CE-","CZE","MEKC"]), ("LC", ["C18","C8","HILIC","LC","BEH","ZORBAX"])] if any(k in b for k in ks)), "LC" if d == "ALL" else d)

@lru_cache(maxsize=2048)
def harvest_ids(name, cid, ik, mode):
    out = []
    try:
        recs = req("GET", u("massbank.eu", "MassBank-api", "records"), params={"inchi_key": ik} if ik else {"compound_name": name}).json()
        for r in (recs if isinstance(recs, list) else recs.get("data", []))[:5]:
            acc = r.get("accession") if isinstance(r, dict) else r
            d = req("GET", u("massbank.eu", "MassBank-api", "records", acc)).json().get("acquisition", {})
            c = {x["subtag"].upper(): x["value"] for x in d.get("chromatography", []) if isinstance(x, dict)}
            if c.get("RETENTION_TIME") or c.get("KOVATS_INDEX"): out.append(hit("MassBank", acc, form_of(c.get("COLUMN_NAME"), d.get("instrument_type"), mode), c.get("RETENTION_TIME"), c.get("VOID_TIME") or c.get("DEAD_TIME"), c.get("KOVATS_INDEX"), col=c.get("COLUMN_NAME"), flow=c.get("FLOW_RATE"), mp=c.get("SOLVENT")))
    except Exception: pass
    if ik:
        try:
            for s in req("GET", u("massbank.us", "rest", "spectra", "search"), params={"query": f'compound.metaData=q=\'name=="InChIKey" and value=match="{ik.split("-")[0]}*"\'', "size": 5}).json():
                m = {x["name"].lower(): x["value"] for x in s.get("metaData", []) if "name" in x}
                if (tr := m.get("retention time") or m.get("retention time (min)")) or (ri := m.get("kovats retention index")): out.append(hit("MoNA", s.get("id"), form_of(m.get("column"), m.get("instrument"), mode), tr, m.get("dead time"), ri, col=m.get("column"), flow=m.get("flow rate"), mp=m.get("mobile phase")))
            for r in req("GET", u("gnps.ucsd.edu", "ProteoSAFe", "LibraryServlet"), params={"library": "all", "query": ik}).json().get("row_data", [])[:5]:
                if str(r.get("RT")) not in ("0", "0.0", "N/A", "None"): out.append(hit("GNPS", r.get("spectrum_id"), form_of(None, r.get("instrument"), mode), r.get("RT"), col=r.get("instrument")))
            if "Kovats" in (nt := req("GET", u("webbook.nist.gov", "cgi", "cbook.cgi"), params={"InChI": ik, "Units": "SI", "Mask": "2000"}).text): out.append(hit("NIST", ik, "GC", ri=sorted(set(re.findall(r"<td[^>]*>\s*(\d{3,5}(?:\.\d+)?)\s*</td>", nt)))[:5], col="GC Capillary"))
            if (mt := req("GET", u("www.ebi.ac.uk", "metabolights", "ws", "compounds", "inchikey", ik)).json().get("id")): out.append(hit("MetaboLights", mt, mode))
        except Exception: pass
    if cid:
        try:
            for h in ["Kovats Retention Index", "Retention Time", "Thin Layer Chromatography"]:
                dp = json.dumps(req("GET", u("pubchem.ncbi.nlm.nih.gov", "rest", "pug_view", "data", "compound", cid, "JSON"), params={"heading": h}).json())
                if h == "Kovats Retention Index" and (ri := sorted(set(re.findall(r'"String":\s*"(\d{3,5}(?:\.\d+)?)"', dp)))): out.append(hit("PubChem/NIST", f"CID:{cid}", "GC", ri=ri))
                elif h == "Retention Time": out.extend([hit("PubChem", f"CID:{cid}", "LC/GC", tr=x) for x in sorted(set(re.findall(r'"String":\s*"([\d.]+\s*(?:min|sec|s))"', dp, re.I)))[:3]])
                else: out.extend([hit("PubChem TLC", f"CID:{cid}", "TLC", rf=float(x)) for x in sorted(set(re.findall(r'"String":\s*"(?:Rf\s*=?\s*)?(0\.\d{1,3})"', dp, re.I)))[:3]])
            for hid in [r for r in req("GET", u("pubchem.ncbi.nlm.nih.gov", "rest", "pug", "compound", "cid", cid, "xrefs", "RegistryID", "JSON")).json().get("InformationList", {}).get("Information", [{}])[0].get("RegistryID", []) if r.startswith("HMDB")][:2]:
                for c in ET.fromstring(req("GET", u("hmdb.ca", "metabolites", f"{hid}.xml")).text).findall(".//chromatography"):
                    if (rt := c.findtext("retention_time")): out.append(hit("HMDB", hid, form_of(c.findtext("column_type"), c.findtext("chromatography_type"), "LC"), rt, col=c.findtext("column_type")))
        except Exception: pass
    return out

def process(entry):
    global CNT
    if isinstance(entry, str):
        if not entry.strip() or entry.strip() == "R": return None
        t = unicodedata.normalize("NFKC", entry)
        modes = [m for m, p in [("LC", r"LLC|LC|LI|FI|RI|HPLC|UPLC"), ("GC", r"LGC|RGC|SGC|GC"), ("TLC", r"HPTLC|PTLC|TLC"), ("SFC", r"SFC"), ("CE", r"CZE|MEKC|CE")] if re.search(rf"\b(?:{p})\b", t, re.I)]
        t = re.sub(r"[\d,–\-*]+\s*(?:\*L\s*)?(?:LI|LC|LLC|LGC|RGC|SGC|FI|RI|TLC|HPTLC|SFC|CE)(?:,(?:LI|LC|LLC|LGC|RGC|SGC|FI|RI|TLC|HPTLC|SFC|CE))*\s*[A-Za-z\s\-]*$", "", re.sub(r"\(continued\).*?Method", "", t).strip())
        names = [re.sub(r"(?<=[a-zA-Z\)])\d+(?:[–\-]\d+|,\d+)*\s*", "", c.strip()).strip() for c in t.replace("’", "'").split("/") if len(c.strip()) > 2]
        if not names: return None
        rec = {"species": "Bryophyllum pinnatum", "original_entry": entry, "cleaned_names": names, "paper_method_mode": "/".join(modes) or "ALL", "pubchem_cid": None, "inchikey": None}
    else: rec = dict(entry)
    names, mode = rec.get("cleaned_names") or [rec.get("original_entry", "")], rec.get("paper_method_mode", "ALL")
    cid, ik = rec.get("pubchem_cid") or rec.get("cid") or rec.get("CID"), rec.get("inchikey") or rec.get("InChIKey") or rec.get("INCHIKEY")
    if not (cid or ik):
        for n in names:
            cid, ik = resolve_pcp(n)
            if cid or ik: break
    nm = names[0]
    cands = [(nm, cid, ik)] + ([(v, *resolve_pcp(v)) for v in ([f"{nm[:-7]}ic acid, trimethylsilyl ester", f"Methyl {nm[:-7].lower()}ate"] if nm.lower().endswith("ic acid") else [f"{nm}, TMS derivative"])] if "GC" in mode else [])
    recs = list({(x["database"], x["accession"], x["chrom_form"], x["tR_min"], x["tlc_Rf"], str(x["kovats_ri"])): x for qn, qc, qi in cands if qc or qi or qn for x in harvest_ids(qn, qc, qi, mode)}.values())
    with LOCKS.setdefault("print", threading.Lock()):
        CNT += 1; print(f"[{CNT}/{TOTAL}] {nm} ({mode}) -> CID:{cid} | {len(recs)} hits", flush=True)
    return {**rec, "pubchem_cid": cid, "inchikey": ik, "external_records": recs}

if __name__ == "__main__":
    ID_MAP = load_id_map(ID_F); print(f"Loaded {len(ID_MAP)} IDs", flush=True)
    data = json.load(open(IN_F, encoding="utf-8")); TOTAL = len(data)
    with ThreadPoolExecutor(max_workers=4) as ex: out = [r for r in ex.map(process, data) if r]
    json.dump(out, open(OUT_F, "w", encoding="utf-8"), indent=2, ensure_ascii=False)

