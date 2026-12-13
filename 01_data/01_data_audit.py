"""
FLASHNet Data Audit — Burdenko-GBM-Progression
================================================
Run in Jupyter/Kaggle notebook or as a script.
Walks the TCIA directory, inventories every patient's DICOM
modalities, reports what's available for FLASHNet.

Requirements: pip install pydicom pandas tqdm
"""

import os
import json
import warnings
from pathlib import Path
from collections import defaultdict

import pydicom
import pandas as pd
from tqdm.auto import tqdm

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────────────────────
DATA_ROOT = ""  # REQUIRED: folder of the TCIA Burdenko-GBM-Progression download (the folder that contains the patient folders)
OUTPUT_DIR = os.path.dirname(DATA_ROOT)


# ──────────────────────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────────────────────
def safe_get(ds, tag, default="N/A"):
    try:
        val = getattr(ds, tag, default)
        return default if val is None else val
    except Exception:
        return default


def classify_mri(ds):
    desc = str(safe_get(ds, "SeriesDescription", "")).lower()
    proto = str(safe_get(ds, "ProtocolName", "")).lower()
    txt = f"{desc} {proto}"
    if "flair" in txt:
        return "FLAIR"
    if "t2" in txt:
        return "T2"
    if any(k in txt for k in ["t1c", "t1_c", "t1+c", "t1 c", "gd", "gado",
                                "contrast", "post", "ce_t1", "ce-t1", "cet1",
                                "mprage+c", "+c", "with_contrast"]):
        return "T1C"
    if "t1" in txt:
        return "T1"
    return "MR_other"


# ──────────────────────────────────────────────────────────────
# PHASE 1 — discover all files
# ──────────────────────────────────────────────────────────────
def discover_files(data_root):
    data_root = Path(data_root)
    all_files = []
    print("Phase 1/3: Scanning directory tree...")
    for root, dirs, files in os.walk(data_root):
        for f in files:
            if not f.startswith("."):
                all_files.append(os.path.join(root, f))
    print(f"  Found {len(all_files):,} files.\n")
    return all_files


def group_by_patient(all_files, data_root):
    data_root_str = str(Path(data_root))
    patient_files = defaultdict(list)
    for fpath in all_files:
        rel = os.path.relpath(fpath, data_root_str)
        patient_id = rel.split(os.sep)[0]
        patient_files[patient_id].append(fpath)
    return dict(patient_files)


# ──────────────────────────────────────────────────────────────
# PHASE 2 — audit each patient
# ──────────────────────────────────────────────────────────────
def audit_patient(patient_id, file_list):
    rec = {
        "patient_id": patient_id,
        "CT": {"found": False, "n_slices": 0, "info": {}},
        "RTDOSE": {"found": False, "n_files": 0, "info": {}},
        "RTPLAN": {"found": False, "n_files": 0, "info": {}},
        "RTSTRUCT": {"found": False, "n_files": 0, "info": {}},
        "MRI": {"found": False, "sequences": set(), "n_slices": 0},
        "OTHER": {"modalities": set()},
        "total_files": len(file_list),
        "readable": 0,
        "unreadable": 0,
    }

    for fpath in file_list:
        try:
            ds = pydicom.dcmread(fpath, stop_before_pixels=True, force=True)
            rec["readable"] += 1
        except Exception:
            rec["unreadable"] += 1
            continue

        mod = str(safe_get(ds, "Modality", "UNKNOWN")).upper().strip()

        if mod == "CT":
            rec["CT"]["n_slices"] += 1
            if not rec["CT"]["found"]:
                rec["CT"]["found"] = True
                rows = int(safe_get(ds, "Rows", 0))
                cols = int(safe_get(ds, "Columns", 0))
                sp = safe_get(ds, "PixelSpacing", [0, 0])
                th = safe_get(ds, "SliceThickness", 0)
                rec["CT"]["info"] = {
                    "matrix": f"{rows}x{cols}",
                    "pixel_spacing_mm": [round(float(s), 3) for s in sp] if sp != "N/A" else "N/A",
                    "slice_thickness_mm": round(float(th), 3) if th not in ("N/A", 0) else "N/A",
                    "kvp": str(safe_get(ds, "KVP", "N/A")),
                }

        elif mod == "RTDOSE":
            rec["RTDOSE"]["n_files"] += 1
            if not rec["RTDOSE"]["found"]:
                rec["RTDOSE"]["found"] = True
                rows = int(safe_get(ds, "Rows", 0))
                cols = int(safe_get(ds, "Columns", 0))
                nf = int(safe_get(ds, "NumberOfFrames", 0))
                sp = safe_get(ds, "PixelSpacing", [0, 0])
                rec["RTDOSE"]["info"] = {
                    "dose_type": str(safe_get(ds, "DoseType", "N/A")),
                    "dose_units": str(safe_get(ds, "DoseUnits", "N/A")),
                    "summation": str(safe_get(ds, "DoseSummationType", "N/A")),
                    "grid_scaling": str(safe_get(ds, "DoseGridScaling", "N/A")),
                    "grid_size": f"{rows}x{cols}x{nf}",
                    "pixel_spacing_mm": [round(float(s), 3) for s in sp] if sp != "N/A" else "N/A",
                }

        elif mod == "RTPLAN":
            rec["RTPLAN"]["n_files"] += 1
            if not rec["RTPLAN"]["found"]:
                rec["RTPLAN"]["found"] = True
                beam_seq = safe_get(ds, "BeamSequence", [])
                if beam_seq == "N/A":
                    beam_seq = []
                beams = []
                for beam in beam_seq:
                    beams.append({
                        "beam_number": safe_get(beam, "BeamNumber", "N/A"),
                        "beam_name": str(safe_get(beam, "BeamName", "N/A")),
                        "beam_type": str(safe_get(beam, "BeamType", "N/A")),
                        "radiation_type": str(safe_get(beam, "RadiationType", "N/A")),
                        "energy_MV": str(safe_get(beam, "NominalBeamEnergy", "N/A")),
                        "n_control_points": int(safe_get(beam, "NumberOfControlPoints", 0)),
                    })
                n_frac = 0
                frac_seq = safe_get(ds, "FractionGroupSequence", [])
                if frac_seq not in ("N/A", []) and len(frac_seq) > 0:
                    n_frac = int(safe_get(frac_seq[0], "NumberOfFractionsPlanned", 0))
                    ref_b = safe_get(frac_seq[0], "ReferencedBeamSequence", [])
                    if ref_b not in ("N/A", []):
                        for rb in ref_b:
                            bnum = safe_get(rb, "ReferencedBeamNumber", None)
                            mu = safe_get(rb, "BeamMeterset", "N/A")
                            for b in beams:
                                if b["beam_number"] == bnum:
                                    try:
                                        b["meterset_MU"] = round(float(mu), 2)
                                    except (ValueError, TypeError):
                                        b["meterset_MU"] = "N/A"
                rec["RTPLAN"]["info"] = {
                    "plan_label": str(safe_get(ds, "RTPlanLabel", "N/A")),
                    "n_fractions": n_frac,
                    "n_beams": len(beams),
                    "beams": beams,
                }

        elif mod == "RTSTRUCT":
            rec["RTSTRUCT"]["n_files"] += 1
            if not rec["RTSTRUCT"]["found"]:
                rec["RTSTRUCT"]["found"] = True
                roi_seq = safe_get(ds, "StructureSetROISequence", [])
                if roi_seq == "N/A":
                    roi_seq = []
                names = [str(safe_get(r, "ROIName", "N/A")) for r in roi_seq]
                rec["RTSTRUCT"]["info"] = {
                    "n_structures": len(names),
                    "structure_names": names,
                }

        elif mod == "MR":
            rec["MRI"]["found"] = True
            rec["MRI"]["n_slices"] += 1
            rec["MRI"]["sequences"].add(classify_mri(ds))

        else:
            rec["OTHER"]["modalities"].add(mod)

    rec["MRI"]["sequences"] = sorted(rec["MRI"]["sequences"])
    rec["OTHER"]["modalities"] = sorted(rec["OTHER"]["modalities"])
    return rec


# ──────────────────────────────────────────────────────────────
# PHASE 3 — report + save
# ──────────────────────────────────────────────────────────────
def report_and_save(results, output_dir):
    n = len(results)
    counts = {"CT": 0, "RTDOSE": 0, "RTPLAN": 0, "RTSTRUCT": 0, "MRI": 0, "COMPLETE": 0}
    all_structs = defaultdict(int)

    for r in results:
        for m in ["CT", "RTDOSE", "RTPLAN", "RTSTRUCT"]:
            if r[m]["found"]:
                counts[m] += 1
        if r["MRI"]["found"]:
            counts["MRI"] += 1
        if all(r[m]["found"] for m in ["CT", "RTDOSE", "RTPLAN", "RTSTRUCT"]):
            counts["COMPLETE"] += 1
        if r["RTSTRUCT"]["found"]:
            for s in r["RTSTRUCT"]["info"].get("structure_names", []):
                all_structs[s] += 1

    # ── Print ──
    print("\n" + "=" * 70)
    print("  FLASHNet DATA AUDIT — Burdenko-GBM-Progression")
    print("=" * 70)
    print(f"\n  Total patients:               {n}")
    print(f"  With CT:                      {counts['CT']}")
    print(f"  With RTDOSE:                  {counts['RTDOSE']}")
    print(f"  With RTPLAN:                  {counts['RTPLAN']}")
    print(f"  With RTSTRUCT:                {counts['RTSTRUCT']}")
    print(f"  With MRI:                     {counts['MRI']}")
    print(f"  {'─' * 45}")
    print(f"  COMPLETE for FLASHNet:        {counts['COMPLETE']}  (CT+RTDOSE+RTPLAN+RTSTRUCT)")

    missing = [(r["patient_id"], [m for m in ["CT","RTDOSE","RTPLAN","RTSTRUCT"] if not r[m]["found"]])
               for r in results if not all(r[m]["found"] for m in ["CT","RTDOSE","RTPLAN","RTSTRUCT"])]
    if missing:
        print(f"\n  Patients MISSING RT data ({len(missing)}):")
        for pid, ms in missing[:15]:
            print(f"    {pid}: missing {', '.join(ms)}")
        if len(missing) > 15:
            print(f"    ... +{len(missing)-15} more")

    print(f"\n  Structure names ({len(all_structs)} unique):")
    for sname, cnt in sorted(all_structs.items(), key=lambda x: -x[1]):
        bar = "█" * max(1, int(cnt / n * 40))
        print(f"    {sname:<30s}  {cnt:>3d}/{n}  {bar}")

    # Sample metadata from first complete patient
    complete = [r for r in results if all(r[m]["found"] for m in ["CT","RTDOSE","RTPLAN","RTSTRUCT"])]
    if complete:
        s = complete[0]
        print(f"\n  ── Sample CT (patient {s['patient_id']}) ──")
        ci = s["CT"]["info"]
        print(f"    Matrix:     {ci.get('matrix')}  |  Spacing: {ci.get('pixel_spacing_mm')} mm")
        print(f"    Thickness:  {ci.get('slice_thickness_mm')} mm  |  Slices: {s['CT']['n_slices']}  |  kVp: {ci.get('kvp')}")

        print(f"\n  ── Sample RTDOSE ──")
        di = s["RTDOSE"]["info"]
        print(f"    Type: {di.get('dose_type')}  |  Units: {di.get('dose_units')}  |  Summation: {di.get('summation')}")
        print(f"    Grid: {di.get('grid_size')}  |  Spacing: {di.get('pixel_spacing_mm')} mm  |  Scaling: {di.get('grid_scaling')}")

        print(f"\n  ── Sample RTPLAN ──")
        pi = s["RTPLAN"]["info"]
        print(f"    Label: {pi.get('plan_label')}  |  Fractions: {pi.get('n_fractions')}  |  Beams: {pi.get('n_beams')}")
        for i, b in enumerate(pi.get("beams", [])[:5]):
            print(f"      Beam {i+1}: {b.get('beam_name','?')}, {b.get('beam_type','?')}, "
                  f"{b.get('energy_MV','?')} MV, {b.get('n_control_points',0)} CPs, "
                  f"MU={b.get('meterset_MU','N/A')}")

        print(f"\n  ── Sample RTSTRUCT ({s['RTSTRUCT']['info']['n_structures']} structures) ──")
        for name in s["RTSTRUCT"]["info"].get("structure_names", []):
            print(f"      • {name}")

    # MRI breakdown
    mri_pts = [r for r in results if r["MRI"]["found"]]
    if mri_pts:
        seq_c = defaultdict(int)
        for r in mri_pts:
            for sq in r["MRI"]["sequences"]:
                seq_c[sq] += 1
        print(f"\n  ── MRI sequences ({len(mri_pts)} patients) ──")
        for sq, c in sorted(seq_c.items(), key=lambda x: -x[1]):
            print(f"    {sq:<20s}  {c} patients")

    print("\n" + "=" * 70)

    # ── Save JSON ──
    jp = os.path.join(output_dir, "flashnet_audit_results.json")
    with open(jp, "w") as f:
        json.dump({"summary": counts, "structure_names": dict(all_structs), "patients": results},
                  f, indent=2, default=str)
    print(f"  JSON: {jp}")

    # ── Save CSV ──
    cp = os.path.join(output_dir, "flashnet_audit_summary.csv")
    rows = []
    for r in results:
        rows.append({
            "patient_id": r["patient_id"],
            "has_CT": r["CT"]["found"], "CT_slices": r["CT"]["n_slices"],
            "has_RTDOSE": r["RTDOSE"]["found"],
            "dose_grid": r["RTDOSE"]["info"].get("grid_size","") if r["RTDOSE"]["found"] else "",
            "has_RTPLAN": r["RTPLAN"]["found"],
            "n_beams": r["RTPLAN"]["info"].get("n_beams",0) if r["RTPLAN"]["found"] else 0,
            "n_fractions": r["RTPLAN"]["info"].get("n_fractions",0) if r["RTPLAN"]["found"] else 0,
            "has_RTSTRUCT": r["RTSTRUCT"]["found"],
            "n_structures": r["RTSTRUCT"]["info"].get("n_structures",0) if r["RTSTRUCT"]["found"] else 0,
            "has_MRI": r["MRI"]["found"],
            "mri_sequences": ", ".join(r["MRI"]["sequences"]),
            "complete": all(r[m]["found"] for m in ["CT","RTDOSE","RTPLAN","RTSTRUCT"]),
        })
    pd.DataFrame(rows).to_csv(cp, index=False)
    print(f"  CSV:  {cp}")
    print("=" * 70 + "\n")

    return counts


# ──────────────────────────────────────────────────────────────
# RUN
# ──────────────────────────────────────────────────────────────
print(f"\nFLASHNet Data Audit")
print(f"Root: {DATA_ROOT}\n")

all_files = discover_files(DATA_ROOT)
patient_files = group_by_patient(all_files, DATA_ROOT)
print(f"Phase 2/3: {len(patient_files)} patient folders. Reading DICOM headers...\n")

results = []
for pid in tqdm(sorted(patient_files.keys()), desc="Auditing patients", unit="pt"):
    results.append(audit_patient(pid, patient_files[pid]))

print("\nPhase 3/3: Generating report...\n")
counts = report_and_save(results, OUTPUT_DIR)

c = counts["COMPLETE"]
print(f"  {c}/{len(results)} patients complete.")
if c >= 150:
    print(f"  Split: {int(c*0.78)} train / {int(c*0.11)} val / {int(c*0.11)} test\n")
elif c >= 100:
    print(f"  Sufficient with careful splitting.\n")
else:
    print(f"  Check missing modalities above.\n")
