"""
FLASHNet Phase 1A — Data Extraction & Tissue Classification (v3)
=================================================================
Optimized: single directory walk per patient, skips MRI files,
classifies DICOM modalities in one pass, then loads each.

Expected runtime: ~1.5–2 hours for 180 patients on HDD.

Requirements: pip install pydicom numpy scipy pandas tqdm
"""

import os
import re
import json
import warnings
from pathlib import Path
from collections import defaultdict

import numpy as np
from scipy.ndimage import zoom
from scipy.interpolate import RegularGridInterpolator
from tqdm.auto import tqdm

warnings.filterwarnings("ignore")

# Lazy import pydicom once
import pydicom
pydicom.config.INVALID_KEY_BEHAVIOR = "IGNORE"

# ══════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════
DATA_ROOT = ""  # REQUIRED: folder of the TCIA Burdenko-GBM-Progression download (the folder that contains the patient folders)
OUTPUT_DIR = ""  # REQUIRED: output folder written by this script
RESAMPLE_MM = 2.0
HU_MIN, HU_MAX = -1024, 3071

TISSUE_CLASSES = {
    "air": 0, "bone": 1, "csf": 2, "gray_matter": 3, "white_matter": 4,
    "edema": 5, "tumor": 6, "brainstem": 7, "optic_struct": 8,
    "eye": 9, "lens": 10, "other_tissue": 11,
}

TISSUE_PHYSIOLOGY = {
    "air":          (0.0,    0.0,   0.0),
    "bone":         (20.0, 200.0,   1.0),
    "csf":          (40.0,   0.0,   0.0),
    "gray_matter":  (35.0,  60.0,   5.0),
    "white_matter": (25.0, 100.0,   3.0),
    "edema":        (20.0, 120.0,   2.5),
    "tumor":        (8.0,  200.0,   8.0),
    "brainstem":    (30.0,  70.0,   4.5),
    "optic_struct": (30.0,  50.0,   4.0),
    "eye":          (25.0,  80.0,   3.0),
    "lens":         (5.0,  300.0,   0.5),
    "other_tissue": (30.0,  80.0,   4.0),
}


# ══════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════
def safe_get(ds, tag, default=None):
    try:
        val = getattr(ds, tag, default)
        return default if val is None else val
    except Exception:
        return default


# ══════════════════════════════════════════════════════════════
# STRUCTURE NAME HARMONIZATION
# ══════════════════════════════════════════════════════════════
def harmonize_structure_name(raw_name):
    """Map Burdenko structure name variants to canonical labels."""
    name = raw_name.strip().lower()

    if name in ("body", "body volume", "external", "outer contour"):
        return "external"
    if name in ("brain stem", "brainstem", "brain_stem"):
        return "brainstem"
    if name in ("chiasm", "chiasma", "optic_chiasm", "optic chiasm"):
        return "chiasm"
    if name in ("left optic nerve", "opticnerve_l", "optic_nerve_l", "l optic nerve"):
        return "optic_nerve_L"
    if name in ("right optic nerve", "opticnerve_r", "optic_nerve_r", "r optic nerve"):
        return "optic_nerve_R"
    if name in ("left eye", "eye_l", "l eye"):
        return "eye_L"
    if name in ("right eye", "eye_r", "r eye"):
        return "eye_R"
    if name in ("left pupil", "lens_l", "left lens", "l lens"):
        return "lens_L"
    if name in ("right pupil", "lens_r", "right lens", "r lens"):
        return "lens_R"
    if name == "brain":
        return "brain"
    if name == "cochlea":
        return "cochlea"

    # GTV variants: gtv*, tumor*
    if re.match(r"^gtv", name) or name in ("tumor", "tumor2-parietal"):
        return "gtv"
    # CTV variants
    if re.match(r"^ctv", name):
        return "ctv"
    # PTV variants
    if re.match(r"^ptv", name):
        return "ptv"

    # Follow-up contours — skip
    if name.startswith("fu_"):
        return None
    # Boost → ptv
    if name == "boost":
        return "ptv"
    if name == "bones":
        return "bones"

    # Catch-all for names containing gtv/ctv anywhere (e.g. "1_GTV=CTV_...")
    if "gtv" in name:
        return "gtv"
    if "ctv" in name:
        return "ctv"

    if name in ("oar", "critical organ", "n/a", ""):
        return None

    return None


# ══════════════════════════════════════════════════════════════
# SINGLE-PASS DIRECTORY CLASSIFIER
# ══════════════════════════════════════════════════════════════
def classify_patient_files(patient_dir):
    """
    Walk patient directory ONCE. Read only DICOM headers (no pixel data).
    Return dict of file paths grouped by modality.
    Skip MRI files entirely — we don't need them.
    """
    classified = {"CT": [], "RTDOSE": [], "RTPLAN": [], "RTSTRUCT": []}

    for root, _, files in os.walk(patient_dir):
        for fname in files:
            if fname.startswith("."):
                continue
            fpath = os.path.join(root, fname)
            try:
                ds = pydicom.dcmread(fpath, stop_before_pixels=True, force=True)
                mod = str(safe_get(ds, "Modality", "")).upper().strip()
                if mod in classified:
                    classified[mod].append(fpath)
                # Skip MR, REG, and other modalities — not needed
            except Exception:
                continue

    return classified


# ══════════════════════════════════════════════════════════════
# LOADERS (read from pre-classified file lists — no re-walking)
# ══════════════════════════════════════════════════════════════
def load_ct_volume(ct_file_list):
    """Load CT slices from pre-classified file paths."""
    if not ct_file_list:
        return None, None

    # Read all CT slices with pixel data
    slices = []
    for fpath in ct_file_list:
        try:
            ds = pydicom.dcmread(fpath, force=True)
            if hasattr(ds, "ImagePositionPatient") and hasattr(ds, "pixel_array"):
                slices.append(ds)
        except Exception:
            continue

    if len(slices) < 10:
        return None, None

    # Sort by z-position
    slices.sort(key=lambda s: float(s.ImagePositionPatient[2]))

    ref = slices[0]
    rows, cols = int(ref.Rows), int(ref.Columns)
    pixel_spacing = [float(ref.PixelSpacing[0]), float(ref.PixelSpacing[1])]

    z_positions = [float(s.ImagePositionPatient[2]) for s in slices]
    slice_spacing = abs(z_positions[1] - z_positions[0]) if len(z_positions) > 1 else float(safe_get(ref, "SliceThickness", 1.0))

    origin = [float(ref.ImagePositionPatient[0]),
              float(ref.ImagePositionPatient[1]),
              float(ref.ImagePositionPatient[2])]

    volume = np.zeros((len(slices), rows, cols), dtype=np.float32)
    for i, s in enumerate(slices):
        arr = s.pixel_array.astype(np.float32)
        slope = float(safe_get(s, "RescaleSlope", 1.0))
        intercept = float(safe_get(s, "RescaleIntercept", 0.0))
        volume[i] = arr * slope + intercept

    volume = np.clip(volume, HU_MIN, HU_MAX)

    meta = {
        "origin": origin,
        "spacing": [slice_spacing, pixel_spacing[0], pixel_spacing[1]],
        "shape": volume.shape,
    }
    return volume, meta


def load_rtdose(dose_file_list, ct_meta):
    """Load RTDOSE from pre-classified file list, resample to CT grid."""
    for fpath in dose_file_list:
        try:
            ds = pydicom.dcmread(fpath, force=True)
            if not hasattr(ds, "pixel_array"):
                continue

            dose_array = ds.pixel_array.astype(np.float64)
            scaling = float(ds.DoseGridScaling)
            dose_gy = dose_array * scaling

            # Dose geometry
            dose_origin = [float(x) for x in ds.ImagePositionPatient]
            dose_spacing_xy = [float(x) for x in ds.PixelSpacing]
            grid_frame_offset = safe_get(ds, "GridFrameOffsetVector", [0])
            if len(grid_frame_offset) > 1:
                dose_spacing_z = abs(float(grid_frame_offset[1]) - float(grid_frame_offset[0]))
            else:
                dose_spacing_z = ct_meta["spacing"][0]

            # Build dose coordinate arrays
            nz, ny, nx = dose_gy.shape
            dose_x = dose_origin[0] + np.arange(nx) * dose_spacing_xy[1]
            dose_y = dose_origin[1] + np.arange(ny) * dose_spacing_xy[0]
            dose_z = np.array([dose_origin[2] + float(off) for off in grid_frame_offset])

            # Build CT coordinate arrays
            ct_origin = ct_meta["origin"]
            ct_spacing = ct_meta["spacing"]
            ct_shape = ct_meta["shape"]
            ct_z = ct_origin[2] + np.arange(ct_shape[0]) * ct_spacing[0]
            ct_y = ct_origin[1] + np.arange(ct_shape[1]) * ct_spacing[1]
            ct_x = ct_origin[0] + np.arange(ct_shape[2]) * ct_spacing[2]

            # Interpolate dose onto CT grid
            try:
                interp = RegularGridInterpolator(
                    (dose_z, dose_y, dose_x), dose_gy,
                    method="linear", bounds_error=False, fill_value=0.0
                )
                zz, yy, xx = np.meshgrid(ct_z, ct_y, ct_x, indexing="ij")
                pts = np.stack([zz.ravel(), yy.ravel(), xx.ravel()], axis=-1)
                dose_on_ct = interp(pts).reshape(ct_shape).astype(np.float32)
            except Exception:
                zoom_factors = [ct_shape[i] / dose_gy.shape[i] for i in range(3)]
                dose_on_ct = zoom(dose_gy, zoom_factors, order=1).astype(np.float32)

            return dose_on_ct
        except Exception:
            continue
    return None


def load_rtplan(plan_file_list):
    """Load RTPLAN from pre-classified file list. Uses TreatmentDeliveryType to filter."""
    for fpath in plan_file_list:
        try:
            ds = pydicom.dcmread(fpath, force=True)
            plan_info = {"n_fractions": 0, "beams": []}

            # Fractions + MU
            mu_map = {}
            frac_seq = safe_get(ds, "FractionGroupSequence", [])
            if frac_seq and len(frac_seq) > 0:
                plan_info["n_fractions"] = int(safe_get(
                    frac_seq[0], "NumberOfFractionsPlanned", 30))
                ref_beams = safe_get(frac_seq[0], "ReferencedBeamSequence", [])
                if ref_beams:
                    for rb in ref_beams:
                        bnum = safe_get(rb, "ReferencedBeamNumber", None)
                        mu = safe_get(rb, "BeamMeterset", None)
                        if bnum is not None and mu is not None:
                            try:
                                mu_map[int(bnum)] = float(mu)
                            except (ValueError, TypeError):
                                pass

            # Beams — filter by TreatmentDeliveryType, not control point count
            beam_seq = safe_get(ds, "BeamSequence", [])
            if beam_seq:
                for beam in beam_seq:
                    btype = str(safe_get(beam, "BeamType", "")).upper()
                    bnum = int(safe_get(beam, "BeamNumber", 0))
                    n_cp = int(safe_get(beam, "NumberOfControlPoints", 0))
                    bname = str(safe_get(beam, "BeamName", "")).upper()
                    treat_del = str(safe_get(beam, "TreatmentDeliveryType", "")).upper()

                    # Skip setup/imaging beams by TreatmentDeliveryType
                    if treat_del == "SETUP":
                        continue
                    # Fallback: skip by name if tag missing
                    if not treat_del or treat_del == "N/A":
                        if any(tag in bname for tag in ["CBCT", "KV_", "KV0", "KV9", "SETUP"]):
                            continue

                    plan_info["beams"].append({
                        "beam_number": bnum,
                        "beam_type": btype,
                        "n_control_points": n_cp,
                        "meterset_MU": mu_map.get(bnum, 0.0),
                    })

            # Accept plan even if no beam details (fraction info is enough)
            if plan_info["n_fractions"] > 0:
                return plan_info
        except Exception:
            continue
    return None


def load_rtstruct(struct_file_list, ct_meta):
    """
    Load RTSTRUCT from pre-classified file list.
    Picks the file with the most ROIs (planning set, not follow-ups).
    """
    if not struct_file_list:
        return {}

    # Find the best RTSTRUCT (most ROIs)
    best_path = None
    best_n_rois = 0
    for fpath in struct_file_list:
        try:
            ds = pydicom.dcmread(fpath, stop_before_pixels=True, force=True)
            roi_seq = safe_get(ds, "StructureSetROISequence", [])
            n = len(roi_seq) if roi_seq else 0
            if n > best_n_rois:
                best_n_rois = n
                best_path = fpath
        except Exception:
            continue

    if not best_path or best_n_rois == 0:
        return {}

    # Rasterize the best file
    try:
        ds = pydicom.dcmread(best_path, force=True)
        roi_seq = safe_get(ds, "StructureSetROISequence", [])

        roi_map = {}
        for roi in roi_seq:
            num = int(safe_get(roi, "ROINumber", -1))
            name = str(safe_get(roi, "ROIName", ""))
            canonical = harmonize_structure_name(name)
            if canonical:
                roi_map[num] = canonical

        if not roi_map:
            return {}

        ct_origin = ct_meta["origin"]
        ct_spacing = ct_meta["spacing"]
        ct_shape = ct_meta["shape"]

        masks = {}
        contour_seq = safe_get(ds, "ROIContourSequence", [])
        if not contour_seq:
            return {}

        for roi_contour in contour_seq:
            ref_num = int(safe_get(roi_contour, "ReferencedROINumber", -1))
            if ref_num not in roi_map:
                continue
            canonical = roi_map[ref_num]

            contour_data_seq = safe_get(roi_contour, "ContourSequence", [])
            if not contour_data_seq:
                continue

            mask = np.zeros(ct_shape, dtype=np.uint8)

            for contour in contour_data_seq:
                points = safe_get(contour, "ContourData", [])
                if not points or len(points) < 9:
                    continue
                pts = np.array([float(p) for p in points]).reshape(-1, 3)

                z_pos = pts[0, 2]
                z_idx = int(round((z_pos - ct_origin[2]) / ct_spacing[0]))
                if z_idx < 0 or z_idx >= ct_shape[0]:
                    continue

                px = ((pts[:, 0] - ct_origin[0]) / ct_spacing[2]).astype(np.int32)
                py = ((pts[:, 1] - ct_origin[1]) / ct_spacing[1]).astype(np.int32)
                px = np.clip(px, 0, ct_shape[2] - 1)
                py = np.clip(py, 0, ct_shape[1] - 1)
                _fill_polygon(mask[z_idx], py, px)

            if mask.any():
                if canonical in masks:
                    masks[canonical] = np.logical_or(masks[canonical], mask).astype(np.uint8)
                else:
                    masks[canonical] = mask

        return masks
    except Exception:
        return {}


# ══════════════════════════════════════════════════════════════
# POLYGON RASTERIZER
# ══════════════════════════════════════════════════════════════
def _fill_polygon(slice_2d, row_coords, col_coords):
    """Scanline polygon fill — no external dependencies."""
    n = len(row_coords)
    if n < 3:
        return

    r_min = max(0, int(row_coords.min()))
    r_max = min(slice_2d.shape[0] - 1, int(row_coords.max()))

    for r in range(r_min, r_max + 1):
        crossings = []
        for i in range(n):
            j = (i + 1) % n
            r1, c1 = row_coords[i], col_coords[i]
            r2, c2 = row_coords[j], col_coords[j]
            if (r1 <= r < r2) or (r2 <= r < r1):
                if r2 != r1:
                    c = c1 + (r - r1) * (c2 - c1) / (r2 - r1)
                    crossings.append(c)
        crossings.sort()
        for k in range(0, len(crossings) - 1, 2):
            c_start = max(0, int(np.ceil(crossings[k])))
            c_end = min(slice_2d.shape[1] - 1, int(np.floor(crossings[k + 1])))
            slice_2d[r, c_start:c_end + 1] = 1


# ══════════════════════════════════════════════════════════════
# TISSUE CLASSIFICATION
# ══════════════════════════════════════════════════════════════
def build_tissue_map(ct_volume, masks):
    """Assign tissue class per voxel. Contours override HU classification."""
    tc = TISSUE_CLASSES
    tissue_map = np.full(ct_volume.shape, tc["other_tissue"], dtype=np.uint8)

    # HU-based baseline
    tissue_map[ct_volume < -500] = tc["air"]
    tissue_map[ct_volume > 300] = tc["bone"]
    tissue_map[(ct_volume >= 0) & (ct_volume <= 15)] = tc["csf"]
    tissue_map[(ct_volume >= 30) & (ct_volume <= 50)] = tc["gray_matter"]
    tissue_map[(ct_volume >= 16) & (ct_volume <= 29)] = tc["white_matter"]

    # Contour overrides (ascending priority)
    if "brainstem" in masks:
        tissue_map[masks["brainstem"] > 0] = tc["brainstem"]
    for name in ("optic_nerve_L", "optic_nerve_R", "chiasm"):
        if name in masks:
            tissue_map[masks[name] > 0] = tc["optic_struct"]
    for name in ("eye_L", "eye_R"):
        if name in masks:
            tissue_map[masks[name] > 0] = tc["eye"]
    for name in ("lens_L", "lens_R"):
        if name in masks:
            tissue_map[masks[name] > 0] = tc["lens"]

    # CTV minus GTV → edema
    if "ctv" in masks and "gtv" in masks:
        edema = (masks["ctv"] > 0) & (masks["gtv"] == 0)
        tissue_map[edema] = tc["edema"]
    elif "ctv" in masks:
        tissue_map[masks["ctv"] > 0] = tc["edema"]

    # GTV → tumor (highest priority)
    if "gtv" in masks:
        tissue_map[masks["gtv"] > 0] = tc["tumor"]

    return tissue_map


# ══════════════════════════════════════════════════════════════
# RESAMPLING
# ══════════════════════════════════════════════════════════════
def resample_isotropic(volume, spacing, target, order=1):
    factors = [spacing[i] / target for i in range(3)]
    return zoom(volume, factors, order=order).astype(volume.dtype)


# ══════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ══════════════════════════════════════════════════════════════
def process_patient(patient_dir, output_dir):
    """Full extraction for one patient. Single directory walk."""
    patient_id = os.path.basename(patient_dir)
    out_path = os.path.join(output_dir, f"{patient_id}.npz")

    if os.path.exists(out_path):
        return {"patient_id": patient_id, "status": "skipped (exists)"}

    # Step 1: classify files in ONE walk (skip MRI)
    classified = classify_patient_files(patient_dir)

    # Step 2: load CT
    ct, ct_meta = load_ct_volume(classified["CT"])
    if ct is None:
        return {"patient_id": patient_id, "status": "FAILED: no CT"}

    # Step 3: load RTDOSE
    dose = load_rtdose(classified["RTDOSE"], ct_meta)
    if dose is None:
        return {"patient_id": patient_id, "status": "FAILED: no RTDOSE"}

    # Step 4: load RTPLAN
    plan = load_rtplan(classified["RTPLAN"])
    if plan is None:
        return {"patient_id": patient_id, "status": "FAILED: no RTPLAN"}

    # Step 5: load RTSTRUCT (picks file with most ROIs)
    masks = load_rtstruct(classified["RTSTRUCT"], ct_meta)
    if not masks:
        return {"patient_id": patient_id, "status": "FAILED: no RTSTRUCT"}

    # Step 6: build tissue map
    tissue_map = build_tissue_map(ct, masks)

    # Step 7: resample to isotropic
    sp = ct_meta["spacing"]
    ct_iso = resample_isotropic(ct, sp, RESAMPLE_MM, order=1)
    dose_iso = resample_isotropic(dose, sp, RESAMPLE_MM, order=1)
    tissue_iso = resample_isotropic(tissue_map, sp, RESAMPLE_MM, order=0)

    # Step 8: compute delivery info
    total_mu = sum(b["meterset_MU"] for b in plan["beams"])
    n_frac = plan["n_fractions"]
    dose_per_frac = float(np.max(dose_iso) / max(n_frac, 1))

    # Step 9: save
    os.makedirs(output_dir, exist_ok=True)
    np.savez_compressed(
        out_path,
        ct=ct_iso,
        dose_gy=dose_iso,
        tissue_map=tissue_iso,
        spacing_mm=RESAMPLE_MM,
        origin=ct_meta["origin"],
        original_spacing=sp,
        total_mu=total_mu,
        n_fractions=n_frac,
        dose_per_fraction_gy=dose_per_frac,
        n_beams=len(plan["beams"]),
        structures_found=list(masks.keys()),
    )

    return {
        "patient_id": patient_id,
        "status": "OK",
        "ct_shape": list(ct_iso.shape),
        "dose_max_gy": round(float(np.max(dose_iso)), 2),
        "n_structures": len(masks),
        "structures": list(masks.keys()),
        "total_mu": round(total_mu, 1),
    }


# ══════════════════════════════════════════════════════════════
# RUN
# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    data_root = Path(DATA_ROOT)
    patient_dirs = sorted([d for d in data_root.iterdir()
                           if d.is_dir() and d.name.startswith("Burdenko")])

    print(f"\nFLASHNet Phase 1A v3: Data Extraction (optimized)")
    print(f"Patients: {len(patient_dirs)}")
    print(f"Output:   {OUTPUT_DIR}")
    print(f"Spacing:  {RESAMPLE_MM} mm isotropic\n")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    results = []
    ok = 0
    fail = 0

    for pdir in tqdm(patient_dirs, desc="Extracting", unit="pt"):
        result = process_patient(str(pdir), OUTPUT_DIR)
        results.append(result)
        if result["status"] == "OK":
            ok += 1
        elif "FAILED" in result["status"]:
            fail += 1
            tqdm.write(f"  WARN: {result['patient_id']} — {result['status']}")

    print(f"\n{'='*55}")
    print(f"  Extracted: {ok}")
    print(f"  Failed:    {fail}")
    print(f"  Skipped:   {len(results) - ok - fail}")
    print(f"  Output:    {OUTPUT_DIR}")
    print(f"{'='*55}")

    log_path = os.path.join(OUTPUT_DIR, "extraction_log.json")
    with open(log_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"  Log: {log_path}\n")

    # Quick summary of structures found
    struct_counts = defaultdict(int)
    for r in results:
        if r["status"] == "OK":
            for s in r.get("structures", []):
                struct_counts[s] += 1
    if struct_counts:
        print("  Structures found across extracted patients:")
        for s, c in sorted(struct_counts.items(), key=lambda x: -x[1]):
            print(f"    {s:<20s}  {c}/{ok}")
    print()
