#!/usr/bin/env python3
"""
Parses a TOPAS .txt beam-on-CT setup + HUtoMaterialSchneider.txt + DICOM CT directory
and writes a compact binary case file (case.bin) for the FlashMC GPU engine.

Matches OpenTOPAS 4.2.3 conventions directly verified from source:
  - TsDicomPatient: IPP sorting, int16 rescaling, voxel-center origin
  - TsImagingToMaterialSchneider: exact HU clamping & density correction formula
  - TsVGeometryComponent: CLHEP rm = Rz(rotZ) * Ry(rotY) * Rx(rotX)
  - TsGeneratorBeam: Marsaglia angular coordinates & piecewise-linear continuous spectrum
"""

import argparse
import glob
import json
import math
import os
import re
import struct
import sys
import numpy as np
import pydicom

CASE_MAGIC = 0x464D4343
CASE_VERSION = 4
MAX_SPECTRUM_BINS = 256
MAX_PHSP_PATH = 512

TOPAS_MATERIAL_ALIASES = {
    "air": "G4_AIR",
    "water": "G4_WATER",
    "tantalum": "Tantalum",
    "lead": "G4_Pb",
    "copper": "G4_Cu",
    "aluminum": "G4_Al",
    "aluminium": "G4_Al",
    "tungsten": "G4_W",
    "iron": "G4_Fe",
    "titanium": "G4_Ti",
    "lucite": "G4_PLEXIGLASS",
    "plexiglass": "G4_PLEXIGLASS",
}


def unit_to_cm(val: float, unit: str) -> float:
    u = unit.lower()
    if u == "cm":
        return val
    if u == "mm":
        return val * 0.1
    if u == "m":
        return val * 100.0
    if u == "um":
        return val * 1e-4
    raise ValueError(f"Unsupported length unit: {unit}")


def unit_to_rad(val: float, unit: str) -> float:
    u = unit.lower()
    if u == "rad":
        return val
    if u == "mrad":
        return val * 1e-3
    if u == "deg":
        return math.radians(val)
    raise ValueError(f"Unsupported angle unit: {unit}")


def unit_to_mev(val: float, unit: str) -> float:
    u = unit.lower()
    if u == "mev":
        return val
    if u == "kev":
        return val * 1e-3
    if u == "ev":
        return val * 1e-6
    if u == "gev":
        return val * 1e3
    raise ValueError(f"Unsupported energy unit: {unit}")


def unit_to_g_cm3(val: float, unit: str) -> float:
    u = unit.lower()
    if u == "g/cm3":
        return val
    if u == "kg/m3":
        return val * 1e-3
    if u == "mg/cm3":
        return val * 1e-3
    if u == "g/mm3":
        return val * 1e3
    raise ValueError(f"Unsupported density unit: {unit}")


def unit_to_tesla(val: float, unit: str) -> float:
    u = unit.lower()
    if u in ("tesla", "t"):
        return val
    if u in ("mt", "millitesla"):
        return val * 1e-3
    if u in ("gauss", "g"):
        return val * 1e-4
    raise ValueError(f"Unsupported magnetic field unit: {unit}")


def unit_to_tesla_per_cm(val: float, unit: str) -> float:
    u = unit.lower().replace(" ", "")
    if u in ("tesla/cm", "t/cm"):
        return val
    if u in ("tesla/m", "t/m"):
        return val * 0.01
    if u in ("tesla/mm", "t/mm"):
        return val * 10.0
    raise ValueError(f"Unsupported magnetic gradient unit: {unit}")


def get_tesla(params, key, default=0.0):
    item = params.get(key.lower())
    if item is None:
        return default
    toks = item[1].split()
    return unit_to_tesla(float(toks[0]), toks[1])


def get_tesla_per_cm(params, key, default=0.0):
    item = params.get(key.lower())
    if item is None:
        return default
    toks = item[1].split()
    return unit_to_tesla_per_cm(float(toks[0]), toks[1])


def get_density_g_cm3(params, key, default=None):
    item = params.get(key.lower())
    if item is None:
        return default
    toks = item[1].split()
    return unit_to_g_cm3(float(toks[0]), toks[1])


def parse_topas_file(path: str, params=None):
    if params is None:
        params = {}
    base_dir = os.path.dirname(os.path.abspath(path))
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.split("#", 1)[0].strip()
            if not line:
                continue
            if line.lower().startswith("includefile"):
                inc = line.split("=", 1)[1].strip().strip('"').strip("'")
                inc_path = inc if os.path.isabs(inc) else os.path.join(base_dir, inc)
                parse_topas_file(inc_path, params)
                continue
            if "=" not in line:
                continue
            lhs, rhs = line.split("=", 1)
            lhs = lhs.strip()
            rhs = rhs.strip()
            # Strip optional type prefix like s:, d:, i:, b:, dv:, uv:, iv:, sv:
            if ":" in lhs:
                ptype, key = lhs.split(":", 1)
                ptype = ptype.strip().lower()
                key = key.strip()
            else:
                ptype, key = "", lhs
            params[key.lower()] = (ptype, rhs, key)
    return params


def get_str(params, key, default=None):
    item = params.get(key.lower())
    if item is None:
        return default
    return item[1].strip().strip('"').strip("'")


def get_int(params, key, default=None):
    item = params.get(key.lower())
    if item is None:
        return default
    return int(float(item[1].split()[0]))


def get_float(params, key, default=0.0):
    item = params.get(key.lower())
    if item is None:
        return default
    return float(item[1].split()[0])


def get_bool(params, key, default=False):
    item = params.get(key.lower())
    if item is None:
        return default
    val = item[1].strip().strip('"').strip("'").lower()
    if val in ("true", "t", "1", "yes"):
        return True
    if val in ("false", "f", "0", "no"):
        return False
    return default


def get_length_cm(params, key, default=0.0):
    item = params.get(key.lower())
    if item is None:
        return default
    toks = item[1].split()
    return unit_to_cm(float(toks[0]), toks[1])


def get_angle_rad(params, key, default=0.0):
    item = params.get(key.lower())
    if item is None:
        return default
    toks = item[1].split()
    return unit_to_rad(float(toks[0]), toks[1])


def get_energy_mev(params, key, default=0.0):
    item = params.get(key.lower())
    if item is None:
        return default
    toks = item[1].split()
    return unit_to_mev(float(toks[0]), toks[1])


def get_vector(params, key):
    item = params.get(key.lower())
    if item is None:
        return None, None
    toks = item[1].split()
    n = int(toks[0])
    # Check if trailing unit exists
    if len(toks) > n + 1:
        unit = toks[n + 1]
    else:
        unit = None
    vals = [float(x) for x in toks[1 : 1 + n]]
    return vals, unit


def rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def topas_component_rm(rx: float, ry: float, rz: float) -> np.ndarray:
    """CLHEP G4RotationMatrix::rotateX(rx); rotateY(ry); rotateZ(rz); -> Rz * Ry * Rx."""
    return rot_z(rz) @ rot_y(ry) @ rot_x(rx)


def resolve_component_to_world(params: dict, comp_name: str):
    """Returns (rm_comp_rel_world, trans_world_cm) matching OpenTOPAS TsVGeometryComponent.
    Local -> World is: p_world = rm^T @ p_local + trans_world_cm."""
    if not comp_name or comp_name.lower() == "world":
        return np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    gp = f"ge/{comp_name.lower()}/"
    # Match TOPAS built-in default from TsDefaultParameters.cc: Ge/BeamPosition/RotX = 180 deg
    default_rx = math.pi if comp_name.lower() == "beamposition" else 0.0
    tx = get_length_cm(params, gp + "transx", 0.0)
    ty = get_length_cm(params, gp + "transy", 0.0)
    tz = get_length_cm(params, gp + "transz", 0.0)
    rx = get_angle_rad(params, gp + "rotx", default_rx)
    ry = get_angle_rad(params, gp + "roty", 0.0)
    rz = get_angle_rad(params, gp + "rotz", 0.0)
    rm_loc = topas_component_rm(rx, ry, rz)
    t_loc = np.array([tx, ty, tz], dtype=np.float64)

    parent = get_str(params, gp + "parent", "World")
    if parent and parent.lower() != "world":
        rm_par, t_par = resolve_component_to_world(params, parent)
        # Child local -> Parent local: p_p = rm_loc^T @ p_c + t_loc
        # Parent local -> World: p_w = rm_par^T @ (rm_loc^T @ p_c + t_loc) + t_par
        #                           = (rm_loc @ rm_par)^T @ p_c + (rm_par^T @ t_loc + t_par)
        return rm_loc @ rm_par, rm_par.T @ t_loc + t_par
    return rm_loc, t_loc


def angle_to_marsaglia(angle: float) -> float:
    """Exact match to TsGeneratorBeam::AngleToMarsagliaCoordinate."""
    deg = math.pi / 180.0
    eps = 1e-6 * deg
    if abs(angle - 90.0 * deg) < eps:
        angle = (90.0 * deg - eps) if angle < 90.0 * deg else (90.0 * deg + eps)
    y = math.tan(angle)
    y = y * y
    if angle <= 90.0 * deg:
        val = (y / (y + 1.0) - 1.0 / math.sqrt(y + 1.0) + 1.0 / (y + 1.0)) / 2.0
    else:
        val = (y / (y + 1.0) + 1.0 / math.sqrt(y + 1.0) + 1.0 / (y + 1.0)) / 2.0
    return math.sqrt(max(0.0, val))


def load_dicom_ct(ct_dir: str):
    paths = [
        p for p in glob.glob(os.path.join(ct_dir, "*.dcm"))
        if not os.path.basename(p).startswith("._")
    ]
    if not paths:
        raise RuntimeError(f"No DICOM files found in {ct_dir}")

    slices = []
    for p in paths:
        ds = pydicom.dcmread(p)
        if getattr(ds, "Modality", "CT") != "CT":
            continue
        ipp = [float(x) for x in ds.ImagePositionPatient]
        iop = [float(x) for x in getattr(ds, "ImageOrientationPatient", [1, 0, 0, 0, 1, 0])]
        # Normal vector = row_dir x col_dir
        r = np.array(iop[:3], dtype=np.float64)
        c = np.array(iop[3:6], dtype=np.float64)
        n = np.cross(r, c)
        z_proj = float(np.dot(ipp, n))
        slices.append((z_proj, ipp, ds))

    slices.sort(key=lambda t: t[0])
    nz = len(slices)
    ds0 = slices[0][2]
    ny, nx = int(ds0.Rows), int(ds0.Columns)
    dy_cm = float(ds0.PixelSpacing[0]) * 0.1
    dx_cm = float(ds0.PixelSpacing[1]) * 0.1
    if nz > 1:
        dz_cm = abs(slices[1][0] - slices[0][0]) * 0.1
    else:
        dz_cm = float(getattr(ds0, "SliceThickness", 1.0)) * 0.1

    hu_vol = np.empty((nz, ny, nx), dtype=np.int16)
    for iz, (_, _, ds) in enumerate(slices):
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        # Match gdcm::Rescaler casting to INT16 (truncation toward zero in C++ cast or rint;
        # GDCM Rescaler uses floor(val + 0.5) or static_cast<int16_t> depending on version;
        # let's use np.rint which matches GDCM's rounding to nearest int16!)
        raw = ds.pixel_array.astype(np.float64)
        hu = np.rint(raw * slope + intercept).clip(-32768, 32767).astype(np.int16)
        hu_vol[iz] = hu

    return hu_vol, (nx, ny, nz), (dx_cm, dy_cm, dz_cm)


def apply_schneider(hu_vol: np.ndarray, params: dict, patient_name: str):
    prefix = f"ge/{patient_name.lower()}/"
    corr_vals, _ = get_vector(params, prefix + "densitycorrection")
    hu_sections, _ = get_vector(params, prefix + "schneiderhounsfieldunitsections")
    offsets, _ = get_vector(params, prefix + "schneiderdensityoffset")
    factors, _ = get_vector(params, prefix + "schneiderdensityfactor")
    factor_offsets, _ = get_vector(params, prefix + "schneiderdensityfactoroffset")
    mat_sections, _ = get_vector(params, prefix + "schneiderhutomaterialsections")

    min_hu = int(hu_sections[0])
    max_hu = int(hu_sections[-1]) - 1
    n_mat = len(mat_sections) - 1

    # Build exact 3996-entry lookup tables for integer HU in [min_hu, max_hu]
    n_hu = max_hu - min_hu + 1
    lut_density = np.zeros(n_hu, dtype=np.float32)
    lut_mat_id = np.zeros(n_hu, dtype=np.uint8)

    for idx in range(n_hu):
        hu = min_hu + idx
        # Density section
        dens = 0.0
        for k in range(len(hu_sections) - 1):
            if hu >= int(hu_sections[k]) and hu < int(hu_sections[k + 1]):
                dens = (offsets[k] + factors[k] * (factor_offsets[k] + hu)) * corr_vals[idx]
                break
        lut_density[idx] = max(dens, 1e-6)
        # Material section
        for k in range(n_mat):
            if hu >= int(mat_sections[k]) and hu < int(mat_sections[k + 1]):
                lut_mat_id[idx] = k
                break

    hu_clamped = np.clip(hu_vol, min_hu, max_hu).astype(np.int32) - min_hu
    mat_id = lut_mat_id[hu_clamped]
    density = lut_density[hu_clamped]
    return mat_id, density, n_mat


def find_beam_names(params: dict):
    names = []
    seen = set()
    for k_low, (_, _, orig_key) in params.items():
        if k_low.startswith("so/") and k_low.endswith("/type"):
            parts = orig_key.split("/")
            if len(parts) == 3 and parts[1].lower() not in seen:
                seen.add(parts[1].lower())
                names.append(parts[1])
    return names


def build_beam_spec(params, bname, rm_pat, trans_pat_cm, half_box_cm):
    sp = f"so/{bname.lower()}/"
    comp_name = get_str(params, sp + "component", "World")
    rm_beam, trans_beam_cm = resolve_component_to_world(params, comp_name)
    # Beam local -> World: p_world = rm_beam^T * p_local + trans_beam
    # World -> CT local (centered): p_ct = rm_pat * (p_world - trans_pat)
    # CT local (centered) -> CT grid [0, L]: + half_box_cm
    rot_beam_to_ct = rm_pat @ rm_beam.T
    origin_ct_cm = rm_pat @ (trans_beam_cm - trans_pat_cm) + half_box_cm

    # Verify direction in world coordinates for diagnostics
    world_dir = rm_beam.T @ np.array([0.0, 0.0, 1.0])
    ct_dir = rot_beam_to_ct @ np.array([0.0, 0.0, 1.0])
    print(f"Beam '{bname}': world_origin={trans_beam_cm.round(4)} cm, world_dir={world_dir.round(4)}, ct_origin={origin_ct_cm.round(4)} cm, ct_dir={ct_dir.round(4)}")

    pstr = (get_str(params, sp + "beamparticle", "gamma") or "gamma").lower().replace(" ", "")
    if pstr in ("gamma", "photon"):
        particle_type = 0
    elif pstr in ("e-", "electron"):
        particle_type = 1
    elif pstr in ("e+", "positron"):
        particle_type = 2
    elif pstr in ("proton", "p", "h1", "genericion(1,1)"):
        particle_type = 3
    elif pstr in ("deuteron", "d", "h2", "genericion(1,2)"):
        particle_type = 4
    elif pstr in ("alpha", "he4", "genericion(2,4)"):
        particle_type = 5
    elif pstr in ("li7", "genericion(3,7)"):
        particle_type = 6
    elif pstr in ("be9", "genericion(4,9)"):
        particle_type = 7
    elif pstr in ("b11", "genericion(5,11)"):
        particle_type = 8
    elif pstr in ("c12", "carbon", "carbon12", "genericion(6,12)", "genericion(6,12,6)"):
        particle_type = 9
    else:
        raise ValueError(f"Unsupported particle: {pstr}")

    pos_dist_str = (get_str(params, sp + "beampositiondistribution", "none") or "none").lower()
    pos_dist = {"none": 0, "flat": 1, "gaussian": 2}[pos_dist_str]
    pos_shape_str = (get_str(params, sp + "beampositioncutoffshape", "ellipse") or "ellipse").lower()
    pos_shape = {"ellipse": 0, "rectangle": 1}[pos_shape_str]
    pos_cx = get_length_cm(params, sp + "beampositioncutoffx", 0.0)
    pos_cy = get_length_cm(params, sp + "beampositioncutoffy", 0.0)
    pos_sx = get_length_cm(params, sp + "beampositionspreadx", 0.0)
    pos_sy = get_length_cm(params, sp + "beampositionspready", 0.0)
    if pos_dist == 2:
        if pos_cx <= 0.0:
            pos_cx = max(10.0 * pos_sx, 100.0)
        if pos_cy <= 0.0:
            pos_cy = max(10.0 * pos_sy, 100.0)

    ang_dist_str = (get_str(params, sp + "beamangulardistribution", "none") or "none").lower()
    ang_dist = {"none": 0, "flat": 1, "gaussian": 2}[ang_dist_str]
    ang_cx = get_angle_rad(params, sp + "beamangularcutoffx", 0.0)
    ang_cy = get_angle_rad(params, sp + "beamangularcutoffy", 0.0)
    ang_sx = get_angle_rad(params, sp + "beamangularspreadx", 0.0)
    ang_sy = get_angle_rad(params, sp + "beamangularspready", 0.0)
    if ang_dist == 2:
        if ang_cx <= 0.0:
            ang_cx = math.pi * 0.5
        if ang_cy <= 0.0:
            ang_cy = math.pi * 0.5
    mcx = angle_to_marsaglia(ang_cx) if ang_dist in (1, 2) else 0.0
    mcy = angle_to_marsaglia(ang_cy) if ang_dist in (1, 2) else 0.0
    msx = angle_to_marsaglia(ang_sx) if ang_dist == 2 else 0.0
    msy = angle_to_marsaglia(ang_sy) if ang_dist == 2 else 0.0

    histories = get_int(params, sp + "numberofhistoriesinrun", 1000000)

    spec_e = np.zeros(MAX_SPECTRUM_BINS, dtype=np.float32)
    spec_w = np.zeros(MAX_SPECTRUM_BINS, dtype=np.float32)
    spec_cdf = np.zeros(MAX_SPECTRUM_BINS, dtype=np.float32)
    spec_slope = np.zeros(MAX_SPECTRUM_BINS, dtype=np.float32)
    mono_e = 0.0
    mono_s = 0.0

    spec_type_str = get_str(params, sp + "beamenergyspectrumtype")
    if spec_type_str is not None:
        st = spec_type_str.lower()
        e_vals, e_unit = get_vector(params, sp + "beamenergyspectrumvalues")
        w_vals, _ = get_vector(params, sp + "beamenergyspectrumweights")
        n_bins = len(e_vals)
        assert n_bins <= MAX_SPECTRUM_BINS, f"Too many spectrum bins: {n_bins}"
        e_mev = [unit_to_mev(v, e_unit) for v in e_vals]
        if st == "continuous":
            spec_type = 1
            # Match TsVGenerator.cc: trapezoidal integration & slopes
            cum = [0.0] * n_bins
            slopes = [0.0] * n_bins
            for j in range(n_bins - 1):
                de = e_mev[j + 1] - e_mev[j]
                slopes[j] = (w_vals[j + 1] - w_vals[j]) / de if de > 0 else 0.0
                cum[j + 1] = cum[j] + 0.5 * (w_vals[j] + w_vals[j + 1]) * de
            for j in range(n_bins):
                spec_e[j] = e_mev[j]
                spec_w[j] = w_vals[j]
                spec_cdf[j] = cum[j]
                spec_slope[j] = slopes[j]
        elif st == "discrete":
            spec_type = 2
            tot = sum(w_vals)
            acc = 0.0
            for j in range(n_bins):
                acc += w_vals[j] / tot
                spec_e[j] = e_mev[j]
                spec_w[j] = w_vals[j] / tot
                spec_cdf[j] = acc
        else:
            raise ValueError(f"Unsupported spectrum type: {spec_type_str}")
    else:
        spec_type = 0
        n_bins = 0
        mono_e = get_energy_mev(params, sp + "beamenergy", 1.0)
        # In TOPAS, u:So/.../BeamEnergySpread is a percentage of BeamEnergy (or d: with energy unit)
        spread_item = params.get((sp + "beamenergyspread").lower())
        if spread_item is None:
            mono_s = 0.0
        else:
            stoks = spread_item[1].split()
            if len(stoks) >= 2:
                mono_s = unit_to_mev(float(stoks[0]), stoks[1])
            else:
                mono_s = mono_e * (float(stoks[0]) / 100.0)

    # Pack BeamSpec struct matching include/flashmc_types.hpp
    header_part = struct.pack(
        "<6IQ3f9f12f",
        particle_type,
        pos_dist,
        pos_shape,
        ang_dist,
        spec_type,
        n_bins,
        histories,
        float(origin_ct_cm[0]), float(origin_ct_cm[1]), float(origin_ct_cm[2]),
        *[float(x) for x in rot_beam_to_ct.ravel()],
        float(pos_cx), float(pos_cy), float(pos_sx), float(pos_sy),
        float(mcx), float(mcy), float(msx), float(msy),
        float(mono_e), float(mono_s), 0.0, 0.0,
    )
    return header_part + spec_e.tobytes() + spec_w.tobytes() + spec_cdf.tobytes() + spec_slope.tobytes()


def build_phsp_spec(params, sname, base_dir, rm_pat, trans_pat_cm, half_box_cm):
    sp = f"so/{sname.lower()}/"
    comp_name = get_str(params, sp + "component", "World")
    rm_src, trans_src_cm = resolve_component_to_world(params, comp_name)
    rot_src_to_ct = rm_pat @ rm_src.T
    origin_ct_cm = rm_pat @ (trans_src_cm - trans_pat_cm) + half_box_cm

    raw_fn = get_str(params, sp + "phasespacefilename")
    if not raw_fn:
        raise ValueError(f"PhaseSpace source '{sname}' missing PhaseSpaceFileName")
    phsp_prefix = raw_fn if os.path.isabs(raw_fn) else os.path.abspath(os.path.join(base_dir, raw_fn))
    phsp_bytes = phsp_prefix.encode("utf-8")
    if len(phsp_bytes) >= MAX_PHSP_PATH:
        raise ValueError(f"PhaseSpaceFileName path exceeds {MAX_PHSP_PATH-1} bytes: {phsp_prefix}")

    sx = get_float(params, sp + "phasespacescalexposby", 1.0)
    sy = get_float(params, sp + "phasespacescaleyposby", 1.0)
    sz = get_float(params, sp + "phasespacescalezposby", 1.0)
    if get_bool(params, sp + "phasespaceignorexpos", False): sx = 0.0
    if get_bool(params, sp + "phasespaceignoreypos", False): sy = 0.0
    if get_bool(params, sp + "phasespaceignorezpos", False): sz = 0.0

    ix = 1 if get_bool(params, sp + "phasespaceinvertxaxis", False) else 0
    iy = 1 if get_bool(params, sp + "phasespaceinvertyaxis", False) else 0
    iz = 1 if get_bool(params, sp + "phasespaceinvertzaxis", False) else 0
    mult = max(1, get_int(params, sp + "phasespacemultipleuse", 1))
    ign = 1 if get_bool(params, sp + "ignoreunsupportedparticles", False) else 0

    print(f"PhaseSpace '{sname}': file='{phsp_prefix}', comp='{comp_name}', origin_ct={origin_ct_cm.round(4)} cm, reuse={mult}x")
    return struct.pack(
        f"<{MAX_PHSP_PATH}s3f9f3f8I",
        phsp_bytes,
        float(origin_ct_cm[0]), float(origin_ct_cm[1]), float(origin_ct_cm[2]),
        *[float(x) for x in rot_src_to_ct.ravel()],
        float(sx), float(sy), float(sz),
        ix, iy, iz, mult, ign, 0, 0, 0,
    )


def load_materials_map(materials_json_path: str):
    if not materials_json_path or not os.path.exists(materials_json_path):
        return {}
    with open(materials_json_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return {k.lower(): (int(v["id"]), float(v["density_g_cm3"])) for k, v in raw.items()}


def resolve_material(mat_name: str, params: dict, mat_map: dict):
    """Authoritatively map TOPAS material name -> (mat_id, density_g_cm3) from materials.json."""
    if not mat_name:
        raise ValueError("Empty material name")
    key = mat_name.strip().lower()
    if key in ("vacuum", "g4_galactic"):
        air_id = mat_map["g4_air"][0] if "g4_air" in mat_map else 25
        return air_id, 0.0
    canon = TOPAS_MATERIAL_ALIASES.get(key, mat_name.strip()).lower()
    if key in mat_map:
        mat_id, dens = mat_map[key]
    elif canon in mat_map:
        mat_id, dens = mat_map[canon]
    else:
        raise ValueError(
            f"Material '{mat_name}' not found in physics materials table. "
            f"Add it to extra_materials.txt and re-run build/g4_export_tables."
        )
    # Respect explicit density override in TOPAS file if defined (mass cross-sections scale linearly with density)
    override_dens = get_density_g_cm3(params, f"ma/{key}/density", None)
    if override_dens is not None:
        dens = override_dens
    return mat_id, dens


def read_stl_triangles(stl_path: str, unit_cm: float) -> np.ndarray:
    """Read binary or ASCII STL into float64 array of shape (N_tri, 3, 3) in cm."""
    with open(stl_path, "rb") as f:
        data = f.read()
    if len(data) < 84:
        raise ValueError(f"STL file too small: {stl_path}")
    n_tri = struct.unpack_from("<I", data, 80)[0]
    expected_bin_size = 84 + n_tri * 50
    if expected_bin_size == len(data):
        # Standard binary STL
        dt = np.dtype([
            ("normal", "<f4", (3,)),
            ("v", "<f4", (3, 3)),
            ("attr", "<u2"),
        ])
        rec = np.frombuffer(data, dtype=dt, offset=84, count=n_tri)
        return rec["v"].astype(np.float64) * unit_cm
    # Fallback: ASCII STL
    text = data.decode("utf-8", errors="ignore")
    verts = []
    for line in text.splitlines():
        s = line.strip()
        if s.lower().startswith("vertex "):
            toks = s.split()
            if len(toks) >= 4:
                verts.append((float(toks[1]), float(toks[2]), float(toks[3])))
    if len(verts) == 0 or len(verts) % 3 != 0:
        raise ValueError(f"Could not parse binary or ASCII STL: {stl_path}")
    return np.asarray(verts, dtype=np.float64).reshape(-1, 3, 3) * unit_cm


def tessellate_cylinder(r_min: float, r_max: float, hl: float, n_seg: int = 128) -> np.ndarray:
    """Watertight outward-wound triangle mesh (N_tri, 3, 3) in cm for a TsCylinder along Z."""
    angles = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    ca = np.cos(angles)
    sa = np.sin(angles)
    tris = []
    for i in range(n_seg):
        j = (i + 1) % n_seg
        xo0, yo0 = r_max * ca[i], r_max * sa[i]
        xo1, yo1 = r_max * ca[j], r_max * sa[j]
        # Outer cylinder wall (outward normal points +r)
        p00 = (xo0, yo0, -hl)
        p10 = (xo1, yo1, -hl)
        p11 = (xo1, yo1, +hl)
        p01 = (xo0, yo0, +hl)
        tris.append((p00, p10, p11))
        tris.append((p00, p11, p01))
        if r_min <= 1e-12:
            # Solid top (+Z) and bottom (-Z) caps
            tris.append(((0.0, 0.0, +hl), p01, p11))
            tris.append(((0.0, 0.0, -hl), p10, p00))
        else:
            xi0, yi0 = r_min * ca[i], r_min * sa[i]
            xi1, yi1 = r_min * ca[j], r_min * sa[j]
            q00 = (xi0, yi0, -hl)
            q10 = (xi1, yi1, -hl)
            q11 = (xi1, yi1, +hl)
            q01 = (xi0, yi0, +hl)
            # Inner bore wall (outward normal from solid points -r into bore)
            tris.append((q00, q11, q10))
            tris.append((q00, q01, q11))
            # Annular top (+Z) cap
            tris.append((q01, p01, p11))
            tris.append((q01, p11, q11))
            # Annular bottom (-Z) cap
            tris.append((q00, p10, p00))
            tris.append((q00, q10, p10))
    return np.asarray(tris, dtype=np.float64)


def tessellate_box(hlx: float, hly: float, hlz: float) -> np.ndarray:
    """Watertight outward-wound triangle mesh (12, 3, 3) in cm for a TsBox."""
    v = [
        (-hlx, -hly, -hlz), (+hlx, -hly, -hlz), (+hlx, +hly, -hlz), (-hlx, +hly, -hlz),
        (-hlx, -hly, +hlz), (+hlx, -hly, +hlz), (+hlx, +hly, +hlz), (-hlx, +hly, +hlz),
    ]
    faces = [
        (0, 2, 1), (0, 3, 2),  # -Z
        (4, 5, 6), (4, 6, 7),  # +Z
        (0, 1, 5), (0, 5, 4),  # -Y
        (3, 7, 6), (3, 6, 2),  # +Y
        (0, 4, 7), (0, 7, 3),  # -X
        (1, 2, 6), (1, 6, 5),  # +X
    ]
    return np.asarray([(v[a], v[b], v[c]) for a, b, c in faces], dtype=np.float64)


def find_geometry_components(params: dict):
    names = []
    seen = set()
    for k_low, (_, _, orig_key) in params.items():
        if k_low.startswith("ge/") and k_low.endswith("/type"):
            parts = orig_key.split("/")
            if len(parts) >= 3:
                cname = "/".join(parts[1:-1])
                if cname.lower() not in seen:
                    seen.add(cname.lower())
                    names.append(cname)
    return names


def build_beamline_geometry(params, base_dir, target_name, rm_pat, trans_pat_cm, half_box_cm, mat_map, skip_names=None):
    skip_lower = {s.lower() for s in (skip_names or ())}
    world_mat_name = get_str(params, "ge/world/material", "G4_AIR")
    if mat_map:
        world_mat_id, world_dens = resolve_material(world_mat_name, params, mat_map)
    else:
        world_mat_id, world_dens = 0, 0.00120479

    solids = []       # list of (mat_id, density)
    all_verts = []    # list of (Nv, 3) float32
    all_indices = []  # list of (Nt, 3) uint32
    all_meta = []     # list of (nx, ny, nz, solid_id)
    vert_offset = 0

    for cname in find_geometry_components(params):
        clow = cname.lower()
        if clow == "world" or clow == target_name.lower() or clow in skip_lower:
            continue
        gp = f"ge/{clow}/"
        if get_bool(params, gp + "isparallel", False):
            continue
        ctype = (get_str(params, gp + "type", "") or "").lower()
        if ctype in ("group", "tsdicompatient"):
            continue

        if get_str(params, gp + "field", None):
            continue
        mat_name = get_str(params, gp + "material", None)
        if not mat_name:
            continue
        mat_id, dens = resolve_material(mat_name, params, mat_map)
        # Skip empty air/world-material spacer volumes (e.g., MyBox2 = Air inside World = G4_AIR),
        # while always preserving Vacuum (dens == 0.0) inside Air worlds (e.g. evacuated beam pipes).
        if mat_id == world_mat_id and abs(dens - world_dens) <= 1e-5 * max(world_dens, 1e-6):
            continue

        if ctype == "tscad":
            ffmt = (get_str(params, gp + "fileformat", "stl") or "stl").lower()
            if ffmt != "stl":
                raise ValueError(f"Unsupported TsCAD FileFormat '{ffmt}' for Ge/{cname} (only 'stl' supported)")
            raw_in = get_str(params, gp + "inputfile")
            if not raw_in:
                raise ValueError(f"Ge/{cname} missing InputFile")
            stl_path = raw_in if os.path.isabs(raw_in) else os.path.join(base_dir, raw_in)
            if not os.path.exists(stl_path) and os.path.exists(stl_path + ".stl"):
                stl_path = stl_path + ".stl"
            if not os.path.exists(stl_path):
                raise FileNotFoundError(f"STL file not found for Ge/{cname}: {stl_path}")
            unit_cm = get_length_cm(params, gp + "units", 0.1)
            tris_local = read_stl_triangles(stl_path, unit_cm)
        elif ctype == "tscylinder":
            r_min = get_length_cm(params, gp + "rmin", 0.0)
            r_max = get_length_cm(params, gp + "rmax", 0.0)
            hl = get_length_cm(params, gp + "hl", 0.0)
            if r_max <= 0.0 or hl <= 0.0:
                raise ValueError(f"Invalid TsCylinder dimensions for Ge/{cname}: RMax={r_max}, HL={hl}")
            tris_local = tessellate_cylinder(r_min, r_max, hl, n_seg=128)
        elif ctype == "tsbox":
            hlx = get_length_cm(params, gp + "hlx", 0.0)
            hly = get_length_cm(params, gp + "hly", 0.0)
            hlz = get_length_cm(params, gp + "hlz", 0.0)
            if hlx <= 0.0 or hly <= 0.0 or hlz <= 0.0:
                raise ValueError(f"Invalid TsBox dimensions for Ge/{cname}: ({hlx}, {hly}, {hlz})")
            tris_local = tessellate_box(hlx, hly, hlz)
        else:
            raise ValueError(f"Unsupported beamline solid type '{ctype}' for Ge/{cname}")

        # Transform local -> World -> CT-grid frame:
        #   v_world = rm_comp^T @ v_local + trans_comp
        #   v_ct    = rm_pat @ (v_world - trans_pat) + half_box
        rm_comp, trans_comp_cm = resolve_component_to_world(params, cname)
        rot_comp_to_ct = rm_pat @ rm_comp.T
        origin_ct_cm = rm_pat @ (trans_comp_cm - trans_pat_cm) + half_box_cm
        tris_ct = tris_local @ rot_comp_to_ct.T + origin_ct_cm

        # Filter zero-area degenerate triangles
        e1 = tris_ct[:, 1, :] - tris_ct[:, 0, :]
        e2 = tris_ct[:, 2, :] - tris_ct[:, 0, :]
        cross = np.cross(e1, e2)
        norms = np.linalg.norm(cross, axis=1)
        valid = norms > 1e-14
        tris_ct = tris_ct[valid]
        cross = cross[valid]
        norms = norms[valid]
        if len(tris_ct) == 0:
            continue

        # Enforce strictly positive signed volume (outward triangle winding)
        vol6 = float(np.sum(np.einsum("ij,ij->i", tris_ct[:, 0, :], np.cross(tris_ct[:, 1, :], tris_ct[:, 2, :]))))
        flipped = False
        if vol6 < 0.0:
            tris_ct = tris_ct[:, [0, 2, 1], :]
            cross = -cross
            vol6 = -vol6
            flipped = True
        unit_normals = (cross / norms[:, None]).astype(np.float32)

        # Compact vertex welding per solid (exact float32 identity)
        tris_f32 = tris_ct.astype(np.float32)
        flat_v = tris_f32.reshape(-1, 3)
        uniq_v, inv_idx = np.unique(flat_v, axis=0, return_inverse=True)
        idx_tri = (inv_idx.reshape(-1, 3).astype(np.uint32)) + np.uint32(vert_offset)
        vert_offset += len(uniq_v)

        solid_id = len(solids)
        solids.append((mat_id, dens))
        all_verts.append(uniq_v)
        all_indices.append(idx_tri)
        for n in unit_normals:
            all_meta.append((float(n[0]), float(n[1]), float(n[2]), solid_id))

        bmin = uniq_v.min(axis=0)
        bmax = uniq_v.max(axis=0)
        print(
            f"Beamline solid[{solid_id}] '{cname}' ({ctype}, mat='{mat_name}' id={mat_id} rho={dens:.4f}): "
            f"{len(idx_tri)} tris, {len(uniq_v)} verts, vol={vol6/6.0:.4f} cm3"
            f"{' [flipped]' if flipped else ''}, CT-Z=[{bmin[2]:.3f}, {bmax[2]:.3f}] cm"
        )

    if not solids:
        hdr_blob = struct.pack("<4I7fI", 0, 0, 0, world_mat_id, float(world_dens), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0)
        return hdr_blob, b"", 0, 0

    verts_arr = np.ascontiguousarray(np.vstack(all_verts), dtype=np.float32)
    idx_arr = np.ascontiguousarray(np.vstack(all_indices), dtype=np.uint32)
    bbox_min = verts_arr.min(axis=0) - 1e-3
    bbox_max = verts_arr.max(axis=0) + 1e-3

    hdr_blob = struct.pack(
        "<4I7fI",
        len(solids),
        len(verts_arr),
        len(idx_arr),
        world_mat_id,
        float(world_dens),
        float(bbox_min[0]), float(bbox_min[1]), float(bbox_min[2]),
        float(bbox_max[0]), float(bbox_max[1]), float(bbox_max[2]),
        0,
    )
    solids_blob = b"".join(struct.pack("<If2I", mid, float(rho), 0, 0) for mid, rho in solids)
    meta_blob = b"".join(struct.pack("<3fI", nx, ny, nz, sid) for nx, ny, nz, sid in all_meta)
    payload = solids_blob + verts_arr.tobytes() + idx_arr.tobytes() + meta_blob
    return hdr_blob, payload, len(solids), len(idx_arr)


def build_beamline_magnets(params, target_name, rm_pat, trans_pat_cm, half_box_cm, mat_map):
    world_mat_name = get_str(params, "ge/world/material", "G4_AIR")
    if world_mat_name.lower() in ("vacuum", "g4_galactic"):
        world_mat_id, world_dens = 25, 0.0
    elif mat_map:
        world_mat_id, world_dens = resolve_material(world_mat_name, params, mat_map)
    else:
        world_mat_id, world_dens = 25, 0.00120479

    mags = []
    for cname in find_geometry_components(params):
        clow = cname.lower()
        if clow == "world" or clow == target_name.lower():
            continue
        gp = f"ge/{clow}/"
        field_str = (get_str(params, gp + "field", "") or "").lower()
        if field_str not in ("quadrupolemagnet", "dipolemagnet"):
            continue
        hlx = get_length_cm(params, gp + "hlx", 20.0)
        hly = get_length_cm(params, gp + "hly", 20.0)
        hlz = get_length_cm(params, gp + "hlz", 9.0)
        mat_name = get_str(params, gp + "material", world_mat_name)
        if mat_name.lower() in ("vacuum", "g4_galactic"):
            mid, dens = world_mat_id, 0.0
        else:
            mid, dens = resolve_material(mat_name, params, mat_map)

        _, trans_comp_cm = resolve_component_to_world(params, cname)
        center_ct = rm_pat @ (trans_comp_cm - trans_pat_cm) + half_box_cm

        if field_str == "quadrupolemagnet":
            ftype = 1
            gx = get_tesla_per_cm(params, gp + "magneticfieldgradientx", 0.0)
            gy = get_tesla_per_cm(params, gp + "magneticfieldgradienty", gx)
            fz = 0.0
            print(
                f"Beamline magnet[{len(mags)}] '{cname}' (Quadrupole, mat='{mat_name}' rho={dens:.5f}): "
                f"center_ct=({center_ct[0]:.2f},{center_ct[1]:.2f},{center_ct[2]:.2f}) cm, "
                f"HL=({hlx:.1f},{hly:.1f},{hlz:.1f}) cm, G=({gx*100:.2f}, {gy*100:.2f}) T/m"
            )
        else:
            ftype = 0
            bstr = get_tesla(params, gp + "magneticfieldstrength", 0.0)
            dx = get_float(params, gp + "magneticfielddirectionx", 0.0)
            dy = get_float(params, gp + "magneticfielddirectiony", 0.0)
            dz = get_float(params, gp + "magneticfielddirectionz", 0.0)
            dnorm = math.sqrt(dx * dx + dy * dy + dz * dz)
            if dnorm > 1e-12:
                dx, dy, dz = dx / dnorm, dy / dnorm, dz / dnorm
            gx, gy, fz = bstr * dx, bstr * dy, bstr * dz
            print(
                f"Beamline magnet[{len(mags)}] '{cname}' (Dipole, mat='{mat_name}' rho={dens:.5f}): "
                f"center_ct=({center_ct[0]:.2f},{center_ct[1]:.2f},{center_ct[2]:.2f}) cm, B=({gx:.3f},{gy:.3f},{fz:.3f}) T"
            )

        mags.append(struct.pack(
            "<2I2f3f3f3f3f",
            ftype, mid, float(dens), 0.0,
            float(center_ct[0]), float(center_ct[1]), float(center_ct[2]),
            float(hlx), float(hly), float(hlz),
            float(gx), float(gy), float(fz),
            0.0, 0.0, 0.0,
        ))

    mag_hdr = struct.pack("<2IfI", len(mags), world_mat_id, float(world_dens), 0)
    return mag_hdr, b"".join(mags), len(mags)


def main():
    env_phys = os.environ.get("DALAFLASH_PHYSICS", "")
    default_mat_json = (env_phys + ".materials.json") if env_phys else ""

    ap = argparse.ArgumentParser(description="Prepare compact DalaFlash binary case from TOPAS .txt + DICOM CT or Phantom")
    ap.add_argument("topas_file", help="Path to TOPAS .txt setup file")
    ap.add_argument("--ct-dir", help="Override DICOM CT directory path")
    ap.add_argument("--materials-json", default=default_mat_json,
                    help="Path to physics_tables.bin.materials.json (or set $DALAFLASH_PHYSICS)")
    ap.add_argument("--target-box", help="Optional TsBox component name to score on instead of TsDicomPatient (e.g. WaterPhantom)")
    ap.add_argument("--voxel-mm", type=float, default=1.0, help="Voxel size in mm when scoring on a uniform --target-box")
    ap.add_argument("--out", required=True, help="Output case.bin path")
    args = ap.parse_args()

    params = parse_topas_file(args.topas_file)
    mat_map = load_materials_map(args.materials_json) if args.materials_json else {}
    base_dir = os.path.dirname(os.path.abspath(args.topas_file))
    rasterized_children = set()

    # Locate TsDicomPatient component (unless --target-box is requested)
    patient_name = None
    if not args.target_box:
        for k_low, (_, val, orig_key) in params.items():
            if k_low.startswith("ge/") and k_low.endswith("/type") and val.strip().strip('"').lower() == "tsdicompatient":
                patient_name = orig_key.split("/")[1]
                break

    if patient_name:
        target_name = patient_name
        pp = f"ge/{patient_name.lower()}/"
        ct_dir = args.ct_dir or get_str(params, pp + "dicomdirectory")
        if not os.path.isabs(ct_dir):
            ct_dir = os.path.join(base_dir, ct_dir)

        print(f"Loading DICOM CT from {ct_dir} ...")
        hu_vol, (nx, ny, nz), (dx_cm, dy_cm, dz_cm) = load_dicom_ct(ct_dir)
        print(f"CT grid: nx={nx}, ny={ny}, nz={nz} ({nx*ny*nz:,} voxels), spacing=({dx_cm*10:.3f}, {dy_cm*10:.3f}, {dz_cm*10:.3f}) mm")

        mat_id, density, n_mat = apply_schneider(hu_vol, params, patient_name)
        print(f"Schneider materials: {n_mat} bins; density min={density.min():.5f}, max={density.max():.4f} g/cm3")
    else:
        # Uniform TsBox phantom target: prefer explicit --target-box, then DoseToMedium scorer component, then G4_WATER box
        target_name = args.target_box
        if not target_name:
            for k_low, (_, val, _) in params.items():
                if k_low.startswith("sc/") and k_low.endswith("/quantity") and val.strip().strip('"').lower() == "dosetomedium":
                    sc_pref = k_low[: -len("quantity")]
                    comp = get_str(params, sc_pref + "component", None)
                    if comp and (get_str(params, f"ge/{comp.lower()}/type", "") or "").lower() == "tsbox":
                        target_name = comp
                        break
        if not target_name:
            for cname in find_geometry_components(params):
                gp = f"ge/{cname.lower()}/"
                if cname.lower() == "world" or get_bool(params, gp + "isparallel", False):
                    continue
                if (get_str(params, gp + "type", "") or "").lower() == "tsbox":
                    m = (get_str(params, gp + "material", "") or "").lower()
                    if m in ("g4_water", "water"):
                        target_name = cname
                        break
        if not target_name:
            raise RuntimeError("No TsDicomPatient or water TsBox target found in TOPAS file (pass --target-box).")
        gp = f"ge/{target_name.lower()}/"
        hlx = get_length_cm(params, gp + "hlx", 0.0)
        hly = get_length_cm(params, gp + "hly", 0.0)
        hlz = get_length_cm(params, gp + "hlz", 0.0)
        xb = get_int(params, gp + "xbins", None)
        yb = get_int(params, gp + "ybins", None)
        zb = get_int(params, gp + "zbins", None)
        v_cm = args.voxel_mm * 0.1
        nx = xb if xb and xb > 1 else max(1, int(round(2.0 * hlx / v_cm)))
        ny = yb if yb and yb > 1 else max(1, int(round(2.0 * hly / v_cm)))
        nz = zb if zb and zb > 1 else max(1, int(round(2.0 * hlz / v_cm)))
        dx_cm, dy_cm, dz_cm = (2.0 * hlx) / nx, (2.0 * hly) / ny, (2.0 * hlz) / nz
        t_mat_name = get_str(params, gp + "material", "G4_WATER")
        t_mid, t_rho = resolve_material(t_mat_name, params, mat_map)
        mat_id = np.full((nz, ny, nx), t_mid, dtype=np.uint8)
        density = np.full((nz, ny, nx), t_rho, dtype=np.float32)
        n_mat = max(len(mat_map), t_mid + 1)
        print(
            f"Target box '{target_name}' ({t_mat_name}, id={t_mid}, rho={t_rho:.4f}): "
            f"{nx}x{ny}x{nz} ({nx*ny*nz:,} voxels), spacing=({dx_cm*10:.3f}, {dy_cm*10:.3f}, {dz_cm*10:.3f}) mm"
        )

        # Rasterize child TsBox slabs nested inside the voxelized target phantom
        rm_pat_tmp, trans_pat_tmp = resolve_component_to_world(params, target_name)
        half_tmp = np.array([0.5 * nx * dx_cm, 0.5 * ny * dy_cm, 0.5 * nz * dz_cm], dtype=np.float64)
        xc = (np.arange(nx, dtype=np.float64) + 0.5) * dx_cm
        yc = (np.arange(ny, dtype=np.float64) + 0.5) * dy_cm
        zc = (np.arange(nz, dtype=np.float64) + 0.5) * dz_cm
        for cname in find_geometry_components(params):
            clow = cname.lower()
            if clow in ("world", target_name.lower()):
                continue
            cgp = f"ge/{clow}/"
            if get_bool(params, cgp + "isparallel", False):
                continue
            parent_c = (get_str(params, cgp + "parent", "") or "").strip()
            ctype_c = (get_str(params, cgp + "type", "") or "").lower()
            if parent_c.lower() != target_name.lower() or ctype_c != "tsbox":
                continue
            cmat_name = get_str(params, cgp + "material", None)
            if not cmat_name:
                continue
            chx = get_length_cm(params, cgp + "hlx", 0.0)
            chy = get_length_cm(params, cgp + "hly", 0.0)
            chz = get_length_cm(params, cgp + "hlz", 0.0)
            if chx <= 0.0 or chy <= 0.0 or chz <= 0.0:
                continue
            cmid, crho = resolve_material(cmat_name, params, mat_map)
            _, ctrans_w = resolve_component_to_world(params, cname)
            c_ct = rm_pat_tmp @ (ctrans_w - trans_pat_tmp) + half_tmp
            mx = (xc >= c_ct[0] - chx) & (xc <= c_ct[0] + chx)
            my = (yc >= c_ct[1] - chy) & (yc <= c_ct[1] + chy)
            mz = (zc >= c_ct[2] - chz) & (zc <= c_ct[2] + chz)
            if np.any(mx) and np.any(my) and np.any(mz):
                mat_id[np.ix_(mz, my, mx)] = cmid
                density[np.ix_(mz, my, mx)] = crho
                n_mat = max(n_mat, cmid + 1)
                rasterized_children.add(cname)
                print(
                    f"  Embedded slab '{cname}' ({cmat_name}, id={cmid}, rho={crho:.4f}): "
                    f"center_ct=({c_ct[0]:.2f},{c_ct[1]:.2f},{c_ct[2]:.2f}) cm, "
                    f"HL=({chx:.2f},{chy:.2f},{chz:.2f}) cm"
                )

    rm_pat, trans_pat_cm = resolve_component_to_world(params, target_name)
    half_box_cm = np.array([0.5 * nx * dx_cm, 0.5 * ny * dy_cm, 0.5 * nz * dz_cm], dtype=np.float64)

    source_names = find_beam_names(params)
    beam_blobs = []
    phsp_blobs = []
    for sn in source_names:
        stype = (get_str(params, f"so/{sn.lower()}/type", "") or "").lower()
        if stype == "beam":
            beam_blobs.append(build_beam_spec(params, sn, rm_pat, trans_pat_cm, half_box_cm))
        elif stype == "phasespace":
            phsp_blobs.append(build_phsp_spec(params, sn, base_dir, rm_pat, trans_pat_cm, half_box_cm))
        else:
            raise ValueError(f"Unsupported source type '{stype}' for So/{sn}")
    seed = get_int(params, "ts/seed", 42)

    bl_hdr_blob, bl_payload_blob, n_bl_solids, n_bl_tris = build_beamline_geometry(
        params, base_dir, target_name, rm_pat, trans_pat_cm, half_box_cm, mat_map,
        skip_names=rasterized_children,
    )
    mag_hdr_blob, mag_payload_blob, n_mags = build_beamline_magnets(
        params, target_name, rm_pat, trans_pat_cm, half_box_cm, mat_map
    )

    case_hdr = struct.pack(
        "<5I3f4I",
        CASE_MAGIC,
        CASE_VERSION,
        nx,
        ny,
        nz,
        float(dx_cm),
        float(dy_cm),
        float(dz_cm),
        len(beam_blobs),
        n_mat,
        seed,
        len(phsp_blobs),
    )

    with open(args.out, "wb") as out:
        out.write(case_hdr)
        for blob in beam_blobs:
            out.write(blob)
        for blob in phsp_blobs:
            out.write(blob)
        out.write(np.ascontiguousarray(mat_id, dtype=np.uint8).tobytes())
        out.write(np.ascontiguousarray(density, dtype=np.float32).tobytes())
        out.write(bl_hdr_blob)
        if bl_payload_blob:
            out.write(bl_payload_blob)
        out.write(mag_hdr_blob)
        if mag_payload_blob:
            out.write(mag_payload_blob)

    sz_mb = os.path.getsize(args.out) / (1024 * 1024)
    print(
        f"Wrote {args.out} ({sz_mb:.1f} MB, {len(beam_blobs)} beams, {len(phsp_blobs)} phase-space sources, "
        f"{n_bl_solids} beamline solids / {n_bl_tris} tris, {n_mags} magnets)"
    )


if __name__ == "__main__":
    main()
