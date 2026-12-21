#!/usr/bin/env python3
"""
Append cut-conditioned Seltzer-Berger bremsstrahlung quantile tables (SBQ1, v4)
with Migdal density suppression to a DalaFlash v3 physics table using public
Geant4 G4EMLOW (brem_SB/br<Z>) differential cross-section data.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import re
import struct
import numpy as np

# Standard IUPAC atomic numbers and atomic masses (g/mol), indexed by both symbol and full name
_ELEMENTS_BASE = [
    ("H",  "Hydrogen",   1,   1.008),
    ("He", "Helium",     2,   4.0026),
    ("Li", "Lithium",    3,   6.94),
    ("Be", "Beryllium",  4,   9.0122),
    ("B",  "Boron",      5,  10.81),
    ("C",  "Carbon",     6,  12.011),
    ("N",  "Nitrogen",   7,  14.007),
    ("O",  "Oxygen",     8,  15.999),
    ("F",  "Fluorine",   9,  18.998),
    ("Ne", "Neon",      10,  20.180),
    ("Na", "Sodium",    11,  22.990),
    ("Mg", "Magnesium", 12,  24.305),
    ("Al", "Aluminum",  13,  26.982),
    ("Si", "Silicon",   14,  28.085),
    ("P",  "Phosphorus",15,  30.974),
    ("S",  "Sulfur",    16,  32.06),
    ("Cl", "Chlorine",  17,  35.45),
    ("Ar", "Argon",     18,  39.948),
    ("K",  "Potassium", 19,  39.098),
    ("Ca", "Calcium",   20,  40.078),
    ("Ti", "Titanium",  22,  47.867),
    ("Cr", "Chromium",  24,  51.996),
    ("Mn", "Manganese", 25,  54.938),
    ("Fe", "Iron",      26,  55.845),
    ("Co", "Cobalt",    27,  58.933),
    ("Ni", "Nickel",    28,  58.693),
    ("Cu", "Copper",    29,  63.546),
    ("Zn", "Zinc",      30,  65.38),
    ("Mo", "Molybdenum",42,  95.95),
    ("Ag", "Silver",    47, 107.868),
    ("Sn", "Tin",       50, 118.71),
    ("I",  "Iodine",    53, 126.904),
    ("Ba", "Barium",    56, 137.327),
    ("Gd", "Gadolinium",64, 157.25),
    ("Ta", "Tantalum",  73, 180.948),
    ("W",  "Tungsten",  74, 183.84),
    ("Pt", "Platinum",  78, 195.084),
    ("Au", "Gold",      79, 196.967),
    ("Pb", "Lead",      82, 207.2),
    ("Bi", "Bismuth",   83, 208.98),
]

ELEMENT = {}
ATOMIC_MASS_BY_Z = {}
for _sym, _name, _z, _a in _ELEMENTS_BASE:
    ELEMENT[_sym] = (_z, _a)
    ELEMENT[_name] = (_z, _a)
    ATOMIC_MASS_BY_Z[_z] = _a
ELEMENT["Aluminium"] = ELEMENT["Aluminum"]

NA = 6.02214076e23
ME = 0.51099895
MIGDAL = 4.0 * math.pi * 2.8179403262e-13 * (3.86159268e-11) ** 2  # cm^3
NQ = 257


def load_materials(materials_json: Path, schneider: Path | None = None, extra_materials: Path | None = None):
    """Resolve ordered list of (name, density_g_cm3, {Z: atoms_per_gram})."""
    meta = json.loads(materials_json.read_text())

    fallback_by_name = {
        "G4_WATER": {"H": 2.0 * 1.008, "O": 15.999},
        "G4_AIR": {"C": 0.000124, "N": 0.755268, "O": 0.231781, "Ar": 0.012827},
        "G4_PLEXIGLASS": {"H": 0.080541, "C": 0.599846, "O": 0.319613},
    }
    for sym, _, _, _ in _ELEMENTS_BASE:
        fallback_by_name[f"G4_{sym}"] = {sym: 1.0}

    if schneider and schneider.exists():
        text = schneider.read_text()
        m_el = re.search(r"SchneiderElements\s*=\s*\d+(.+)", text)
        if m_el:
            names = m_el[1].replace('"', "").split()
            for idx, line in re.findall(r"SchneiderMaterialsWeight(\d+)\s*=\s*\d+(.+)", text):
                w = list(map(float, line.split("#")[0].split()))
                if len(w) != len(names):
                    raise ValueError(f"Schneider weight count mismatch for bin {idx}")
                fallback_by_name[f"SchneiderMat_{idx}"] = dict(zip(names, w))

    if extra_materials and extra_materials.exists():
        for line in extra_materials.read_text().splitlines():
            row = line.split("#")[0].split()
            if not row:
                continue
            if row[0] == "CUSTOM":
                fallback_by_name[row[1]] = {e: float(w) for e, w in (x.split(":") for x in row[3:])}
            elif row[0] == "NIST" and row[2] in fallback_by_name:
                fallback_by_name[row[1]] = fallback_by_name[row[2]]

    result = []
    for key in sorted(meta, key=lambda k: meta[k]["id"]):
        entry = meta[key]
        if entry["id"] != len(result):
            raise ValueError(f"Non-contiguous material id for {key}")
        mix = entry.get("elements") or fallback_by_name.get(key)
        if not mix:
            raise ValueError(
                f"Missing elemental composition for '{key}'. Re-export with tools/g4_export_tables "
                f"(which embeds 'elements' in .materials.json) or pass --schneider / --extra-materials."
            )
        w_sum = sum(float(w) for w in mix.values() if float(w) > 0.0)
        atoms = {}
        for el, w in mix.items():
            wf = float(w)
            if wf <= 0.0:
                continue
            z, a = ELEMENT[el]
            atoms[z] = atoms.get(z, 0.0) + (wf / w_sum) * NA / a
        result.append((key, float(entry["density_g_cm3"]), atoms))
    return result


def load_sb_differential(brem_dir: Path, atoms: dict[int, float]):
    values = 0.0
    x = y = None
    for z, n in atoms.items():
        a = np.fromstring((brem_dir / f"br{z}").read_text(), sep=" ")
        nx, ny = map(int, a[1:3])
        xx, yy = a[3 : 3 + nx], a[3 + nx : 3 + nx + ny]
        if x is None:
            x, y = xx, yy
        elif not np.array_equal(x, xx) or not np.array_equal(y, yy):
            raise ValueError(f"G4EMLOW brem_SB grid mismatch at Z={z}")
        values = values + a[3 + nx + ny :].reshape(ny, nx) * (n * z * z * 1e-27)
    return x, y, values


def generate_sb_quantiles(base: bytes, brem_dir: Path, mats):
    magic, ver, nm, ne, nq, emin, emax, _, _, cut = struct.unpack_from("<5I5f", base)
    if ver != 3 or magic != 0x464D4350 or not (0 < emin < cut < emax):
        raise ValueError(f"Expected v3 FMCP physics table, got magic={hex(magic)} ver={ver}")
    if len(mats) != nm:
        raise ValueError(f"Material count mismatch: table={nm}, json={len(mats)}")
    zeff = np.frombuffer(base, "<f4", nm, 48 + 4 * (11 * nm * ne + nm))
    grid = np.geomspace(emin, emax, ne)
    p = np.linspace(0.0, 1.0, NQ)

    for i, (name, rho, atoms) in enumerate(mats):
        nel = sum(z * n for z, n in atoms.items())
        if abs(sum(z * z * n for z, n in atoms.items()) / nel / zeff[i] - 1.0) > 0.002:
            raise ValueError(f"Material composition check failed for {name} (table Zeff={zeff[i]})")
        x, y, v = load_sb_differential(brem_dir, atoms)
        if np.log(emax) > y[-1] or np.log(cut) < y[0]:
            raise ValueError("Energy grid exceeds G4EMLOW brem_SB coverage")
        rows = np.empty((ne, NQ), dtype="<f4")
        for j, e in enumerate(grid):
            if e <= cut:
                rows[j] = p
                continue
            le = np.log(e)
            iy = int(np.clip(np.searchsorted(y, le), 1, len(y) - 1))
            t = (le - y[iy - 1]) / (y[iy] - y[iy - 1])
            curve = (1.0 - t) * v[iy - 1] + t * v[iy]
            span = math.log(e / cut)
            u = np.unique(np.r_[np.linspace(0.0, 1.0, 1025), 1.0 + np.log(x[x > cut / e]) / span])
            k = cut * np.exp(span * u)
            dens = MIGDAL * rho * nel * (e + ME) ** 2
            w = np.interp(k / e, x, curve) / (1.0 + dens / (k * k))
            cdf = np.r_[0.0, np.cumsum((w[:-1] + w[1:]) * np.diff(u))]
            rows[j] = np.interp(p, cdf / cdf[-1], u)
        if not np.isfinite(rows).all() or (np.diff(rows) < 0).any():
            raise ValueError(f"Invalid SBQ1 quantile table generated for {name}")
        yield rows


def pack_sb(v3_path: Path, emlow_dir: Path, output_path: Path,
            materials_json: Path, schneider: Path | None, extra_materials: Path | None):
    base = v3_path.read_bytes()
    mats = load_materials(materials_json, schneider, extra_materials)
    rows = list(generate_sb_quantiles(base, emlow_dir / "brem_SB", mats))
    with output_path.open("xb") as f:
        f.write(base[:4] + struct.pack("<I", 4) + base[8:])
        f.write(struct.pack("<4sI", b"SBQ1", NQ))
        for r in rows:
            r.tofile(f)
    print(f"Wrote v4 SBQ1 physics table -> {output_path} (sha256={hashlib.sha256(output_path.read_bytes()).hexdigest()})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("v3", type=Path, help="Input v3 physics_tables.bin exported by tools/g4_export_tables")
    ap.add_argument("emlow", type=Path, help="Path to Geant4 G4EMLOW data directory (containing brem_SB/)")
    ap.add_argument("output", type=Path, help="Output v4 physics table path")
    ap.add_argument("--materials-json", type=Path, default=None,
                    help="Path to physics_tables.bin.materials.json (default: <v3>.materials.json)")
    ap.add_argument("--schneider", type=Path, default=None, help="Optional HUtoMaterialSchneider.txt fallback")
    ap.add_argument("--extra-materials", type=Path, default=None, help="Optional extra materials text file fallback")
    args = ap.parse_args()
    mjson = args.materials_json or Path(str(args.v3) + ".materials.json")
    pack_sb(args.v3, args.emlow, args.output, mjson, args.schneider, args.extra_materials)
