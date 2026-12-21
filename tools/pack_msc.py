#!/usr/bin/env python3
"""
Append material-resolved screened mixed multiple Coulomb scattering tables
(MSC1, v5: McKinley-Feshbach nuclear elastic + atomic electron elastic +
above-cut Moller transport moment) to a DalaFlash v4 SBQ1 physics table.
"""
from pathlib import Path
import argparse
import hashlib
import struct
import numpy as np

from pack_sb import ATOMIC_MASS_BY_Z, ME, load_materials

ALPHA = 1.0 / 137.035999
RE = 2.8179403262e-13  # cm
N_INV_CDF = 129
# Inverse CDF nodes clustered toward rare large-angle deflections
U_GRID = 1.0 - (1.0 - np.linspace(0.0, 1.0, N_INV_CDF)) ** 4


def moller_delta_moment(e, cut, rate):
    """First transport moment of explicit above-cut Moller knock-on scattering."""
    x0 = np.minimum(0.5, cut / e)
    x = x0 * (0.5 / x0) ** np.linspace(0.0, 1.0, 257)
    g = 1.0 + e / ME
    r = x / (1.0 - x)
    w = (1.0 - (2.0 * g - 1.0) / (g * g) * r + r * r + ((g - 1.0) / g * x) ** 2) / x
    s2 = 2.0 * ME * x / (e * (1.0 - x) + 2.0 * ME)
    t = s2 / (1.0 + np.sqrt(1.0 - s2))
    w[:, [0, -1]] *= 0.5
    return np.where(x0 < 0.5, rate * (w * t).sum(1, keepdims=True) / w.sum(1, keepdims=True), 0.0)


def generate_msc_rows(E, cut, base, atoms, q_sep):
    e = E[:, None]
    p2 = e * (e + 2.0 * ME)
    beta2 = p2 / (e + ME) ** 2
    c = 2.0 * np.pi * (RE * ME) ** 2 / (p2 * beta2)

    tc = np.minimum(2.0, q_sep * q_sep / (2.0 * p2))
    mesh = np.linspace(0.0, 1.0, 513)
    y = np.hstack((np.log(tc) - 31.0 * (1.0 - mesh[:-1]), np.log(tc) + np.log(2.0 / tc) * mesh))
    t = np.exp(y)
    d = np.minimum(cut, 0.5 * e)
    s2 = 2.0 * ME * d / (e * (e - d + 2.0 * ME))
    te = s2 / (1.0 + np.sqrt(1.0 - s2))

    electron = 0.0
    kernel = np.zeros_like(t)
    h = np.sqrt(t * 0.5)
    for z, n in atoms.items():
        z23 = z ** (2.0 / 3.0)
        scr = 1.0 if z == 1 else np.minimum(
            1.13 * z,
            1.13 + 3.76 * (ALPHA * z) ** 2 / beta2 * np.sqrt(e / (e + ME * z23)),
        )
        a = 0.5 * (ALPHA * ME / 0.88534) ** 2 * z23 * scr / p2
        l = np.log1p(te / a)
        electron += c * n * z * (l - te / (te + a) - 0.5 * beta2 * (te - 2.0 * a * l + a * te / (te + a)))
        # Leading McKinley-Feshbach spin correction and nuclear form factor
        f_nuc = 3.097e-6 if z == 1 else 6.937e-6 * ATOMIC_MASS_BY_Z[z] ** 0.54
        spin = 1.0 - beta2 * h * h + np.pi * ALPHA * z * np.sqrt(beta2) * h * (1.0 - h)
        kernel += c * n * z * z * spin * t / ((t + a) ** 2 * (1.0 + f_nuc * p2 * t) ** 4)

    dy = np.diff(y) * 0.5
    mom = kernel * t
    sums = (mom[:, 1:] + mom[:, :-1]) * dy
    nuc = sums.sum(1, keepdims=True)
    soft = sums[:, :512].sum(1, keepdims=True)
    rates = ((kernel[:, 1:] + kernel[:, :-1]) * dy)[:, 512:]
    rate = rates.sum(1, keepdims=True)
    delta = moller_delta_moment(e, cut, base[7, :, None])

    elastic = nuc + electron
    data = np.empty((len(e), 4 + N_INV_CDF), "<f4")
    data[:, :4] = np.hstack((elastic + delta, soft + electron, rate, delta))
    for i, r in enumerate(rate[:, 0]):
        data[i, 4:] = np.interp(U_GRID, np.r_[0.0, np.cumsum(rates[i]) / r], y[i, 512:]) if r else np.log(2.0)
    if not np.isfinite(data).all() or (np.diff(data[:, 4:]) < 0).any():
        raise ValueError("Invalid MSC1 inverse CDF generated")
    return data


def pack_msc(v4_path: Path, output_path: Path, q_sep: float,
             materials_json: Path, schneider: Path | None, extra_materials: Path | None):
    b = v4_path.read_bytes()
    magic, v, nm, ne, _, emin, emax, _, _, cut = struct.unpack_from("<5I5f", b)
    mats = load_materials(materials_json, schneider, extra_materials)
    if magic != 0x464D4350 or v != 4 or nm != len(mats) or not (0 < emin < cut < emax) or not (q_sep > 0):
        raise ValueError("Expected valid v4 SBQ1 physics table and positive separator")
    if b[-(8 + nm * ne * 257 * 4) :][:8] != struct.pack("<4sI", b"SBQ1", 257):
        raise ValueError("Missing trailing SBQ1 block in v4 physics table")
    base = np.frombuffer(b, "<f4", 11 * nm * ne, 48).reshape(11, nm, ne).astype(float)
    zeff = np.frombuffer(b, "<f4", nm, 48 + 4 * (11 * nm * ne + nm))
    E = np.geomspace(emin, emax, ne)

    data = []
    for i, (name, rho, atoms) in enumerate(mats):
        if abs(sum(n * z * z for z, n in atoms.items()) / sum(z * n for z, n in atoms.items()) / zeff[i] - 1.0) > 0.002:
            raise ValueError(f"Material composition mismatch for {name}")
        data.append(generate_msc_rows(E, cut, base[:, i, :], atoms, q_sep))

    with output_path.open("xb") as f:
        f.write(b[:4] + struct.pack("<I", 5) + b[8:])
        f.write(struct.pack("<4sIf", b"MSC1", 4 + N_INV_CDF, q_sep))
        np.asarray(data).tofile(f)
    print(f"Wrote v5 MSC1 physics table -> {output_path} (sha256={hashlib.sha256(output_path.read_bytes()).hexdigest()})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("v4", type=Path, help="Input v4 SBQ1 physics table produced by tools/pack_sb.py")
    ap.add_argument("output", type=Path, help="Output v5 MSC1 physics table path")
    ap.add_argument("--separator", type=float, default=0.5, help="Momentum-transfer separator q_c in MeV/c (default: 0.5)")
    ap.add_argument("--materials-json", type=Path, default=None,
                    help="Path to physics_tables.bin.materials.json (default: <v4>.materials.json)")
    ap.add_argument("--schneider", type=Path, default=None, help="Optional HUtoMaterialSchneider.txt fallback")
    ap.add_argument("--extra-materials", type=Path, default=None, help="Optional extra materials text file fallback")
    args = ap.parse_args()
    mjson = args.materials_json or Path(str(args.v4) + ".materials.json")
    pack_msc(args.v4, args.output, args.separator, mjson, args.schneider, args.extra_materials)
