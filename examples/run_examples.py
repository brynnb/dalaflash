#!/usr/bin/env python3
"""
Runs DalaFlash on the three included water and slab OpenTOPAS examples
(6 MV photons, 12 MeV electrons, 150 MeV protons) with 64-bit energy-conservation
auditing and verifies physical depth-dose characteristics and numerical closure.
"""
import argparse
import os
import re
import struct
import subprocess
import sys
import tempfile
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_dose_bin(path: str):
    with open(path, "rb") as f:
        hdr = f.read(56)
        magic, ver, nx, ny, nz, dx, dy, dz, n_hist, gpu_s, tot_s = struct.unpack("<5I3fQ2d", hdr)
        assert magic == 0x464D4344, f"Unexpected dose magic {hex(magic)}"
        n_batches, mean_u = (0, 0.0)
        if ver >= 2:
            n_batches, mean_u = struct.unpack("<If", f.read(8))
        n_vox = nx * ny * nz
        dose = np.fromfile(f, dtype=np.float32, count=n_vox).reshape((nz, ny, nx))
    return dose, dict(nx=nx, ny=ny, nz=nz, dx=dx, dy=dy, dz=dz,
                      histories=n_hist, gpu_s=gpu_s, tot_s=tot_s,
                      batches=n_batches, uncert_pct=mean_u)


def parse_residual_ppm(stdout: str):
    m = re.search(r"Closure residual\s*:.*?([+-]?[0-9.]+)\s*ppm", stdout)
    return float(m.group(1)) if m else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--physics", default=os.environ.get("DALAFLASH_PHYSICS", ""),
                    help="Path to physics_tables.bin (or set $DALAFLASH_PHYSICS)")
    ap.add_argument("--materials-json", default="", help="Optional .materials.json sidecar path")
    ap.add_argument("--exe", default="", help="Optional path to compiled dalaflash binary")
    ap.add_argument("--batches", type=int, default=10, help="Number of batches per test (default: 10)")
    args = ap.parse_args()

    if not args.physics or not os.path.isfile(args.physics):
        raise SystemExit("Pass --physics /path/to/physics_tables.bin (or set $DALAFLASH_PHYSICS).")

    exe = args.exe
    if not exe:
        for rel in ("build/dalaflash", "build_macos/dalaflash"):
            cand = os.path.join(ROOT, rel)
            if os.path.isfile(cand):
                exe = cand
                break
    if not exe or not os.path.isfile(exe):
        raise SystemExit("Compiled dalaflash binary not found. Build with CMake or ./build_macos.sh first.")

    tests = [
        # (label, topas_file, roi_half_vox, expected_peak_cm_range)
        ("6 MV Photons (Water)",        "examples/water_6mv_photon.txt",    12, (1.0, 2.6)),
        ("12 MeV Electrons (Water)",    "examples/water_12mev_electron.txt", 6, (1.5, 4.0)),
        ("150 MeV Protons (Bone+Lung)", "examples/slab_150mev_proton.txt",   2, (15.5, 19.5)),
    ]

    print(f"Executable : {exe}")
    print(f"Physics    : {args.physics}")
    print("-" * 88)
    print(f"{'Case':<28s} {'Histories':>10s} {'GPU Time':>10s} {'Rate':>11s} {'Peak Depth':>11s} {'Closure':>11s}")
    print("-" * 88)

    all_ok = True
    with tempfile.TemporaryDirectory(prefix="dalaflash_ex_") as tmp:
        for label, rel_txt, hw, (z_lo, z_hi) in tests:
            topas_txt = os.path.join(ROOT, rel_txt)
            out_bin = os.path.join(tmp, os.path.basename(rel_txt).replace(".txt", ".dose.bin"))
            cmd = [
                sys.executable, os.path.join(ROOT, "scripts/run_topas_gpu.py"),
                topas_txt,
                "--physics", args.physics,
                "--exe", exe,
                "--batches", str(args.batches),
                "--energy-audit",
                "--out-bin", out_bin,
            ]
            if args.materials_json:
                cmd += ["--materials-json", args.materials_json]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                print(f"FAIL: {label}\n{proc.stdout}\n{proc.stderr}", file=sys.stderr)
                all_ok = False
                continue

            dose, meta = load_dose_bin(out_bin)
            # Central-axis depth-dose curve averaged over central ROI inside beam core
            cx, cy = meta["nx"] // 2, meta["ny"] // 2
            pdd = dose[:, cy - hw : cy + hw, cx - hw : cx + hw].mean(axis=(1, 2))
            z_cm = (np.arange(meta["nz"]) + 0.5) * meta["dz"]
            z_peak = float(z_cm[int(np.argmax(pdd))])
            res_ppm = parse_residual_ppm(proc.stdout)
            rate_ms = meta["histories"] / max(meta["gpu_s"], 1e-9) * 1e-6

            ok_peak = (z_lo <= z_peak <= z_hi)
            ok_closure = (res_ppm is not None and abs(res_ppm) <= 1.0)
            status = "" if (ok_peak and ok_closure) else "  [CHECK]"
            if not (ok_peak and ok_closure):
                all_ok = False

            res_str = f"{res_ppm:+.3f} ppm" if res_ppm is not None else "n/a"
            print(f"{label:<28s} {meta['histories']:>10,d} {meta['gpu_s']:>8.3f} s {rate_ms:>8.2f} M/s {z_peak:>8.2f} cm {res_str:>11s}{status}")

    print("-" * 88)
    if not all_ok:
        raise SystemExit("One or more example validation checks failed.")
    print("All example GPU validation tests passed.")


if __name__ == "__main__":
    main()
