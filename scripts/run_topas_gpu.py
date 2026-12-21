#!/usr/bin/env python3
"""
One-command runner: takes a TOPAS .txt beam-on-CT or water-phantom setup, prepares the compact
binary case, runs DalaFlash on the GPU (AMD HIP or Apple Metal), and optionally exports a
32-bit DICOM RT Dose volume.
"""

import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def detect_default_exe():
    for rel in ("build/dalaflash", "build_macos/dalaflash"):
        p = os.path.join(ROOT, rel)
        if os.path.isfile(p):
            return p
    return os.path.join(ROOT, "build/dalaflash")


def main():
    ap = argparse.ArgumentParser(description="Run a TOPAS .txt setup on GPU with DalaFlash")
    ap.add_argument("topas_file", help="Path to TOPAS .txt setup file")
    ap.add_argument("--ct-dir", help="Override DICOM CT directory")
    ap.add_argument("--physics", default=os.environ.get("DALAFLASH_PHYSICS", ""),
                    help="Path to Geant4-exported physics_tables.bin (or set $DALAFLASH_PHYSICS)")
    ap.add_argument("--materials-json", help="Optional override path to .materials.json sidecar")
    ap.add_argument("--exe", default=detect_default_exe(), help="Path to compiled dalaflash executable")
    ap.add_argument("--target-box", help="Optional TsBox component name to score on instead of TsDicomPatient")
    ap.add_argument("--voxel-mm", type=float, default=1.0, help="Voxel size in mm for uniform TsBox phantoms without explicit X/Y/ZBins")
    ap.add_argument("--out-bin", required=True, help="Output DalaFlash binary dose file")
    ap.add_argument("--out-dcm", help="Optional output 32-bit DICOM RT Dose file")
    ap.add_argument("--out-uncert-dcm", help="Optional output 32-bit DICOM for 1-sigma statistical uncertainty [Gy]")
    ap.add_argument("--histories-per-beam", type=int, default=0, help="Override histories per beam (0 = use TOPAS file)")
    ap.add_argument("--phsp-multiple-use", type=int, default=0, help="Override PhaseSpaceMultipleUse (0 = use TOPAS file)")
    ap.add_argument("--batches", type=int, default=20, help="Number of independent batches for uncertainty estimation")
    ap.add_argument("--target-uncert-pct", type=float, default=0.0, help="Auto-stop when >50%% dose mean uncertainty <= target %% (0 = off)")
    ap.add_argument("--max-batches", type=int, default=200, help="Max batches cap when auto-stopping")
    ap.add_argument("--seed", type=int, default=0, help="Override RNG seed (0 = use TOPAS file)")
    ap.add_argument("--electron-transport", type=int, default=1, choices=[0, 1], help="1 = condensed-history e- tracking, 0 = local kerma")
    ap.add_argument("--ecut-kev", type=float, default=5.0, help="Electron tracking cutoff in keV")
    ap.add_argument("--energy-audit", action="store_true", help="Enable 64-bit GPU energy conservation audit")
    args = ap.parse_args()

    if not args.physics or not os.path.isfile(args.physics):
        raise RuntimeError("Missing physics table: pass --physics /path/to/physics_tables.bin or set $DALAFLASH_PHYSICS")

    case_bin = os.path.splitext(args.out_bin)[0] + ".case.bin"
    mat_json = args.materials_json or (args.physics + ".materials.json")
    prep_cmd = [sys.executable, os.path.join(ROOT, "scripts/prepare_case.py"), args.topas_file, "--out", case_bin]
    if os.path.exists(mat_json):
        prep_cmd += ["--materials-json", mat_json]
    if args.ct_dir:
        prep_cmd += ["--ct-dir", args.ct_dir]
    if args.target_box:
        prep_cmd += ["--target-box", args.target_box]
    if args.voxel_mm != 1.0:
        prep_cmd += ["--voxel-mm", str(args.voxel_mm)]
    subprocess.run(prep_cmd, check=True)

    run_cmd = [
        args.exe,
        "--case", case_bin,
        "--physics", args.physics,
        "--out", args.out_bin,
        "--batches", str(args.batches),
        "--max-batches", str(args.max_batches),
        "--electron-transport", str(args.electron_transport),
        "--ecut-kev", str(args.ecut_kev),
    ]
    if args.energy_audit:
        run_cmd += ["--energy-audit"]
    if args.histories_per_beam > 0:
        run_cmd += ["--histories-per-beam", str(args.histories_per_beam)]
    if args.phsp_multiple_use > 0:
        run_cmd += ["--phsp-multiple-use", str(args.phsp_multiple_use)]
    if args.target_uncert_pct > 0.0:
        run_cmd += ["--target-uncert-pct", str(args.target_uncert_pct)]
    if args.seed > 0:
        run_cmd += ["--seed", str(args.seed)]
    subprocess.run(run_cmd, check=True)

    if args.out_dcm or args.out_uncert_dcm:
        ct_dir = args.ct_dir
        if not ct_dir:
            sys.path.insert(0, os.path.join(ROOT, "scripts"))
            from prepare_case import parse_topas_file
            params = parse_topas_file(args.topas_file)
            for k, (_, v, _) in params.items():
                if k.endswith("/dicomdirectory"):
                    raw_dir = v.strip().strip('"').strip("'")
                    ct_dir = raw_dir if os.path.isabs(raw_dir) else os.path.join(os.path.dirname(os.path.abspath(args.topas_file)), raw_dir)
                    break
        if not ct_dir:
            raise RuntimeError("Could not infer CT DICOM directory; pass --ct-dir with --out-dcm")
        exp_cmd = [
            sys.executable, os.path.join(ROOT, "scripts/export_rtdose.py"),
            "--dose-bin", args.out_bin,
            "--ct-dir", ct_dir,
            "--out-dcm", args.out_dcm or (os.path.splitext(args.out_bin)[0] + ".dcm"),
        ]
        if args.out_uncert_dcm:
            exp_cmd += ["--out-uncert-dcm", args.out_uncert_dcm]
        subprocess.run(exp_cmd, check=True)


if __name__ == "__main__":
    main()
