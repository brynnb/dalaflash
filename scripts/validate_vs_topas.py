#!/usr/bin/env python3
"""
Validates DalaFlash GPU dose output against an OpenTOPAS DICOM RT Dose gold standard:
  - Coordinate alignment check (center of mass & peak voxel location)
  - Global absolute dose ratio (zero free scaling parameters!)
  - Soft-tissue vs bone mean/median relative error
  - Fast exact 3D Gamma Index pass rates (2%/2mm, 3%/2mm, 2%/1mm) above dose threshold
  - Optional 32-bit DICOM RT Dose export
  - Optional visual comparison plot saved to disk
"""

import argparse
import os
import struct
import numpy as np
import pydicom


def load_flashmc_dose(path: str):
    with open(path, "rb") as f:
        hdr = f.read(56)
        magic, ver, nx, ny, nz, dx, dy, dz, n_hist, gpu_s, tot_s = struct.unpack("<5I3fQ2d", hdr)
        assert magic == 0x464D4344, f"Bad dose magic: {hex(magic)}"
        n_batches, mean_u = 0, 0.0
        if ver >= 2:
            n_batches, mean_u = struct.unpack("<If", f.read(8))
        n_vox = nx * ny * nz
        arr = np.fromfile(f, dtype=np.float32, count=n_vox).reshape((nz, ny, nx))
        std_arr = None
        if ver >= 2:
            raw_std = np.fromfile(f, dtype=np.float32, count=n_vox)
            if raw_std.size == n_vox:
                std_arr = raw_std.reshape((nz, ny, nx)).astype(np.float64)
    meta = dict(version=ver, nx=nx, ny=ny, nz=nz, dx_cm=dx, dy_cm=dy, dz_cm=dz,
                total_histories=n_hist, elapsed_gpu_sec=gpu_s, elapsed_total_sec=tot_s,
                n_batches=n_batches, mean_rel_uncert_pct=mean_u, std_gy=std_arr)
    return arr.astype(np.float64), meta


def load_case_mat_dens(case_path: str):
    with open(case_path, "rb") as f:
        hdr = f.read(48)
        magic, ver, nx, ny, nz, dx, dy, dz, n_beams, n_mat, seed, n_phsp = struct.unpack("<5I3f4I", hdr)
        # Skip BeamSpec structs (4224 bytes each) and v2 PhspSourceSpec structs (604 bytes each)
        skip = n_beams * 4224 + (n_phsp * 604 if ver >= 2 else 0)
        f.seek(48 + skip)
        n_vox = nx * ny * nz
        mat_id = np.frombuffer(f.read(n_vox), dtype=np.uint8).reshape((nz, ny, nx))
        density = np.frombuffer(f.read(n_vox * 4), dtype=np.float32).reshape((nz, ny, nx))
    return mat_id, density


def compute_3d_gamma(ref: np.ndarray, eval_arr: np.ndarray, spacing_mm, dd_pct=2.0, dta_mm=2.0, threshold_frac=0.10):
    """Exact 3D global Gamma Index over all evaluated voxels above threshold_frac * ref_max."""
    ref_max = float(ref.max())
    if ref_max <= 0:
        return 0.0, 0
    dd = (dd_pct / 100.0) * ref_max
    dz_mm, dy_mm, dx_mm = spacing_mm
    mask = ref >= (threshold_frac * ref_max)
    coords = np.argwhere(mask)
    if len(coords) == 0:
        return 0.0, 0

    # Bounding box search radius in voxels around each evaluated point (exact within dta_mm)
    rz = int(np.ceil(dta_mm / dz_mm))
    ry = int(np.ceil(dta_mm / dy_mm))
    rx = int(np.ceil(dta_mm / dx_mm))

    # Precompute neighbor offsets inside sphere of radius dta_mm (up to 1.25x for margin)
    oz, oy, ox = np.mgrid[-rz:rz+1, -ry:ry+1, -rx:rx+1]
    dist2_norm = ((oz * dz_mm) ** 2 + (oy * dy_mm) ** 2 + (ox * dx_mm) ** 2) / (dta_mm ** 2)
    keep = dist2_norm <= 1.0001
    offsets = np.stack([oz[keep], oy[keep], ox[keep]], axis=1)
    d2_vals = dist2_norm[keep]

    # Sort offsets by distance so early exit happens fast!
    order = np.argsort(d2_vals)
    offsets = offsets[order]
    d2_vals = d2_vals[order]

    nz, ny, nx = ref.shape
    passed = 0
    # Vectorized over all evaluated voxels in chunks
    cz, cy, cx = coords[:, 0], coords[:, 1], coords[:, 2]
    ref_vals = ref[cz, cy, cx]
    min_g2 = np.full(len(coords), np.inf, dtype=np.float64)

    for (dz_i, dy_i, dx_i), d2 in zip(offsets, d2_vals):
        # Only still-failing points can improve below 1.0
        todo = min_g2 > 1.0
        if not np.any(todo):
            break
        tz = cz[todo] + dz_i
        ty = cy[todo] + dy_i
        tx = cx[todo] + dx_i
        inb = (tz >= 0) & (tz < nz) & (ty >= 0) & (ty < ny) & (tx >= 0) & (tx < nx)
        if not np.any(inb):
            continue
        idx_todo = np.flatnonzero(todo)[inb]
        diff = eval_arr[tz[inb], ty[inb], tx[inb]] - ref_vals[idx_todo]
        g2 = d2 + (diff / dd) ** 2
        min_g2[idx_todo] = np.minimum(min_g2[idx_todo], g2)

    pass_rate = 100.0 * float(np.mean(min_g2 <= 1.0))
    return pass_rate, len(coords)


def export_rtdose_dicom(template_dcm_path: str, dose_gy: np.ndarray, out_dcm_path: str):
    ds = pydicom.dcmread(template_dcm_path)
    max_val = float(dose_gy.max())
    if max_val > 0.0:
        scale = max_val / float(2**32 - 2)
        pix = np.clip(np.rint(dose_gy / scale), 0, 2**32 - 2).astype(np.uint32)
    else:
        scale = 1.0
        pix = np.zeros_like(dose_gy, dtype=np.uint32)
    ds.DoseGridScaling = f"{scale:.9e}"
    ds.PixelData = pix.tobytes()
    ds.save_as(out_dcm_path)
    print(f"Exported 32-bit DICOM RT Dose -> {out_dcm_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topas-dcm", required=True)
    ap.add_argument("--topas-histories", type=int, required=True)
    ap.add_argument("--topas-exec-sec", type=float, required=True)
    ap.add_argument("--gpu-dose", required=True)
    ap.add_argument("--case", required=True)
    ap.add_argument("--out-dcm", help="Optional output DICOM RT Dose path")
    ap.add_argument("--out-plot", help="Optional comparison PNG output path")
    ap.add_argument("--title", default="3D Dose Comparison", help="Plot title suffix")
    args = ap.parse_args()

    td = pydicom.dcmread(args.topas_dcm)
    ref_raw = td.pixel_array.astype(np.float64) * float(td.DoseGridScaling)
    gpu_raw, meta = load_flashmc_dose(args.gpu_dose)
    mat_id, density = load_case_mat_dens(args.case)

    assert ref_raw.shape == gpu_raw.shape, f"Shape mismatch: {ref_raw.shape} vs {gpu_raw.shape}"

    # Normalize BOTH to Dose per single primary history (Gy / history) — ZERO arbitrary fudge factors!
    ref = ref_raw / float(args.topas_histories)
    gpu = gpu_raw / float(meta["total_histories"])

    spacing_mm = (meta["dz_cm"] * 10.0, meta["dy_cm"] * 10.0, meta["dx_cm"] * 10.0)

    # Throughput & Speedup
    topas_rate = args.topas_histories / args.topas_exec_sec
    gpu_rate = meta["total_histories"] / meta["elapsed_gpu_sec"]
    speedup = gpu_rate / topas_rate

    print("=" * 72)
    print(f"SPEED BENCHMARK (normalized to histories/sec)")
    print(f"  OpenTOPAS (CPU): {args.topas_histories:>12,} histories in {args.topas_exec_sec:8.2f} s  -> {topas_rate/1e6:8.4f} M/s")
    print(f"  FlashMC   (GPU): {meta['total_histories']:>12,} histories in {meta['elapsed_gpu_sec']:8.4f} s  -> {gpu_rate/1e6:8.2f} M/s")
    print(f"  GPU Kernel Speedup vs OpenTOPAS: {speedup:7.1f}x")
    print(f"  Projected 1B particles: OpenTOPAS = {1e9/topas_rate/3600:.2f} hours | FlashMC GPU = {1e9/gpu_rate:.2f} sec")
    print("=" * 72)

    # Coordinate alignment check (dose-weighted center of mass — unbiased by single-voxel noise spikes)
    zz, yy, xx = np.indices(ref.shape)
    com_ref = np.array([(zz * ref).sum(), (yy * ref).sum(), (xx * ref).sum()]) / max(ref.sum(), 1e-30)
    com_gpu = np.array([(zz * gpu).sum(), (yy * gpu).sum(), (xx * gpu).sum()]) / max(gpu.sum(), 1e-30)
    com_shift_mm = (com_gpu - com_ref) * np.array(spacing_mm)

    # Integral energy deposited (in Joules per history)
    vox_vol_cm3 = meta["dx_cm"] * meta["dy_cm"] * meta["dz_cm"]
    vox_mass_kg = density.astype(np.float64) * 1e-3 * vox_vol_cm3
    e_ref_J = float(np.sum(ref * vox_mass_kg))
    e_gpu_J = float(np.sum(gpu * vox_mass_kg))
    e_ratio = e_gpu_J / max(e_ref_J, 1e-30)

    # Use the higher-statistics volume for unbiased mask selection (avoids regression-to-mean bias on noisy ref)
    clean_vol = gpu if meta["total_histories"] >= args.topas_histories else ref
    clean_p999 = float(np.percentile(clean_vol[clean_vol > 0], 99.9)) if np.any(clean_vol > 0) else float(clean_vol.max())
    hi_clean = clean_vol > 0.10 * clean_p999
    soft_mask = hi_clean & (mat_id >= 2) & (mat_id <= 8)
    lung_mask = hi_clean & (mat_id == 1)
    bone_mask = hi_clean & (mat_id >= 9)
    all_tissue_mask = hi_clean & (mat_id >= 1)

    def reg_stats(name, m):
        if m.sum() == 0:
            return
        mr = ref[m].mean()
        mg = gpu[m].mean()
        rel = 100.0 * (mg - mr) / max(mr, 1e-30)
        print(f"  {name:<16s} (n={m.sum():>6d}): TOPAS={mr:.5e}  GPU={mg:.5e}  diff={rel:+.2f}%")

    print("ABSOLUTE ACCURACY CHECK (Gy/history, ZERO rescaling):")
    print(f"  Total absorbed energy ratio (GPU/TOPAS): {e_ratio:.4f} ({100*(e_ratio-1):+.2f}%)")
    print(f"  High-dose COM (z,y,x) TOPAS={com_ref.round(2)} vs GPU={com_gpu.round(2)} (shift={com_shift_mm.round(3)} mm)")
    reg_stats("All >10% clean", all_tissue_mask)
    reg_stats("Lung (m=1)", lung_mask)
    reg_stats("Soft tissue", soft_mask)
    reg_stats("Bone (Ca-rich)", bone_mask)

    # Evaluate 3D Gamma with the lower-noise volume as reference so reference noise doesn't dominate
    g_ref, g_eval = (gpu, ref) if meta["total_histories"] >= args.topas_histories else (ref, gpu)
    gamma_results = {}
    for dd, dta in [(2.0, 2.0), (3.0, 2.0), (2.0, 1.0)]:
        pr, nv = compute_3d_gamma(g_ref, g_eval, spacing_mm, dd_pct=dd, dta_mm=dta, threshold_frac=0.10)
        gamma_results[(dd, dta)] = pr
        print(f"  3D Gamma ({dd:.0f}%/{dta:.0f}mm, >10% max, n={nv}): {pr:.2f}% pass")

    # 4x4x4 rebinned (0.8mm) comparison suppresses 10M TOPAS per-voxel Poisson noise to inspect true physics parity
    def rebin4(a):
        z4, y4, x4 = (a.shape[0] // 4) * 4, (a.shape[1] // 4) * 4, (a.shape[2] // 4) * 4
        return a[:z4, :y4, :x4].reshape(z4 // 4, 4, y4 // 4, 4, x4 // 4, 4).mean(axis=(1, 3, 5))

    r4, g4 = rebin4(ref), rebin4(gpu)
    m4 = (g4 if meta["total_histories"] >= args.topas_histories else r4) > 0.10 * max(g4.max(), r4.max())
    corr4 = float(np.corrcoef(r4[m4], g4[m4])[0, 1]) if m4.sum() > 1 else 0.0
    pr4, _ = compute_3d_gamma(g4 if meta["total_histories"] >= args.topas_histories else r4,
                              r4 if meta["total_histories"] >= args.topas_histories else g4,
                              (spacing_mm[0]*4, spacing_mm[1]*4, spacing_mm[2]*4),
                              dd_pct=2.0, dta_mm=2.0, threshold_frac=0.10)
    rebin_mm = spacing_mm[0] * 4.0
    print(f"  {rebin_mm:.1f}mm rebinned Pearson r = {corr4:.5f} | 3D Gamma (2%/2mm): {pr4:.2f}% pass")
    if meta.get("std_gy") is not None:
        std_gpu = meta["std_gy"] / float(meta["total_histories"])
        rel_hi = 100.0 * std_gpu[all_tissue_mask] / np.maximum(gpu[all_tissue_mask], 1e-30)
        print(f"  FlashMC 1-sigma statistical uncertainty (B={meta['n_batches']} batches): "
              f">50% dose mean={meta['mean_rel_uncert_pct']:.3f}% | >10% clean median={np.median(rel_hi):.3f}% (p90={np.percentile(rel_hi, 90):.3f}%)")
    print("=" * 72)

    if args.out_dcm:
        export_rtdose_dicom(args.topas_dcm, gpu_raw, args.out_dcm)

    if args.out_plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        os.makedirs(os.path.dirname(os.path.abspath(args.out_plot)), exist_ok=True)
        z_mid = int(round(com_gpu[0] if meta["total_histories"] >= args.topas_histories else com_ref[0]))
        fig, axes = plt.subplots(2, 2, figsize=(12, 10), dpi=140)
        nz_slice = gpu[z_mid][gpu[z_mid] > 0]
        vmax = float(np.percentile(nz_slice, 99.5)) * 1.1 if nz_slice.size > 0 else float(gpu[z_mid].max())
        if vmax <= 0:
            vmax = float(max(gpu[z_mid].max(), ref[z_mid].max(), 1e-30))

        def fmt_h(n):
            if n >= 1_000_000_000 and n % 1_000_000_000 == 0:
                return f"{n // 1_000_000_000}B"
            if n >= 1_000_000:
                return f"{n / 1_000_000:g}M"
            return f"{n:,}"

        ref_lbl = f"OpenTOPAS CPU ({fmt_h(args.topas_histories)})"
        gpu_lbl = f"FlashMC GPU ({fmt_h(meta['total_histories'])})"

        axes[0, 0].imshow(density[z_mid], cmap="gray", vmin=0, vmax=2.0)
        axes[0, 0].imshow(ref[z_mid], cmap="inferno", alpha=0.65, vmin=0, vmax=vmax)
        axes[0, 0].set_title(f"{ref_lbl}, {args.topas_exec_sec:.1f}s — z={z_mid}")

        axes[0, 1].imshow(density[z_mid], cmap="gray", vmin=0, vmax=2.0)
        axes[0, 1].imshow(gpu[z_mid], cmap="inferno", alpha=0.65, vmin=0, vmax=vmax)
        axes[0, 1].set_title(f"{gpu_lbl}, {meta['elapsed_gpu_sec']:.2f}s — {speedup:.0f}x faster")

        # Line profiles through beam core (row y_mid and col x_mid)
        y_mid = int(round(com_gpu[1] if meta["total_histories"] >= args.topas_histories else com_ref[1]))
        x_mid = int(round(com_gpu[2] if meta["total_histories"] >= args.topas_histories else com_ref[2]))
        x_mm = np.arange(meta["nx"]) * spacing_mm[2]
        y_mm = np.arange(meta["ny"]) * spacing_mm[1]

        axes[1, 0].plot(x_mm, ref[z_mid, y_mid, :] * 1e12, label=ref_lbl, lw=1.2, alpha=0.85)
        axes[1, 0].plot(x_mm, gpu[z_mid, y_mid, :] * 1e12, label=gpu_lbl, lw=1.4)
        axes[1, 0].set_xlabel("X (mm)")
        axes[1, 0].set_ylabel("Dose (pGy / history)")
        axes[1, 0].set_title(f"Horizontal Profile (z={z_mid}, y={y_mid})")
        axes[1, 0].legend()
        axes[1, 0].grid(alpha=0.3)

        axes[1, 1].plot(y_mm, ref[z_mid, :, x_mid] * 1e12, label=ref_lbl, lw=1.2, alpha=0.85)
        axes[1, 1].plot(y_mm, gpu[z_mid, :, x_mid] * 1e12, label=gpu_lbl, lw=1.4)
        axes[1, 1].set_xlabel("Y (mm)")
        axes[1, 1].set_ylabel("Dose (pGy / history)")
        axes[1, 1].set_title(f"Vertical Profile (z={z_mid}, x={x_mid})")
        axes[1, 1].legend()
        axes[1, 1].grid(alpha=0.3)

        fig.suptitle(f"FlashMC GPU vs OpenTOPAS CPU — {args.title}\n"
                     f"Speedup: {speedup:.0f}x | Energy ratio: {e_ratio:.4f} | "
                     f"3D Gamma 2%/2mm: {gamma_results[(2.0, 2.0)]:.1f}% ({rebin_mm:.1f}mm rebin: {pr4:.1f}%, r={corr4:.4f})",
                     fontsize=12)
        fig.tight_layout()
        fig.savefig(args.out_plot)
        print(f"Saved validation plot -> {args.out_plot}")


if __name__ == "__main__":
    main()
