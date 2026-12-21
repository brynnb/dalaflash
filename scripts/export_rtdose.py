#!/usr/bin/env python3
"""
32-bit DICOM RT Dose exporter for DalaFlash dose.bin volumes.
Builds an OpenTOPAS-compatible RTDOSE dataset directly from the input CT DICOM directory.
"""

import argparse
import datetime
import glob
import os
import struct
import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.uid import ImplicitVRLittleEndian, RTDoseStorage, generate_uid


def load_flashmc_dose(path: str):
    with open(path, "rb") as f:
        hdr_v1 = f.read(56)
        magic, ver, nx, ny, nz, dx, dy, dz, tot_hist, elapsed_s, total_s = struct.unpack(
            "<5I3fQ2d", hdr_v1
        )
        assert magic == 0x464D4344, f"Bad dose magic: {hex(magic)}"
        n_batches = 0
        mean_uncert_pct = 0.0
        if ver >= 2:
            n_batches, mean_uncert_pct = struct.unpack("<If", f.read(8))
        n_vox = nx * ny * nz
        dose = np.fromfile(f, dtype=np.float32, count=n_vox).reshape((nz, ny, nx))
        std_gy = None
        if ver >= 2:
            raw_std = np.fromfile(f, dtype=np.float32, count=n_vox)
            if raw_std.size == n_vox:
                std_gy = raw_std.reshape((nz, ny, nx))
    meta = dict(
        version=ver, nx=nx, ny=ny, nz=nz, dx_cm=dx, dy_cm=dy, dz_cm=dz,
        total_histories=tot_hist, elapsed_gpu_sec=elapsed_s, elapsed_total_sec=total_s,
        n_batches=n_batches, mean_rel_uncert_pct=mean_uncert_pct,
    )
    return dose, std_gy, meta


def export_rtdose_from_ct(ct_dir: str, dose_gy: np.ndarray, out_dcm_path: str, series_desc: str = "DalaFlash DoseToMedium [Gy]"):
    # Read and sort CT slices ascending by ImagePositionPatient[2] (matching OpenTOPAS TsDicomPatient)
    slices = []
    for fn in sorted(glob.glob(os.path.join(ct_dir, "*"))):
        if not os.path.isfile(fn):
            continue
        try:
            ds_ct = pydicom.dcmread(fn, stop_before_pixels=True)
            if hasattr(ds_ct, "ImagePositionPatient"):
                slices.append((float(ds_ct.ImagePositionPatient[2]), ds_ct))
        except Exception:
            continue
    slices.sort(key=lambda t: t[0])
    if not slices:
        raise RuntimeError(f"No readable CT DICOM slices found in {ct_dir}")

    nz, ny, nx = dose_gy.shape
    if len(slices) != nz:
        raise ValueError(f"CT slice count ({len(slices)}) != dose nz ({nz})")

    ref_ct = slices[0][1]
    z0 = slices[0][0]
    offsets = [f"{s[0] - z0:.12g}" for s in slices]

    now = datetime.datetime.now()
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = RTDoseStorage
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ImplicitVRLittleEndian
    file_meta.ImplementationClassUID = generate_uid()

    ds = FileDataset(out_dcm_path, {}, file_meta=file_meta, preamble=b"\x00" * 128)
    ds.is_little_endian = True
    ds.is_implicit_VR = True

    ds.SOPClassUID = RTDoseStorage
    ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    ds.Modality = "RTDOSE"
    ds.Manufacturer = "DalaFlash"
    ds.ManufacturerModelName = "DalaFlash GPU"
    ds.SeriesDescription = series_desc
    ds.InstanceCreationDate = now.strftime("%Y%m%d")
    ds.InstanceCreationTime = now.strftime("%H%M%S")
    ds.SeriesDate = ds.InstanceCreationDate
    ds.SeriesTime = ds.InstanceCreationTime
    ds.ContentDate = ds.InstanceCreationDate
    ds.ContentTime = ds.InstanceCreationTime

    # Copy patient/study/frame-of-reference alignment tags from CT
    for tag in [
        "PatientName", "PatientID", "PatientBirthDate", "PatientSex",
        "StudyDate", "StudyTime", "StudyInstanceUID", "StudyID",
        "FrameOfReferenceUID", "PatientPosition", "ImageOrientationPatient",
        "PixelSpacing", "SliceThickness",
    ]:
        if hasattr(ref_ct, tag):
            setattr(ds, tag, getattr(ref_ct, tag))

    ds.SeriesInstanceUID = generate_uid()
    ds.ImagePositionPatient = list(ref_ct.ImagePositionPatient)
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.NumberOfFrames = str(nz)
    ds.FrameIncrementPointer = pydicom.tag.Tag(0x3004, 0x000C)
    ds.Rows = ny
    ds.Columns = nx
    ds.BitsAllocated = 32
    ds.BitsStored = 32
    ds.HighBit = 31
    ds.PixelRepresentation = 0
    ds.DoseUnits = "GY"
    ds.DoseType = "PHYSICAL"
    ds.DoseSummationType = "PLAN"
    ds.GridFrameOffsetVector = offsets

    dose64 = np.maximum(dose_gy.astype(np.float64), 0.0)
    max_val = float(dose64.max())
    if max_val > 0.0:
        scale = max_val / float(2**32 - 2)
        pix = np.clip(np.rint(dose64 / scale), 0, 2**32 - 2).astype(np.uint32)
    else:
        scale = 1.0
        pix = np.zeros_like(dose64, dtype=np.uint32)
    ds.DoseGridScaling = f"{scale:.9e}"
    ds.PixelData = pix.tobytes()

    os.makedirs(os.path.dirname(os.path.abspath(out_dcm_path)), exist_ok=True)
    ds.save_as(out_dcm_path, write_like_original=False)
    print(f"Exported 32-bit DICOM RT Dose -> {out_dcm_path} (max={max_val:.4e} Gy)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dose-bin", required=True)
    ap.add_argument("--ct-dir", required=True)
    ap.add_argument("--out-dcm", required=True)
    ap.add_argument("--out-uncert-dcm", help="Optional output 32-bit DICOM for 1-sigma uncertainty [Gy]")
    args = ap.parse_args()
    dose, std_gy, _ = load_flashmc_dose(args.dose_bin)
    export_rtdose_from_ct(args.ct_dir, dose, args.out_dcm)
    if args.out_uncert_dcm:
        if std_gy is None:
            raise RuntimeError(f"{args.dose_bin} does not contain v2 per-voxel uncertainty data")
        export_rtdose_from_ct(args.ct_dir, std_gy, args.out_uncert_dcm, series_desc="DalaFlash 1-sigma Uncertainty [Gy]")


if __name__ == "__main__":
    main()
