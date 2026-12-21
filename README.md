# DalaFlash

GPU-accelerated Monte Carlo radiation transport engine for **OpenTOPAS** parameter files, written in C++17 with native **AMD HIP** (Linux) and **Apple Silicon Metal 3.1+** (macOS) backends.

DalaFlash reads standard OpenTOPAS `.txt` setups, DICOM CT volumes (with Schneider HU-to-material conversion), voxelized water/slab phantoms, and TOPAS/IAEA `.phsp` phase-space files, runs particle transport on the GPU, and exports absolute physical `DoseToMedium` volumes (plus per-voxel 1-sigma statistical uncertainty) in 32-bit DICOM RT Dose format.

## Capabilities

- **Multi-modality GPU transport:**
  - **Photons (`1 keV – 350 MeV`):** Hierarchical `8×8×8` super-voxel Woodcock (delta-scattering) transport with per-block, per-energy-band majorants and exact 3D DDA block traversal. Models photoelectric absorption, Compton scattering with atomic incoherent scattering function $S(q)/Z$, Rayleigh coherent scattering with atomic form factor $F(q)^2/Z^2$, and Bethe-Heitler pair production.
  - **Electrons & positrons (`1 keV – 350 MeV`):** Class-II condensed-history transport with restricted stopping power, multi-generation CT electromagnetic showers, relativistic Møller $\delta$-ray production (lower-energy-first stack-bounded tracking), positron annihilation at rest, optional **Seltzer-Berger cut-conditioned bremsstrahlung** with Migdal density suppression (`SBQ1`, table v4+), and optional **material-resolved screened mixed multiple Coulomb scattering** (`MSC1`, McKinley-Feshbach nuclear + atomic electron elastic + Møller moment, table v5+).
  - **Protons & light ions (`0.05 – 500 MeV/u`, `p` through `C-12`):** Tabulated stopping power and CSDA range, Bohr/Vavilov energy-loss straggling with Barkas effective charge, multiple Coulomb scattering, hadronic elastic scattering, and a Geant4-sampled nuclear fragmentation reaction bank (`QGSP_BIC` / `BinaryLightIonReaction`).
- **Magnetic beamline optics:** Native OpenTOPAS `QuadrupoleMagnet` and `DipoleMagnet` support via 4th-order Runge-Kutta relativistic Lorentz integration coupled with air scattering, energy loss, and bremsstrahlung.
- **Optional hardware ray-traced CAD/STL beamlines:** Parses OpenTOPAS `TsCAD` (`.stl`), `TsCylinder`, and `TsBox` beamline components and accelerates transport through arbitrary multi-solid geometries using **AMD HIPRT** (on Linux when enabled) or **Apple Metal Ray Tracing** (`MTLPrimitiveAccelerationStructure`, on Apple Silicon), paired with wavefront queue sorting and a conservative 3D Euclidean Distance Transform safety field.
- **Online uncertainty & energy conservation:** Double-precision Welford batch statistics across independent batches (including disjoint phase-space partitioning), optional `--target-uncert-pct` auto-stopping, and an optional 64-bit GPU `--energy-audit` verifying full kinetic-energy and rest-mass closure.

## Repository Layout

- `include/` — Binary schema definitions (`flashmc_types.hpp`) and host/device engine API (`flashmc_engine.hpp`).
- `src/` — AMD HIP GPU transport engine (`gpu_transport.hip`), Apple Silicon Metal 3.1+ backend (`metal_transport.mm`, `metal_kernels.metal`), native TOPAS ASCII/Binary and Varian IAEA `.phsp` reader (`phsp_reader.cpp`), and CLI driver (`main.cpp`).
- `tools/` — Geant4 physics table exporter (`g4_export_tables.cpp`) plus optional v4 Seltzer-Berger (`pack_sb.py`) and v5 mixed MSC (`pack_msc.py`) table packers.
- `scripts/` — End-to-end TOPAS `.txt` GPU runner (`run_topas_gpu.py`), TOPAS/DICOM case compiler (`prepare_case.py`), 32-bit DICOM RT Dose exporter (`export_rtdose.py`), and OpenTOPAS DICOM comparator (`validate_vs_topas.py`).
- `examples/` — Three OpenTOPAS `.txt` phantom setups (6 MV photons in water, 12 MeV electrons in water, 150 MeV protons in a heterogeneous water + bone/lung slab phantom) and a verification script (`run_examples.py`).

## Build

### Linux (AMD ROCm HIP)

Requirements for voxel CT, water/slab phantom, phase-space, and magnetic-optics transport: ROCm (`hipcc`) and CMake (`>= 3.20`).

```bash
cmake -S . -B build -DDALAFLASH_GPU_ARCH=gfx1201
cmake --build build -j
```

Set `-DDALAFLASH_GPU_ARCH` to match your AMD GPU (for example `gfx1201`, `gfx1100`, `gfx1030`, or `gfx90a`).

To also enable **AMD HIPRT** hardware ray tracing for `TsCAD` (`.stl`) beamline geometries, point CMake to an AMD HIPRT build:

```bash
cmake -S . -B build \
  -DDALAFLASH_GPU_ARCH=gfx1201 \
  -DDALAFLASH_HIPRT_DIR=/path/to/HIPRT \
  -DDALAFLASH_HIPRT_RTIP=31
cmake --build build -j
```

### macOS (Apple Silicon Metal)

Requires Xcode Command Line Tools (`xcode-select --install`).

```bash
./build_macos.sh
```

See [MACOS.md](MACOS.md) for CMake instructions and Metal runtime options.

## Generating Physics Tables

DalaFlash reads compact binary physics tables exported from a local **Geant4** (`g4em-standard_opt4`, `G4EMLOW`, `QGSP_BIC_HP`, `IonBinaryCascade`) installation:

1. Compile `tools/g4_export_tables.cpp` against your local Geant4 installation and export a base v3 table (`physics_tables.bin` + `physics_tables.bin.materials.json`) from a standard Schneider HU-to-material table and any optional extra materials.
2. *(Optional — recommended for high-accuracy MeV/VHEE electron transport)* Upgrade the v3 table to **v4 (`SBQ1`)** and **v5 (`MSC1`)** using public Geant4 `G4EMLOW` data (`brem_SB/`):

```bash
python3 tools/pack_sb.py  physics_tables.bin /path/to/G4EMLOW physics_v4.bin
python3 tools/pack_msc.py physics_v4.bin physics_v5.bin --materials-json physics_tables.bin.materials.json
```

Both the AMD HIP and Apple Metal backends automatically support v2, v3, v4 (`SBQ1`), and v5 (`MSC1`) tables.

## Quick Start

Run the three included OpenTOPAS phantom examples with 64-bit energy-conservation auditing:

```bash
python3 examples/run_examples.py --physics /path/to/physics_tables.bin
```

Run any OpenTOPAS `.txt` setup (DICOM CT or phantom) and optionally export 32-bit DICOM RT Dose + 1-sigma uncertainty volumes:

```bash
python3 scripts/run_topas_gpu.py \
  examples/water_6mv_photon.txt \
  --physics /path/to/physics_tables.bin \
  --out-bin water_6mv.dose.bin \
  --energy-audit
```

To auto-stop once the high-dose (`> 50%`) region reaches a target statistical uncertainty:

```bash
python3 scripts/run_topas_gpu.py \
  my_ct_plan.txt \
  --physics /path/to/physics_tables.bin \
  --target-uncert-pct 2.0 --max-batches 500 \
  --out-bin dose_2pct.bin \
  --out-dcm dose_2pct.dcm \
  --out-uncert-dcm dose_2pct_uncert.dcm
```

Compare GPU output against an OpenTOPAS DICOM RT Dose reference:

```bash
python3 scripts/validate_vs_topas.py \
  --topas-dcm ref_topas.dcm \
  --topas-histories 10000000 \
  --topas-exec-sec 120.0 \
  --gpu-dose dose.bin \
  --case dose.case.bin \
  --out-plot validation.png
```

## Example GPU Benchmarks (AMD Radeon RX 9070 XT)

Measured with `examples/run_examples.py` (`100×100×100` to `100×100×125` 2 mm voxel grids, 10 batches, `--energy-audit` enabled):

| Example Case | Histories | Table v3 GPU Time (Rate) | Table v5 (`SBQ1`+`MSC1`) GPU Time (Rate) | Peak Depth | Energy Closure |
|---|---:|---:|---:|---:|---:|
| **6 MV Photons** (`examples/water_6mv_photon.txt`) | 2,000,000 | `0.566 s` (`3.53 M/s`) | `0.484 s` (`4.13 M/s`) | `1.5–2.3 cm` | `+0.000 ppm` |
| **12 MeV Electrons** (`examples/water_12mev_electron.txt`) | 1,000,000 | `0.657 s` (`1.52 M/s`) | `0.476 s` (`2.10 M/s`) | `2.3–2.5 cm` | `+0.000 ppm` |
| **150 MeV Protons** (`examples/slab_150mev_proton.txt`, Bone+Lung) | 1,000,000 | `0.232 s` (`4.32 M/s`) | `0.244 s` (`4.10 M/s`) | `16.90 cm` | `+0.000 ppm` |

## License

DalaFlash is released under the [MIT License](LICENSE).
