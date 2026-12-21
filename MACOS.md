# DalaFlash on Apple Silicon (Metal 3.1+ GPU)

DalaFlash includes a native Apple Metal 3.1+ backend (`src/metal_transport.mm` and `src/metal_kernels.metal`) built for Apple Silicon unified memory and hardware ray-tracing cores, sharing the same physics table formats (v2–v5), case files, and CLI as the Linux AMD HIP backend.

## Build on macOS

Requires Xcode Command Line Tools (`xcode-select --install`). Metal shaders compile at runtime via the macOS Metal framework.

**Option A — One-command build script:**
```bash
chmod +x build_macos.sh
./build_macos.sh
```
This builds `build_macos/dalaflash` and copies `metal_kernels.metal` alongside it.

**Option B — CMake:**
```bash
cmake -S . -B build_macos
cmake --build build_macos -j
```

## Run the Examples

Once you have exported `physics_tables.bin` (see `README.md`):

```bash
python3 examples/run_examples.py \
  --physics /path/to/physics_tables.bin \
  --exe ./build_macos/dalaflash
```

Or run a single OpenTOPAS `.txt` setup directly:

```bash
python3 scripts/run_topas_gpu.py \
  examples/water_6mv_photon.txt \
  --physics /path/to/physics_tables.bin \
  --out-bin water_6mv.dose.bin \
  --energy-audit
```

## Metal Backend Highlights
- **Physics parity (v3/v4/v5 tables):** Full electromagnetic transport (photoelectric, Compton with atomic `S(q)`, Rayleigh with `F(q)^2`, Bethe-Heitler pair production, condensed-history electrons/positrons with optional v4 `SBQ1` Seltzer-Berger bremsstrahlung and v5 `MSC1` screened mixed multiple scattering, multi-generation CT EM showers) plus heavy ions (`p` through `C-12`) with nuclear fragmentation.
- **Magnetic optics & Hardware RT beamlines:** Relativistic RK4 Lorentz integrator (`QuadrupoleMagnet` / `DipoleMagnet`) unified with Apple Silicon hardware ray tracing (`MTLPrimitiveAccelerationStructure`) for STL and primitive beamline geometries.
- **Unified Memory & Precision:** Zero-copy `MTLResourceStorageModeShared` buffers, Knuth `TwoSum` compensated double-float energy tracking, 0.1 eV fixed-point `atomic_ulong` energy audit, and double-precision host Welford batch statistics.

## Runtime Environment Variables
- `FLASHMC_METAL_SHADER=/path/to/metal_kernels.metal`: Override the runtime-compiled Metal shader path.
- `FLASHMC_METAL_CHUNK=16384`: Tune dispatch chunk size (`1024`–`262144`) to balance GPU throughput against display responsiveness and thermals.
