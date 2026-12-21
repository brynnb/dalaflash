#!/usr/bin/env bash
# One-command build for DalaFlash on Apple Silicon (M1/M2/M3/M4) macOS.
# Requires Xcode Command Line Tools (`xcode-select --install`).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${ROOT_DIR}/build_macos"
mkdir -p "${OUT_DIR}"

echo "Building DalaFlash (Apple Silicon Metal 3.1+ GPU + Hardware RT) -> ${OUT_DIR}/dalaflash"
clang++ -O3 -std=c++17 -arch arm64 -I"${ROOT_DIR}/include" -c "${ROOT_DIR}/src/main.cpp" -o "${OUT_DIR}/main.o"
clang++ -O3 -std=c++17 -arch arm64 -I"${ROOT_DIR}/include" -c "${ROOT_DIR}/src/phsp_reader.cpp" -o "${OUT_DIR}/phsp_reader.o"
clang++ -O3 -std=c++17 -arch arm64 -fobjc-arc \
    -DFLASHMC_BACKEND_METAL=1 \
    -DFLASHMC_SOURCE_DIR="\"${ROOT_DIR}\"" \
    -I"${ROOT_DIR}/include" \
    -c "${ROOT_DIR}/src/metal_transport.mm" -o "${OUT_DIR}/metal_transport.o"
clang++ -O3 -arch arm64 \
    "${OUT_DIR}/main.o" "${OUT_DIR}/phsp_reader.o" "${OUT_DIR}/metal_transport.o" \
    -framework Metal -framework Foundation \
    -o "${OUT_DIR}/dalaflash"
rm -f "${OUT_DIR}/main.o" "${OUT_DIR}/phsp_reader.o" "${OUT_DIR}/metal_transport.o"

cp "${ROOT_DIR}/src/metal_kernels.metal" "${OUT_DIR}/metal_kernels.metal"
echo "Done! Run: ${OUT_DIR}/dalaflash --help"
