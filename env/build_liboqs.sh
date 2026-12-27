#!/usr/bin/env sh
# Build liboqs 0.14.0 (ML-KEM + ML-DSA only) into .deps/oqs — used by src/pqfc/oqs_backend.py.
# Tested: Windows 11, MinGW-w64 GCC 15.2.0 (winlibs r5), CMake 4.2.1. On Linux/macOS drop -G.
set -e
cd "$(dirname "$0")/.."
mkdir -p .deps && cd .deps
[ -d liboqs ] || git clone --depth 1 --branch 0.14.0 https://github.com/open-quantum-safe/liboqs.git
cd liboqs   # commit 94b421ebb82405c843dba4e9aa521a56ee5a333d
cmake -S . -B build -G "MinGW Makefiles" -DBUILD_SHARED_LIBS=ON -DCMAKE_BUILD_TYPE=Release \
  -DOQS_BUILD_ONLY_LIB=ON -DOQS_USE_OPENSSL=OFF \
  -DOQS_MINIMAL_BUILD="KEM_ml_kem_512;KEM_ml_kem_768;KEM_ml_kem_1024;SIG_ml_dsa_44;SIG_ml_dsa_65;SIG_ml_dsa_87" \
  -DCMAKE_INSTALL_PREFIX="$(pwd)/../oqs"
cmake --build build -j 8
cmake --install build
