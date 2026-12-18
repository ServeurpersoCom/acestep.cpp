#!/bin/bash
# buildik.sh: Build acestep with ik_llama's ggml fork for better CPU performance
#
# Usage:
#   ./buildik.sh                          # build with default ik_llama path
#   ./buildik.sh /path/to/ik_llama/ggml   # build with custom ggml path
#
set -e

IK_GGML="${1:-/data4/work/ik-new/ggml}"

if [ ! -d "$IK_GGML" ]; then
    echo "ERROR: ik_llama ggml not found at $IK_GGML"
    exit 1
fi

BUILD_DIR="build_ik"
rm -rf "$BUILD_DIR"
mkdir -p "$BUILD_DIR"

cd "$BUILD_DIR"
cmake -DGGML_SOURCE_DIR="$IK_GGML" \
      -DCMAKE_BUILD_TYPE=Release \
      ..

make -j$(nproc)

echo ""
echo "Build complete. Binaries in $BUILD_DIR/"
ls -la ace-* quantize neural-codec mp3-codec 2>/dev/null
