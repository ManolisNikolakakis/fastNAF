#!/usr/bin/env bash
# Creates the two conda envs, builds TIGRE and the hash encoder.
# Needs conda, a CUDA 12.x toolkit (nvcc on PATH) and a C++ compiler.
# Usage: bash setup.sh [tigre_src_dir]
set -e
TIGRE_DIR=${1:-../TIGRE}
TIGRE_COMMIT=69bdd9f728e02095f38d27a9746a88eb79fc5e09  # TIGRE 3.1.3

conda env create -f environment.yml
conda env create -f environment_tigre.yml

if [ ! -d "$TIGRE_DIR" ]; then
    git clone https://github.com/CERN/TIGRE.git "$TIGRE_DIR"
fi
git -C "$TIGRE_DIR" checkout $TIGRE_COMMIT
(cd "$TIGRE_DIR" && conda run -n tigre python setup.py install)
conda run -n tigre python -c "import tigre; print('TIGRE OK')"

# hash encoder is JIT-compiled on first import; build it once here
conda run -n naf python -c "from src.encoder.hashencoder.backend import _backend; print('hash encoder OK')"
