#!/usr/bin/env bash
# Clone the official PatientSim code (Kyung et al., 2025) at the commit used in the paper into third_party/PatientSim.
# The code is not redistributed here; see https://github.com/dek924/PatientSim for its terms of use.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMMIT=9c262e692bd94305d922654d05bd1741c4d97433
DEST="${HERE}/third_party/PatientSim"
if [[ ! -d "${DEST}/.git" ]]; then
  mkdir -p "${HERE}/third_party"
  git clone https://github.com/dek924/PatientSim.git "${DEST}"
fi
git -C "${DEST}" fetch --quiet origin
git -C "${DEST}" checkout --quiet "${COMMIT}"
echo "PatientSim at $(git -C "${DEST}" rev-parse HEAD) in ${DEST}"
