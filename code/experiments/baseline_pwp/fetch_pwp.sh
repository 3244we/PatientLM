#!/usr/bin/env bash
# Clone the official PatientsWithPersonality code (Schlager et al., 2026; MIT License) at the commit used in the
# paper into third_party/PatientsWithPersonality. The code is not redistributed here.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMMIT=b24ee15
DEST="${HERE}/third_party/PatientsWithPersonality"
if [[ ! -d "${DEST}/.git" ]]; then
  mkdir -p "${HERE}/third_party"
  git clone https://github.com/mo374z/PatientsWithPersonality.git "${DEST}"
fi
git -C "${DEST}" fetch --quiet origin
git -C "${DEST}" checkout --quiet "${COMMIT}"
echo "PatientsWithPersonality at $(git -C "${DEST}" rev-parse HEAD) in ${DEST}"
