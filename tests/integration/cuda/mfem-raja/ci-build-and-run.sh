#!/bin/bash

set -euo pipefail
bash "${CI_PROJECT_DIR}/tests/integration/mfem-raja/ci-build-and-run.sh" cuda
