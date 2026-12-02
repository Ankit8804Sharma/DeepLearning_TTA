#!/usr/bin/env bash

set -euo pipefail

source /root/tta-miniconda/etc/profile.d/conda.sh

cd /root/Deep_Learning_TTA/TTA/src

FEATURE_DIR="/mnt/d/TTA_Data/UNI/TCGA-BRCA-uni"

DOWNLOAD_DIR="/mnt/d/TTA_Data/UNI"

mkdir -p logs

echo "========================================"
echo "SYSTEM 2 AUTOMATED REPRODUCTION"
echo "Started: $(date)"
echo "Git commit: $(git rev-parse HEAD)"
echo "========================================"

echo "Verifying RNA and patient split files..."

sha256sum -c /root/tta_data_checksums.sha256

echo "All RNA and split checksums passed."

export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=120
export HF_HUB_ETAG_TIMEOUT=60

RETRIES=0

while true; do

    COUNT=$(find "$FEATURE_DIR" -maxdepth 1 \
        -type f -name "*.h5" | wc -l)

    echo "$(date) - Pathology: $COUNT / 2855"

    if pgrep -f '[h]f download LIUWJ/Data_TMI' >/dev/null; then

        echo "Existing download is active."
        sleep 60
        continue

    fi

    if [[ "$COUNT" -eq 2855 ]]; then
        echo "All pathology files present."
        break
    fi

    if [[ "$RETRIES" -ge 5 ]]; then
        echo "ERROR: Maximum download retries reached."
        exit 1
    fi

    RETRIES=$((RETRIES + 1))

    echo "Resuming incomplete download."
    echo "Retry: $RETRIES / 5"

    if /root/tta-miniconda/envs/tta-download/bin/hf \
        download LIUWJ/Data_TMI \
        --repo-type dataset \
        --revision 2ee7a453020c4cf67ec912e21500291488c761c4 \
        --include "TCGA-BRCA-uni/*" \
        --local-dir "$DOWNLOAD_DIR" \
        --max-workers 4
    then
        echo "Download command completed."
    else
        echo "Download interrupted. Will retry."
    fi

    sleep 60

done

conda activate tta

echo "Verifying pathology H5 files..."

python -u - <<'PY'
from pathlib import Path
import h5py
import torch

root = Path("/mnt/d/TTA_Data/UNI/TCGA-BRCA-uni")
files = sorted(root.glob("*.h5"))

assert len(files) == 2855, len(files)
assert torch.cuda.is_available(), "CUDA unavailable"

for i, path in enumerate(files, 1):
    with h5py.File(path, "r") as f:
        assert "features" in f, path
        assert f["features"].ndim == 2, path
        assert f["features"].shape[1] == 1024, path
        assert f["features"].shape[0] > 0, path

    if i % 100 == 0 or i == len(files):
        print(f"Verified {i}/{len(files)}")

print("ALL PATHOLOGY FILES PASSED")
print("CUDA:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0))
PY

echo "========================================"
echo "ALL PREREQUISITES PASSED"
echo "STARTING 30-EPOCH TRAINING"
echo "Time: $(date)"
echo "========================================"

bash scripts/survival/run_all_brca_folds.sh 30ep 0 4 \
2>&1 | tee "logs/system2_30ep_$(date +%Y%m%d_%H%M%S).log"

echo "ALL FIVE FOLDS COMPLETED"
echo "Finished: $(date)"

