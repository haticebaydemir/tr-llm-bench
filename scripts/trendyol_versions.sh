#!/usr/bin/env bash
# CLAIMS T8: Trendyol tokenizer 1.22 hangi transformers surumunden geliyor?
# Yalnizca CPU; GPU kullanmaz. Her surum icin /disk3 altinda gecici bir venv kurar,
# trbench.tokenizer_tax.trendyol_versions'i calistirir (results/tokenizer_trendyol.csv'ye satir ekler).
# Koke (/) hicbir sey yazilmaz: cache, tmp ve pip cache /disk3'te.
#   cd /disk3/trbench/yeni && nohup bash scripts/trendyol_versions.sh > /disk3/trbench/logs/trendyol_versions.out 2>&1 &
set -u
ROOT=${TRBENCH_ROOT:-/disk3/trbench}
export HF_HOME=$ROOT/hf_cache TMPDIR=$ROOT/tmp PIP_CACHE_DIR=$ROOT/tmp/pip-cache
export CUDA_VISIBLE_DEVICES=""
mkdir -p "$HF_HOME" "$TMPDIR" "$PIP_CACHE_DIR"
VERSIONS=${TRBENCH_TF_VERSIONS:-"4.36.2 4.38.2 4.40.2 4.42.4 4.44.2 4.46.3 4.48.3 4.51.3"}
FAIL=0
for v in $VERSIONS; do
  VENV=$TMPDIR/venv-tf-$v
  echo "=== transformers $v ==="
  if [ ! -x "$VENV/bin/python" ]; then
    python3 -m venv "$VENV" || { echo "HATA venv $v"; FAIL=1; continue; }
  fi
  if ! "$VENV/bin/pip" install -q "transformers==$v" sentencepiece protobuf pandas pyarrow huggingface_hub; then
    echo "ATLANDI $v (kurulamadi)"; continue
  fi
  # trbench venv'e kurulmaz, repodan okunur (PYTHONPATH)
  PYTHONPATH=. "$VENV/bin/python" -m trbench.tokenizer_tax.trendyol_versions || { echo "HATA olcum $v"; FAIL=1; }
done
if [ "$FAIL" -ne 0 ]; then echo "HATA"; exit 1; fi
echo "HEPSI BITTI"
