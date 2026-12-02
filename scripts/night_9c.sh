#!/usr/bin/env bash
# Faz 9c gecesi (GPU 2, ~8 GB pay, guard her adimda acik), ~2 saat: acik dongu, gercek 1K dokumanlarla.
#   cd /disk3/trbench/yeni && nohup bash scripts/night_9c.sh > /disk3/trbench/logs/night_9c.out 2>&1 &
# Istege bagli arguman: config (varsayilan 9c). Dusuk hizlar: scripts/night_9c.sh configs/gpu_9_openloop_docs_low.yaml
# Servis etkilenirse guard adimi durdurur.
set -uo pipefail
cd "$(dirname "$0")/.."
FAIL=0   # adim hata verirse rapor uretilmez, son satir HATA olur, cikis kodu 1
PY="${TRBENCH_PY:-/disk3/trbench/venv/bin/python}"   # testte sahte python ile degistirilir
CFG="${1:-configs/gpu_9_openloop_docs.yaml}"
echo "[9c] basladi $CFG $(date)"
if [ ! -f data/flores/flores_parallel.parquet ]; then
  echo "[9c] HATA: data/flores/flores_parallel.parquet yok (FLORES+ kapili, elle kopyalanir)"; exit 1
fi
TRBENCH_VLLM=/disk3/trbench/venv-vllm-up/bin/vllm bash scripts/gpu_bench.sh "$CFG" \
  || { echo "[9c] hata"; FAIL=1; }
if [ "$FAIL" -ne 0 ]; then
  echo "[9c] HATA: adim basarisiz, rapor uretilmedi $(date)"
  exit 1
fi
"$PY" -m trbench.eval.phase9_report openloop || { echo "[9c] rapor hata"; FAIL=1; }
if [ "$FAIL" -ne 0 ]; then
  echo "[9c] HATA: rapor uretimi basarisiz $(date)"
  exit 1
fi
echo "[9c] HEPSI BITTI $(date)"
