#!/usr/bin/env bash
# Faz 9 gecesi (GPU 2, ~8 GB pay, guard her adimda acik), ~2,5-3 saat:
#   9a gercek paralel metinle baglam (llama.cpp, 7 model) -> 9b acik dongu yuk testi (vLLM, Mistral-7B GPTQ)
#   cd /disk3/trbench/yeni && nohup bash scripts/night_9.sh > /disk3/trbench/logs/night_9.out 2>&1 &
# Her adim bagimsiz: biri basarisiz olursa digeri calisir. Servis etkilenirse guard o adimi durdurur.
set -uo pipefail
cd "$(dirname "$0")/.."
FAIL=0   # bir adim hata verirse rapor uretilmez, son satir HATA olur, cikis kodu 1
PY="${TRBENCH_PY:-/disk3/trbench/venv/bin/python}"   # testte sahte python ile degistirilir
echo "[9] basladi $(date)"
if [ ! -f data/flores/flores_parallel.parquet ]; then
  echo "[9] HATA: data/flores/flores_parallel.parquet yok (FLORES+ kapili, elle kopyalanir)"; exit 1
fi
bash scripts/gpu_bench.sh configs/gpu_9_realtext.yaml || { echo "[9a] hata"; FAIL=1; }
bash scripts/gpu_bench.sh configs/gpu_9_realtext_gemma.yaml || { echo "[9a] gemma hata"; FAIL=1; }
TRBENCH_VLLM=/disk3/trbench/venv-vllm-up/bin/vllm bash scripts/gpu_bench.sh configs/gpu_9_openloop.yaml \
  || { echo "[9b] hata"; FAIL=1; }
if [ "$FAIL" -ne 0 ]; then
  echo "[9] HATA: en az bir adim basarisiz, rapor uretilmedi $(date)"
  exit 1
fi
"$PY" -m trbench.eval.phase9_report realtext || { echo "[9a] rapor hata"; FAIL=1; }
"$PY" -m trbench.eval.phase9_report openloop || { echo "[9b] rapor hata"; FAIL=1; }
if [ "$FAIL" -ne 0 ]; then
  echo "[9] HATA: rapor uretimi basarisiz $(date)"
  exit 1
fi
echo "[9] HEPSI BITTI $(date)"
