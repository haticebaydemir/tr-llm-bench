#!/usr/bin/env bash
# Kaggle 2xT4 kosusu (notebook'tan cagrilir; kurulum notebook'ta). Repo kokunden:
#   bash scripts/kaggle_run.sh [k1 k2 k3 k4 k5]      (varsayilan: hepsi, sirayla)
# GPU yalnizca bize ait: guard ve servis payi yok (TRBENCH_EXCLUSIVE=1). Agirliklar model bitince
# silinir (TRBENCH_DELETE_AFTER=1, disk kucuk). Bir adim basarisiz olursa digerleri yine kosar.
set -uo pipefail
cd "$(dirname "$0")/.."
export TRBENCH_EXCLUSIVE=1 TRBENCH_DELETE_AFTER=1
export TRBENCH_ROOT="${TRBENCH_ROOT:-/tmp/trb}"
export HF_HOME="$TRBENCH_ROOT/hf" TMPDIR="$TRBENCH_ROOT/tmp"
mkdir -p "$TRBENCH_ROOT/logs" "$HF_HOME" "$TMPDIR"
# vLLM T4'te (sm_75) FlashInfer kullanir ve cekirdekleri -lcuda ile derler; Kaggle imajinda
# surumsuz libcuda.so yok (yalniz libcuda.so.<surum>). Surumlu dosyaya baglanti acip ld'ye gosteriyoruz.
LIBCUDA=$(ldconfig -p 2>/dev/null | grep -m1 "libcuda.so" | awk '{print $NF}')
[ -z "$LIBCUDA" ] && LIBCUDA=$(find /usr/local/nvidia /usr/lib /usr/lib64 -name "libcuda.so*" 2>/dev/null | head -1)
if [ -n "$LIBCUDA" ]; then
  mkdir -p "$TRBENCH_ROOT/cudalib" && ln -sf "$LIBCUDA" "$TRBENCH_ROOT/cudalib/libcuda.so"
  export LIBRARY_PATH="$TRBENCH_ROOT/cudalib${LIBRARY_PATH:+:$LIBRARY_PATH}"
fi
PY="${TRBENCH_PY:-python}"
STEPS="${*:-${TRBENCH_STEPS:-k1 k2 k3 k4 k5}}"
FAIL=0

run() {   # $1 = config, $2 = GPU'lar
  echo "=== $1 (GPU $2) $(date -u) ==="
  TRBENCH_GPUS="$2" "$PY" -m trbench.runner "$1" || { echo "[kaggle] HATA: $1"; FAIL=1; }
}

for s in $STEPS; do
  case "$s" in
    k1) run configs/kaggle/k1_llamacpp_cold.yaml 0 ;;
    k2) run configs/kaggle/k2_realtext.yaml 0 ;;
    k3) run configs/kaggle/k3_llamacpp_q8.yaml 0 ;;
    k4) run configs/kaggle/k4_vllm_tp2.yaml 0,1 ;;
    k5) run configs/kaggle/k5_openloop_fp16.yaml 0,1 ;;
    *) echo "[kaggle] bilinmeyen adim: $s"; FAIL=1 ;;
  esac
done

if [ "$FAIL" -ne 0 ]; then echo "[kaggle] HATA: en az bir adim basarisiz $(date -u)"; exit 1; fi
echo "[kaggle] HEPSI BITTI $(date -u)"
