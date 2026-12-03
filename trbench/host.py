"""Calisilan makine. Varsayilan: paylasimli sunucu (GPU 2, /disk3, servisle ortak 8 GB pay).
Baska bir makinede (Kaggle 2xT4 gibi, GPU yalnizca bize ait) ortam degiskenleriyle degistirilir:

  TRBENCH_ROOT=/kaggle/working/trb   model, log, llama.cpp kokleri
  TRBENCH_GPUS=0                     CUDA_VISIBLE_DEVICES (tensor parallel icin "0,1")
  TRBENCH_EXCLUSIVE=1                GPU paylasilmiyor: servis payi / guard bütçe kontrolleri kapali
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("TRBENCH_ROOT", "/disk3/trbench"))
GPUS = os.environ.get("TRBENCH_GPUS", "2")
SMI_INDEX = GPUS.split(",")[0]          # bellek izleme: ilk GPU
EXCLUSIVE = os.environ.get("TRBENCH_EXCLUSIVE") == "1"
