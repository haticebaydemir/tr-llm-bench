@echo off
rem CLAIMS T8: Trendyol tokenizer orani hangi transformers surumunde 1.22?  Yalnizca CPU.
rem Repo kokunden calistir:  scripts\trendyol_versions.bat
rem Tek venv (%TEMP%\trb-tf), surumler sirayla degisir; sonuclar results\tokenizer_trendyol.csv'ye eklenir.
setlocal enabledelayedexpansion
set VENV=%TEMP%\trb-tf
if not exist "%VENV%\Scripts\python.exe" python -m venv "%VENV%" || (echo HATA venv & exit /b 1)
"%VENV%\Scripts\python.exe" -m pip install -q sentencepiece protobuf pandas pyarrow huggingface_hub || (echo HATA kurulum & exit /b 1)
set PYTHONPATH=%CD%
set FAIL=0
for %%v in (4.36.2 4.38.2 4.40.2 4.42.4 4.44.2 4.46.3 4.48.3 4.51.3) do (
  echo === transformers %%v ===
  "%VENV%\Scripts\python.exe" -m pip install -q "transformers==%%v"
  if errorlevel 1 (
    echo ATLANDI %%v
  ) else (
    "%VENV%\Scripts\python.exe" -m trbench.tokenizer_tax.trendyol_versions
    if errorlevel 1 (echo HATA olcum %%v & set FAIL=1)
  )
)
if !FAIL! neq 0 (echo HATA & exit /b 1)
echo HEPSI BITTI
