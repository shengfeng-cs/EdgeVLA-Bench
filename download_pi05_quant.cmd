@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ====================================================================
echo  EdgeVLA-Bench - Pi0.5 LIBERO Resumable Download + Quantize Export
echo ====================================================================
echo  Default: downloads lerobot/pi05_libero_finetuned (6.96 GiB, 32 MiB
echo  chunks with auto-resume) and exports compact RTX 4060 8GB versions:
echo    - checkpoints\pi05_libero_int8_wo_all          (~3.6 GiB)
echo    - checkpoints\pi05_libero_mixed_vit16_vlm4_act8 (~2.5 GiB)
echo.
echo  Tip: Pass --hf-token hf_xxx for gated PaliGemma tokenizer,
echo       or --delete-raw to remove the 6.96 GiB BF16 file afterward.
echo ====================================================================
echo.
".venv\Scripts\python.exe" "scripts\download_pi05_quant.py" %*
echo.
pause
