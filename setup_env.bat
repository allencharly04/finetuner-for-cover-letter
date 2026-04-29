@echo off
REM Setup script for Fine-Tuning Coach on Windows + RTX 2060
REM Run from D:\allen\Agents\12. fine-tuning coach\

echo Creating conda env 'finetune-coach' with Python 3.11...
call conda create -n finetune-coach python=3.11 -y
call conda activate finetune-coach

echo Installing PyTorch 2.4 with CUDA 12.1...
pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121

echo Installing training stack...
pip install transformers>=4.45.0 peft>=0.13.0 trl>=0.11.0 accelerate>=0.34.0 datasets>=3.0.0

echo Installing bitsandbytes (Windows)...
pip install bitsandbytes>=0.43.0
REM If above fails on Windows, try: pip install bitsandbytes-windows

echo Installing UI...
pip install streamlit>=1.38.0 plotly>=5.24.0 pandas>=2.2.0

echo Installing utilities...
pip install sentencepiece protobuf

echo.
echo Verifying CUDA is visible...
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"

echo.
echo Done. Launch with: streamlit run launch.py
pause
