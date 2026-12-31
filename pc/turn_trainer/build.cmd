@echo off
setlocal
cd /d "%~dp0"
if not defined TURN_PYTHON (
  py -3.14 -m venv .venv || exit /b 1
  set "TURN_PYTHON=.venv\Scripts\python.exe"
)
"%TURN_PYTHON%" -B -m pip install --only-binary=:all: -r requirements.txt || exit /b 1
"%TURN_PYTHON%" -B make_icon.py || exit /b 1
for %%I in ("%TURN_PYTHON%") do set "RUNTIME=%%~dpI"
"%TURN_PYTHON%" -B -m PyInstaller --noconfirm --noupx --onedir --windowed --name K5TurnLab --icon turn.ico --add-data "turn.ico;." --add-data "turn.capnp;." --add-binary "native_lateral\K5Lateral.dll;native_lateral" --add-data "report.html;." --add-data "loop_report.html;." --add-data "hybrid.html;." --add-data "simulation_review.html;." --add-data "balance_report.html;." --add-data "course_report.html;." --add-data "simulation_assets\guide.onnx;simulation_assets" --add-data "simulation_assets\junctions-01-10.npz;simulation_assets" --add-data "simulation_assets\junctions-11-19.npz;simulation_assets" --paths "..\turn_sim" --exclude-module scipy --exclude-module metadrive --exclude-module panda3d --add-data "guide.txt;." --add-data "read_comma.py;." --add-binary "%RUNTIME%msvcp140_1.dll;." --add-binary "%RUNTIME%msvcp140.dll;." --collect-data pyopencl --hidden-import pyopencl.invoker --collect-all capnp --collect-submodules av turnlab.py || exit /b 1
"%TURN_PYTHON%" -B -m PyInstaller --noconfirm --noupx --onefile --windowed --name K5LoopWorker --icon turn.ico --distpath "dist\K5TurnLab\_internal" --add-data "loop_report.html;." --exclude-module tkinter --exclude-module pyopencl --exclude-module scipy --exclude-module onnxruntime --add-data "turn.capnp;." --add-binary "native_lateral\K5Lateral.dll;native_lateral" --add-binary "%RUNTIME%msvcp140_1.dll;." --add-binary "%RUNTIME%msvcp140.dll;." --collect-all capnp --collect-submodules av loop_worker.py
exit /b %errorlevel%
