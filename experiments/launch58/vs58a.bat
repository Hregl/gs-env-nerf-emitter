@echo off
set PATH=C:\Program Files (x86)\Microsoft Visual Studio\Installer;%PATH%
call "F:\Microsoft Visual Studio\2019\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set DISTUTILS_USE_SDK=1
set MSSdk=1
set PYTHONUTF8=1
set OPENCV_IO_ENABLE_OPENEXR=1
set PYTHONPATH=D:\projPaperNew\third_party\nerf-emitter-main;D:\projPaperNew\third_party\nerf-emitter-main\differentiable-sdf-rendering\python;D:\projPaperNew;D:\projPaperNew\tools;D:\projPaperNew\experiments;D:\projPaperNew\Head_5_8\Head_5_8
set GS_FAST_QUERY=1
set GS_FAST_MODE=cuda_shell
set GS_FAST_BACKWARD=cuda
cd /d D:\projPaperNew\third_party\nerf-emitter-main
set P=D:\anaconda\envs\nerfemitter\python.exe
for %%H in (gs nerf) do (
  %P% D:\projPaperNew\experiments\head_calib_cross_57.py --host %%H --dump-groups 5703 > D:\projPaperNew\results\head_sampling_58\groups57_%%H_5703.log 2>&1
  %P% D:\projPaperNew\experiments\head_calib_cross_57.py --host %%H --dump-groups 5704 > D:\projPaperNew\results\head_sampling_58\groups57_%%H_5704.log 2>&1
)
echo GROUPS58_DONE
