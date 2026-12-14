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
set R=D:\projPaperNew\experiments\head_replay58.py
set L=D:\projPaperNew\results\head_capacity_55\lights\A.pt
set O=D:\projPaperNew\results\head_sampling_58\native
if not exist %O% mkdir %O%
%P% %R% --host gs --lightpath %L% --frames 0004,0066,0104,0166 --debug > %O%\..\replay_gs_full.log 2>&1
echo REPLAY_GS_DONE
%P% %R% --host nerf --lightpath %L% --frames 0004,0066,0104,0166 --debug > %O%\..\replay_nerf_full.log 2>&1
echo REPLAY_NERF_DONE
