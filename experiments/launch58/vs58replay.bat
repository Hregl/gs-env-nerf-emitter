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
set R=D:\projPaperNew\experiments\head_render_58.py
set L=D:\projPaperNew\results\head_capacity_55\lights\A.pt
set O=D:\projPaperNew\results\head_sampling_58\eval
set F=0004,0066,0104,0166
if not exist %O% mkdir %O%
%P% %R% --host gs --tag A256 --lightpath %L% --frames %F% --resume > %O%\..\replay_gs_A256.log 2>&1
echo R_GS_A_DONE
%P% %R% --host gs --tag O256 --lightpath %L% --frames %F% --resume > %O%\..\replay_gs_O256.log 2>&1
echo R_GS_O_DONE
%P% %R% --host nerf --tag A256 --lightpath %L% --frames %F% --resume > %O%\..\replay_nerf_A256.log 2>&1
echo R_NERF_A_DONE
%P% %R% --host nerf --tag O256 --lightpath %L% --frames %F% --resume > %O%\..\replay_nerf_O256.log 2>&1
echo R_NERF_O_DONE
