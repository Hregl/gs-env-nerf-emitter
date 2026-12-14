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
%P% %R% --host gs --tag A1024 --lightpath %L% --frames %F% --seeds 1 --resume > %O%\..\scout_gs_A1024.log 2>&1
echo S_GS_A1024_DONE
%P% %R% --host gs --tag O1024 --lightpath %L% --frames %F% --seeds 1 --resume > %O%\..\scout_gs_O1024.log 2>&1
echo S_GS_O1024_DONE
%P% %R% --host gs --tag A4096 --lightpath %L% --frames %F% --seeds 1 --resume > %O%\..\scout_gs_A4096.log 2>&1
echo S_GS_A4096_DONE
%P% %R% --host gs --tag N256 --lightpath %L% --frames %F% --seeds 1 --resume > %O%\..\scout_gs_N256.log 2>&1
echo S_GS_N256_DONE
%P% %R% --host nerf --tag A1024 --lightpath %L% --frames %F% --seeds 1 --resume > %O%\..\scout_nerf_A1024.log 2>&1
echo S_NERF_A1024_DONE
%P% %R% --host nerf --tag O1024 --lightpath %L% --frames %F% --seeds 1 --resume > %O%\..\scout_nerf_O1024.log 2>&1
echo S_NERF_O1024_DONE
%P% %R% --host nerf --tag A4096 --lightpath %L% --frames %F% --seeds 1 --resume > %O%\..\scout_nerf_A4096.log 2>&1
echo S_NERF_A4096_DONE
%P% %R% --host nerf --tag N256 --lightpath %L% --frames %F% --seeds 1 --resume > %O%\..\scout_nerf_N256.log 2>&1
echo S_NERF_N256_DONE
echo SCOUT58_ALL_DONE
