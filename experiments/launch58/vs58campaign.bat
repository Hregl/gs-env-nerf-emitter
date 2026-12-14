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
set F=0004,0016,0028,0041,0054,0066,0078,0091,0104,0116,0128,0141,0154,0166,0178,0191
set H=%1
%P% %R% --host %H% --tag A256 --lightpath %L% --frames %F% --resume > %O%\..\camp_%H%_A256.log 2>&1
echo C_A256_DONE
%P% %R% --host %H% --tag O256 --lightpath %L% --frames %F% --resume --redo 0004,0066,0104,0166 > %O%\..\camp_%H%_O256.log 2>&1
echo C_O256_DONE
%P% %R% --host %H% --tag A1024 --lightpath %L% --frames %F% --resume > %O%\..\camp_%H%_A1024.log 2>&1
echo C_A1024_DONE
%P% %R% --host %H% --tag O1024 --lightpath %L% --frames %F% --resume > %O%\..\camp_%H%_O1024.log 2>&1
echo C_O1024_DONE
%P% %R% --host %H% --tag A4096 --lightpath %L% --frames %F% --resume > %O%\..\camp_%H%_A4096.log 2>&1
echo C_A4096_DONE
%P% %R% --host %H% --tag N256 --lightpath %L% --frames %F% --resume > %O%\..\camp_%H%_N256.log 2>&1
echo C_N256_DONE
echo CAMPAIGN58_DONE
