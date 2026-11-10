@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2019\Community\VC\Auxiliary\Build\vcvars64.bat"
set CUDA_HOME=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8
set PATH=%CUDA_HOME%\bin;%PATH%
set TORCH_CUDA_ARCH_LIST=8.6
D:\anaconda\envs\nerfemitter\python.exe -m pip install --disable-pip-version-check --trusted-host mirrors.tuna.tsinghua.edu.cn --index-url http://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple ninja
D:\anaconda\envs\nerfemitter\python.exe -m pip install --disable-pip-version-check --no-build-isolation --trusted-host mirrors.tuna.tsinghua.edu.cn --index-url http://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple "D:\projPaperNew\third_party\tiny-cuda-nn-master\bindings\torch"
