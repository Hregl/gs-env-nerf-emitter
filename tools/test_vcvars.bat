@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2019\Community\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 echo VCVARS_FAILED
cl 2>&1 | findstr /C:"Microsoft"
nvcc --version 2>&1 | findstr /C:"release"
