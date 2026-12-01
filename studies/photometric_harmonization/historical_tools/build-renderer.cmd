@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1
set TORCH_CUDA_ARCH_LIST=8.9
set MAX_JOBS=3
set DISTUTILS_USE_SDK=1
python -m pip install --no-build-isolation --no-deps --target work/vendor work/gaussian-splatting/submodules/diff-gaussian-rasterization work/gaussian-splatting/submodules/simple-knn work/gaussian-splatting/submodules/fused-ssim
