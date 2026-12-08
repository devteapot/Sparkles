# Merged CUDA toolkit tree with the classic /usr/local/cuda layout
# (bin/nvcc, include/, lib64/) so the Makefile's CUDA_HOME logic works unchanged.
{
  lib,
  symlinkJoin,
  cudaPackages,
}:
symlinkJoin {
  name = "cuda-home-${cudaPackages.cudaMajorMinorVersion}";
  paths = with cudaPackages; [
    cuda_nvcc
    cuda_cudart
    cccl
    (lib.getDev libcublas)
    (lib.getInclude libcublas)
    (lib.getLib libcublas)
  ];
  postBuild = ''
    ln -s lib $out/lib64
  '';
}
