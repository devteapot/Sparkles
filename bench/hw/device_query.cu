#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CHECK_CUDA(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while (0)

static int getAttr(cudaDeviceAttr attr, int dev) {
    int val = 0;
    cudaError_t err = cudaDeviceGetAttribute(&val, attr, dev);
    if (err != cudaSuccess) return -999;
    return val;
}

int main() {
    int count = 0;
    CHECK_CUDA(cudaGetDeviceCount(&count));
    printf("CUDA Device Count: %d\n", count);

    int runtimeVer = 0, driverVer = 0;
    CHECK_CUDA(cudaRuntimeGetVersion(&runtimeVer));
    CHECK_CUDA(cudaDriverGetVersion(&driverVer));
    printf("CUDA Driver Version:  %d.%d (%d)\n", driverVer / 1000, (driverVer % 1000) / 10, driverVer);
    printf("CUDA Runtime Version: %d.%d (%d)\n", runtimeVer / 1000, (runtimeVer % 1000) / 10, runtimeVer);

    for (int dev = 0; dev < count; ++dev) {
        cudaDeviceProp p;
        CHECK_CUDA(cudaGetDeviceProperties(&p, dev));
        size_t freeMem = 0, totalMem = 0;
        CHECK_CUDA(cudaMemGetInfo(&freeMem, &totalMem));

        printf("\n=== Device %d: %s ===\n", dev, p.name);
        printf("Compute Capability:                %d.%d (SM %d%d)\n", p.major, p.minor, p.major, p.minor);
        printf("SM Count (multiProcessorCount):    %d\n", p.multiProcessorCount);
        printf("Clock Rate (attr, kHz):            %d (%.2f MHz)\n", getAttr(cudaDevAttrClockRate, dev), getAttr(cudaDevAttrClockRate, dev) / 1000.0);
        printf("Memory Clock Rate (attr, kHz):     %d (%.2f MHz)\n", getAttr(cudaDevAttrMemoryClockRate, dev), getAttr(cudaDevAttrMemoryClockRate, dev) / 1000.0);
        printf("Memory Bus Width (bits):           %d\n", p.memoryBusWidth);
        double memClkHz = (double)getAttr(cudaDevAttrMemoryClockRate, dev) * 1000.0;
        double theoBwGBs = 2.0 * memClkHz * (p.memoryBusWidth / 8.0) / 1e9;
        printf("Theoretical Mem BW (2*clk*bus/8):  %.2f GB/s (note: check LPDDR5X effective rate)\n", theoBwGBs);
        printf("Total Global Mem (prop):           %.2f GiB (%zu bytes)\n", p.totalGlobalMem / (1024.0*1024.0*1024.0), p.totalGlobalMem);
        printf("cudaMemGetInfo Free / Total:       %.2f GiB / %.2f GiB\n", freeMem / (1024.0*1024.0*1024.0), totalMem / (1024.0*1024.0*1024.0));
        printf("L2 Cache Size:                     %d bytes (%.2f MiB)\n", p.l2CacheSize, p.l2CacheSize / (1024.0*1024.0));
        printf("Persisting L2 Cache Max Size:      %d bytes (%.2f MiB)\n", p.persistingL2CacheMaxSize, p.persistingL2CacheMaxSize / (1024.0*1024.0));
        printf("Shared Mem per SM:                 %zu bytes (%.1f KiB)\n", p.sharedMemPerMultiprocessor, p.sharedMemPerMultiprocessor / 1024.0);
        printf("Shared Mem per Block (default):    %zu bytes (%.1f KiB)\n", p.sharedMemPerBlock, p.sharedMemPerBlock / 1024.0);
        printf("Shared Mem per Block (opt-in):     %zu bytes (%.1f KiB)\n", p.sharedMemPerBlockOptin, p.sharedMemPerBlockOptin / 1024.0);
        printf("Reserved Shared Mem per Block:     %zu bytes (%.1f KiB)\n", p.reservedSharedMemPerBlock, p.reservedSharedMemPerBlock / 1024.0);
        printf("Registers per SM (32-bit):         %d\n", p.regsPerMultiprocessor);
        printf("Registers per Block (32-bit):      %d\n", p.regsPerBlock);
        printf("Warp Size:                         %d\n", p.warpSize);
        printf("Max Threads per SM:                %d (%d warps)\n", p.maxThreadsPerMultiProcessor, p.maxThreadsPerMultiProcessor / p.warpSize);
        printf("Max Blocks per SM:                 %d\n", p.maxBlocksPerMultiProcessor);
        printf("Max Threads per Block:             %d\n", p.maxThreadsPerBlock);
        printf("Max Block Dim:                     (%d, %d, %d)\n", p.maxThreadsDim[0], p.maxThreadsDim[1], p.maxThreadsDim[2]);
        printf("Max Grid Dim:                      (%d, %d, %d)\n", p.maxGridSize[0], p.maxGridSize[1], p.maxGridSize[2]);
        printf("Async Engine Count:                %d\n", p.asyncEngineCount);
        printf("Concurrent Kernels:                %d\n", p.concurrentKernels);
        printf("ECC Enabled:                       %d\n", p.ECCEnabled);
        printf("PCI Domain:Bus:Device:             %04x:%02x:%02x\n", p.pciDomainID, p.pciBusID, p.pciDeviceID);

        printf("\n--- Unified / Coherent Memory & System Properties ---\n");
        printf("integrated:                                %d\n", p.integrated);
        printf("unifiedAddressing:                         %d\n", p.unifiedAddressing);
        printf("managedMemory:                             %d\n", p.managedMemory);
        printf("concurrentManagedAccess:                   %d\n", p.concurrentManagedAccess);
        printf("pageableMemoryAccess:                      %d\n", p.pageableMemoryAccess);
        printf("pageableMemoryAccessUsesHostPageTables:    %d\n", p.pageableMemoryAccessUsesHostPageTables);
        printf("directManagedMemAccessFromHost:            %d\n", getAttr(cudaDevAttrDirectManagedMemAccessFromHost, dev));
        printf("hostNativeAtomicSupported:                 %d\n", p.hostNativeAtomicSupported);
        printf("canMapHostMemory:                          %d\n", p.canMapHostMemory);
        printf("hostRegisterSupported:                     %d\n", p.hostRegisterSupported);
        printf("hostRegisterReadOnlySupported:             %d\n", p.hostRegisterReadOnlySupported);
        printf("memoryPoolsSupported:                      %d\n", p.memoryPoolsSupported);
        printf("gpuDirectRDMASupported:                    %d\n", getAttr(cudaDevAttrGPUDirectRDMASupported, dev));
        printf("hostNumaId:                                %d\n", getAttr(cudaDevAttrHostNumaId, dev));
        printf("gpuDirectRDMAFlushWritesOptions:           %d\n", getAttr(cudaDevAttrGPUDirectRDMAFlushWritesOptions, dev));
        printf("numaConfig:                                %d\n", getAttr(cudaDevAttrNumaConfig, dev));
        printf("numaId:                                    %d\n", getAttr(cudaDevAttrNumaId, dev));
        printf("clusterLaunch:                             %d\n", p.clusterLaunch);
        printf("cooperativeLaunch:                         %d\n", p.cooperativeLaunch);
        printf("globalL1CacheSupported:                    %d\n", p.globalL1CacheSupported);
        printf("localL1CacheSupported:                     %d\n", p.localL1CacheSupported);
        printf("computePreemptionSupported:                %d\n", p.computePreemptionSupported);
        printf("timelineSemaphoreInteropSupported:         %d\n", p.timelineSemaphoreInteropSupported);
        printf("deferredMappingCudaArraySupported:         %d\n", p.deferredMappingCudaArraySupported);
        printf("maxAccessPolicyWindowSize:                 %d bytes\n", p.accessPolicyMaxWindowSize);
    }
    return 0;
}
