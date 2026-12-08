#pragma once
/*
 * Sparkles CPU P-Core Affinity Helper (header-only, zero external dependencies).
 *
 * Detects heterogeneous big.LITTLE / P-core + E-core CPU topologies on Linux
 * (e.g., NVIDIA DGX Spark GB10: 10x Cortex-X925 @ 3.90 GHz + 10x Cortex-A725
 * @ 2.81 GHz) strictly within the process's currently allowed CPU set
 * (respecting Docker/cgroup/taskset quotas), and pins hot serving threads
 * (GPU scheduler/dispatch loop on a dedicated P-core; HTTP/SSE threads on the
 * remaining P-cores) so GPU launch loops are never preempted or scheduled onto
 * slower E-cores.
 *
 * Gracefully degrades to a complete no-op on non-Linux platforms, homogeneous
 * CPUs, or containers without cpufreq sysfs.
 */

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif

namespace sparkles {

/* Format a list of CPU indices into compact Linux cpulist syntax (e.g. "5-9,15-19"). */
inline std::string format_cpu_list(const std::vector<int>& cpus) {
    if (cpus.empty()) return "";
    std::vector<int> sorted = cpus;
    std::sort(sorted.begin(), sorted.end());
    sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());

    std::string out;
    size_t i = 0u;
    while (i < sorted.size()) {
        const int start = sorted[i];
        int end = start;
        while (i + 1u < sorted.size() && sorted[i + 1u] == end + 1) {
            ++i;
            end = sorted[i];
        }
        if (!out.empty()) out.push_back(',');
        out += std::to_string(start);
        if (end > start) {
            out.push_back('-');
            out += std::to_string(end);
        }
        ++i;
    }
    return out;
}

struct PcoreTopology {
    bool             heterogeneous = false;
    uint32_t         max_khz       = 0u;
    uint32_t         min_khz       = 0u;
    std::vector<int> pcores;
    std::vector<int> ecores;

    std::string summary() const {
        if (!heterogeneous || pcores.empty()) {
            return "homogeneous";
        }
        char ghz_buf[32];
        std::snprintf(ghz_buf, sizeof(ghz_buf), "%.2fGHz", (double)max_khz / 1e6);
        return std::to_string(pcores.size()) + "x P-cores [" +
               format_cpu_list(pcores) + "] @ " + ghz_buf;
    }
};

/* Detect P-core topology within the calling process's currently allowed CPU set.
 * Returns heterogeneous=false (graceful no-op) on non-Linux, homogeneous CPUs
 * (< 2% frequency spread or < 2 tiers), or when sysfs cpufreq is unavailable. */
inline PcoreTopology detect_pcores() {
    PcoreTopology topo{};
#ifdef __linux__
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) {
        return topo;
    }

    std::vector<std::pair<int, uint32_t>> freqs;
    freqs.reserve(64u);
    for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (!CPU_ISSET(c, &allowed)) continue;
        char path[96];
        std::snprintf(path, sizeof(path),
                      "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", c);
        FILE* f = std::fopen(path, "r");
        if (!f) continue;
        unsigned long khz = 0ul;
        const int scanned = std::fscanf(f, "%lu", &khz);
        std::fclose(f);
        if (scanned == 1 && khz > 0ul && khz <= 0xFFFFFFFFul) {
            freqs.emplace_back(c, (uint32_t)khz);
        }
    }

    if (freqs.size() < 2u) {
        return topo;
    }

    uint32_t min_khz = freqs[0].second;
    uint32_t max_khz = freqs[0].second;
    for (const auto& kv : freqs) {
        if (kv.second < min_khz) min_khz = kv.second;
        if (kv.second > max_khz) max_khz = kv.second;
    }
    topo.max_khz = max_khz;
    topo.min_khz = min_khz;

    /* Homogeneous check: require >= 2% frequency spread between fastest and slowest tier. */
    if (max_khz == 0u ||
        ((uint64_t)(max_khz - min_khz) * 100ull < (uint64_t)max_khz * 2ull)) {
        return topo;
    }

    /* Select top-tier P-cores: freq_khz >= 95% of max_khz. */
    const uint64_t thresh_khz = ((uint64_t)max_khz * 95ull) / 100ull;
    std::vector<int> pcores;
    std::vector<int> ecores;
    pcores.reserve(freqs.size());
    ecores.reserve(freqs.size());
    for (const auto& kv : freqs) {
        if ((uint64_t)kv.second >= thresh_khz) {
            pcores.push_back(kv.first);
        } else {
            ecores.push_back(kv.first);
        }
    }

    /* Require at least 2 distinct tiers (both P-cores and non-P-cores present). */
    if (pcores.empty() || ecores.empty()) {
        return topo;
    }

    topo.heterogeneous = true;
    topo.pcores        = std::move(pcores);
    topo.ecores        = std::move(ecores);
#endif
    return topo;
}

/* Return the P-core subset reserved for HTTP/SSE/accept threads:
 * pcores[1..N-1] when N > 1 (leaving pcores[0] dedicated to the GPU scheduler),
 * or all of pcores when N == 1. Empty when !topo.heterogeneous. */
inline std::vector<int> http_pcores_for(const PcoreTopology& topo) {
    std::vector<int> out;
    if (!topo.heterogeneous || topo.pcores.empty()) return out;
    if (topo.pcores.size() == 1u) {
        out.push_back(topo.pcores[0]);
        return out;
    }
    out.reserve(topo.pcores.size() - 1u);
    for (size_t i = 1u; i < topo.pcores.size(); ++i) {
        out.push_back(topo.pcores[i]);
    }
    return out;
}

/* Pin the calling thread to the specified set of logical CPUs. */
inline bool pin_current_thread_to_cpus(const std::vector<int>& cpus) {
#ifdef __linux__
    if (cpus.empty()) return false;
    cpu_set_t set;
    CPU_ZERO(&set);
    int count = 0;
    for (int cpu : cpus) {
        if (cpu >= 0 && cpu < CPU_SETSIZE) {
            CPU_SET(cpu, &set);
            ++count;
        }
    }
    if (count == 0) return false;
    return pthread_setaffinity_np(pthread_self(), sizeof(set), &set) == 0;
#else
    (void)cpus;
    return false;
#endif
}

/* Pin the calling thread to a single dedicated logical CPU (e.g., GPU dispatch loop). */
inline bool pin_current_thread_to_single_cpu(int cpu) {
#ifdef __linux__
    if (cpu < 0 || cpu >= CPU_SETSIZE) return false;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    return pthread_setaffinity_np(pthread_self(), sizeof(set), &set) == 0;
#else
    (void)cpu;
    return false;
#endif
}

} /* namespace sparkles */
