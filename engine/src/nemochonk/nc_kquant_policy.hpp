// nc_kquant_policy.hpp - host-side policy for architecture-specific dense K-quant GEMV launches.
#pragma once

#include <cstddef>
#include <cstdlib>
#include <cstring>

namespace strata::nemochonk {

inline bool nc_is_gfx90a_arch(const char* arch) {
    if (arch == nullptr) return false;

    constexpr char kBase[] = "gfx90a";
    constexpr std::size_t kBaseLen = sizeof(kBase) - 1;
    if (std::strncmp(arch, kBase, kBaseLen) != 0) return false;
    if (arch[kBaseLen] == '\0') return true;
    if (arch[kBaseLen] != ':') return false;

    const char* feature = arch + kBaseLen + 1;
    while (*feature != '\0') {
        const char* end = std::strchr(feature, ':');
        if (end == nullptr) end = feature + std::strlen(feature);
        if (end == feature || (end[-1] != '+' && end[-1] != '-')) return false;
        for (const char* p = feature; p + 1 < end; ++p) {
            const bool valid = (*p >= 'a' && *p <= 'z') || (*p >= 'A' && *p <= 'Z') ||
                               (*p >= '0' && *p <= '9') || *p == '_';
            if (!valid) return false;
        }
        if (*end == '\0') return true;
        feature = end + 1;
    }
    return false;
}

inline bool nc_gfx90a_q6k_r1_wpb2_policy(const char* arch, int M, int N, int K) {
    if (M != 1 || !nc_is_gfx90a_arch(arch)) return false;
    // These are the only production Q6_K shapes with parity and timing evidence for this launch.
    return (K == 3072 && N == 1536) || (K == 1536 && N == 3072);
}

inline bool nc_gfx90a_q5k_r3_wpb2_policy(const char* arch, int M, int N, int K) {
    return M == 1 && K == 3072 && N == 262144 && nc_is_gfx90a_arch(arch);
}

inline bool nc_gfx90a_q5k_r2_wpb2_policy(const char* arch, int M, int N, int K) {
    return M == 1 && K == 3072 && N == 4608 && nc_is_gfx90a_arch(arch);
}

inline bool nc_gfx90a_q5k_r1_wpb2_policy(const char* arch, int M, int N, int K) {
    return M == 1 && K == 4096 && N == 3072 && nc_is_gfx90a_arch(arch);
}

inline bool nc_gfx90a_q4k_r3_wpb2_policy(const char* arch, int M, int N, int K) {
    if (M != 1 || K != 3072 || !nc_is_gfx90a_arch(arch)) return false;
    return N == 9216 || N == 12288;
}

inline bool nc_gfx90a_q8_r1_wpb6_policy(const char* arch, int M, int N, int K) {
    return M == 1 && K == 768 && N == 3072 && nc_is_gfx90a_arch(arch);
}

inline bool nc_gfx90a_wide_rmsnorm_b1024_policy(const char* arch, int T, int H, int R,
                                                 bool prebaked, bool fused_q8) {
    const bool measured_t = T == 1 || T == 2 || T == 6;
    return measured_t && H == 3072 && R == 3 && prebaked && fused_q8 && nc_is_gfx90a_arch(arch);
}

inline bool nc_gfx90a_cuda_graph_default_policy(const char* arch) {
    return nc_is_gfx90a_arch(arch);
}

inline bool nc_gfx90a_cuda_graph_default_policy(const char* const* arches, std::size_t count) {
    if (arches == nullptr || count == 0) return false;
    for (std::size_t i = 0; i < count; ++i) {
        if (!nc_is_gfx90a_arch(arches[i])) return false;
    }
    return true;
}

using NcCudaGraphDeviceProbe = bool (*)(int device, bool* is_gfx90a, void* context);

inline bool nc_gfx90a_cuda_graph_device_policy(const int* device_ids, std::size_t count,
                                                NcCudaGraphDeviceProbe probe, void* context) {
    if (device_ids == nullptr || count == 0 || probe == nullptr) return false;
    for (std::size_t i = 0; i < count; ++i) {
        bool is_gfx90a = false;
        if (!probe(device_ids[i], &is_gfx90a, context) || !is_gfx90a) return false;
    }
    return true;
}

// Returns -1 when architecture auto-policy should decide. Explicit options take precedence over the environment.
inline int nc_cuda_graph_user_override_policy(int option, const char* env) {
    if (option >= 0) return option != 0 ? 1 : 0;
    if (env != nullptr) return std::atoi(env) != 0 ? 1 : 0;
    return -1;
}

// user_override must come from nc_cuda_graph_user_override_policy. Only -1 consults device auto-policy.
inline bool nc_cuda_graph_policy(int user_override, const int* device_ids, std::size_t count,
                                 NcCudaGraphDeviceProbe probe, void* context) {
    if (user_override >= 0) return user_override != 0;
    if (user_override != -1) return false;
    return nc_gfx90a_cuda_graph_device_policy(device_ids, count, probe, context);
}

}  // namespace strata::nemochonk
