#include "nc_kquant_policy.hpp"

#include <cstdio>

using strata::nemochonk::nc_gfx90a_q4k_r3_wpb2_policy;
using strata::nemochonk::nc_gfx90a_q5k_r1_wpb2_policy;
using strata::nemochonk::nc_gfx90a_q5k_r2_wpb2_policy;
using strata::nemochonk::nc_gfx90a_q5k_r3_wpb2_policy;
using strata::nemochonk::nc_gfx90a_q6k_r1_wpb2_policy;
using strata::nemochonk::nc_gfx90a_q8_r1_wpb6_policy;
using strata::nemochonk::nc_cuda_graph_policy;
using strata::nemochonk::nc_cuda_graph_user_override_policy;
using strata::nemochonk::nc_gfx90a_cuda_graph_device_policy;
using strata::nemochonk::nc_gfx90a_cuda_graph_default_policy;
using strata::nemochonk::nc_gfx90a_wide_rmsnorm_b1024_policy;
using strata::nemochonk::nc_is_gfx90a_arch;

namespace {

bool check(bool condition, const char* message) {
    if (!condition) std::printf("[FAIL] %s\n", message);
    return condition;
}

struct DeviceProbeFixture {
    const bool* query_ok;
    const bool* is_gfx90a;
    std::size_t count;
    std::size_t calls = 0;
    int queried_devices[4]{};
};

bool probe_device(int device, bool* is_gfx90a, void* opaque) {
    auto& fixture = *static_cast<DeviceProbeFixture*>(opaque);
    if (fixture.calls >= fixture.count) return false;
    const std::size_t i = fixture.calls;
    fixture.queried_devices[fixture.calls++] = device;
    if (!fixture.query_ok[i]) return false;
    *is_gfx90a = fixture.is_gfx90a[i];
    return true;
}

}  // namespace

int main() {
    bool ok = true;

    ok &= check(nc_is_gfx90a_arch("gfx90a"), "plain gfx90a is recognized");
    ok &= check(nc_is_gfx90a_arch("gfx90a:sramecc+:xnack-"), "valid feature suffixes are recognized");
    ok &= check(!nc_is_gfx90a_arch(nullptr), "null architecture fails closed");
    ok &= check(!nc_is_gfx90a_arch(""), "empty architecture fails closed");
    ok &= check(!nc_is_gfx90a_arch("gfx90"), "truncated architecture fails closed");
    ok &= check(!nc_is_gfx90a_arch("gfx90aextra"), "architecture prefix is not accepted");
    ok &= check(!nc_is_gfx90a_arch("gfx90a:"), "empty feature suffix fails closed");
    ok &= check(!nc_is_gfx90a_arch("gfx90a:xnack"), "feature without state fails closed");
    ok &= check(!nc_is_gfx90a_arch("gfx90a::xnack-"), "empty feature component fails closed");

    ok &= check(nc_gfx90a_q6k_r1_wpb2_policy("gfx90a", 1, 1536, 3072),
                "measured 3072x1536 shape is selected");
    ok &= check(nc_gfx90a_q6k_r1_wpb2_policy("gfx90a:sramecc+:xnack-", 1, 3072, 1536),
                "measured 1536x3072 shape is selected with feature suffixes");
    ok &= check(!nc_gfx90a_q6k_r1_wpb2_policy("gfx90a", 2, 1536, 3072),
                "prefill M=2 retains the baseline");
    ok &= check(!nc_gfx90a_q6k_r1_wpb2_policy("gfx90a", 1, 512, 3072),
                "unmeasured Q6_K shape retains the baseline");
    ok &= check(!nc_gfx90a_q6k_r1_wpb2_policy("gfx942", 1, 1536, 3072),
                "other architectures retain the baseline");

    ok &= check(nc_gfx90a_q5k_r3_wpb2_policy("gfx90a", 1, 262144, 3072),
                "Q5_K measured 3072x262144 shape selects R3/WPB2");
    ok &= check(nc_gfx90a_q5k_r2_wpb2_policy("gfx90a:sramecc+:xnack-", 1, 4608, 3072),
                "Q5_K measured 3072x4608 shape selects R2/WPB2 with feature suffixes");
    ok &= check(nc_gfx90a_q5k_r1_wpb2_policy("gfx90a", 1, 3072, 4096),
                "Q5_K measured 4096x3072 shape selects R1/WPB2");
    ok &= check(!nc_gfx90a_q5k_r3_wpb2_policy("gfx90a", 2, 262144, 3072),
                "Q5_K policy is decode M=1 only");
    ok &= check(!nc_gfx90a_q5k_r3_wpb2_policy("gfx90a", 1, 3072, 3072),
                "optional Q5_K 3072x3072 shape retains the baseline");
    ok &= check(!nc_gfx90a_q5k_r2_wpb2_policy("gfx942", 1, 4608, 3072),
                "Q5_K other architectures retain the baseline");
    ok &= check(!nc_gfx90a_q5k_r1_wpb2_policy("gfx90a:xnack", 1, 3072, 4096),
                "Q5_K malformed architecture suffix fails closed");

    ok &= check(nc_gfx90a_q4k_r3_wpb2_policy("gfx90a", 1, 9216, 3072),
                "Q4_K measured 3072x9216 shape selects R3/WPB2");
    ok &= check(nc_gfx90a_q4k_r3_wpb2_policy("gfx90a:sramecc+:xnack-", 1, 12288, 3072),
                "Q4_K measured 3072x12288 shape selects R3/WPB2 with feature suffixes");
    ok &= check(!nc_gfx90a_q4k_r3_wpb2_policy("gfx90a", 2, 9216, 3072),
                "Q4_K policy is decode M=1 only");
    ok &= check(!nc_gfx90a_q4k_r3_wpb2_policy("gfx90a", 1, 262144, 3072),
                "Q4_K embedding shape retains the baseline");
    ok &= check(!nc_gfx90a_q4k_r3_wpb2_policy(nullptr, 1, 9216, 3072),
                "Q4_K null architecture fails closed");

    ok &= check(nc_gfx90a_q8_r1_wpb6_policy("gfx90a:sramecc+:xnack-", 1, 3072, 768),
                "Q8_0 measured M=1 768x3072 shape selects R1/WPB6");
    ok &= check(!nc_gfx90a_q8_r1_wpb6_policy("gfx90a", 2, 3072, 768),
                "Q8_0 unmeasured M=2 retains the baseline");
    ok &= check(!nc_gfx90a_q8_r1_wpb6_policy("gfx90a", 1, 256, 3072),
                "optional Q8_0 3072x256 shape retains the baseline");
    ok &= check(!nc_gfx90a_q8_r1_wpb6_policy("gfx1100", 1, 3072, 768),
                "Q8_0 other architectures retain the baseline");

    ok &= check(nc_gfx90a_wide_rmsnorm_b1024_policy("gfx90a:sramecc+:xnack-", 1, 3072, 3, true, true),
                "gfx90a measured H=3072 prebaked fused-Q8 decode selects 1024 threads");
    ok &= check(nc_gfx90a_wide_rmsnorm_b1024_policy("gfx90a", 2, 3072, 3, true, true),
                "measured T=2 fused-Q8 mode selects 1024 threads");
    ok &= check(nc_gfx90a_wide_rmsnorm_b1024_policy("gfx90a", 6, 3072, 3, true, true),
                "measured T=6 fused-Q8 mode selects 1024 threads");
    ok &= check(!nc_gfx90a_wide_rmsnorm_b1024_policy("gfx90a", 1, 5632, 3, true, true),
                "unpromoted hidden sizes retain the baseline");
    ok &= check(!nc_gfx90a_wide_rmsnorm_b1024_policy("gfx90a", 1, 3072, 3, false, true),
                "raw-factor path retains the baseline");
    ok &= check(!nc_gfx90a_wide_rmsnorm_b1024_policy("gfx90a", 1, 3072, 3, true, false),
                "non-fused path retains the baseline");
    ok &= check(!nc_gfx90a_wide_rmsnorm_b1024_policy("gfx942", 1, 3072, 3, true, true),
                "other architectures retain the baseline");
    ok &= check(!nc_gfx90a_wide_rmsnorm_b1024_policy(nullptr, 1, 3072, 3, true, true),
                "unknown architecture fails closed");

    ok &= check(nc_gfx90a_cuda_graph_default_policy("gfx90a:sramecc+:xnack-"),
                "gfx90a defaults decode segment graphs on");
    ok &= check(!nc_gfx90a_cuda_graph_default_policy("gfx942"),
                "other architectures retain the existing graph default");
    ok &= check(!nc_gfx90a_cuda_graph_default_policy(nullptr),
                "unknown architecture retains the existing graph default");

    const char* homogeneous_gfx90a[] = {"gfx90a", "gfx90a:sramecc+:xnack-"};
    const char* homogeneous_other[] = {"gfx942", "gfx942"};
    const char* heterogeneous[] = {"gfx90a", "gfx942"};
    const char* missing_arch[] = {"gfx90a", nullptr};
    const char* malformed_arch[] = {"gfx90a", "gfx90a:xnack"};
    ok &= check(nc_gfx90a_cuda_graph_default_policy(homogeneous_gfx90a, 2),
                "all selected gfx90a devices default decode segment graphs on");
    ok &= check(!nc_gfx90a_cuda_graph_default_policy(homogeneous_other, 2),
                "homogeneous non-gfx90a devices retain the existing graph default");
    ok &= check(!nc_gfx90a_cuda_graph_default_policy(heterogeneous, 2),
                "heterogeneous architectures fail closed instead of trusting gpu_ids.front()");
    ok &= check(!nc_gfx90a_cuda_graph_default_policy(missing_arch, 2),
                "a missing selected-device architecture fails closed");
    ok &= check(!nc_gfx90a_cuda_graph_default_policy(malformed_arch, 2),
                "a malformed selected-device architecture fails closed");
    ok &= check(!nc_gfx90a_cuda_graph_default_policy(nullptr, 0),
                "an absent selected-device architecture list fails closed");

    const int devices[] = {3, 7};
    const bool both_queries_ok[] = {true, true};
    const bool both_gfx90a[] = {true, true};
    DeviceProbeFixture homogeneous_fixture{both_queries_ok, both_gfx90a, 2};
    ok &= check(nc_gfx90a_cuda_graph_device_policy(devices, 2, probe_device, &homogeneous_fixture),
                "all successfully queried gfx90a devices enable the auto-policy");
    ok &= check(homogeneous_fixture.calls == 2,
                "the auto-policy queries every selected device");

    const bool second_query_fails[] = {true, false};
    DeviceProbeFixture partial_failure_fixture{second_query_fails, both_gfx90a, 2};
    ok &= check(!nc_gfx90a_cuda_graph_device_policy(devices, 2, probe_device, &partial_failure_fixture),
                "a property query failure after partial success fails closed");
    ok &= check(partial_failure_fixture.calls == 2,
                "the partial property-query failure is exercised deterministically");

    const bool first_query_fails[] = {false, true};
    DeviceProbeFixture first_failure_fixture{first_query_fails, both_gfx90a, 2};
    ok &= check(!nc_gfx90a_cuda_graph_device_policy(devices, 2, probe_device, &first_failure_fixture),
                "a property query failure on the first selected device fails closed");
    ok &= check(first_failure_fixture.calls == 1,
                "a first property-query failure stops before later devices");

    const bool second_not_gfx90a[] = {true, false};
    DeviceProbeFixture mixed_device_fixture{both_queries_ok, second_not_gfx90a, 2};
    ok &= check(!nc_gfx90a_cuda_graph_device_policy(devices, 2, probe_device, &mixed_device_fixture),
                "a successfully queried non-gfx90a selected device fails closed");
    ok &= check(mixed_device_fixture.calls == 2,
                "the mixed-device auto-policy checks the non-gfx90a selection");

    DeviceProbeFixture empty_fixture{both_queries_ok, both_gfx90a, 2};
    ok &= check(!nc_gfx90a_cuda_graph_device_policy(nullptr, 0, probe_device, &empty_fixture),
                "an empty GPU selection does not enable the auto-policy");
    ok &= check(empty_fixture.calls == 0,
                "an empty GPU selection does not query an implicit device zero");
    ok &= check(!nc_gfx90a_cuda_graph_device_policy(devices, 2, nullptr, &empty_fixture),
                "a missing property probe fails closed");
    ok &= check(empty_fixture.calls == 0,
                "a missing property probe does not query selected devices");

    ok &= check(nc_cuda_graph_user_override_policy(1, "0") == 1,
                "explicit --cuda-graph on takes precedence over the environment");
    ok &= check(nc_cuda_graph_user_override_policy(0, "1") == 0,
                "explicit --cuda-graph off takes precedence over the environment");
    ok &= check(nc_cuda_graph_user_override_policy(-1, "1") == 1,
                "the environment enables graphs when the option is absent");
    ok &= check(nc_cuda_graph_user_override_policy(-1, "0") == 0,
                "the environment disables graphs when the option is absent");
    ok &= check(nc_cuda_graph_user_override_policy(-1, "") == 0,
                "an empty environment value disables graphs");
    ok &= check(nc_cuda_graph_user_override_policy(-1, "not-a-number") == 0,
                "a malformed environment value disables graphs");
    ok &= check(nc_cuda_graph_user_override_policy(-1, nullptr) == -1,
                "absent user overrides defer to architecture auto-policy");

    DeviceProbeFixture cli_on_fixture{both_queries_ok, both_gfx90a, 2};
    ok &= check(nc_cuda_graph_policy(nc_cuda_graph_user_override_policy(1, "0"),
                                     devices, 2, probe_device, &cli_on_fixture),
                "explicit CLI on wins without probing selected devices");
    ok &= check(cli_on_fixture.calls == 0,
                "explicit CLI on bypasses architecture probes");

    DeviceProbeFixture cli_off_fixture{both_queries_ok, both_gfx90a, 2};
    ok &= check(!nc_cuda_graph_policy(nc_cuda_graph_user_override_policy(0, "1"),
                                      devices, 2, probe_device, &cli_off_fixture),
                "explicit CLI off wins without probing selected devices");
    ok &= check(cli_off_fixture.calls == 0,
                "explicit CLI off bypasses architecture probes");

    DeviceProbeFixture env_fixture{both_queries_ok, both_gfx90a, 2};
    ok &= check(!nc_cuda_graph_policy(nc_cuda_graph_user_override_policy(-1, "not-a-number"),
                                      devices, 2, probe_device, &env_fixture),
                "an environment override resolves before architecture policy");
    ok &= check(env_fixture.calls == 0,
                "an environment override bypasses architecture probes");

    DeviceProbeFixture invalid_resolution_fixture{both_queries_ok, both_gfx90a, 2};
    ok &= check(!nc_cuda_graph_policy(-2, devices, 2, probe_device, &invalid_resolution_fixture),
                "only the resolver's exact -1 sentinel enters architecture auto-policy");
    ok &= check(invalid_resolution_fixture.calls == 0,
                "an invalid negative resolution bypasses architecture probes");

    DeviceProbeFixture auto_fixture{both_queries_ok, both_gfx90a, 2};
    ok &= check(nc_cuda_graph_policy(nc_cuda_graph_user_override_policy(-1, nullptr),
                                     devices, 2, probe_device, &auto_fixture),
                "absent CLI and environment overrides use selected-device auto-policy");
    ok &= check(auto_fixture.calls == 2 && auto_fixture.queried_devices[0] == 3 &&
                    auto_fixture.queried_devices[1] == 7,
                "auto-policy probes exactly the selected device identifiers");
    ok &= check(!nc_cuda_graph_policy(nc_cuda_graph_user_override_policy(-1, nullptr),
                                      devices, 2, nullptr, nullptr),
                "an unsupported backend leaves absent overrides disabled");

    std::printf("gfx90a K-quant GEMV policy: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
