/// @file cuda/scf/internal/hf_graph.cuh
/// @brief Conditional SCF replay for restricted and unrestricted HF.
#pragma once
#include "atomiverse/cuda/driver/internal/device_verdict.cuh"
#include "atomiverse/cuda/scf/internal/diis_mixer.cuh"
#include <functional>

namespace ATV::cuda::scf::internal {
/// Device policy supplied by the registered HF criterion.
struct HfAcceptance {
    bool required;
    __host__ __device__ driver::internal::DeviceVerdict
    judge(bool polish, bool candidate, const int* info) const {
        driver::internal::DeviceVerdict decision{};
        decision.stopped = info[0] || info[1] || info[2] || info[3];
        decision.add(
            0, polish && candidate ? Verdict::Converged : Verdict::Continue,
            required);
        return decision;
    }
};

/// Iteration and mixer state for one HF graph.
struct HfProgress {
    static constexpr int history = 8;
    static constexpr int last_variant = 2 * history - 1;
    int count = 0;
    int variant = 0;
    bool polish = false;
    int info[4]{};
    driver::internal::DeviceVerdict decision{};

    __host__ __device__ void advance(bool candidate) {
        ++count;
        // Step zero has no history. A full ring repeats after history pushes.
        if (!polish)
            variant = variant == last_variant ? history : variant + 1;
        polish = candidate && !polish;
    }
};

/// Both spin channels share the history cursor and one capture workspace.
/// RHF leaves the second solver status pair zero.
struct HfGraph {
    void* blas_workspace = nullptr;
    HfProgress* progress = nullptr;

    void mix(const SolverContext& ctx, SCFWorkspace& ws, DIISMixer& mixer,
             DIISMixer* partner = nullptr, SCFWorkspace* other = nullptr);
    HfProgress replay(void*& stream, SCFWorkspace& ws,
                      const std::function<void(int)>& dispatch,
                      HfAcceptance criterion, int cap);
    void destroy();

  private:
    void* mix_branch = nullptr;
};
} // namespace ATV::cuda::scf::internal
