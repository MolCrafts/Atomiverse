/// Port of LAMMPS src/MOLECULE/angle_charmm.cpp and src/angle.cpp
/// (e8c4c278a8). Copyright (2003) Sandia Corporation. GNU GPL.
#include "atomiverse/core/internal/angle_charmm.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/potentials/angle_charmm.cuh"
#include "internal/harmonic_angle.cuh"
#include "internal/topology_types.cuh"
#include <algorithm>

namespace ATV::cuda {
struct AngleCharmm::State {
    std::vector<force_t> coefficients;
    force_t* device = nullptr;
    int types;
    bool endpoint;
    ~State() {
        if (device)
            cudaFree(device);
    }
};

AngleCharmm::AngleCharmm(std::vector<double> K, std::vector<double> theta0,
                         std::vector<double> Kub, std::vector<double> r0)
    : state_(std::make_unique<State>()) {
    ATV::internal::validate_angle_charmm(K, theta0, Kub, r0);
    state_->types = static_cast<int>(K.size());
    state_->endpoint =
        std::any_of(Kub.begin(), Kub.end(), [](double k) { return k != 0; });
    auto& table = state_->coefficients;
    table.reserve(K.size() * (state_->endpoint ? 4 : 2));
    table.insert(table.end(), K.begin(), K.end());
    table.insert(table.end(), theta0.begin(), theta0.end());
    if (state_->endpoint) {
        table.insert(table.end(), Kub.begin(), Kub.end());
        table.insert(table.end(), r0.begin(), r0.end());
    }
}
AngleCharmm::~AngleCharmm() = default;
AngleCharmm::AngleCharmm(AngleCharmm&&) noexcept = default;
AngleCharmm& AngleCharmm::operator=(AngleCharmm&&) noexcept = default;

void AngleCharmm::build(const BuildContext& ctx) {
    internal::require_topology_types(name().c_str(), ctx.frame.angles.type,
                                     ctx.frame.n_angles(), state_->types);
    const auto bytes = state_->coefficients.size() * sizeof(force_t);
    ATV_CUDA_CHECK(device_malloc(&state_->device, bytes));
    ATV_CUDA_CHECK(cudaMemcpy(state_->device, state_->coefficients.data(),
                              bytes, cudaMemcpyHostToDevice));
}

void AngleCharmm::compute(const LaunchContext& ctx) {
    const auto* K = state_->device;
    const int n = state_->types;
    if (state_->endpoint)
        internal::launch_harmonic_angle<true>(ctx, K, K + n, K + 2 * n,
                                              K + 3 * n);
    else
        internal::launch_harmonic_angle<false>(ctx, K, K + n);
}

void AngleCharmm::destroy(const DestroyContext&) {
    ATV_CUDA_CHECK(cudaFree(state_->device));
    state_->device = nullptr;
}
} // namespace ATV::cuda
