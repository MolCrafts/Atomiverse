// Replay the final CP2K spectra independently of SCF. See REFERENCE.md.
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/gpw/internal/metallic.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <string_view>
#include <vector>

int main(int argc, char** argv) {
    using namespace ATV::cuda::gpw::internal;
    using ATV::electronic::Smearing;
    const std::string_view deck = argc == 2 ? argv[1] : "";
    if (deck != "h2_gap" && deck != "h2_fd" && deck != "h2_mp1"
        && deck != "h3_fd" && deck != "h3_mp1")
        return 2;
    const bool gap = deck == "h2_gap";
    const int spins = deck.starts_with("h3") ? 2 : 1;
    const int rank = spins == 2 ? 6 : 4;
    const double sigma = gap ? .01 : (spins == 2 ? .04 : .15);
    const auto kind = deck.ends_with("mp1") ? Smearing::methfessel_paxton
                                            : Smearing::fermi_dirac;
    const std::vector<double> weights =
        gap ? std::vector{1.} : std::vector{2. / 3, 1. / 3};
    const std::vector<int> ranks(weights.size() * spins, rank);
    std::vector<double> levels(rank * ranks.size()), expected(levels.size());
    double correction, mu;
    if (!(std::cin >> correction >> mu))
        return 2;
    double populations[2]{};
    for (size_t i = 0; i < levels.size(); ++i) {
        if (!(std::cin >> levels[i] >> expected[i]))
            return 2;
        const auto block = i / rank;
        populations[block % spins] += weights[block / spins] * expected[i];
    }
    if (!(std::cin >> std::ws).eof())
        return 2;

    const double electrons = spins + 1;
    Metallic device(rank, ranks, weights, electrons, sigma, kind, 1);
    const auto bytes = levels.size() * sizeof(double);
    ATV_CUDA_CHECK(cudaMemcpy(device.levels(0), levels.data(), bytes,
                              cudaMemcpyHostToDevice));
    device.fill(nullptr, nullptr);
    Filling got;
    ATV_CUDA_CHECK(
        cudaMemcpy(&got, device.result(), sizeof(got), cudaMemcpyDeviceToHost));
    if (got.status != Filling::success)
        return 1;
    std::vector<double> q(levels.size());
    ATV_CUDA_CHECK(cudaMemcpy(q.data(), device.occupations(0), bytes,
                              cudaMemcpyDeviceToHost));
    double error = 0;
    for (size_t i = 0; i < q.size(); ++i) {
        if (!std::isfinite(q[i]))
            return 1;
        error = std::max(error, std::abs(q[i] - expected[i]));
    }
    std::printf(
        R"({"spectrum":"%s","mu":%.15g,"minus_ts":%.15g,"alpha":%.15g,"beta":%.15g,"max_occ_error":%.9g})"
        "\n",
        argv[1], got.mu, got.minus_ts, got.alpha, got.beta, error);
    const bool chemical = gap ? levels[0] < got.mu && got.mu < levels[1]
                              : std::abs(got.mu - mu) <= 1e-5;
    return chemical && error <= 1e-5
                   && std::abs(got.minus_ts - correction) <= 1e-5
                   && std::abs(got.alpha - populations[0]) <= 1e-5
                   && std::abs(got.beta - populations[1]) <= 1e-5
                   && std::abs(got.alpha + got.beta - electrons) <= 1e-10
               ? 0
               : 1;
}
