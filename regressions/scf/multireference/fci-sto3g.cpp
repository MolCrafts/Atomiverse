// Standalone public replay. Inputs and PySCF 2.15.1 pins are in REFERENCE.md.
#if defined(ATV_HAS_CUDA) && !defined(ATV_GPU_HIP)
#include "atomiverse/cuda/scf/fci.cuh"
#include "atomiverse/cuda/scf/rhf.cuh"
#include <chrono>
#endif
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string_view>

#include "../../../examples/cpp/molecules.h"
#include "atomiverse/cpu/scf/methods.h"

int main() {
    using namespace ATV::cpu::scf;
    constexpr auto basis = BasisSet::STO3G;
    constexpr std::array<examples::Atom, 3> water{
        {{8, 15.999, 0, 0, 0.1173},
         {1, 1.008, 0, 0.7572, -0.4692},
         {1, 1.008, 0, -0.7572, -0.4692}}};
    auto check = [=](ATV::cpu::Frame frame, int charge, double total,
                     double corr) {
        RHF mf{basis, charge, 1e-12};
        const auto result = FCI<RHF>{mf}.run(frame);
        std::printf("FCI total=%.17g correlation=%.17g Ha\n", result.e_fci,
                    result.e_corr);
        if (!(mf.converged() && std::abs(result.e_fci - total) <= 1e-6
              && std::abs(result.e_corr - corr) <= 1e-6))
            throw std::runtime_error("PySCF FCI mismatch");
#if defined(ATV_HAS_CUDA) && !defined(ATV_GPU_HIP)
        using DeviceRHF = ATV::cuda::scf::RHF;
        auto reference = result;
        // Match the actual device input for the strict parity comparison.
        // Single stores positions without a low-order correction.
        if constexpr (ATV::cuda::kPrecisionMode
                      == ATV::cuda::PrecisionMode::Single) {
            for (auto key : {ATV::kAtom_x, ATV::kAtom_y, ATV::kAtom_z})
                for (int i = 0; i < frame.nlocal(); ++i)
                    frame.span(key)[i] = static_cast<float>(frame.span(key)[i]);
            reference = FCI<RHF>{mf}.run(frame);
            std::printf(
                "Stored geometry CPU total=%.17g correlation=%.17g Ha\n",
                reference.e_fci, reference.e_corr);
        }
        const double reference_ev = frame.meta.get(ATV::kEnergy);
        DeviceRHF gpu{basis, charge, 1e-12};
        const auto actual = ATV::cuda::scf::FCI<DeviceRHF>{gpu}.run(frame);
        std::printf("CUDA FCI total=%.17g correlation=%.17g Ha\n", actual.e_fci,
                    actual.e_corr);
        if (!(gpu.converged()
              && std::abs(frame.meta.get(ATV::kEnergy) - reference_ev)
                     <= 1e-9 * std::abs(reference_ev)
              && std::abs(frame.meta.get(ATV::kEnergyElectronic) - reference_ev)
                     <= 1e-9 * std::abs(reference_ev)
              && std::abs(actual.e_fci - reference.e_fci)
                     <= 1e-9 * std::abs(reference.e_fci)
              && std::abs(actual.e_corr - reference.e_corr)
                     <= 1e-9 * std::abs(reference.e_corr)
              && std::abs(actual.e_fci - total) <= 1e-6
              && std::abs(actual.e_corr - corr) <= 1e-6))
            throw std::runtime_error("CUDA FCI mismatch");
        if (charge == 2) {
            using Clock = std::chrono::steady_clock;
            for (int repeat = 0; repeat < 2; ++repeat) {
                const auto start = Clock::now();
                FCI<RHF>{mf}.run(frame);
                const auto mid = Clock::now();
                ATV::cuda::scf::FCI<DeviceRHF>{gpu}.run(frame);
                const auto end = Clock::now();
                std::printf(
                    "{\"molecule\":\"H2O2+\",\"atoms\":3,\"determinants\":1225,"
                    "\"cpu_s\":%.9g,\"cuda_s\":%.9g}\n",
                    std::chrono::duration<double>(mid - start).count(),
                    std::chrono::duration<double>(end - mid).count());
            }
        }
#endif
        return result;
    };
    const auto he = check(examples::molecule<1>({{{2, 4.003, 0, 0, 0}}}), 0,
                          -2.8077839575399737, 0);
    if (he.e_corr != 0)
        return 1;
    auto h2 =
        examples::molecule<2>({{{1, 1.008, 0, 0, 0}, {1, 1.008, 0, 0, 0.74}}});
    const auto hydrogen =
        check(h2, 0, -1.137283834488502, -0.020524527092077305);
    RHF reference{basis, 0, 1e-12};
    const auto cas = CASCI<RHF>{reference}.run(h2, 2, 2);
    if (!(std::abs(cas.e_casci - hydrogen.e_fci) <= 1e-12))
        return 1;
    check(examples::molecule(water), 0, -75.01257824109202,
          -0.04955510262909968);
    check(examples::molecule(water), 2, -73.73147386626802,
          -0.1174177813814481);

    auto reject = [&](RHF& mf, std::string_view reason) {
        auto frame = examples::molecule(water);
        try {
            FCI<RHF>{mf}.run(frame);
        } catch (const std::invalid_argument& error) {
            std::printf("Rejected: %s\n", error.what());
            return std::string_view(error.what()).find(reason)
                   != std::string_view::npos;
        }
        return false;
    };
#if defined(ATV_HAS_CUDA) && !defined(ATV_GPU_HIP)
    using DeviceRHF = ATV::cuda::scf::RHF;
    DeviceRHF short_run{basis, 0, 1e-12, 1};
    DeviceRHF large{BasisSet::Pople631G, 0, 1e-12};
    auto frame = examples::molecule(water);
    try {
        ATV::cuda::scf::FCI<DeviceRHF>{short_run}.run(frame);
        return 1;
    } catch (const std::runtime_error& error) {
        if (std::string_view(error.what()).find("did not converge")
            == std::string_view::npos)
            throw;
    }
    try {
        ATV::cuda::scf::FCI<DeviceRHF>{large}.run(frame);
        return 1;
    } catch (const std::invalid_argument& error) {
        if (std::string_view(error.what()).find("N_det")
            == std::string_view::npos)
            throw;
    }
#endif
    RHF unconverged{basis, 0, 1e-12, 1};
    RHF oversized{BasisSet::Pople631G, 0, 1e-12};
    return reject(unconverged, "did not converge") && reject(oversized, "N_det")
               ? 0
               : 1;
}
