/// @brief Public restricted CCSD energy and stopping checks for backend parity.
/// Standalone archived client. See REFERENCE.md for the PySCF 2.15.1 inputs.
#include <chrono>
#include <cmath>
#ifdef ATV_HAS_CUDA
#include "atomiverse/cuda/scf/ccsd.cuh"
#endif
#include <cstdio>
#include <stdexcept>
#include <utility>

#include "../../../examples/cpp/molecules.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/scf/post_hf.h"
#include "atomiverse/cpu/scf/rhf.h"

namespace {
using namespace ATV;

struct Pin {
    double reference, correlation, total; // Hartree
};

template <class Rhf, class Ccsd>
bool compare(const char* name, cpu::Frame frame, const Pin* pin) {
    double jacobi = 0;
    for (bool diis : {false, true}) {
        Rhf mf{cpu::scf::BasisSet::STO3G, 0, 1e-12, 100};
        Ccsd method{mf, diis, 0, 1e-10, 100};
        const auto start = std::chrono::steady_clock::now();
        const auto result = method.run(frame);
        const double seconds = std::chrono::duration<double>(
                                   std::chrono::steady_clock::now() - start)
                                   .count();
        std::printf("%s diis=%d t_s=%.9g ", name, diis, seconds);
        const double reference = mf.energy();
        std::printf("%s diis=%d reference=%.17g correlation=%.17g total=%.17g "
                    "Ha iterations=%d\n",
                    name, diis, reference, result.e_corr, result.e_tot,
                    result.iterations);
        if (!(mf.converged() && result.converged && method.converged()
              && std::abs(result.e_tot - (reference + result.e_corr)) <= 1e-12
              && std::abs(frame.meta.get(kEnergy)
                          - result.e_tot * units::kHartreeInEv)
                     <= 1e-8))
            return false;
        if (!pin) {
            // He/STO-3G has no virtual orbitals.
            if (result.e_corr != 0 || result.iterations != 0)
                return false;
            continue;
        }
        if (!(std::abs(reference - pin->reference) <= 1e-6
              && std::abs(result.e_corr - pin->correlation) <= 1e-6
              && std::abs(result.e_tot - pin->total) <= 1e-6
              && result.iterations > 1 && result.iterations <= method.max_iter))
            return false;
        if (diis && std::abs(result.e_corr - jacobi) > 1e-9)
            return false;
        jacobi = result.e_corr;

        // Repeat with fresh references so a warm start cannot hide an off-by-one.
        constexpr double saved = 123.0;
        frame.meta.get(kEnergy) = saved;
        Rhf fresh{cpu::scf::BasisSet::STO3G, 0, 1e-12, 100};
        Ccsd exact{fresh, diis, 0, method.tol, result.iterations};
        const auto last = exact.run(std::as_const(frame));
        if (!last.converged || last.iterations != result.iterations
            || !(std::abs(last.e_tot - result.e_tot) <= 1e-12)
            || frame.meta.get(kEnergy) != saved)
            return false;
        Rhf short_ref{cpu::scf::BasisSet::STO3G, 0, 1e-12, 100};
        Ccsd short_run{short_ref, diis, 0, method.tol, result.iterations - 1};
        try {
            short_run.run(std::as_const(frame));
            return false;
        } catch (const std::invalid_argument&) {
            if (!short_ref.converged() || short_run.converged())
                return false;
        }
    }
    return true;
}
} // namespace

int main() {
    using Rhf = ATV::cpu::scf::RHF;
    using Ccsd = ATV::cpu::scf::CCSD<Rhf>;
    constexpr Pin h2{-1.1167593073964255, -0.020524527098082293,
                     -1.1372838344945078};
    constexpr Pin water{-74.96302313846289, -0.04943856303196309,
                        -75.01246170149486};
    auto hydrogen =
        examples::molecule<2>({{{1, 1.008, 0, 0, 0}, {1, 1.008, 0, 0, 0.74}}});
    auto h2o = examples::molecule<3>({{{8, 15.999, 0, 0, 0.1173},
                                       {1, 1.008, 0, 0.7572, -0.4692},
                                       {1, 1.008, 0, -0.7572, -0.4692}}});
    auto helium = examples::molecule<1>({{{2, 4.003, 0, 0, 0}}});
#ifdef ATV_HAS_CUDA
    using GPU = ATV::cuda::scf::RHF;
    using DeviceCC = ATV::cuda::scf::CCSD;
    for (auto* input : {&hydrogen, &h2o, &helium}) {
        for (bool diis : {false, true}) {
            Rhf cpu_ref{ATV::cpu::scf::BasisSet::STO3G, 0, 1e-12, 100};
            GPU gpu_ref{ATV::cpu::scf::BasisSet::STO3G, 0, 1e-12, 100};
            auto cpu = Ccsd{cpu_ref, diis}.run(std::as_const(*input));
            auto gpu = DeviceCC{gpu_ref, diis}.run(std::as_const(*input));
            if (!(gpu_ref.last_scf_on_device()
                  && std::abs(cpu.e_corr - gpu.e_corr)
                         <= 1e-9 * std::abs(cpu.e_corr)
                  && std::abs(cpu.e_tot - gpu.e_tot)
                         <= 1e-9 * std::abs(cpu.e_tot)
                  && std::abs(cpu_ref.energy() - gpu_ref.energy())
                         <= 1e-9 * std::abs(cpu_ref.energy())))
                return 1;
        }
    }
    if (!compare<GPU, DeviceCC>("cuda-h2", hydrogen, &h2)
        || !compare<GPU, DeviceCC>("cuda-water", h2o, &water)
        || !compare<GPU, DeviceCC>("cuda-he", helium, nullptr))
        return 1;
#endif
    return compare<Rhf, Ccsd>("h2", hydrogen, &h2)
                   && compare<Rhf, Ccsd>("water", h2o, &water)
                   && compare<Rhf, Ccsd>("he", helium, nullptr)
               ? 0
               : 1;
}
