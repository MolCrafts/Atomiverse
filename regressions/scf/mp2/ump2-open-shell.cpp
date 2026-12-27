// Standalone public C++ client. PySCF 2.15.1 inputs and energies in REFERENCE.md.
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/post_hf.h"
#include "atomiverse/cpu/scf/rohf.h"
#include "atomiverse/cpu/scf/uhf.h"

#ifdef ATV_HAS_CUDA
#include "atomiverse/cuda/scf/mp2.cuh"
#include "atomiverse/cuda/scf/uhf.cuh"
#include <stdexcept>
#endif

#include <array>
#include <cmath>
#include <cstdio>
#include <initializer_list>

namespace {
using namespace ATV;
using namespace ATV::cpu::scf;

struct Atom {
    int number;
    double y, z; // Angstrom, x = 0
};

bool check(const char* name, std::initializer_list<Atom> atoms, int alpha,
           int beta, int charge, const std::array<double, 5>& pin,
           const std::array<double, 5>& tight) {
    cpu::Frame frame(static_cast<int>(atoms.size()));
    int row = 0;
    for (auto atom : atoms) {
#if defined(ATV_HAS_CUDA) && defined(ATV_CUDA_PRECISION_SINGLE)
        // Compare at the geometry the single-mode Frame can represent.
        atom.y = static_cast<ATV::cuda::mixed_t>(atom.y);
        atom.z = static_cast<ATV::cuda::mixed_t>(atom.z);
#endif
        frame.span(kAtom_atomic_number)[row] = atom.number;
        frame.span(kAtom_x)[row] = 0;
        frame.span(kAtom_y)[row] = atom.y;
        frame.span(kAtom_z)[row] = atom.z;
        ++row;
    }
    frame.box = cpu::Box::cubic(20);
    SCFInitialGuess guess;
    const auto seed_guess = [&](auto& seed) {
        seed.run(frame);
        if (!seed.converged())
            return false;
        using Spin = SlaterDeterminant::Spin;
        const auto& det = seed.determinant();
        guess = {det.density(Spin::alpha), det.density(Spin::beta), true, true};
        return true;
    };
    if (alpha == 9 && beta == 7) {
        // O2 has competing UHF stationary points. Seed with ROHF densities.
        ROHF rohf(BasisSet::STO3G, alpha, beta, charge);
        rohf.tol = 1e-12;
        rohf.max_iter = 200;
        if (!seed_guess(rohf))
            return false;
    } else if (atoms.size() == 2) {
        // Start both OH solves from the same open-shell pi density.
        UHF seed(BasisSet::STO3G, alpha, beta, charge, 1e-12, 200);
        seed.conv_tol_grad = 1e-13;
        if (!seed_guess(seed))
            return false;
    }
    const auto* initial = guess.has_alpha ? &guess : nullptr;
    const auto original = guess;
    const auto unchanged = [&] {
        return guess.has_alpha == original.has_alpha
               && guess.has_beta == original.has_beta
               && guess.P_alpha == original.P_alpha
               && guess.P_beta == original.P_beta;
    };
    const auto consistent = [](cpu::Frame& output, double reference,
                               const MP2Result& r) {
        return !r.ri && r.frozen == 0
               && std::abs(r.e_corr - r.e_corr_ss - r.e_corr_os) < 1e-12
               && std::abs(r.e_tot - (reference + r.e_corr)) < 1e-12
               && std::abs(output.meta.get(kEnergy) / units::kHartreeInEv
                           - r.e_tot)
                      < 1e-12;
    };
#ifdef ATV_HAS_CUDA
    cpu::Frame device_input(frame);
#endif
    UHF uhf(BasisSet::STO3G, alpha, beta, charge, 1e-12, 200);
    uhf.conv_tol_grad = 1e-11;
    const auto result = MP2<UHF>{uhf}.run(frame, initial);
    if (!unchanged())
        return false;
#ifdef ATV_HAS_CUDA
    ATV::cuda::scf::UHF device(BasisSet::STO3G, alpha, beta, charge, 1e-12,
                               200);
    if (guess.has_alpha) {
        auto invalid = guess;
        invalid.has_beta = false;
        for (int attempt = 0; attempt < 2; ++attempt) {
            try {
                ATV::cuda::scf::MP2{device}.run(device_input, &invalid);
                return false;
            } catch (const std::invalid_argument&) {
                invalid.has_beta = true;
                invalid.P_beta.resize({1, 1});
            }
        }
    }
    const auto gpu = ATV::cuda::scf::MP2{device}.run(device_input, initial);
    if (!unchanged())
        return false;
    const double cuda_values[] = {device.energy(), gpu.e_corr_ss, gpu.e_corr_os,
                                  gpu.e_corr, gpu.e_tot};
#endif
    const double got[] = {uhf.energy(), result.e_corr_ss, result.e_corr_os,
                          result.e_corr, result.e_tot};
    constexpr const char* labels[] = {"UHF", "SS", "OS", "correlation",
                                      "total"};
    std::printf("%s converged=%d iterations=%d\n", name, uhf.converged(),
                uhf.iterations());
    bool ok = uhf.converged() && consistent(frame, uhf.energy(), result);
#ifdef ATV_HAS_CUDA
    std::printf("%s CUDA converged=%d iterations=%d\n", name,
                device.converged(), device.iterations());
    ok &= device.converged() && device.last_scf_on_device()
          && consistent(device_input, device.energy(), gpu);
#endif
    for (int i = 0; i < 5; ++i) {
        const auto matches = [&](const char* backend, double value) {
            const double error = std::abs(value - pin[i]);
            const double tight_error = std::abs(value - tight[i]);
            std::printf("%s %s %s %.17g Ha PySCF 2.15.1 original=%.17g "
                        "abs_error=%.6e tight=%.17g tight_abs_error=%.6e",
                        name, backend, labels[i], value, pin[i], error,
                        tight[i], tight_error);
            if (tight[i] != 0)
                std::printf(" tight_rel_error=%.6e",
                            tight_error / std::abs(tight[i]));
            std::puts("");
            bool pass =
                pin[i] == 0 ? error <= 1e-12 : error < (i == 0 ? 1e-8 : 1e-6);
#if !defined(ATV_HAS_CUDA) || defined(ATV_CUDA_PRECISION_DOUBLE)
            pass &= tight_error
                    <= (tight[i] == 0 ? 1e-12 : 1e-9 * std::abs(tight[i]));
#endif
            return pass;
        };
        ok &= matches("CPU", got[i]);
#ifdef ATV_HAS_CUDA
        ok &= matches("CUDA", cuda_values[i]);
        ok &= std::abs(cuda_values[i] - got[i])
              <= (pin[i] == 0 ? 1e-12 : 1e-9 * std::abs(got[i]));
#endif
        if (!ok && i == 0)
            return false;
    }
    return ok;
}
} // namespace

int main() {
    bool ok =
        check("O2", {{8, 0, 0}, {8, 0, 1.2075}}, 9, 7, 0,
              {-147.6339467854502, -0.045877590878761185, -0.050515553251017656,
               -0.09639314412977884, -147.73033992958},
              {-147.63394678545026, -0.045877590878163024, -0.05051555324335851,
               -0.09639314412152153, -147.73033992957178});
    ok &= check("OH", {{8, 0, 0}, {1, 0, 0.969660}}, 5, 4, 0,
                {-74.3626332768421, 0.0, -0.015799144730521106,
                 -0.015799144730521106, -74.37843242157263},
                {-74.3626332768421, 0.0, -0.01579914474682017,
                 -0.01579914474682017, -74.37843242158893});
    ok &= check(
        "H2O+", {{8, 0, 0.1173}, {1, 0.7572, -0.4692}, {1, -0.7572, -0.4692}},
        5, 4, 1,
        {-74.65589871362084, -0.0016351229571212123, -0.026030203117600275,
         -0.027665326074721486, -74.68356403969557},
        {-74.65589871362087, -0.0016351229574226352, -0.02603020312376542,
         -0.027665326081188053, -74.68356403970206});
    return ok ? 0 : 1;
}
