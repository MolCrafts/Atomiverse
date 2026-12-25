// Standalone public C++ client. PySCF 2.15.1 inputs and energies in REFERENCE.md.
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/post_hf.h"
#include "atomiverse/cpu/scf/rohf.h"
#include "atomiverse/cpu/scf/uhf.h"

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
           int beta, int charge, const std::array<double, 5>& pin) {
    cpu::Frame frame(static_cast<int>(atoms.size()));
    int row = 0;
    for (auto atom : atoms) {
        frame.span(kAtom_atomic_number)[row] = atom.number;
        frame.span(kAtom_x)[row] = 0;
        frame.span(kAtom_y)[row] = atom.y;
        frame.span(kAtom_z)[row] = atom.z;
        ++row;
    }
    frame.box = cpu::Box::cubic(20);
    SCFInitialGuess guess;
    if (alpha == 9 && beta == 7) {
        // O2 has competing UHF stationary points. Seed with ROHF densities.
        ROHF rohf(BasisSet::STO3G, alpha, beta, charge);
        rohf.tol = 1e-12;
        rohf.max_iter = 200;
        rohf.run(frame);
        if (!rohf.converged())
            return false;
        using Spin = SlaterDeterminant::Spin;
        guess = {rohf.determinant().density(Spin::alpha),
                 rohf.determinant().density(Spin::beta), true, true};
    }
    UHF uhf(BasisSet::STO3G, alpha, beta, charge, 1e-12, 200);
    const auto result =
        MP2<UHF>{uhf}.run(frame, guess.has_alpha ? &guess : nullptr);
    const double got[] = {uhf.energy(), result.e_corr_ss, result.e_corr_os,
                          result.e_corr, result.e_tot};
    constexpr const char* labels[] = {"UHF", "SS", "OS", "correlation",
                                      "total"};
    std::printf("%s converged=%d iterations=%d\n", name, uhf.converged(),
                uhf.iterations());
    bool ok = uhf.converged() && !result.ri && result.frozen == 0;
    for (int i = 0; i < 5; ++i) {
        const double error = std::abs(got[i] - pin[i]);
        std::printf("%s %s %.17g Ha PySCF 2.15.1 %.17g abs_error=%.4e\n", name,
                    labels[i], got[i], pin[i], error);
        ok &= error < (i == 0 ? 1e-8 : 1e-6);
        if (!ok && i == 0)
            return false;
    }
    return ok
           && std::abs(result.e_corr - result.e_corr_ss - result.e_corr_os)
                  < 1e-12
           && std::abs(result.e_tot - (uhf.energy() + result.e_corr)) < 1e-12
           && std::abs(frame.meta.get(kEnergy) / units::kHartreeInEv
                       - result.e_tot)
                  < 1e-12;
}
} // namespace

int main() {
    bool ok =
        check("O2", {{8, 0, 0}, {8, 0, 1.2075}}, 9, 7, 0,
              {-147.6339467854502, -0.045877590878761185, -0.050515553251017656,
               -0.09639314412977884, -147.73033992958});
    ok &= check("OH", {{8, 0, 0}, {1, 0, 0.969660}}, 5, 4, 0,
                {-74.3626332768421, 0.0, -0.015799144730521106,
                 -0.015799144730521106, -74.37843242157263});
    ok &= check(
        "H2O+", {{8, 0, 0.1173}, {1, 0.7572, -0.4692}, {1, -0.7572, -0.4692}},
        5, 4, 1,
        {-74.65589871362084, -0.0016351229571212123, -0.026030203117600275,
         -0.027665326074721486, -74.68356403969557});
    return ok ? 0 : 1;
}
