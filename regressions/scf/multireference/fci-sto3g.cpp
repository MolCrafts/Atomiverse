// Standalone public replay. Inputs and PySCF 2.15.1 pins are in REFERENCE.md.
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
    RHF unconverged{basis, 0, 1e-12, 1};
    RHF oversized{BasisSet::Pople631G, 0, 1e-12};
    return reject(unconverged, "did not converge") && reject(oversized, "N_det")
               ? 0
               : 1;
}
