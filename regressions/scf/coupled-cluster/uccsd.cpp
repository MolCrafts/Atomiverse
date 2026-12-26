/// Public UCCSD replay of the PySCF 2.15.1 controls in REFERENCE.md.
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/scf/methods.h"
#include "atomiverse/cpu/scf/post_hf.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

using namespace ATV;
using namespace ATV::cpu::scf;

int main() {
    // A single electron has no correlation and degenerate spin projections.
    {
        cpu::Frame frame(1);
        frame.box = cpu::Box::cubic(20.);
        frame.span(kAtom_atomic_number)[0] = 1;
        frame.span(kAtom_x)[0] = frame.span(kAtom_y)[0] =
            frame.span(kAtom_z)[0] = 0.;
        UHF mf{BasisSet::STO3G, 1, 0};
        CCSD method{mf};
        const auto ground = method.run(frame);
        const auto sf = method.eom_sf_ccsd(frame);
        if (!ground.converged || ground.e_corr != 0. || ground.iterations != 0
            || !sf.converged || sf.e_corr_ha != 0. || sf.ccsd_iterations != 0
            || sf.energy_ev.size() != 1 || !(std::abs(sf.energy_ev[0]) < 1e-10))
            return 5;
        std::printf("H spin flip %.14g eV\n", sf.energy_ev[0]);
        try {
            method.eom_sf_ccsd(frame, 2);
            return 6;
        } catch (const std::invalid_argument& error) {
            if (!std::strstr(error.what(), "exceeds EOM dimension"))
                throw;
        }
    }
    struct Case {
        int na, nb, z1, z2;
        double distance, reference, correlation, total, l2, maximum;
    };
    const Case cases[] = {
        {9, 7, 8, 8, 1.2075, -147.6339467854502, -.10798953758869409,
         -147.7419363230389, 7.436669238002593e-11, 4.262584729630703e-11},
        {5, 4, 8, 1, .969660, -74.36263327684212, -.024493544602216928,
         -74.38712682144434, 8.648933358874618e-11, 8.304746126897022e-11},
        {5, 5, 8, 1, 0, -74.9630231384629, -.04943856302905696,
         -75.01246170149196, 7.136726533816099e-11, 2.7167559868424007e-11},
        {1, 1, 1, 1, .74, -1.1167593073964253, -.020524527096302293,
         -1.1372838344927276, 1.5118795104740457e-11, 1.5118795104740457e-11}};
    for (const auto& c : cases) {
        const bool water = c.distance == 0;
        cpu::Frame frame(water ? 3 : 2);
        frame.box = cpu::Box::cubic(20.);
        for (int i = 0; i < (water ? 3 : 2); ++i) {
            frame.span(kAtom_atomic_number)[i] = i ? c.z2 : c.z1;
            frame.span(kAtom_x)[i] = 0;
            frame.span(kAtom_y)[i] =
                water && i ? (i == 1 ? .7572 : -.7572) : 0.;
            frame.span(kAtom_z)[i] =
                water ? (i ? -.4692 : .1173) : i * c.distance;
        }
        UHF mf{BasisSet::STO3G, c.na, c.nb, 0, 1e-12};
        mf.init_guess = InitGuess::MINAO;
        mf.conv_tol_grad = 1e-8;
        if (c.z2 == 8) {
            for (const bool fail_reference : {true, false}) {
                UHF reference{BasisSet::STO3G,         c.na, c.nb, 0, 1e-12,
                              fail_reference ? 1 : 100};
                reference.init_guess = InitGuess::MINAO;
                frame.meta.get(kEnergy) = 42.;
                frame.meta.get(kEnergyElectronic) = 17.;
                try {
                    CCSD{reference, true, 0, 1e-10, fail_reference ? 100 : 1}
                        .run(frame);
                    return 4;
                } catch (const std::invalid_argument& error) {
                    const char* expected =
                        fail_reference ? "SCF reference did not converge"
                                       : "amplitudes did not converge";
                    if (!std::strstr(error.what(), expected)
                        || frame.meta.get(kEnergy) != 42.
                        || frame.meta.get(kEnergyElectronic) != 17.)
                        throw;
                    std::printf("%s, energies preserved\n", expected);
                }
            }
        }
        CCSD method{mf};
        frame.meta.get(kEnergy) = 42.;
        const cpu::Frame& input = frame;
        auto result = method.run(input);
        std::printf("(%d,%d) UHF %.14f corr %.14f total %.14f L2 %.4g max %.4g "
                    "cycles %d\n",
                    c.na, c.nb, mf.energy(), result.e_corr, result.e_tot,
                    method.residual_l2(), method.residual_max(),
                    result.iterations);
        if (!result.converged || !method.converged()
            || frame.meta.get(kEnergy) != 42.
            || !(std::abs(mf.energy() - c.reference) < 1e-8
                 && std::abs(result.e_tot - c.total) < 1e-6
                 && std::abs(result.e_corr - c.correlation) < 1e-6
                 && method.residual_l2() < 1e-10
                 && method.residual_max() < 1e-10
                 && std::abs(method.residual_l2() - c.l2) <= 1e-10
                 && std::abs(method.residual_max() - c.maximum) <= 1e-10))
            return 1;
        if (c.na == c.nb) {
            RHF restricted{BasisSet::STO3G, 0, 1e-12};
            if (!(std::abs(CCSD{restricted}.run(input).e_tot - result.e_tot)
                  < 1e-9))
                return 2;
        }
        if (c.z2 == 8) {
            try {
                CCSD{mf, true, 0, 1e-10, 1}.eom_sf_ccsd(frame);
                return 7;
            } catch (const std::invalid_argument& error) {
                if (!std::strstr(error.what(), "amplitudes did not converge"))
                    throw;
            }
            const auto sf = method.eom_sf_ccsd(frame);
            if (!sf.converged
                || !(std::abs(sf.e_ccsd_ha - result.e_tot) < 1e-9))
                return 3;
        }
    }
}
