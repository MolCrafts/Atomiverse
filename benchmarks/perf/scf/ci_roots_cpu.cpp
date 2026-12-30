#include "atomiverse/cpu/scf/rhf.h"
#include "water_chain.h"

#include <array>

namespace
{
using namespace atv_perf;
using namespace ATV;

// atv_perf run --case scf.ci-roots-cpu --variant fci|casci --threads 1
// Fresh RHF/STO-3G, three Ms=0 roots and spin analysis. The 1225 determinants
// of H7+ are the largest full sector for six electrons under the 2000 cap.
// H7+ via Python, RHF then set_n_states(3) and calc_energy, one thread,
// AMD EPYC 9655, best of five alternating calls against PySCF 2.15.1
// direct_spin1 (pspace_size=2000), energy/residual limits 1e-12/1e-10:
// FCI 0.035713 vs 0.378668 s, full CAS(6e,7o) 0.032921 vs 0.361427 s.
ATV_PERF_CASE(s, {"scf.ci-roots-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Fresh RHF and three FCI roots on H7+ or CAS(4e,9o) roots on 40 waters",
                  {"fci", "casci"},
                  0.03,
                  1e-4})
{
    constexpr int waters = 40;
    const bool cas = s.variant() == "casci";
    auto frame = cas ? water_chain::make(waters) : cpu::Frame(7);
    if (cas)
    {
        for (int i = 0; i < 3 * waters; ++i)
        {
            const int w = i / 3;
            frame.span(kAtom_x)[i] += .002 * w * w;
            frame.span(kAtom_y)[i] += .17 * (w % 3);
            frame.span(kAtom_z)[i] += .013 * w;
        }
    }
    else
    {
        constexpr double xyz[][3] = {{0, 0, 0},        {0, 0, .74},     {.3, .1, 2},      {.4, .2, 2.81},
                                     {.12, .34, 4.21}, {.24, .3, 4.98}, {.53, -.16, 6.03}};
        frame.box = cpu::Box::cubic(40.);
        for (int i = 0; i < 7; ++i)
        {
            frame.span(kAtom_atomic_number)[i] = 1;
            frame.span(kAtom_mass)[i] = 1.008;
            frame.span(kAtom_x)[i] = xyz[i][0];
            frame.span(kAtom_y)[i] = xyz[i][1];
            frame.span(kAtom_z)[i] = xyz[i][2];
        }
    }
    cpu::scf::FCIResult full{};
    cpu::scf::CASCIResult active{};
    auto run = [&] {
        cpu::scf::RHF hf{cpu::scf::BasisSet::STO3G, cas ? 0 : 1, 1e-12, 200};
        hf.set_convergence(1e-12, 1e-10);
        hf.set_max_memory_mb(12000.);
        if (cas)
        {
            active = cpu::scf::CASCI{hf}.calc_energy(frame, 9, 4, 3);
        }
        else
        {
            full = cpu::scf::FCI{hf}.calc_energy(frame, 3);
        }
    };
    s.warmup(run);
    s.measure(1, "call", run);
    const auto& energies = cas ? active.root_energies : full.root_energies;
    const auto& spins = cas ? active.multiplicities : full.multiplicities;
    const auto reference = cas ? std::array{-2998.4710684505512, -2997.661625370462, -2997.6469852675355}
                               : std::array{-3.4750492951788283, -3.3383102460354737, -3.2991999236414946};
    for (std::size_t r = 0; r < reference.size(); ++r)
    {
        constexpr auto source = "PySCF 2.15.1 direct_spin1, fixed RHF/STO-3G orbitals, energy 1e-12, residual 1e-10";
        s.check_oracle("total_" + std::to_string(r), energies.at(r), reference[r], 1e-8, 0., "Ha", source);
        s.check_oracle("multiplicity_" + std::to_string(r), spins.at(r), r == 1 ? 3. : 1., 0., 0., "count", source);
    }
}
} // namespace
