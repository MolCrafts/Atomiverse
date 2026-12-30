/// @file
/// @brief Fresh pentadienyl doublet, lowest full LSDA excitation and total nuclear forces.
#include "../core/perf.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/tdhf.h"
#include "atomiverse/cpu/scf/uks.h"
#include "pentadienyl.h"

namespace
{
using namespace atv_perf;
using namespace ATV::cpu::scf;

ATV_PERF_CASE(s, {"scf.uks-tddft-forces-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Pentadienyl C5H7, STO-3G, 499 spin-conserving singles, LSDA (99,770)",
                  {"pentadienyl"}})
{
    auto frame = pentadienyl();
    std::vector<double> f;
    auto sample = [&] {
        UKS mf(BasisSet::STO3G, 19, 18, ATV::cpu::xc::XCType::LSDA);
        mf.set_init_guess(InitGuess::MINAO);
        mf.set_max_iter(200);
        mf.set_convergence(1e-11, 1e-9);
        mf.set_grid(99, 770);
        f = TDDFT<UKS>{mf}.calc_forces(frame);
    };
    s.warmup(sample);
    s.measure(1, "call", sample);
    s.check_oracle("carbon_1_x",
                   ATV::units::convert(f.at(0), ATV::units::Force::eVPerAngstrom, ATV::units::Force::HartreePerBohr),
                   -0.04118182167417128, 2e-5, 0., "Ha/bohr",
                   "PySCF 2.15.1, C5H7 Cartesian STO-3G LSDA, state 1, unpruned Treutler/Becke 99 x 770");
}
} // namespace
