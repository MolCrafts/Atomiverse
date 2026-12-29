/// @file
/// @brief Fresh pentadienyl doublet, lowest full LSDA excitation and total nuclear forces.
#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/tdhf.h"
#include "atomiverse/cpu/scf/uks.h"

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
    constexpr double xyz[][3] = {{0, 0, 0},        {1.2, 0.7, 0.01},   {2.42, -0.01, -0.02}, {3.62, 0.69, 0},
                                 {4.83, 0, 0.01},  {-0.95, 0.54, 0},   {0.01, -1.08, 0},     {1.2, 1.78, 0.03},
                                 {2.42, -1.09, 0}, {3.62, 1.77, 0.01}, {5.77, 0.54, 0},      {4.82, -1.08, 0.02}};
    ATV::cpu::Frame frame(12);
    for (int i = 0; i < 12; ++i)
    {
        frame.span(ATV::kAtom_atomic_number)[i] = i < 5 ? 6 : 1;
        frame.span(ATV::kAtom_mass)[i] = i < 5 ? 12. : 1.;
        frame.span(ATV::kAtom_x)[i] = xyz[i][0];
        frame.span(ATV::kAtom_y)[i] = xyz[i][1];
        frame.span(ATV::kAtom_z)[i] = xyz[i][2];
    }
    frame.box = ATV::cpu::Box::cubic(20.);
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
