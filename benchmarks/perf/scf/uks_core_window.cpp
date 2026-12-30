/// @file
/// @brief Fresh alkanal doublet cations, Cartesian STO-3G, four LSDA roots.
#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/tdhf.h"
#include "atomiverse/cpu/scf/uks.h"

namespace
{
using namespace atv_perf;
using namespace ATV::cpu::scf;

enum class Selection
{
    Core,
    Window
};

void alkanal(Session& s, Selection selection)
{
    const bool core = selection == Selection::Core;
    const int carbons = core ? 5 : 4;
    const int alpha = 4 * carbons + 4;
    ATV::cpu::Frame frame(3 * carbons + 1);
    frame.box = ATV::cpu::Box::cubic(20.);
    int row = 0;
    auto atom = [&](int z, double x, double y, double height) {
        frame.span(ATV::kAtom_atomic_number)[row] = z;
        frame.span(ATV::kAtom_mass)[row] = z == 6 ? 12. : z == 8 ? 16. : 1.;
        frame.span(ATV::kAtom_x)[row] = x;
        frame.span(ATV::kAtom_y)[row] = y;
        frame.span(ATV::kAtom_z)[row] = height;
        ++row;
    };
    atom(6, 0., 0., 0.);
    atom(8, -.64, 1.028, .01);
    atom(1, -.58, -.94, -.02);
    double x = 0.;
    double y = 0.;
    for (int j = 1; j < carbons; ++j)
    {
        const bool odd = j % 2 != 0;
        x += odd ? 1.51 : .54;
        y += odd ? 0. : 1.43;
        atom(6, x, y, 0.);
        for (double height : {.89, -.89})
            atom(1, x + (odd ? .36 : -.36), y + (odd ? -.52 : .52), height);
    }
    atom(1, x + (core ? 1.09 : .38), y + (core ? 0. : 1.02), .02);

    ExcitedStatesResult result;
    auto sample = [&] {
        UKS mf(BasisSet::STO3G, alpha, alpha - 1, ATV::cpu::xc::XCType::LSDA, 1);
        mf.set_init_guess(InitGuess::MINAO);
        mf.set_max_iter(200);
        mf.set_convergence(1e-11, 1e-9);
        mf.set_grid(99, 770);
        mf.calc_energy(frame);
        TDDFT<UKS> td(mf);
        result = core ? td.cvs(4, 1) : td.rew(4, 275., 292.);
    };
    s.warmup(sample);
    s.measure(1, "call", sample);
    s.check_oracle("first", result.energy_ev.at(0), core ? 500.5767887351887 : 274.8416073647133, 1e-5, 0., "eV",
                   "PySCF 2.15.1 UKS LSDA 99 x 770, projected get_ab on the alkanal cation above");
}

// AMD EPYC 9655, one thread, best of five after warm-up. Fresh UKS and four
// roots, alternating Python calls with PySCF 2.15.1 UKS and frozen get_ab.
// Pentanal cation (16 atoms): TDDFT.cvs(4, 1) 38.6684 s, PySCF 81.6230 s.
// atv_perf run --case scf.uks-cvs-cpu --threads 1 --repeats 5 took 38.1135 s.
ATV_PERF_CASE(
    s, {"scf.uks-cvs-cpu", Backend::cpu, Scope::warm_e2e, "Pentanal cation, 16 atoms, one core per spin", {"pentanal"}})
{
    alkanal(s, Selection::Core);
}

// AMD EPYC 9655, one thread, best of five after warm-up. Fresh UKS and four
// roots, alternating Python calls with PySCF 2.15.1 UKS and projected get_ab.
// Butanal cation (13 atoms): TDDFT.rew(4, 275, 292) 24.0392 s, PySCF 41.2890 s.
// atv_perf run --case scf.uks-rew-cpu --threads 1 --repeats 5 took 21.6074 s.
ATV_PERF_CASE(s, {"scf.uks-rew-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Butanal cation, 13 atoms, orbital gaps 275 to 292 eV",
                  {"butanal"}})
{
    alkanal(s, Selection::Window);
}
} // namespace
