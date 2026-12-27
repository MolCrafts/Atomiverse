#include "thermal.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/semiempirical/gfn1.h"

int main() {
    using namespace ATV;
    using cpu::semiempirical::GFN1;
    // Repeat the 10000 K water deck with a stretched O-H bond in between.
    cpu::Frame f(3);
    f.box = cpu::Box::cubic(30);
    for (int i = 0; i < 3; ++i) {
        f.span(kAtom_atomic_number)[i] = i == 0 ? 8 : 1;
        f.span(kAtom_mass)[i] = i == 0 ? 15.999 : 1.008;
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_y)[i] = i == 2 ? 0.93 : 0.;
        f.span(kAtom_z)[i] = 0.;
    }
    f.span(kAtom_x)[0] = 0.;
    f.span(kAtom_x)[2] = -0.24;
    GFN1 m{0, 1, 10000};
    m.with_forces = true;
    cpu::Evaluate ev;
    ev.set_units("metal");
    ev.on(evaluate::Phase::evaluate).add_ref(m);
    ev.build();
    auto energy = [&](double bond) {
        f.span(kAtom_x)[1] = bond;
        ev.run(f);
        if (!(0 <= m.last_scc_residual() && m.last_scc_residual() < m.scc_tol))
            throw std::runtime_error("Water SCC did not converge");
        return m.last_energy();
    };
    const auto initial = energy(0.96);
    const auto* occupations = m.last_occupations().data();
    const auto* charges = m.last_charges().data();
    if (energy(0.96 + 0.1) == initial
        || occupations != m.last_occupations().data()
        || charges != m.last_charges().data())
        throw std::runtime_error("Water displacement or storage reuse failed");
    if (!(std::abs(energy(0.96) - initial) <= 1e-12)
        || !(std::abs(m.last_electron_count() - 8.) <= 1e-11))
        throw std::runtime_error(
            "Restored water energy or electron count changed");
    return thermal<cpu::Evaluate, GFN1>();
}
