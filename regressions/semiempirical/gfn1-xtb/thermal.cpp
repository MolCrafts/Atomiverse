/// Archived public CPU client. Input is atom count, temperature, then Z and xyz [Angstrom].
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/semiempirical/gfn1.h"
#include <iomanip>
#include <iostream>

int main() {
    using namespace ATV;
    int n;
    double temperature;
    while (std::cin >> n >> temperature) {
        if (temperature != 0 || n < 1)
            return 2;
        cpu::Frame f(n);
        for (int i = 0; i < n; ++i) {
            std::cin >> f.span(kAtom_atomic_number)[i] >> f.span(kAtom_x)[i]
                >> f.span(kAtom_y)[i] >> f.span(kAtom_z)[i];
            f.span(kAtom_tag)[i] = i + 1;
            f.span(kAtom_mass)[i] = 1;
        }
        f.box = cpu::Box::cubic(30);
        cpu::semiempirical::GFN1 m;
        m.with_forces = true;
        m.scc_tol = 1e-11;
        m.max_scc = 500;
        cpu::Evaluate ev;
        ev.set_units("metal");
        ev.on(evaluate::Phase::evaluate).add_ref(m);
        ev.build();
        // Reuse the evaluator after changing the geometry.
        auto displaced = f;
        displaced.span(kAtom_x)[0] += 0.01;
        ev.run(displaced);
        ev.run(f);
        if (!std::cin || !(m.last_scc_residual() <= 1e-11))
            return 1;
        std::cout << std::setprecision(17) << "GFN1 " << f.meta.get(kEnergy);
        for (int i = 0; i < n; ++i)
            std::cout << " " << f.span(kAtom_fx)[i] << " "
                      << f.span(kAtom_fy)[i] << " " << f.span(kAtom_fz)[i];
        std::cout << std::endl;
    }
}
