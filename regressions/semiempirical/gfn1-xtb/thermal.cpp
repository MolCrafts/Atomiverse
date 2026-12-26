/// Archived public CPU client. Input is atom count, temperature, then Z and xyz [Angstrom].
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/semiempirical/gfn1.h"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>

int main() {
    using namespace ATV;
    int n;
    double temperature;
    while (std::cin >> n >> temperature) {
        if (n < 1)
            return 2;
        cpu::Frame f(n);
        for (int i = 0; i < n; ++i) {
            std::cin >> f.span(kAtom_atomic_number)[i] >> f.span(kAtom_x)[i]
                >> f.span(kAtom_y)[i] >> f.span(kAtom_z)[i];
            f.span(kAtom_tag)[i] = i + 1;
            f.span(kAtom_mass)[i] = 1;
        }
        f.box = cpu::Box::cubic(30);
        auto energy_frame = f;
        cpu::semiempirical::GFN1 m{0, 1, temperature};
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
        // Compare the default to explicit zero, and verify energy-only reuse
        // of the same thermodynamic state at every temperature.
        cpu::semiempirical::GFN1 cold, warm{0, 1, temperature};
        auto& energy_only = temperature == 0 ? cold : warm;
        energy_only.scc_tol = m.scc_tol;
        energy_only.max_scc = m.max_scc;
        cpu::Evaluate single;
        single.set_units("metal");
        single.on(evaluate::Phase::evaluate).add_ref(energy_only);
        single.build();
        single.run(energy_frame);
        if (!(std::abs(energy_frame.meta.get(kEnergy) - f.meta.get(kEnergy))
              <= 1e-10)
            || !(std::abs(m.last_energy() - f.meta.get(kEnergy)) <= 1e-10)
            || !(std::abs(m.last_internal_energy()
                          - energy_only.last_internal_energy())
                 <= 1e-10))
            return 3;
        for (int i = 0; i < n; ++i)
            if (energy_frame.span(kAtom_fx)[i] != 0
                || energy_frame.span(kAtom_fy)[i] != 0
                || energy_frame.span(kAtom_fz)[i] != 0)
                return 4;
        // Force an unconverged trial. The diagnostics printed below must
        // still describe the accepted, undisplaced geometry.
        if (m.last_scc_iterations() > 1) {
            const double accepted = m.last_energy();
            m.max_scc = 1;
            try {
                ev.run(displaced);
                return 5;
            } catch (const std::runtime_error& error) {
                if (std::string_view(error.what()).find("SCC did not converge")
                    == std::string_view::npos)
                    throw;
            }
            if (m.last_energy() != accepted || m.last_scc_iterations() <= 1)
                return 6;
        }
        std::cout << std::setprecision(17) << "GFN1 " << f.meta.get(kEnergy);
        for (int i = 0; i < n; ++i)
            std::cout << " " << f.span(kAtom_fx)[i] << " "
                      << f.span(kAtom_fy)[i] << " " << f.span(kAtom_fz)[i];
        for (double x : m.last_occupations())
            std::cout << " " << x;
        for (double x : m.last_charges())
            std::cout << " " << x;
        std::cout << " " << m.last_electron_count() << " " << m.last_entropy()
                  << " " << m.last_internal_energy() << " "
                  << m.last_scc_residual() << std::endl;
    }
}
