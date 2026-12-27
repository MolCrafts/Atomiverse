#pragma once
/// Archived public client. Input is atom count, temperature, then Z and xyz [Angstrom].
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/frame/frame.h"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>

template <class Driver, class Method>
int thermal() {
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
        Method m{0, 1, temperature};
        m.with_forces = true;
        m.scc_tol = 1e-11;
        m.max_scc = 500;
        Driver ev;
        ev.set_units("metal");
        ev.on(evaluate::Phase::evaluate).add_ref(m);
        ev.build();
        // Reuse the evaluator after changing the geometry.
        auto displaced = f;
        displaced.span(kAtom_x)[0] += 0.01;
        ev.run(displaced);
        ev.run(f);
        if (!std::cin
            || !(0 <= m.last_scc_residual()
                 && m.last_scc_residual() < m.scc_tol))
            return 1;
        // Compare the default to explicit zero, and verify energy-only reuse
        // of the same thermodynamic state at every temperature.
        Method cold, warm{0, 1, temperature};
        auto& energy_only = temperature == 0 ? cold : warm;
        energy_only.scc_tol = m.scc_tol;
        energy_only.max_scc = m.max_scc;
        Driver single;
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
        // Standalone calls must override, then restore, the attached mode.
        auto direct = energy_frame;
        direct.span(kAtom_fx)[0] = 42;
        energy_only.with_forces = true;
        energy_only.run(direct);
        if (!energy_only.with_forces || direct.span(kAtom_fx)[0] != 42
            || !(std::abs(direct.meta.get(kEnergy) - f.meta.get(kEnergy))
                 <= 1e-10))
            return 7;
        energy_only.with_forces = false;
        energy_only.forces(direct);
        if (energy_only.with_forces
            || !(std::abs(direct.meta.get(kEnergy) - f.meta.get(kEnergy))
                 <= 1e-10)
            || !(std::abs(energy_only.last_energy() - f.meta.get(kEnergy))
                 <= 1e-10))
            return 8;
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            for (int i = 0; i < n; ++i)
                if (!(std::abs(direct.span(key)[i] - f.span(key)[i])
                      <= 1e-9 * std::abs(f.span(key)[i])))
                    return 9;
        // Force an unconverged trial. The diagnostics printed below must
        // still describe the accepted, undisplaced geometry.
        if (m.last_scc_iterations() > 1) {
            energy_only.max_scc = 1;
            displaced.meta.get(kEnergy) = 42;
            try {
                energy_only.forces(displaced);
                return 10;
            } catch (const std::runtime_error& error) {
                if (std::string_view(error.what()).find("SCC did not converge")
                    == std::string_view::npos)
                    throw;
            }
            if (energy_only.with_forces || displaced.meta.get(kEnergy) != 42
                || energy_only.last_scc_iterations() <= 1)
                return 11;
            const double accepted = m.last_energy();
            m.max_scc = 1;
            displaced.span(kAtom_fx)[0] = 17;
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
#ifdef __CUDACC__
            if (displaced.meta.get(kEnergy) != 42
                || displaced.span(kAtom_fx)[0] != 17)
                return 12;
            m.max_scc = 500;
            ev.run(f);
#endif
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
    return 0;
}
