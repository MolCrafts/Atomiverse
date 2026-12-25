// Pipe closed_form_check.py into this public Evaluate client (REFERENCE.md).
#include <algorithm>
#include <cmath>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/potentials/pim_induced_dipole.h"

using namespace ATV;
#ifdef PIM_CUDA
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pim_induced_dipole.cuh"
namespace backend = ATV::cuda;
#else
namespace backend = ATV::cpu;
#endif

int main() {
    int cases = 0;
    for (std::string line; std::getline(std::cin, line);) {
        if (line.starts_with('#'))
            continue;
        std::istringstream row(line);
        row.exceptions(std::ios::failbit);
        std::string name;
        double a0, a1, a, b, d[3], m[2], energy, force[3], virial[6];
        row >> name >> a0 >> a1 >> a >> b >> d[0] >> d[1] >> d[2] >> m[0]
            >> m[1] >> energy;
        for (double& x : force)
            row >> x;
        for (double& x : virial)
            row >> x;
        double field, coupling;
        row >> field >> coupling;
        cpu::Frame f(2);
        f.box = cpu::Box::cubic(50);
        for (int i = 0; i < 2; ++i) {
            f.span(kAtom_tag)[i] = i + 1;
            f.span(kAtom_type)[i] = i + 1;
            f.span(kAtom_mass)[i] = 1;
            f.span(kAtom_charge)[i] = i ? -1 : 1;
            f.span(kAtom_x)[i] = 10 + i * d[0];
            f.span(kAtom_y)[i] = 10 + i * d[1];
            f.span(kAtom_z)[i] = 10 + i * d[2];
        }
        backend::PimInducedDipole pim(20, {0, a0, a1}, a,
                                      name == "bare" ? 1e-14 : 1e-12, 500);
        pim.tt_b = b;
        backend::Evaluate eval;
        eval.set_units("metal");
#ifdef PIM_CUDA
        eval.set_neighbor(backend::NeighborList{20, 0.5});
#endif
        eval.set_evaluator_ref(pim);
        eval.build();
        eval.run(f);
        const bool inactive = a0 == 0 && a1 == 0;
        if (!pim.last_pol_converged()
            || (pim.last_pol_iters() == 0) != inactive)
            throw std::runtime_error(name + " SCC status");
        auto check = [&](const char* key, double value, double ref,
                         double tol = 0.) {
            if (tol == 0)
                tol = ref == 0 ? 1e-12 : 1e-9 * std::abs(ref);
            if (!(std::abs(value - ref) < tol) || (inactive && value != 0)) {
                std::cerr << name << ' ' << key << " got " << value
                          << " expected " << ref << '\n';
                throw std::runtime_error("dimer mismatch");
            }
        };
        check("energy", f.meta.get(kEnergy), energy);
        check("pair", f.meta.get(kEnergyPair), energy);
        check("polarization", pim.last_pol_energy(), energy);
        for (int c = 0; c < 6; ++c)
            check("virial", f.meta.get(kStress)[c], virial[c]);
        double residual = 0;
        for (int i = 0; i < 2; ++i) {
            const int site = f.span(kAtom_tag)[i] - 1;
            if (site < 0 || site > 1 || f.span(kAtom_tag)[1 - i] == site + 1)
                throw std::runtime_error("invalid dimer tags");
            const double forces[] = {f.span(kAtom_fx)[i], f.span(kAtom_fy)[i],
                                     f.span(kAtom_fz)[i]};
            for (int c = 0; c < 3; ++c) {
                const double expected =
                    (site ? a1 : a0)
                    * (field * d[c] / 3
                       + coupling * pim.last_mu().at(3 * (1 - i) + c));
                residual = std::max(
                    residual, std::abs(pim.last_mu().at(3 * i + c) - expected));
                check("dipole", pim.last_mu().at(3 * i + c),
                      m[site] * d[c] / 3);
                check("force", forces[c], site ? -force[c] : force[c]);
            }
            if (name == "bare") {
                constexpr double bohr = 0.529177210903, ha = 27.211386245988;
                const double mu = site ? 0.34109164490134 : 0.23523561717334;
                const double fx = 0.0067922032485569;
                const double u = -0.0089660039191731;
                check("MW mu", pim.last_mu()[3 * i] / bohr, mu);
                check("MW force", forces[0] * bohr / ha, site ? -fx : fx,
                      1e-7 * fx);
                check("MW energy", f.meta.get(kEnergy) / ha, u, -1e-7 * u);
            }
            if (name == "thole") {
                constexpr double scale = 14.399645 / units::coulomb;
                check("archived U", f.meta.get(kEnergy) * scale,
                      -0.12040946414707571, 1e-9);
                check("archived Fx", forces[0] * scale,
                      (site ? -1 : 1) * 0.040341072868572643, 1e-8);
            }
        }
        check("axial SCC residual", residual, 0, pim.pol_tol);
        std::cout << name << " passed in " << pim.last_pol_iters()
                  << " iterations, max residual " << residual << "\n";
        ++cases;
    }
    return cases == 7 ? 0 : 1;
}
