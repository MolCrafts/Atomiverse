// Public single-point client. Feed cases as described in REFERENCE.md.
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/core/log.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/gb_obc2.h"
#ifdef GB_CUDA
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/gb_obc2.cuh"
namespace backend = ATV::cuda;
using List = ATV::cuda::NeighborList;
#else
namespace backend = ATV::cpu;
using List = ATV::cpu::md::NeighborList<>;
#endif
#include <iomanip>
#include <iostream>
#include <vector>
using namespace ATV;

int main() {
    log_init({.console = false});
    std::cout << std::setprecision(17);
    int n, nt, bonded;
    double box, cutoff, gamma, solute, solvent, reference_k;
    while (std::cin >> n >> nt >> bonded >> box >> cutoff >> gamma >> solute
           >> solvent >> reference_k) {
        std::vector<double> radius(nt), scale(nt);
        for (int i = 0; i < nt; ++i) {
            std::cin >> radius[i] >> scale[i];
            radius[i] *= 10;
        }
        cpu::Frame f(n);
        f.box = cpu::Box::cubic(box ? 10 * box : 40);
        for (int i = 0; i < n; ++i) {
            f.span(kAtom_tag)[i] = n - i;
            f.span(kAtom_mass)[i] = 1;
            std::cin >> f.span(kAtom_type)[i] >> f.span(kAtom_charge)[i];
            for (auto key : {kAtom_x, kAtom_y, kAtom_z}) {
                double x;
                if (!(std::cin >> x))
                    return 2;
                f.span(key)[i] = 10 * x;
            }
        }
        if (bonded) {
            f.clear_tag_index();
            f.rebuild_tag_index(0, n);
            f.add_bond(n, n - 1, 0);
        }
        backend::Evaluate eval;
        eval.enable_profiling(ProfileLevel::off);
        eval.set_units("real");
        // Match OpenMM's electrostatic constant without changing the dielectric ratio.
        const double factor = eval.units().coulomb_constant() * 0.4184
                              * (1 / solvent - 1 / solute) / reference_k;
        using Mode = backend::GbObc2::Mode;
        backend::GbObc2 gb(radius, scale,
                           box      ? Mode::CutoffPeriodic
                           : cutoff ? Mode::CutoffNonPeriodic
                                    : Mode::NoCutoff,
                           10 * cutoff, solute * factor, solvent * factor,
                           gamma);
        if (cutoff)
            eval.set_neighbor(List{10 * cutoff, 0.5});
        eval.set_evaluator_ref(gb);
        eval.build();
        if (n >= 31) {
            // Prime the list and charge state, then move beyond half the skin.
            const double charge = f.span(kAtom_charge)[0];
            f.span(kAtom_charge)[0] = 0;
            f.span(kAtom_x)[0] += 1;
            eval.run(f);
            for (int i = 0; i < n; ++i)
                if (f.span(kAtom_tag)[i] == n) {
                    f.span(kAtom_charge)[i] = charge;
                    f.span(kAtom_x)[i] -= 1;
                }
        }
        eval.run(f);
        std::vector<int> rows(n), result(n);
        for (int i = 0; i < n; ++i) {
            rows.at(n - f.span(kAtom_tag)[i]) = i;
            result.at(n - gb.radius_tags()[i]) = i;
        }
        std::cout << 4.184 * f.meta.get(kEnergy) << ' '
                  << 4.184 * gb.polar_energy() << ' '
                  << 4.184 * gb.ace_energy();
        for (int i : result)
            std::cout << ' ' << gb.born_radii()[i] / 10;
        for (int i : rows)
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
                std::cout << ' ' << 41.84 * f.span(key)[i];
        for (int i = 0; i < 6; ++i)
            std::cout << ' ' << 4.184 * f.meta.get(kStress)[i];
        std::cout << '\n';
    }
}
