// Public MD replay for the two-site closed forms in REFERENCE.md.
#include <array>
#include <cstdio>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#ifdef BO_CUDA
#include "atomiverse/cuda/dynamics/const_pot_bo.cuh"
#include "atomiverse/cuda/dynamics/md.cuh"
#include "atomiverse/cuda/dynamics/velocity_verlet.cuh"
#include "atomiverse/cuda/electrodes/charging_work.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pair_gaussian_coul.cuh"

namespace backend = ATV::cuda;
using List = ATV::cuda::NeighborList;
#else
#include "atomiverse/cpu/dynamics/const_pot_bo.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/electrodes/charging_work.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_gaussian_coul.h"

namespace backend = ATV::cpu;
using List = ATV::cpu::md::NeighborList<>;
#endif
using namespace ATV;

namespace {
void run(std::string_view mode, bool full, int steps) {
    const bool split = mode == "split";
    const bool fixed = mode == "conq" || split;
    const bool mixed = mode == "mixed";
    const double eta = fixed ? 1.4 : 0.8;
    cpu::Frame f(3);
    f.box = cpu::Box::cubic(32);
    for (int i = 0; i < 3; ++i) {
        const int tag = (i + (steps ? 1 : 2)) % 3;
        f.span(kAtom_tag)[i] = tag;
        f.span(kAtom_type)[i] = split && tag == 1 ? 1 : tag + 1;
        f.span(kAtom_charge)[i] = tag == 2 ? 0.25 : 7.0;
        // Ballistic displacement at FP64 precision without masking forces.
        f.span(kAtom_mass)[i] = 1e30;
        f.span(kAtom_x)[i] = tag == 2 ? 11 : 10;
        f.span(kAtom_y)[i] = tag == 2 ? 11.5 : 10;
        f.span(kAtom_z)[i] = tag == 2 ? (split ? 12 : 11.25) : 10 + 4 * tag;
        if (mode == "singular" && tag == 1)
            f.span(kAtom_z)[i] = 10;
        f.span(kAtom_vx)[i] = tag == 2 ? 125 : 0;
        f.span(kAtom_vy)[i] = f.span(kAtom_vz)[i] = 0;
    }
    backend::md::ConstPotBO bo(1.4);
    bo.electroneutrality = mode != "free";
    bo.global_electroneutrality = mode != "neutral";
    bo.write_electrode_forces = !full;
    std::vector<int> types;
    std::vector<double> volts;
    if (fixed || mode == "singular") {
        bo.add_electrode_charge(1, split ? 0.32 : 0.12);
    } else {
        bo.add_electrode(1, 0.6, eta);
        types.push_back(1);
        volts.push_back(0.6);
    }
    if (!split) {
        if (fixed || mixed || mode == "singular")
            bo.add_electrode_charge(2, -0.17);
        else {
            bo.add_electrode(2, -0.3);
            types.push_back(2);
            volts.push_back(-0.3);
        }
    }

    backend::md::MD sim;
    sim.set_units("metal");
    sim.set_integrator(backend::md::VelocityVerlet{0.001});
    sim.on(md::Phase::pre_force).add_ref(bo, -50);
    if (full) {
        sim.set_neighbor(List{6.0, 0.5});
        sim.set_evaluator(
            backend::PairGaussianCoul{6.0, {0, eta, 1.4, 0}, true});
    }
    sim.set_evaluator(backend::electrodes::ChargingWork{types, volts});
#ifdef BO_CUDA
    sim.set_thermo(0, {"step", "press"});
#endif
    sim.build();
    sim.run(f, steps);
    std::printf(R"({"id":"%s","step":%d,"full":%d,"values":[)", mode.data(),
                steps, full);
    std::array<int, 3> rows{-1, -1, -1};
    for (int i = 0; i < f.nlocal(); ++i)
        rows.at(f.span(kAtom_tag)[i]) = i;
    for (int i : rows) {
        if (i < 0)
            throw std::runtime_error("missing tag");
        std::printf("%.17g,%.17g,%.17g,%.17g,%.17g,",
                    double(f.span(kAtom_x)[i]), double(f.span(kAtom_charge)[i]),
                    double(f.span(kAtom_fx)[i]), double(f.span(kAtom_fy)[i]),
                    double(f.span(kAtom_fz)[i]));
    }
    for (int g = 0; g < (split ? 1 : 2); ++g)
        std::printf("%.17g,%.17g,", bo.total_charge(g),
                    bo.electrode_potential(g));
    for (int k = 0; k < 6; ++k)
        std::printf("%.17g,", double(f.meta.get(kStress)[k]));
    std::printf("%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g]}\n", bo.delta_psi(),
                bo.neutrality_target(), bo.neutrality_residual(),
                bo.solve_residual(), f.meta.get(kEnergyPair),
                f.meta.get(kEnergyChargingWork), f.meta.get(kEnergy));
}
} // namespace
int main() {
    for (auto mode : {"free", "neutral", "global", "mixed", "conq", "split"})
        for (bool full : {true, false})
            for (int steps : {0, 2})
                run(mode, full, steps);
    try {
        run("singular", true, 0);
    } catch (const std::runtime_error& e) {
        if (std::string_view(e.what()).find("coincident")
            != std::string_view::npos)
            return 0;
        throw;
    }
    throw std::runtime_error("accepted singular electrode matrix");
}
