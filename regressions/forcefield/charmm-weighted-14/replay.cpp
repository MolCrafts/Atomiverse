// Public Evaluate and MD run-zero replay of the LAMMPS CHARMM deck.
#include "deck.h"
#include <numbers>
#include <string>
#include <vector>
#ifdef CHARMM_CUDA
#include "atomiverse/cuda/dynamics/md.cuh"
#include "atomiverse/cuda/dynamics/velocity_verlet.cuh"
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pair_coul_cut.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"
#include "atomiverse/cuda/potentials/periodic_torsion.cuh"
namespace backend = ATV::cuda;
using List = ATV::cuda::NeighborList;
#else
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/dihedral_charmm.h"
#include "atomiverse/cpu/potentials/pair_coul_cut.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"

namespace backend = ATV::cpu;
using List = ATV::cpu::md::NeighborList<>;
#endif
using namespace ATV;

void replay(std::string name, std::string only, bool md, bool mutate,
            bool isolated) {
    cpu::Frame frame(9);
    charmm_deck::populate(frame, only == "_lj", isolated);
    std::vector<double> K, delta, w;
    std::vector<int> n;
    auto add = [&](double amp, int mult, double deg, double weight, int i,
                   int j, int k, int l) {
        frame.add_dihedral(i - 1, j - 1, k - 1, l - 1, int(K.size()));
        K.push_back(amp);
        n.push_back(mult);
        delta.push_back(deg * std::numbers::pi / 180);
        w.push_back(weight);
    };
    if (name != "endpoint_only")
        add(1.5, 3, 37,
            name == "zero"    ? 0
            : name == "split" ? .25
                              : 1,
            1, 2, 3, 4);
    if (name == "split")
        add(0, 1, 0, .75, 4, 5, 6, 1);
    if (name == "repeated")
        add(.25, 2, 120, 0, 4, 3, 2, 1);
    if (name == "duplicate")
        add(0, 1, 0, 1, 4, 3, 2, 1);
    if (name == "shared" || name == "endpoint_only")
        add(0, 2, 0, .5, 2, 3, 4, 5);
    if (name == "shared")
        add(0, 1, 0, .25, 1, 2, 3, 9);
    if (mutate && name == "unit")
        w[0] = .9;
    std::vector<LJTypeCoeff> ordinary = {{1, 1, .2, 1}, {2, 2, .8, 1.2}};
    std::vector<LJTypeCoeff> rows = {{1, 1, .5, 1.5}, {2, 2, .125, 1.75}};
    if (name != "mixed") {
        ordinary.push_back({1, 2, .3, 1.05});
        rows.push_back(name == "inherited" ? ordinary.back()
                                           : LJTypeCoeff{1, 2, .6, 2});
    }
    if (only == "_coul") {
        for (auto& r : ordinary)
            r.epsilon = 0;
        for (auto& r : rows)
            r.epsilon = 0;
    }
    auto setup = [&](auto& sim) {
        sim.set_units("lj");
        sim.set_neighbor(List{3, .5});
        backend::PairLJCut lj(ordinary, 3);
        lj.set_energy_shift(false).set_special_bonds(0, 0, 0);
        sim.set_evaluator(std::move(lj));
        sim.set_evaluator(backend::PairCoulCut(3).set_special_bonds(0, 0, 0));
        sim.set_evaluator(backend::DihedralCharmm(K, n, delta, w, rows));
        sim.build();
    };
    try {
        if (md) {
            backend::md::MD sim;
            sim.set_integrator(backend::md::VelocityVerlet{.001});
            sim.set_thermo(1, {"pe", "press"});
            setup(sim);
            sim.run(frame, 0);
        } else {
            backend::Evaluate sim;
            setup(sim);
            sim.run(frame);
        }
    } catch (const std::invalid_argument& e) {
        if (name != "duplicate"
            || std::string(e.what()).find("total endpoint weight exceeds one")
                   == std::string::npos)
            throw;
        std::printf(
            R"({"case":"%s","driver":"%s","rejected":"total endpoint weight exceeds one"})"
            "\n",
            (name + only).c_str(), md ? "MD" : "Evaluate");
        return;
    }
    if (name == "duplicate")
        throw std::runtime_error("duplicate accepted");
    charmm_deck::print(frame, (name + only).c_str(), md ? "MD" : "Evaluate");
}

int main(int argc, char** argv) {
    bool isolated = false, mutate = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        if (arg == "--isolated")
            isolated = true;
        else if (arg == "mutate")
            mutate = true;
        else
            throw std::invalid_argument("expected [--isolated] [mutate]");
    }
    for (bool md : {false, true})
        for (auto only : {"", "_lj", "_coul"})
            for (auto name :
                 {"zero", "unit", "mixed", "inherited", "endpoint_only",
                  "split", "repeated", "shared", "duplicate"})
                replay(name, only, md, mutate, isolated);
}
