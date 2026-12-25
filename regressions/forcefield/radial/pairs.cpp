// Public single-point client for the radial LAMMPS pins. See REFERENCE.md.
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef RADIAL_CUDA
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/bond_fene.cuh"
#include "atomiverse/cuda/potentials/pair_buck.cuh"
#include "atomiverse/cuda/potentials/pair_coul_soft.cuh"
#include "atomiverse/cuda/potentials/pair_lj_soft.cuh"
#include "atomiverse/cuda/potentials/pair_morse.cuh"
#include "atomiverse/cuda/potentials/pair_wca.cuh"
#include "atomiverse/cuda/potentials/pair_yukawa.cuh"

namespace backend = ATV::cuda;
using List = ATV::cuda::NeighborList;
#else
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/bond_fene.h"
#include "atomiverse/cpu/potentials/pair_buck.h"
#include "atomiverse/cpu/potentials/pair_coul_soft.h"
#include "atomiverse/cpu/potentials/pair_lj_soft.h"
#include "atomiverse/cpu/potentials/pair_morse.h"
#include "atomiverse/cpu/potentials/pair_wca.h"
#include "atomiverse/cpu/potentials/pair_yukawa.h"

namespace backend = ATV::cpu;
using List = ATV::cpu::md::NeighborList<>;
#endif

using namespace ATV;

namespace {

void sample(backend::Evaluate& eval, const std::string& key, double x, double y,
            double z, double origin, double q1, double q2, int copies,
            const auto& pair) {
    const bool bonded = key == "fene-wca";
    const int size = bonded ? 3 : 2;
    cpu::Frame f(size * copies);
    f.box = cpu::Box::cubic(12);
    for (int i = 0; i < f.nlocal(); ++i) {
        const int cell = i / size, a = i % size;
        f.span(kAtom_tag)[i] = i;
        f.span(kAtom_type)[i] = 0;
        f.span(kAtom_mass)[i] = 1;
        f.span(kAtom_charge)[i] = a == 0 ? q1 : q2;
        f.span(kAtom_x)[i] =
            (copies == 1 ? origin : 1) + a * x + 4 * (cell % 3);
        f.span(kAtom_y)[i] =
            (copies == 1 ? 4 : 1) + a * y + 4 * ((cell / 3) % 3);
        f.span(kAtom_z)[i] = (copies == 1 ? 4 : 1) + a * z + 4 * (cell / 9);
    }
    if (bonded) {
        f.clear_tag_index();
        f.rebuild_tag_index(0, f.nlocal());
        for (int i = 0; i < f.nlocal(); i += size)
            f.add_bond(i, i + 1, 0);
    }
    eval.run(f);
    std::vector<int> rows(f.nlocal(), -1);
    for (int i = 0; i < f.nlocal(); ++i)
        rows.at(f.span(kAtom_tag)[i]) = i;
    std::printf("{\"%s%s\":[%.17g", key.c_str(), copies > 1 ? "/x17" : "",
                f.meta.get(kEnergy));
    for (int i : rows) {
        if (i < 0)
            throw std::runtime_error("Missing owned tag");
        std::printf(",%.17g,%.17g,%.17g", f.span(kAtom_fx)[i],
                    f.span(kAtom_fy)[i], f.span(kAtom_fz)[i]);
    }
    for (int i = 0; i < 6; ++i)
        std::printf(",%.17g", f.meta.get(kStress)[i]);
    if constexpr (requires { pair.dU_dlambda(); })
        std::printf(",%.17g", pair.dU_dlambda());
    std::puts("]}");
}

template <class Pair>
void measure(std::string name, Pair pair, int power = 1) {
    const bool ions = name == "coul-soft";
    backend::Evaluate eval;
    eval.set_units(ions ? "metal" : "lj");
    eval.enable_profiling(ProfileLevel::off);
    eval.set_neighbor(List{3.0, 0.3});
    eval.set_evaluator_ref(pair);
    if (name == "fene-wca")
        eval.set_evaluator(backend::BondFene{{30.0}, {1.5}});
    eval.build();
    auto oblique = [&](const std::string& key, double q1, double q2) {
        for (int copies : {1, 17})
            sample(eval, key, 0.75, 0.5, 0.25, 4, q1, q2, copies, pair);
    };
    auto boundary = [&](const std::string& prefix, double q1, double q2) {
        sample(eval, prefix + "cut", pair.pair_cutoff(), 0, 0, 0, q1, q2, 1,
               pair);
        sample(eval, prefix + "out", 3.125, 0, 0, 4, q1, q2, 1, pair);
    };
    if constexpr (requires { pair.lambda; }) {
        auto sweep = [&](std::string charges, double q1, double q2) {
            for (const char* lam : {"0", "0.25", "0.5", "0.75", "1"}) {
                pair.lambda = std::stod(lam);
                const auto key = name + "/" + charges + "/p"
                                 + std::to_string(power) + "/" + lam;
                oblique(key, q1, q2);
                if (power == 1 && pair.lambda == 0.5)
                    boundary(key + "/", q1, q2);
            }
        };
        if (ions) {
            sweep("1*(-1)", 1, -1);
            sweep("0.75*(-0.5)", 0.75, -0.5);
            sweep("0*(-0.5)", 0, -0.5);
        } else
            sweep("1", 0, 0);
    } else {
        oblique(name, 0, 0);
        if (name != "fene-wca") {
            sample(eval, name + "-image", -11.25, 0.5, 0.25, 11.75, 0, 0, 1,
                   pair);
            boundary(name + "-", 0, 0);
        }
    }
}

} // namespace

int main() {
    measure("wca", backend::PairWCA{1, 1});
    measure("yukawa", backend::PairYukawa{2, 0.8, 3});
    measure("buck", backend::PairBuck{100, 0.25, 1, 3});
    measure("morse", backend::PairMorse{1.5, 2, 1.1, 3});
    measure("fene-wca", backend::PairWCA{1, 1});
    for (int p : {1, 2}) {
        measure("lj-soft", backend::PairLJSoft{1, 1, 3, 0.5, double(p)}, p);
        measure("coul-soft", backend::PairCoulSoft{3, 1, 0.5, double(p)}, p);
    }
}
