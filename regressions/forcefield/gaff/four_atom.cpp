// Public Evaluate client for four_atom.jsonl. Run from the repository root.
#include <cstdio>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

#include "atomiverse/cpu/io/forcefield_coeffs.h"
#include "atomiverse/cpu/io/molecular_data.h"
#ifdef FOUR_ATOM_CUDA
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/potentials/improper_harmonic.cuh"
#include "atomiverse/cuda/potentials/periodic_torsion.cuh"
namespace backend = ATV::cuda;
#else
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/potentials/dihedral_charmm.h"
#include "atomiverse/cpu/potentials/dihedral_fourier.h"
#include "atomiverse/cpu/potentials/improper_cvff.h"
#include "atomiverse/cpu/potentials/improper_harmonic.h"
namespace backend = ATV::cpu;
#endif

using namespace ATV;

namespace {
void measure(cpu::Frame& frame, const char* name, int z, auto... styles) {
    backend::Evaluate eval;
    eval.set_units(z ? "metal" : "real");
    (eval.set_evaluator(std::move(styles)), ...);
    eval.build();
    eval.run(frame);

    std::vector<int> rows(frame.nlocal(), -1);
    for (int i = 0; i < frame.nlocal(); ++i)
        rows.at(frame.span(kAtom_tag)[i]) = i;
    std::printf(
        R"({"case":"%s","z":%s,"energy":%.17g,"edihed":%.17g,"eimp":%.17g,"forces":[)",
        name, z ? std::to_string(z).c_str() : "null", frame.meta.get(kEnergy),
        frame.meta.get(kEnergyDihedral), frame.meta.get(kEnergyImproper));
    for (int i : rows) {
        if (i < 0)
            throw std::runtime_error("Missing owned tag");
        std::printf("%s[%.17g,%.17g,%.17g]", i == rows.front() ? "" : ",",
                    frame.span(kAtom_fx)[i], frame.span(kAtom_fy)[i],
                    frame.span(kAtom_fz)[i]);
    }
    std::printf("],\"virial\":[");
    for (int i = 0; i < 6; ++i)
        std::printf("%s%.17g", i ? "," : "", frame.meta.get(kStress)[i]);
    std::puts("]}");
}
} // namespace

int main() {
    constexpr double deg = std::numbers::pi / 180;
    for (int z : {-1, 1}) {
        const int xyz[4][3] = {{1, 2, 3 * z}, {0, 0, 0}, {2, 1, z}, {3, 3, -z}};
        for (int topology = 0; topology < 5; ++topology) {
            cpu::Frame f(4);
            f.box = cpu::Box::cubic(20);
            for (int i = 0; i < 4; ++i) {
                const int tag = (i + 1) % 4;
                f.span(kAtom_tag)[i] = tag;
                f.span(kAtom_type)[i] = 0;
                f.span(kAtom_mass)[i] = 1;
                f.span(kAtom_x)[i] = 10 + xyz[tag][0];
                f.span(kAtom_y)[i] = 10 + xyz[tag][1];
                f.span(kAtom_z)[i] = 10 + xyz[tag][2];
            }
            f.clear_tag_index();
            f.rebuild_tag_index(0, 4);
            if (topology == 0) {
                f.add_dihedral(0, 1, 2, 3, 1);
                measure(
                    f, "charmm", z,
                    backend::DihedralCharmm({0, 1.5}, {1, 3}, {0, 37 * deg}));
                measure(f, "fourier", z,
                        backend::DihedralFourier(
                            {{}, {{4, 1, 37 * deg}, {3, 3, 112 * deg}}}));
            } else if (topology == 1) {
                f.add_improper(0, 1, 2, 3, 1);
                for (int sign : {-1, 1})
                    measure(f, sign > 0 ? "cvff_plus" : "cvff_minus", z,
                            backend::ImproperCvff({0, 5}, {1, sign}, {1, 3}));
                for (int angle : {-25, 0, 25})
                    measure(
                        f,
                        angle < 0 ? "harmonic_minus25"
                        : angle   ? "harmonic_25"
                                  : "harmonic_0",
                        z,
                        backend::ImproperHarmonic({0, 10}, {0, angle * deg}));
            } else {
                if (topology == 2)
                    f.add_improper(3, 2, 1, 0, 1);
                else if (topology == 3)
                    f.add_improper(3, 1, 2, 0, 1);
                else {
                    f.add_improper(0, 1, 2, 3, 1);
                    f.add_improper(3, 1, 2, 0, 2);
                }
                const char* name = topology == 2   ? "harmonic_reverse"
                                   : topology == 3 ? "harmonic_exchange"
                                                   : "harmonic_overlap";
                measure(f, name, z,
                        backend::ImproperHarmonic({0, 10, 4},
                                                  {0, 25 * deg, 25 * deg}));
            }
        }
    }
    const std::string dir = "tests/data/gaff_fourier_cvff/";
    auto frame = cpu::load_molecular_data(dir + "system.data", "real");
    const auto ff = cpu::load_forcefield_coeffs(dir + "torsion.ff");
    measure(frame, "gaff_fourier_cvff", 0,
            backend::DihedralFourier(ff.dihedral_fourier),
            backend::ImproperCvff(ff.improper_K, ff.improper_d, ff.improper_n));
}
