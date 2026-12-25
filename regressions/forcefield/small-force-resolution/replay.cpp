// Public Evaluate replay. Compile with SMALL_FORCE_CUDA for the device client.
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "atomiverse/cpu/io/lammps_coeffs.h"
#include "atomiverse/cpu/io/lammps_data.h"
#ifdef SMALL_FORCE_CUDA
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/potentials/angle_cosine.cuh"
#include "atomiverse/cuda/potentials/periodic_torsion.cuh"
namespace backend = ATV::cuda;
#else
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/potentials/angle_cosine.h"
#include "atomiverse/cpu/potentials/dihedral_fourier.h"
#include "atomiverse/cpu/potentials/improper_cvff.h"
namespace backend = ATV::cpu;
#endif

using namespace ATV;

namespace {
void measure(cpu::Frame& frame, const char* name, const char* units,
             auto... styles) {
    backend::Evaluate eval;
    eval.set_units(units);
    eval.enable_profiling(ProfileLevel::off);
    (eval.set_evaluator(std::move(styles)), ...);
    eval.build();
    eval.run(frame);

    std::vector<int> rows(frame.nlocal(), -1);
    for (int i = 0; i < frame.nlocal(); ++i)
        rows.at(frame.span(kAtom_tag)[i]) = i;
    std::printf(
        R"({"id":"%s","units":"%s","energy":%.17g,"edihed":%.17g,"eimp":%.17g,"forces":[)",
        name, units, frame.meta.get(kEnergy), frame.meta.get(kEnergyDihedral),
        frame.meta.get(kEnergyImproper));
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
    cpu::Frame angle(3);
    angle.box = cpu::Box::cubic(40);
    constexpr double xyz[][3] = {{4, 4, 4}, {4.75, 4.5, 4.25}, {5.9, 4.3, 5.3}};
    for (int i = 0; i < 3; ++i) {
        angle.span(kAtom_tag)[i] = i;
        angle.span(kAtom_type)[i] = 0;
        angle.span(kAtom_mass)[i] = 1;
        angle.span(kAtom_x)[i] = xyz[i][0];
        angle.span(kAtom_y)[i] = xyz[i][1];
        angle.span(kAtom_z)[i] = xyz[i][2];
    }
    angle.clear_tag_index();
    angle.rebuild_tag_index(0, 3);
    angle.add_angle(0, 1, 2, 0);
    measure(angle, "cosine-obtuse", "metal",
            backend::AngleCosine{{0.051703999572000003}});

    const std::string dir = "tests/data/gaff_fourier_cvff/";
    const auto ff = cpu::load_lammps_coeffs(dir + "torsion.ff");
    // The reader maps consecutive file IDs and type numbers to zero-based indices.
    for (int interaction : {56, 57, 8}) {
        auto frame = cpu::load_lammps_data(dir + "system.data", "real");
        for (int i = 0; i < frame.nlocal(); ++i) {
            frame.span(kAtom_num_dihedral)[i] = 0;
            frame.span(kAtom_num_improper)[i] = 0;
        }
        if (interaction == 8) {
            frame.add_improper(12, 14, 13, 17, 4);
            measure(frame, "cvff-8", "real",
                    backend::ImproperCvff(ff.improper_K, ff.improper_d,
                                          ff.improper_n));
        } else {
            if (interaction == 56)
                frame.add_dihedral(15, 14, 13, 12, 8);
            else
                frame.add_dihedral(16, 17, 13, 12, 8);
            measure(frame, interaction == 56 ? "fourier-56" : "fourier-57",
                    "real", backend::DihedralFourier(ff.dihedral_fourier));
        }
    }
    auto frame = cpu::load_lammps_data(dir + "system.data", "real");
    measure(frame, "fourier", "real",
            backend::DihedralFourier(ff.dihedral_fourier));
    measure(frame, "cvff", "real",
            backend::ImproperCvff(ff.improper_K, ff.improper_d, ff.improper_n));
    measure(frame, "gaff_fourier_cvff", "real",
            backend::DihedralFourier(ff.dihedral_fourier),
            backend::ImproperCvff(ff.improper_K, ff.improper_d, ff.improper_n));
}
