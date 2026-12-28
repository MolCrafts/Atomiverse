// Public Evaluate replay. Compile with SMALL_FORCE_CUDA for the device client.
#include "observables.h"
#include <string>
#include <utility>

#include "atomiverse/cpu/io/forcefield_coeffs.h"
#include "atomiverse/cpu/io/molecular_data.h"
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

    print_observables(frame, name, units);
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
    const auto ff = cpu::load_forcefield_coeffs(dir + "torsion.ff");
    // The reader maps consecutive file IDs and type numbers to zero-based indices.
    for (int interaction : {56, 57, 8}) {
        auto frame = cpu::load_molecular_data(dir + "system.data", "real");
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
    auto frame = cpu::load_molecular_data(dir + "system.data", "real");
    measure(frame, "fourier", "real",
            backend::DihedralFourier(ff.dihedral_fourier));
    measure(frame, "cvff", "real",
            backend::ImproperCvff(ff.improper_K, ff.improper_d, ff.improper_n));
    measure(frame, "gaff_fourier_cvff", "real",
            backend::DihedralFourier(ff.dihedral_fourier),
            backend::ImproperCvff(ff.improper_K, ff.improper_d, ff.improper_n));

    const std::string controls =
        "tools/lammps_oracle/inputs/small_force_resolution/";
    for (const char* name : {"cvff-plane", "cvff-chains"}) {
        const auto path = controls + name;
        auto control = cpu::load_molecular_data(path + ".data", "real");
        const auto coeffs = cpu::load_forcefield_coeffs(path + ".ff");
        measure(control, name, "real",
                backend::ImproperCvff(coeffs.improper_K, coeffs.improper_d,
                                      coeffs.improper_n));
    }
}
