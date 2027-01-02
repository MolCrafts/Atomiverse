/// @file python/src/bindings/semiempirical/oniom.cpp
/// @brief Two-layer ONIOM with a semiempirical inner region.
#include "semiempirical.h"

#ifdef ATV_HAS_POTENTIALS
#include "atomiverse/cpu/multiscale/qmmm_oniom.h"
#include "atomiverse/cpu/semiempirical/am1.h"
#include "atomiverse/cpu/semiempirical/dftb0.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "atomiverse/cpu/semiempirical/dftb3.h"
#include "atomiverse/cpu/semiempirical/gfn0.h"
#include "atomiverse/cpu/semiempirical/mndo.h"
#include "atomiverse/cpu/semiempirical/pm3.h"
#include "atomiverse/cpu/semiempirical/rm1.h"

using namespace ATV;

void bind_semiempirical_oniom(nb::module_& m)
{
    using cpu::QmmmOniom;
    using cpu::semiempirical::AM1;
    using cpu::semiempirical::DFTB2;
    nb::class_<QmmmOniom, cpu::Component> oniom(
        m, "QmmmOniom",
        "Mechanical ONIOM. Supply LJTypeCoeff pairs or diagonals and a common "
        "cutoff in run units, which the NeighborList of the driver "
        "must cover. The optional truncated Coulomb terms require "
        "atoms.charge. The fixed atoms.qm mask selects the vacuum model. "
        "In a fixed periodic cell keep each molecular layer compact about its "
        "first atom. Link bonds use nearest images. No cell virial or lattice sum.");
    oniom
        .def(nb::init<std::vector<LJTypeCoeff>, double, bool>(), nb::arg("coeffs"), nb::arg("cutoff"),
             nb::arg("with_coulomb") = false)
        .def_prop_ro("device", [](const QmmmOniom&) { return "cpu"; })
        .def_prop_ro("with_coulomb", &QmmmOniom::with_coulomb)
        .def_prop_ro("link_scale", &QmmmOniom::link_scale)
        .def("set_link_scale", &QmmmOniom::set_link_scale, nb::arg("g"),
             "Place each link hydrogen the fraction g (0 < g < 1) from its QM atom to its MM partner.")
        .def_prop_ro("reset_history_each_launch", &QmmmOniom::reset_history_each_launch)
        .def("set_reset_history_each_launch", &QmmmOniom::set_reset_history_each_launch, nb::arg("reset"),
             "Drop the electronic history before each normal evaluation.")
        .def("last_high_energy", &QmmmOniom::last_high_energy, "Vacuum model energy in run units.")
        .def("last_low_real_energy", &QmmmOniom::last_low_real_energy, "Full classical energy in run units.")
        .def("last_low_model_energy", &QmmmOniom::last_low_model_energy, "Classical energy subtracted in run units.")
        .def("last_middle_model_energy", &QmmmOniom::last_middle_model_energy, "M(S) before subtraction in run units.")
        .def("last_middle_intermediate_energy", &QmmmOniom::last_middle_intermediate_energy, "M(I) in run units.")
        .def("last_low_intermediate_energy", &QmmmOniom::last_low_intermediate_energy,
             "L(I) before subtraction in run units.")
        .def("last_n_intermediate_links", &QmmmOniom::last_n_intermediate_links,
             "Number of intermediate link hydrogens.")
        .def("last_n_links", &QmmmOniom::last_n_links, "Number of high-level link hydrogens.");
    auto bind_engine = [&]<typename E> {
        oniom.def(
            "set_evaluator",
            [](QmmmOniom& self, E& engine) -> QmmmOniom& {
                self.set_evaluator_ref(engine);
                return self;
            },
            nb::arg("engine"), nb::rv_policy::reference_internal, nb::keep_alive<1, 2>(),
            "Borrow a vacuum engine for the lifetime of this evaluator.");
    };
    bind_engine.operator()<AM1>();
    bind_engine.operator()<cpu::semiempirical::RM1>();
    bind_engine.operator()<cpu::semiempirical::MNDO>();
    bind_engine.operator()<cpu::semiempirical::PM3>();
    bind_engine.operator()<cpu::semiempirical::DFTB0>();
    bind_engine.operator()<DFTB2>();
    bind_engine.operator()<cpu::semiempirical::DFTB3>();
    bind_engine.operator()<cpu::semiempirical::GFN0>();
}
#endif
