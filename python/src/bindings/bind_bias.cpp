#include <memory>
#include <new>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include "bind_modules.h"
#include "frame_guards.h"
#include "molpy_frame_bridge.h"

#ifdef ATV_HAS_MD
#include "atomiverse/cpu/bias/abf.h"
#endif
#include "atomiverse/cpu/bias/angle_cv.h"
#include "atomiverse/cpu/bias/dihedral_cv.h"
#include "atomiverse/cpu/bias/distance_cv.h"
#include "atomiverse/cpu/bias/harmonic_bias.h"
#include "atomiverse/cpu/bias/metadynamics_1d.h"
#include "atomiverse/cpu/bias/opes_1d.h"
#include "atomiverse/cpu/bias/rmsd_cv.h"
#include "atomiverse/cpu/frame/molpy_exchange.h"

namespace nb = nanobind;
using namespace ATV::cpu::bias;

namespace
{
template <class Bias, class CV, class... Params>
void init_bias(Bias* self, const CV& cv, Params... params)
{
    new (self) Bias(std::make_unique<CV>(cv), params...);
}
} // namespace

void bind_bias(nb::module_& m)
{
    using ATV::TagInt;
    using namespace nb::literals;
    nb::class_<CollectiveVariable>(m, "_CollectiveVariable");
    nb::class_<DistanceCV, CollectiveVariable>(m, "DistanceCV",
                                               "Minimum-image distance between two atom tags in run length units.")
        .def(nb::init<TagInt, TagInt>(), "tag_i"_a, "tag_j"_a);
    nb::class_<AngleCV, CollectiveVariable>(m, "AngleCV", "Angle in radians at the middle atom tag.")
        .def(nb::init<TagInt, TagInt, TagInt>(), "tag_i"_a, "tag_j"_a, "tag_k"_a);
    nb::class_<DihedralCV, CollectiveVariable>(m, "DihedralCV",
                                               "Signed torsion in radians for four ordered atom tags. Exactly planar "
                                               "trans gives +pi after minimum imaging.")
        .def(nb::init<TagInt, TagInt, TagInt, TagInt>(), "tag_i"_a, "tag_j"_a, "tag_k"_a, "tag_l"_a);
    nb::class_<RmsdCV, CollectiveVariable>(m, "RmsdCV",
                                           "Snapshot a molpy.Frame with unique atoms.tag and whole Cartesian "
                                           "positions converted from units_style to angstroms. On one rank, fit "
                                           "the same "
                                           "tags with equal weights by translation and proper rotation.")
        .def(
            "__init__",
            [](RmsdCV* self, const nb::object& reference) {
                auto frame = borrow_molpy_frame(reference);
                if (!has_molpy_column(*frame, "atoms", "tag"))
                    throw nb::value_error("RmsdCV: provide atoms.tag in the reference Frame");
                new (self) RmsdCV(ATV::cpu::from_molpy_for_run(*frame, "metal"));
            },
            "reference"_a);
#ifdef ATV_HAS_MD
    nb::class_<ABF, ATV::cpu::Component>(m, "ABF",
                                         "Adaptive biasing force for an unconstrained distance in top-level Verlet MD. "
                                         "Sample [lower, upper) in run length units at positive run temperature. "
                                         "Keep upper within the minimum-image inradius throughout the run. "
                                         "The shell term ignores periodic clipping. "
                                         "Ramp from half to full_samples per bin. Potential energy stays physical.")
        .def(nb::init<DistanceCV, double, double, int, double, ATV::BigInt>(), "cv"_a, "lower"_a, "upper"_a, "bins"_a,
             "temperature"_a, "full_samples"_a)
        .def_prop_ro("cv", &ABF::cv, "Independent copy of the tagged distance.")
        .def_prop_ro("lower", &ABF::lower, "Inclusive lower bound in run length units.")
        .def_prop_ro("upper", &ABF::upper, "Exclusive upper bound in run length units.")
        .def_prop_ro("bins", &ABF::bins, "Number of uniform bins.")
        .def_prop_ro("temperature", &ABF::temperature, "Temperature in run units for the shell term.")
        .def_prop_ro("full_samples", &ABF::full_samples, "Samples per bin needed for full feedback.")
        .def("counts", &ABF::counts, "Return a snapshot of production sample counts.")
        .def("mean_forces", &ABF::mean_forces, "Return a snapshot of radial mean forces including 2 kBT/r.")
        .def("last_cv", &ABF::last_cv, "Return the last distance in run length units.")
        .def("last_bias_force", &ABF::last_bias_force, "Return the signed radial correction in run force units.")
        .def_prop_ro("device", [](const ABF&) { return "cpu"; });
#endif
    nb::class_<HarmonicBias, ATV::cpu::Component>(m, "HarmonicBias",
                                                  "Own a copy of cv and add k*(cv-center)**2/2. Use positive k in run "
                                                  "energy per squared CV unit. Torsion differences are unwrapped.")
        .def("__init__", &init_bias<HarmonicBias, DistanceCV, double, double>, "cv"_a, "k"_a, "center"_a)
        .def("__init__", &init_bias<HarmonicBias, AngleCV, double, double>, "cv"_a, "k"_a, "center"_a)
        .def("__init__", &init_bias<HarmonicBias, DihedralCV, double, double>, "cv"_a, "k"_a, "center"_a)
        .def("__init__", &init_bias<HarmonicBias, RmsdCV, double, double>, "cv"_a, "k"_a, "center"_a,
             "For RMSD use center in angstroms and k in run energy per square "
             "angstrom.")
        .def("last_cv", &HarmonicBias::last_cv, "Return the last coordinate in length units or radians.")
        .def("last_bias_energy", &HarmonicBias::last_bias_energy, "Return this window's last energy in run units.")
        .def_prop_ro("device", [](const HarmonicBias&) { return "cpu"; });
    using History = MetadynamicsHistory1D;
    using Reference = std::tuple<std::string, double, double, double>;
    nb::class_<History>(m, "MetadynamicsHistory1D",
                        "Immutable ordered hills and production clock. Use run energy, temperature and CV units. "
                        "The optional LJ reference is (identity, mass_kg, length_m, energy_j).")
        .def(
            "__init__",
            [](History* self, std::vector<double> centers, std::vector<double> heights, double sigma, double height,
               double temperature, double bias_factor, int pace, ATV::BigInt calls, std::string kind,
               std::vector<TagInt> tags, std::string style, const std::optional<Reference>& reference) {
                std::optional<ATV::units::ReducedReference> ref;
                if (reference)
                {
                    const auto& [id, mass, length, energy] = *reference;
                    ref = ATV::units::ReducedReference{id, mass, length, energy};
                }
                new (self) History(std::move(centers), std::move(heights), sigma, height, temperature, bias_factor,
                                   pace, calls, std::move(kind), std::move(tags), std::move(style), std::move(ref));
            },
            "centers"_a, "heights"_a, "sigma"_a, "height"_a, "temperature"_a, "bias_factor"_a, "pace"_a,
            "production_calls"_a, "cv_kind"_a, "tags"_a, "units_style"_a, "reference"_a = nb::none())
        .def_prop_ro("centers", [](const History& h) { return nb::tuple(nb::cast(h.centers())); })
        .def_prop_ro("heights", [](const History& h) { return nb::tuple(nb::cast(h.heights())); })
        .def_prop_ro("widths", [](const History& h) { return nb::tuple(nb::cast(h.widths())); })
        .def_prop_ro("tags", [](const History& h) { return nb::tuple(nb::cast(h.tags())); })
        .def_prop_ro("sigma", &History::sigma)
        .def_prop_ro("height", &History::height)
        .def_prop_ro("temperature", &History::temperature)
        .def_prop_ro("bias_factor", &History::bias_factor)
        .def_prop_ro("pace", &History::pace)
        .def_prop_ro("production_calls", &History::production_calls)
        .def_prop_ro("phase", &History::phase)
        .def_prop_ro("cv_kind", &History::cv_kind)
        .def_prop_ro("cv_units", &History::cv_units)
        .def_prop_ro("units_style", &History::units_style)
        .def_prop_ro("reference", [](const History& h) -> std::optional<Reference> {
            if (!h.reference())
                return std::nullopt;
            const auto& ref = *h.reference();
            return Reference{ref.identity, ref.mass_kg, ref.length_m, ref.energy_j};
        });
    auto meta = nb::class_<Metadynamics1D, ATV::cpu::Component>(
        m, "Metadynamics1D",
        "Single-rank top-level MD only. Own a copy of cv. Deposit a Gaussian every pace "
        "production calls "
        "starting at pace + 1. Use run energy for height, CV units for sigma "
        "and run temperature units. Set bias_factor=1 for constant heights. "
        "For RMSD use whole tagged coordinates and sigma in angstroms with an angstrom run style.");
    auto opes = nb::class_<OPES1D, ATV::cpu::Component>(
        m, "OPES1D",
        "Fixed-width OPES in top-level single-rank Verlet MD. Copy cv and deposit on production "
        "calls 1 + pace, 1 + 2*pace, ... . Use positive sigma in CV units, temperature in run units, "
        "barrier in run energy units and bias_factor > 1. Torsion differences are unwrapped. "
        "For RMSD use whole coordinates in angstroms.");
    auto bind_cv = [&]<class CV> {
        opes.def("__init__", &init_bias<OPES1D, CV, double, double, double, double, ATV::BigInt>, "cv"_a, "sigma"_a,
                 "temperature"_a, "barrier"_a, "bias_factor"_a = 10.0, "pace"_a = 10);
        meta.def("__init__", &init_bias<Metadynamics1D, CV, double, double, double, double, int>, "cv"_a, "height"_a,
                 "sigma"_a, "temperature"_a, "bias_factor"_a = 10.0, "pace"_a = 10);
    };
    bind_cv.operator()<DistanceCV>();
    bind_cv.operator()<AngleCV>();
    bind_cv.operator()<DihedralCV>();
    bind_cv.operator()<RmsdCV>();
    opes.def_prop_ro("cv", &OPES1D::cv, nb::rv_policy::copy, "Independent copy of the collective variable.")
        .def_prop_ro("sigma", &OPES1D::sigma, "Fixed Gaussian width in CV units.")
        .def_prop_ro("temperature", &OPES1D::temperature, "Sampling temperature in run units.")
        .def_prop_ro("barrier", &OPES1D::barrier, "Magnitude of the lower bias bound in run energy units.")
        .def_prop_ro("bias_factor", &OPES1D::bias_factor, "Dimensionless well-tempered factor.")
        .def_prop_ro("pace", &OPES1D::pace, "Production calls between deposits.")
        .def("n_kernels", &OPES1D::n_kernels, "Return the number of deposited kernels.")
        .def("centers", &OPES1D::centers, "Copy the kernel centers in CV units.")
        .def("weights", &OPES1D::weights, "Copy the dimensionless deposition weights.")
        .def("weight_sum", &OPES1D::weight_sum, "Return the total kernel weight.")
        .def("normalization", &OPES1D::normalization, "Return Z in inverse CV units, zero before deposition.")
        .def("last_cv", &OPES1D::last_cv, "Return the last coordinate in CV units.")
        .def("last_bias_energy", &OPES1D::last_bias_energy, "Return the updated bias in run energy units.")
        .def("last_bias_gradient", &OPES1D::last_bias_gradient, "Return dV/ds in run energy per CV unit.")
        .def_prop_ro("device", [](const OPES1D&) { return "cpu"; });
    meta.def("history", &Metadynamics1D::history,
             "Between MD runs, copy the distance, angle or dihedral history and production clock.")
        .def("set_history", &Metadynamics1D::set_history, "history"_a,
             "Restore once on a fresh matching bias. MD checks units at setup. The import stays pending until "
             "the first successful CV evaluation.")
        .def("n_hills", &Metadynamics1D::n_hills, "Return the number of hills including imported hills.")
        .def("last_cv", &Metadynamics1D::last_cv, "Return the last coordinate in length units or radians.")
        .def("last_bias_energy", &Metadynamics1D::last_bias_energy,
             "Return the bias including any new hill in run energy units.")
        .def_prop_ro("device", [](const Metadynamics1D&) { return "cpu"; });
}
