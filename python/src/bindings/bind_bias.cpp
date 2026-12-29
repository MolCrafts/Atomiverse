#include <memory>
#include <new>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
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
    nb::class_<DistanceCV>(m, "DistanceCV", "Minimum-image distance between two atom tags in run length units.")
        .def(nb::init<TagInt, TagInt>(), "tag_i"_a, "tag_j"_a);
    nb::class_<AngleCV>(m, "AngleCV", "Angle in radians at the middle atom tag.")
        .def(nb::init<TagInt, TagInt, TagInt>(), "tag_i"_a, "tag_j"_a, "tag_k"_a);
    nb::class_<DihedralCV>(m, "DihedralCV",
                           "Signed torsion in radians for four ordered atom tags. Exactly planar "
                           "trans gives +pi after minimum imaging.")
        .def(nb::init<TagInt, TagInt, TagInt, TagInt>(), "tag_i"_a, "tag_j"_a, "tag_k"_a, "tag_l"_a);
    nb::class_<RmsdCV>(m, "RmsdCV",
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
    auto harmonic = nb::class_<HarmonicBias, ATV::cpu::Component>(
        m, "HarmonicBias",
        "Own a copy of cv. Supply center or keyword bounds lower and/or upper. "
        "The energy is k/2 times the squared distance outside the allowed interval. "
        "Use finite positive k in run energy per squared CV unit. Torsion differences are unwrapped. "
        "Use angstroms for RMSD.");
    auto bind_window = [&harmonic]<class CV> {
        using Bound = std::optional<double>;
        harmonic.def("__init__", &init_bias<HarmonicBias, CV, double, double>, "cv"_a, "k"_a, "center"_a)
            .def("__init__", &init_bias<HarmonicBias, CV, double, Bound, Bound>, "cv"_a, "k"_a, nb::kw_only(),
                 "lower"_a = nb::none(), "upper"_a = nb::none());
    };
    bind_window.operator()<DistanceCV>();
    bind_window.operator()<AngleCV>();
    bind_window.operator()<DihedralCV>();
    bind_window.operator()<RmsdCV>();
    harmonic.def_prop_ro("k", &HarmonicBias::k)
        .def_prop_ro("lower", &HarmonicBias::lower)
        .def_prop_ro("upper", &HarmonicBias::upper)
        .def("last_cv", &HarmonicBias::last_cv, "Return the last coordinate in length units or radians.")
        .def("last_bias_energy", &HarmonicBias::last_bias_energy, "Return this window's last energy in run units.")
        .def_prop_ro("device", [](const HarmonicBias&) { return "cpu"; });
    nb::class_<HarmonicWindows, ATV::cpu::Component>(
        m, "HarmonicWindows",
        "Sum a nonempty sequence of built-in distance, angle and dihedral HarmonicBias objects. "
        "Retain each window and refresh its diagnostics in sequence.")
        .def(nb::init<std::vector<std::shared_ptr<HarmonicBias>>>(), "windows"_a)
        .def_prop_ro(
            "windows", [](const HarmonicWindows& group) { return nb::tuple(nb::cast(group.windows())); },
            "Tuple of the original windows in evaluation order, including repeated entries.")
        .def_prop_ro("device", [](const HarmonicWindows&) { return "cpu"; });
    auto meta = nb::class_<Metadynamics1D, ATV::cpu::Component>(
        m, "Metadynamics1D",
        "Single-rank top-level MD only. Own a copy of cv. Deposit a Gaussian every pace "
        "production calls "
        "starting at pace + 1. Use run energy for height, CV units for sigma "
        "and kelvin for temperature. Set bias_factor=1 for constant heights. "
        "For RMSD use whole tagged coordinates and sigma in angstroms with an angstrom run style.");
    auto bind_cv = [&]<class CV> {
        meta.def("__init__", &init_bias<Metadynamics1D, CV, double, double, double, double, int>, "cv"_a, "height"_a,
                 "sigma"_a, "temperature"_a, "bias_factor"_a = 10.0, "pace"_a = 10);
    };
    bind_cv.operator()<DistanceCV>();
    bind_cv.operator()<AngleCV>();
    bind_cv.operator()<DihedralCV>();
    bind_cv.operator()<RmsdCV>();
    meta.def("n_hills", &Metadynamics1D::n_hills, "Return the number of hills since the last build.")
        .def("last_cv", &Metadynamics1D::last_cv, "Return the last coordinate in length units or radians.")
        .def("last_bias_energy", &Metadynamics1D::last_bias_energy,
             "Return the bias including any new hill in run energy units.")
        .def_prop_ro("device", [](const Metadynamics1D&) { return "cpu"; });
}
