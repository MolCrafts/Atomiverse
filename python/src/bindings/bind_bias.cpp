#include <memory>
#include <new>

#include <nanobind/nanobind.h>

#include "atomiverse/cpu/bias/angle_cv.h"
#include "atomiverse/cpu/bias/dihedral_cv.h"
#include "atomiverse/cpu/bias/distance_cv.h"
#include "atomiverse/cpu/bias/harmonic_bias.h"

namespace nb = nanobind;
using namespace ATV::cpu::bias;

template <class CV>
static void init_window(HarmonicBias* self, const CV& cv, double k,
                        double center) {
    new (self) HarmonicBias(std::make_unique<CV>(cv), k, center);
}

void bind_bias(nb::module_& m) {
    using ATV::TagInt;
    using namespace nb::literals;
    nb::class_<DistanceCV>(
        m, "DistanceCV",
        "Minimum-image distance between two atom tags in run length units.")
        .def(nb::init<TagInt, TagInt>(), "tag_i"_a, "tag_j"_a);
    nb::class_<AngleCV>(m, "AngleCV",
                        "Angle in radians at the middle atom tag.")
        .def(nb::init<TagInt, TagInt, TagInt>(), "tag_i"_a, "tag_j"_a,
             "tag_k"_a);
    nb::class_<DihedralCV>(
        m, "DihedralCV",
        "Signed torsion in radians for four ordered atom tags. Exactly planar "
        "trans gives +pi after minimum imaging.")
        .def(nb::init<TagInt, TagInt, TagInt, TagInt>(), "tag_i"_a, "tag_j"_a,
             "tag_k"_a, "tag_l"_a);
    nb::class_<HarmonicBias, ATV::cpu::Component>(
        m, "HarmonicBias",
        "Own a copy of cv and add k*(cv-center)**2/2. Use positive k in run "
        "energy per squared CV unit. Torsion differences are unwrapped.")
        .def("__init__", &init_window<DistanceCV>, "cv"_a, "k"_a, "center"_a)
        .def("__init__", &init_window<AngleCV>, "cv"_a, "k"_a, "center"_a)
        .def("__init__", &init_window<DihedralCV>, "cv"_a, "k"_a, "center"_a)
        .def("last_cv", &HarmonicBias::last_cv,
             "Return the last coordinate in length units or radians.")
        .def("last_bias_energy", &HarmonicBias::last_bias_energy,
             "Return this window's last energy in run units.")
        .def_prop_ro("device", [](const HarmonicBias&) { return "cpu"; });
}
