#include <memory>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include "bind_modules.h"
#include "frame_guards.h"
#include "molpy_frame_bridge.h"

#ifdef ATV_HAS_MD
#include "atomiverse/cpu/bias/abf.h"
#endif
#include "atomiverse/cpu/bias/angle_cv.h"
#include "atomiverse/cpu/bias/coordination_cv.h"
#include "atomiverse/cpu/bias/dihedral_cv.h"
#include "atomiverse/cpu/bias/distance_cv.h"
#include "atomiverse/cpu/bias/harmonic_bias.h"
#include "atomiverse/cpu/bias/metadynamics.h"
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
    nb::class_<CoordinationCV>(
        m, "CoordinationCV",
        "Smooth contact count for HarmonicBias on one rank. Use uint64 atoms.group_mask bits 1 and 2 "
        "and a NeighborList covering cutoff. Distances use run length units.")
        .def(nb::init<double, double>(), "switch_distance"_a, "cutoff"_a)
        .def_prop_ro("switch_distance", &CoordinationCV::switch_distance)
        .def_prop_ro("cutoff", &CoordinationCV::cutoff);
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
    auto harmonic = nb::class_<HarmonicBias, ATV::cpu::Component>(
        m, "HarmonicBias",
        "Own a copy of cv. Supply center or keyword bounds lower and/or upper. "
        "The energy is k/2 times the squared distance outside the allowed interval. "
        "Use finite positive k in run energy per squared CV unit. Torsion bounds use direct differences. "
        "Use angstroms for RMSD. Coordination requires a point center.");
    auto bind_window = [&harmonic]<class CV> {
        using Bound = std::optional<double>;
        if constexpr (std::is_same_v<CV, DihedralCV>)
        {
            harmonic.def(
                "__init__", &init_bias<HarmonicBias, CV, double, double, bool>, "cv"_a, "k"_a, "center"_a,
                nb::kw_only(), "periodic"_a = false,
                "Use periodic=True for the nearest difference from a finite center in radians, with ties at +pi.");
        }
        else
        {
            harmonic.def("__init__", &init_bias<HarmonicBias, CV, double, double>, "cv"_a, "k"_a, "center"_a);
        }
        harmonic.def("__init__", &init_bias<HarmonicBias, CV, double, Bound, Bound>, "cv"_a, "k"_a, nb::kw_only(),
                     "lower"_a = nb::none(), "upper"_a = nb::none());
    };
    bind_window.operator()<DistanceCV>();
    bind_window.operator()<AngleCV>();
    bind_window.operator()<DihedralCV>();
    bind_window.operator()<RmsdCV>();
    harmonic
        .def(nb::init<CoordinationCV, double, double>(), "cv"_a, "k"_a, "center"_a,
             "For coordination use dimensionless center and k in run energy units.")
        .def_prop_ro("cv", &HarmonicBias::cv, nb::rv_policy::copy, "Independent copy of the collective variable.")
        .def_prop_ro("k", &HarmonicBias::k, "Stiffness in run energy per squared CV unit.")
        .def_prop_ro("center", &HarmonicBias::center,
                     "Point target in CV units. Raises ValueError for an interval or wall.")
        .def_prop_ro("lower", &HarmonicBias::lower)
        .def_prop_ro("upper", &HarmonicBias::upper)
        .def_prop_ro("periodic", &HarmonicBias::periodic, "Whether torsion differences wrap.")
        .def("last_cv", &HarmonicBias::last_cv,
             "Return the last coordinate in length units, radians or dimensionless contacts.")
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
    nb::class_<Metadynamics, ATV::cpu::Component>(
        m, "Metadynamics",
        "Joint Gaussian bias for one live top-level, single-rank Verlet MD driver. Copy the ordered CVs. "
        "Use height in run energy, temperature in run units and sigma in matching lengths or radians. "
        "Use whole angstrom coordinates for RMSD. Torsion differences are unwrapped. Deposit on production "
        "calls 1 + pace, 1 + 2*pace, ... . Set bias_factor=1 for constant heights. Continue on the same "
        "Frame, probe with zero steps and start fresh on a new Frame.")
        .def(
            "__init__",
            [](Metadynamics* self, const nb::sequence& cvs, double height, std::vector<double> sigma,
               double temperature, double bias_factor, ATV::BigInt pace) {
                std::vector<std::unique_ptr<CollectiveVariable>> owned;
                owned.reserve(nb::len(cvs));
                for (nb::handle item : cvs)
                {
                    if (nb::isinstance<DistanceCV>(item))
                    {
                        owned.push_back(std::make_unique<DistanceCV>(nb::cast<const DistanceCV&>(item)));
                    }
                    else if (nb::isinstance<AngleCV>(item))
                    {
                        owned.push_back(std::make_unique<AngleCV>(nb::cast<const AngleCV&>(item)));
                    }
                    else if (nb::isinstance<DihedralCV>(item))
                    {
                        owned.push_back(std::make_unique<DihedralCV>(nb::cast<const DihedralCV&>(item)));
                    }
                    else if (nb::isinstance<RmsdCV>(item))
                    {
                        owned.push_back(std::make_unique<RmsdCV>(nb::cast<const RmsdCV&>(item)));
                    }
                    else
                    {
                        throw nb::type_error("Metadynamics: expected DistanceCV, AngleCV, DihedralCV or RmsdCV");
                    }
                }
                new (self) Metadynamics(std::move(owned), height, std::move(sigma), temperature, bias_factor, pace);
            },
            "cvs"_a, "height"_a, "sigma"_a, "temperature"_a, "bias_factor"_a = 10., "pace"_a = 10)
        .def_prop_ro(
            "cvs",
            [](const Metadynamics& bias) {
                nb::list result;
                for (std::size_t a = 0; a < bias.ndim(); ++a)
                    result.append(nb::cast(bias.cv(a), nb::rv_policy::copy));
                return result;
            },
            "Independent copies in coordinate order.")
        .def_prop_ro("height", &Metadynamics::height, "Initial height in run energy units.")
        .def_prop_ro("sigma", &Metadynamics::sigma, "Fixed widths in CV units.")
        .def_prop_ro("temperature", &Metadynamics::temperature, "Sampling temperature in run units.")
        .def_prop_ro("bias_factor", &Metadynamics::bias_factor, "Dimensionless tempering factor.")
        .def_prop_ro("pace", &Metadynamics::pace, "Production calls between deposits.")
        .def_prop_ro("ndim", &Metadynamics::ndim, "Number of coordinates per hill.")
        .def_prop_ro("device", [](const Metadynamics&) { return "cpu"; })
        .def("n_hills", &Metadynamics::n_hills, "Return the number of deposited hills.")
        .def(
            "centers",
            [](const Metadynamics& bias) {
                std::vector<std::vector<double>> result;
                result.reserve(bias.n_hills());
                const auto& centers = bias.centers();
                for (std::size_t i = 0; i < centers.size(); i += bias.ndim())
                    result.emplace_back(centers.data() + i, centers.data() + i + bias.ndim());
                return result;
            },
            "Copy one CV vector per hill in deposition order.")
        .def("heights", &Metadynamics::heights, "Copy deposited heights in run energy units.")
        .def("last_cv", &Metadynamics::last_cv, "Copy the last coordinate vector in CV units.")
        .def("last_bias_energy", &Metadynamics::last_bias_energy, "Return the updated bias in run energy units.");
    using History = MetadynamicsHistory1D;
    using Reference = std::tuple<std::string, double, double, double>;
    nb::class_<History>(m, "MetadynamicsHistory1D",
                        "Immutable ordered hills and production clock. Use run energy, temperature and CV units. "
                        "The optional LJ reference is (identity, mass_kg, length_m, energy_j).")
        .def(
            "__init__",
            [](History* self, std::vector<double> centers, std::vector<double> heights, double sigma, double height,
               double temperature, double bias_factor, int pace, ATV::BigInt calls, std::string kind,
               std::vector<TagInt> tags, std::string style, const std::optional<Reference>& reference, bool periodic) {
                std::optional<ATV::units::ReducedReference> ref;
                if (reference)
                {
                    const auto& [id, mass, length, energy] = *reference;
                    ref = ATV::units::ReducedReference{id, mass, length, energy};
                }
                new (self)
                    History(std::move(centers), std::move(heights), sigma, height, temperature, bias_factor, pace,
                            calls, std::move(kind), std::move(tags), std::move(style), std::move(ref), periodic);
            },
            "centers"_a, "heights"_a, "sigma"_a, "height"_a, "temperature"_a, "bias_factor"_a, "pace"_a,
            "production_calls"_a, "cv_kind"_a, "tags"_a, "units_style"_a, "reference"_a = nb::none(), nb::kw_only(),
            "periodic"_a = false)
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
        .def_prop_ro("periodic", &History::periodic, "Whether torsion differences wrap. Centers stay in [-pi, pi].")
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
        if constexpr (std::is_same_v<CV, DihedralCV>)
        {
            meta.def("__init__", &init_bias<Metadynamics1D, CV, double, double, double, double, int, bool>, "cv"_a,
                     "height"_a, "sigma"_a, "temperature"_a, "bias_factor"_a = 10.0, "pace"_a = 10, nb::kw_only(),
                     "periodic"_a = false,
                     "Use periodic=True for the nearest difference from each hill in radians, with ties at +pi. The "
                     "default is "
                     "direct subtraction.");
        }
        else
        {
            meta.def("__init__", &init_bias<Metadynamics1D, CV, double, double, double, double, int>, "cv"_a,
                     "height"_a, "sigma"_a, "temperature"_a, "bias_factor"_a = 10.0, "pace"_a = 10);
        }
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
             "Restore once on a fresh bias with matching parameters and periodicity. MD checks units at setup. The "
             "import stays pending until "
             "the first successful CV evaluation.")
        .def("n_hills", &Metadynamics1D::n_hills, "Return the number of hills including imported hills.")
        .def_prop_ro("periodic", &Metadynamics1D::periodic, "Whether torsion differences wrap.")
        .def("last_cv", &Metadynamics1D::last_cv, "Return the last coordinate in length units or radians.")
        .def("last_bias_energy", &Metadynamics1D::last_bias_energy,
             "Return the bias including any new hill in run energy units.")
        .def_prop_ro("device", [](const Metadynamics1D&) { return "cpu"; });
}
