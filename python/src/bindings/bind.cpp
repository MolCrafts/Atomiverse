/// @file python/src/bindings/bind.cpp
/// @brief Top-level extension module definition for _atomiverse.
///
/// Atomiverse binds the driver / component API only — never a Frame data
/// type. Simulation state crosses the boundary as a `molpy.Frame` (from
/// molpy's own `molpy._core` extension); each `run()` borrows it via a PyCapsule.
///
/// Per-domain init functions are compiled only when the matching
/// ATV_BUILD_* product module is ON (see cmake/AtvProductModules.cmake).

#ifdef ATV_HAS_PATH
#include "atomiverse/cpu/bias/harmonic_bias.h"
#endif
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/driver/driver_node.h"
#include "atomiverse/cpu/evaluate/single_point.h"
#include "atomiverse/cpu/frame/molpy_exchange.h"
#ifdef ATV_HAS_HF
#include "atomiverse/cpu/multiscale/qmmm_electrostatic.h"
#include "atomiverse/cpu/scf/krhf.h"
#include "atomiverse/cpu/scf/kuhf.h"
#endif
#if defined(ATV_HAS_HF) && defined(ATV_HAS_SEMIEMPIRICAL) && defined(ATV_HAS_POTENTIALS)
#include "atomiverse/cpu/multiscale/qmmm_mechanical.h"
#include "atomiverse/cpu/multiscale/qmmm_polarizable.h"
#endif
#if defined(ATV_HAS_SEMIEMPIRICAL) && defined(ATV_HAS_POTENTIALS)
#include "atomiverse/cpu/multiscale/qmmm_oniom.h"
#endif
#include "atomiverse/cpu/task/launcher_gate.h"
#include "atomiverse/cpu/units/frame.h"
#ifdef ATV_HAS_POTENTIALS
#include "atomiverse/cpu/longrange/ewald_columns.h"
#ifdef ATV_HAS_NEIGHBOR
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#endif
#ifdef ATV_HAS_MD
#include "atomiverse/cpu/dynamics/fix_efield.h"
#include "atomiverse/cpu/dynamics/fix_wall_harmonic.h"
#include "atomiverse/cpu/dynamics/fix_wall_lj.h"
#include "atomiverse/cpu/dynamics/fix_wall_morse.h"
#include "atomiverse/cpu/dynamics/fix_wall_region.h"
#include "atomiverse/cpu/electrodes/charging_work.h"
#endif
#ifdef ATV_HAS_KSPACE
#include "atomiverse/cpu/longrange/multilevel_summation.h"
#include "atomiverse/cpu/longrange/pme.h"
#include "atomiverse/cpu/longrange/pppm.h"
#endif
#include "atomiverse/cpu/longrange/ewald.h"
#include "atomiverse/cpu/task/internal/potential_builders.h"
#include "damped_coulomb_setters.h"
#include "endpoint_energies.h"
#include "potential_headers.h"
#include "radial_setters.h"
#include "torsion_setters.h"
#ifdef ATV_HAS_KSPACE
#include "lj_pme_params.h"
#endif
#endif
#include "atv_source_stamp.h"
#include "bind_modules.h"
#include "frame_guards.h"
#include "molpy_frame_bridge.h"
#include "units_binding.h"
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>

#include <algorithm>
#include <optional>
#ifdef ATV_HAS_SEMIEMPIRICAL
#include "atomiverse/cpu/semiempirical/am1.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "atomiverse/cpu/semiempirical/dftb3.h"
#include "atomiverse/cpu/semiempirical/gasteiger.h"
#include "atomiverse/cpu/semiempirical/mndo.h"
#include "atomiverse/cpu/semiempirical/pm3.h"
#include "atomiverse/cpu/semiempirical/rm1.h"
#endif

namespace nb = nanobind;

namespace
{

template <class T>
using MolpyColumn = nb::ndarray<nb::numpy, const T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

/// The columns of a molpy frame that a run reads in place, alive until their data has crossed into the Frame.
class MolpyColumns
{
  public:
    /// Fills `views` with the columns that `obj` has; its capsule `frame` was checked before.
    void borrow(const auto& frame, nb::handle obj, ATV::cpu::internal::AtomViews& views)
    {
        nb::object atoms = obj["atoms"];
        for (const char* key : {"x", "y", "z", "vx", "vy", "vz", "fx", "fy", "fz", "mass", "charge"})
            borrow_column(atoms, key, real_, views.real);
        for (const char* key : {"tag", "ix", "iy", "iz"})
            borrow_column(atoms, key, integer_, views.integer);
        if (!molrs::frame_has_block(frame, "bonds"))
            return;
        nb::object bonds = obj["bonds"];
        for (const char* key : {"atomi", "atomj", "type_id"})
            borrow_column(bonds, key, topology_, views.bonds);
    }

  private:
    template <class View>
    static void borrow_column(nb::object& block, const char* key, std::vector<View>& owners, auto& columns)
    {
        View view;
        if (nb::cast<bool>(block.attr("__contains__")(key)) && nb::try_cast(block[key], view, false))
        {
            columns.emplace(key, std::span(view.data(), view.size()));
            owners.push_back(std::move(view));
        }
    }

    std::vector<MolpyColumn<double>> real_;
    std::vector<MolpyColumn<std::int32_t>> integer_;
    std::vector<MolpyColumn<std::uint64_t>> topology_;
};

/// Marks the axes that a wall or a slab correction leaves without periodic images.
void set_open_axes(const auto& components, ATV::cpu::internal::AtomViews& views)
{
    views.open_axes[2] = std::ranges::any_of(components, is_slab_ewald);
#ifdef ATV_HAS_MD
    for (const auto* c : components)
        ConfiningWalls::open_axis(c, views.open_axes);
#endif
#ifdef ATV_HAS_KSPACE
    for (const auto* c : components)
    {
        const auto* mesh = dynamic_cast<const ATV::cpu::KSpacePPPM*>(c);
        if (mesh && mesh->slab_factor())
            views.open_axes[2] = true;
    }
#endif
}

} // namespace

// NOLINTNEXTLINE(misc-use-anonymous-namespace,cppcoreguidelines-pro-type-cstyle-cast,readability-function-cognitive-complexity): the macro of the binding library
NB_MODULE(_atomiverse, m)
{
    nb::class_<ATV::units::UnitSystem>(m, "_UnitSystem")
        .def_prop_ro("style", [](const ATV::units::UnitSystem& u) { return std::string(u.name()); })
        .def_prop_ro("boltzmann_constant", &ATV::units::UnitSystem::boltzmann_constant)
        .def_prop_ro("planck_constant", &ATV::units::UnitSystem::planck_constant)
        .def_prop_ro("coulomb_constant", &ATV::units::UnitSystem::coulomb_constant)
        .def("thermal_energy", &ATV::units::UnitSystem::thermal_energy, nb::arg("temperature"));
    m.def("_units_from_style", [](const std::string& style) { return ATV::units::from_style(style); });
    const auto reference = [](const std::optional<std::array<double, 3>>& values,
                              const std::string& identity) -> std::optional<ATV::units::ReducedReference> {
        if (!values)
            return {};
        ATV::units::ReducedReference ref{identity, (*values)[0], (*values)[1], (*values)[2]};
        ref.validate();
        return ref;
    };
    m.def(
        "_unit_scales",
        [reference](const std::string& source, const std::string& target,
                    const std::optional<std::array<double, 3>>& scales, const std::string& identity) {
            if (source != "electronic")
                (void)ATV::units::parse_style(source);
            if (target != "electronic")
                (void)ATV::units::parse_style(target);
            if (source == target)
                return std::array<double, 5>{1., 1., 1., 1., 1.};
            const auto ref = reference(scales, identity);
            const auto a = ATV::units::PhysicalUnits::from_style(source, ref);
            const auto b = ATV::units::PhysicalUnits::from_style(target, ref);
            using ATV::units::convert;
            return std::array<double, 5>{convert(1., a.energy(), b.energy()), convert(1., a.length(), b.length()),
                                         convert(1., a.charge(), b.charge()), convert(1., a.mass(), b.mass()),
                                         convert(1., a.time(), b.time())};
        },
        nb::arg("source"), nb::arg("target"), nb::arg("reference") = nb::none(), nb::arg("identity") = "");
    m.def(
        "_convert_frame_units",
        [reference](nb::handle obj, const std::string& target, const std::optional<std::array<double, 3>>& scales,
                    const std::string& identity) {
            auto frame = borrow_molpy_frame(obj);
            auto work = ATV::units::convert(ATV::cpu::from_molpy(*frame), target, reference(scales, identity));
            ATV::cpu::to_molpy(work, *frame, false);
        },
        nb::arg("frame"), nb::arg("target"), nb::arg("reference") = nb::none(), nb::arg("identity") = "");
    m.def("_validate_unit_reference", [reference](const std::optional<std::array<double, 3>>& scales,
                                                  const std::string& identity) { (void)reference(scales, identity); });

    m.def("_frame_run_style", [](nb::handle obj) {
        auto frame = borrow_molpy_frame(obj);
        const auto entry = molrs::frame_get_meta(*frame, "units_style");
        if (entry.dtype != molrs::MetaType::String)
            throw std::invalid_argument("units_style must be a string");
        std::string style(entry.string_value.data(), entry.string_value.size());
        if (style == "electronic")
            return std::string("metal");
        (void)ATV::units::parse_style(style);
        return style;
    });
    m.doc() = "Atomiverse: molecular simulation compute backend";
    // The source revision this extension was built from
    // (cmake/AtvSourceStamp.cmake): a 40-hex commit or "unknown", and
    // whether tracked files differed from it (None when unknown).
    m.attr("__git_commit__") = ATV_SOURCE_COMMIT;
    if (ATV_SOURCE_DIRTY < 0)
    {
        m.attr("__git_dirty__") = nb::none();
    }
    else
    {
        m.attr("__git_dirty__") = nb::bool_(ATV_SOURCE_DIRTY == 1);
    }
    // NOLINTNEXTLINE(bugprone-unused-raii): the constructor registers the class
    nb::class_<ATV::cpu::Component>(m, "_Component");
#ifdef ATV_HAS_PATH
    bind_bias(m);
#endif
    // NOLINTNEXTLINE(bugprone-unused-raii): the constructor registers the class
    nb::class_<ATV::cpu::DriverNode>(m, "_DriverNode");
    m.def("_single_point_component", [](nb::handle frame_obj, ATV::cpu::Component& evaluator) {
        if (ATV::cpu::task::LauncherGate{}.active())
        {
            throw std::runtime_error("this evaluator has no MPI single-point task payload; "
                                     "run without the launcher");
        }
        auto frame = borrow_molpy_frame(frame_obj);
        auto work = ATV::cpu::from_molpy(*frame);
        {
            nb::gil_scoped_release release;
            ATV::cpu::single_point(work, evaluator);
        }
        ATV::cpu::to_molpy(work, *frame);
    });

#ifdef ATV_HAS_SEMIEMPIRICAL
    m.def("_gas_type_id", &ATV::cpu::semiempirical::GasteigerCharges::type_id);
#endif
    // NOLINTNEXTLINE(bugprone-exception-escape): moving a driver may throw, and nothing moves a handle
    struct EvaluateHandle
    {
        bool qm_mask = false;
#if defined(ATV_HAS_SEMIEMPIRICAL) && defined(ATV_HAS_POTENTIALS)
        const ATV::cpu::QmmmOniom* oniom = nullptr;
#endif
        bool requires_charge = false;
        bool requires_type = false;
        bool water_tags = false;
#ifdef ATV_HAS_POTENTIALS
        std::vector<ATV::cpu::task::BondHarmonicParams> springs;
        double energy_a = 0;
        ATV::python::SoftTerms soft_terms;
        // The driver owns its LJ copies. Any scaled term needs the shells
        // even if another registration uses unit weights.
        std::optional<ATV::cpu::internal::SpecialList> lj_special;
#endif
#ifdef ATV_HAS_MD
        bool charging_work = false;
#endif
        ATV::cpu::internal::GeometryStorage geometry;
        ATV::cpu::internal::EvaluationIndex previous_index;
        ATV::cpu::Evaluate driver;
    };
#ifdef ATV_HAS_EVALUATE
    m.attr("_has_evaluate") = true;
#endif
    nb::class_<EvaluateHandle> evaluate(m, "_Evaluate");
    ATV::python::bind_units(
        evaluate, [](EvaluateHandle& d) -> ATV::cpu::Evaluate& { return d.driver; },
        [](const EvaluateHandle&, const char*) {});
    evaluate
        .def(nb::init<>())
#ifdef ATV_HAS_SEMIEMPIRICAL
        .def("set_gasteiger",
             [](EvaluateHandle& self) { self.driver.set_evaluator(ATV::cpu::semiempirical::GasteigerCharges{}); })
        .def(
            "set_evaluator",
            [](EvaluateHandle& self, ATV::cpu::semiempirical::AM1& method) { self.driver.set_evaluator_ref(method); },
            nb::arg("method"), nb::keep_alive<1, 2>())
        .def(
            "set_evaluator",
            [](EvaluateHandle& self, ATV::cpu::semiempirical::RM1& method) { self.driver.set_evaluator_ref(method); },
            nb::arg("method"), nb::keep_alive<1, 2>())
        .def(
            "set_evaluator",
            [](EvaluateHandle& self, ATV::cpu::semiempirical::MNDO& method) { self.driver.set_evaluator_ref(method); },
            nb::arg("method"), nb::keep_alive<1, 2>())
        .def(
            "set_evaluator",
            [](EvaluateHandle& self, ATV::cpu::semiempirical::PM3& method) { self.driver.set_evaluator_ref(method); },
            nb::arg("method"), nb::keep_alive<1, 2>())
        .def(
            "set_evaluator",
            [](EvaluateHandle& self, ATV::cpu::semiempirical::DFTB2& method) { self.driver.set_evaluator_ref(method); },
            nb::arg("method"), nb::keep_alive<1, 2>())
        .def(
            "set_evaluator",
            [](EvaluateHandle& self, ATV::cpu::semiempirical::DFTB3& method) { self.driver.set_evaluator_ref(method); },
            nb::arg("method"), nb::keep_alive<1, 2>())
#endif
#ifdef ATV_HAS_POTENTIALS
        .def(
            "set_evaluator",
            [](EvaluateHandle& self, ATV::cpu::AsphericalIon& method) { self.driver.set_evaluator_ref(method); },
            nb::arg("method"), nb::keep_alive<1, 2>())
        .def(
            "set_evaluator",
            [](EvaluateHandle& self, ATV::cpu::StillingerWeber& method) { self.driver.set_evaluator_ref(method); },
            nb::arg("method"), nb::keep_alive<1, 2>())
        .def(
            "set_evaluator", [](EvaluateHandle& self, ATV::cpu::ADP& method) { self.driver.set_evaluator_ref(method); },
            nb::arg("method"), nb::keep_alive<1, 2>())
        .def(
            "set_evaluator", [](EvaluateHandle& self, ATV::cpu::EAM& method) { self.driver.set_evaluator_ref(method); },
            nb::arg("method"), nb::keep_alive<1, 2>())
        .def(
            "set_evaluator",
            [](EvaluateHandle& self, ATV::cpu::AGNI& method) { self.driver.set_evaluator_ref(method); },
            nb::arg("method"), nb::keep_alive<1, 2>())
        .def(
            "set_evaluator",
            [](EvaluateHandle& self, ATV::cpu::DispersionD3& method) { self.driver.set_evaluator_ref(method); },
            nb::arg("method"), nb::keep_alive<1, 2>())
        .def(
            "set_evaluator",
            [](EvaluateHandle& self, ATV::cpu::ReaxFFBonds& method) { self.driver.set_evaluator_ref(method); },
            nb::arg("method"), nb::keep_alive<1, 2>())
        .def(
            "set_evaluator",
            [](EvaluateHandle& self, ATV::cpu::REBO& method) { self.driver.set_evaluator_ref(method); },
            nb::arg("method"), nb::keep_alive<1, 2>())
        .def(
            "set_evaluator",
            [](EvaluateHandle& self, ATV::cpu::Tersoff& method) { self.driver.set_evaluator_ref(method); },
            nb::arg("method"), nb::keep_alive<1, 2>())
        .def(
            "set_evaluator", [](EvaluateHandle& self, ATV::cpu::UF3& method) { self.driver.set_evaluator_ref(method); },
            nb::arg("method"), nb::keep_alive<1, 2>())
        .def(
            "set_evaluator",
            [](EvaluateHandle& self, ATV::cpu::PimInducedDipole& method) {
                self.driver.set_evaluator_ref(method);
                self.requires_charge = true;
            },
            nb::arg("method"), nb::keep_alive<1, 2>())
        .def(
            "set_evaluator",
            [](EvaluateHandle& self, ATV::cpu::PbMolecular& method) {
                self.driver.set_evaluator_ref(method);
                self.requires_charge = true;
                self.requires_type = true;
            },
            nb::arg("method"), nb::keep_alive<1, 2>())
        .def(
            "set_evaluator",
            [](EvaluateHandle& self, ATV::cpu::ThreeBodyTable& method) { self.driver.set_evaluator_ref(method); },
            nb::arg("method"), nb::keep_alive<1, 2>())
        .def(
            "set_evaluator",
            [](EvaluateHandle& self, ATV::cpu::PbSphere& method) {
                self.driver.set_evaluator_ref(method);
                self.requires_charge = true;
            },
            nb::arg("method"), nb::keep_alive<1, 2>())
        .def(
            "set_evaluator",
            [](EvaluateHandle& self, ATV::cpu::GbHct& method) {
                self.driver.set_evaluator_ref(method);
                self.requires_charge = true;
            },
            nb::arg("method"), nb::keep_alive<1, 2>())
        .def(
            "set_evaluator",
            [](EvaluateHandle& self, ATV::cpu::GbN& method) {
                self.driver.set_evaluator_ref(method);
                self.requires_charge = true;
            },
            nb::arg("method"), nb::keep_alive<1, 2>())
        .def(
            "set_evaluator",
            [](EvaluateHandle& self, ATV::cpu::GbN2& method) {
                self.driver.set_evaluator_ref(method);
                self.requires_charge = true;
            },
            nb::arg("method"), nb::keep_alive<1, 2>())
        .def(
            "set_evaluator",
            [](EvaluateHandle& self, ATV::cpu::GbObc1& method) {
                self.driver.set_evaluator_ref(method);
                self.requires_charge = true;
            },
            nb::arg("method"), nb::keep_alive<1, 2>())
        .def(
            "set_evaluator",
            [](EvaluateHandle& self, ATV::cpu::GbObc2& method) {
                self.driver.set_evaluator_ref(method);
                self.requires_charge = true;
            },
            nb::arg("method"), nb::keep_alive<1, 2>())
        .def(
            "set_evaluator",
            [](EvaluateHandle& self, const ATV::cpu::PairGaussianCoul& method) {
                self.driver.set_evaluator(
                    ATV::cpu::PairGaussianCoul{method.pair_cutoff(), method.eta_by_type(), method.include_self()});
                self.requires_charge = true;
            },
            nb::arg("method"))
#endif
#ifdef ATV_HAS_HF
        // DriverNode is a secondary base. Let C++ adjust the concrete method pointer.
        .def(
            "set_evaluator",
            [](EvaluateHandle& self, ATV::cpu::scf::KRHF& method) { self.driver.set_evaluator_ref(method); },
            nb::arg("method"), nb::keep_alive<1, 2>())
        .def(
            "set_evaluator",
            [](EvaluateHandle& self, ATV::cpu::scf::KUHF& method) { self.driver.set_evaluator_ref(method); },
            nb::arg("method"), nb::keep_alive<1, 2>())
        .def(
            "set_rhf_multipoles",
            [](EvaluateHandle& self, ATV::cpu::DriverNode& method) { mount_rhf_multipoles(self.driver, method); },
            nb::arg("method"), nb::keep_alive<1, 2>())
#endif
        .def(
            "set_evaluator",
            [](EvaluateHandle& self, ATV::cpu::DriverNode& method) { self.driver.set_evaluator_ref(method); },
            nb::arg("method"), nb::keep_alive<1, 2>())
        .def(
            "set_evaluator",
            [](EvaluateHandle& self, ATV::cpu::Component& method) {
                self.driver.set_evaluator_ref(method);
#ifdef ATV_HAS_HF
                if (dynamic_cast<ATV::cpu::QmmmElectrostatic*>(&method))
                {
                    self.qm_mask = true;
                    self.requires_charge = true;
                }
#endif
#if defined(ATV_HAS_HF) && defined(ATV_HAS_SEMIEMPIRICAL) && defined(ATV_HAS_POTENTIALS)
                if (dynamic_cast<ATV::cpu::QmmmMechanical*>(&method) ||
                    dynamic_cast<ATV::cpu::QmmmPolarizable*>(&method))
                {
                    self.qm_mask = true;
                    self.requires_charge = true;
                }
#endif
#if defined(ATV_HAS_SEMIEMPIRICAL) && defined(ATV_HAS_POTENTIALS)
                if (auto* term = dynamic_cast<ATV::cpu::QmmmOniom*>(&method))
                {
                    self.qm_mask = true;
                    self.oniom = term;
                    self.requires_charge |= term->with_coulomb();
                }
#endif
            },
            nb::arg("method"), nb::keep_alive<1, 2>())
        .def("build", [](EvaluateHandle& self) { self.driver.build(); })
        .def("_invalidate_results",
             [](EvaluateHandle& self) {
                 ATV::cpu::internal::FrameEvaluation<ATV::cpu::Evaluate>::invalidate(self.driver);
             })
        .def(
            "run",
            [](EvaluateHandle& self, nb::handle obj) {
                const ATV::cpu::internal::FrameEvaluation evaluation(self.driver);
#ifdef ATV_HAS_POTENTIALS
                ATV::python::SoftRun soft_run(self.soft_terms);
#endif
                if (ATV::cpu::task::LauncherGate{}.active())
                    throw std::runtime_error("Evaluate has no MPI task payload; run locally");
                auto frame = borrow_molpy_frame(obj);
#ifdef ATV_HAS_POTENTIALS
#ifdef ATV_HAS_MD
                if (self.charging_work)
                    require_charging_work_inputs(*frame, self.driver.units().name());
#endif
#endif
                if (self.water_tags)
                    require_water_tags(*frame);
                if (self.requires_type && !has_molpy_column(*frame, "atoms", "type_id"))
                    throw nb::value_error("PbMolecular requires atoms.type_id");
                if (self.requires_charge && !has_molpy_column(*frame, "atoms", "charge"))
                {
                    throw std::runtime_error("Coulomb evaluation requires a "
                                             "charge column in frame['atoms']");
                }
                MolpyColumns columns;
                ATV::cpu::internal::AtomViews views;
#if defined(ATV_HAS_SEMIEMPIRICAL) && defined(ATV_HAS_POTENTIALS)
                views.qm_intermediate = self.oniom && self.oniom->has_middle_evaluators();
#endif
                if (self.qm_mask)
                {
                    for (const char* field : {"type_id", "atomic_number"})
                    {
                        if (!has_molpy_column(*frame, "atoms", field))
                            throw std::runtime_error(std::string("QM/MM requires atoms.") + field);
                    }
                }
                if (self.qm_mask || (molrs::frame_has_block(*frame, "atoms") &&
                                     obj.type().is(nb::module_::import_("molpy").attr("Frame"))))
                    columns.borrow(*frame, obj, views);
                using ATV::cpu::internal::SpecialList;
                auto special = SpecialList::build;
                const auto components = self.driver.plan().components();
                set_open_axes(components, views);
                views.defer_tag_index = std::ranges::none_of(
                    components, [](const ATV::cpu::Component* c) { return c->requires_tag_index(); });
#if defined(ATV_HAS_POTENTIALS) || (defined(ATV_HAS_PATH) && !defined(ATV_HAS_MPI))
                const auto standard_stage = [](const ATV::cpu::Component* c) {
                    using namespace ATV::cpu;
                    return dynamic_cast<const ZeroForces*>(c) || dynamic_cast<const ZeroEnergy*>(c) ||
                           dynamic_cast<const ZeroStress*>(c) || dynamic_cast<const md::mpi::Reduce*>(c);
                };
#endif
#ifdef ATV_HAS_POTENTIALS
                views.open_solute = std::ranges::any_of(components, [](const ATV::cpu::Component* c) {
#ifdef ATV_HAS_KSPACE
                    if (dynamic_cast<const ATV::cpu::MultilevelSummation*>(c))
                        return true;
#endif
                    const auto* gb = dynamic_cast<const ATV::cpu::GbN2*>(c);
                    return gb && gb->mode() != ATV::cpu::GbN2::Mode::CutoffPeriodic;
                });
#ifdef ATV_HAS_NEIGHBOR
                // A single pass cannot amortize sorting and restoring molpy
                // rows. Born radii carry their spatial order in radius_tags.
                const bool spatial = std::ranges::any_of(components, [](const ATV::cpu::Component* c) {
                    return dynamic_cast<const ATV::cpu::GbHct*>(c) || dynamic_cast<const ATV::cpu::GbN*>(c) ||
                           dynamic_cast<const ATV::cpu::GbN2*>(c) || dynamic_cast<const ATV::cpu::GbObc1*>(c) ||
                           dynamic_cast<const ATV::cpu::GbObc2*>(c);
                });
                for (auto* c : components)
                {
                    if (auto* list = dynamic_cast<ATV::cpu::NeighborList<>*>(c))
                        list->set_atom_sort(1, std::nullopt, spatial);
                }
#endif
                // Bond and angle terms consume topology directly. Keep
                // exclusion shells for every unrecognized component,
                // including torsions that evaluate 1-4 interactions.
                if (!components.empty() && std::ranges::all_of(components, [&](const ATV::cpu::Component* c) {
                        using namespace ATV::cpu;
                        return dynamic_cast<const Bond*>(c) || dynamic_cast<const BondMorse*>(c) ||
                               dynamic_cast<const BondTable*>(c) || dynamic_cast<const Angle*>(c) ||
                               dynamic_cast<const AngleSDK*>(c) || dynamic_cast<const AngleTable*>(c) ||
                               (self.lj_special == SpecialList::omit && dynamic_cast<const PairLJCut*>(c)) ||
                               c->as_neighbor_provider() || standard_stage(c);
                    }))
                    special = SpecialList::omit;
#ifndef ATV_HAS_MPI
                views.direct_bonded =
                    !self.lj_special && special == SpecialList::omit && std::is_same_v<ATV::StorageReal, double>;
#endif
#endif
#if defined(ATV_HAS_PATH) && !defined(ATV_HAS_MPI)
                // Only built-in Python harmonic windows consume geometry
                // and tags alone. Recheck the plan after each registration.
                if (std::is_same_v<ATV::StorageReal, double> && !components.empty() &&
                    std::ranges::all_of(components, [&](const ATV::cpu::Component* c) {
                        using namespace ATV::cpu;
                        return dynamic_cast<const bias::HarmonicBias*>(c) ||
                               dynamic_cast<const bias::HarmonicWindows*>(c) || standard_stage(c);
                    }))
                {
                    special = SpecialList::omit;
                    views.direct_bonded = true;
                    views.storage = &self.geometry;
                }
#endif
                ATV::cpu::internal::evaluate_molpy(
                    *frame, self.driver.units().name(),
                    [&](ATV::cpu::Frame& work) {
                        nb::gil_scoped_release release;
                        self.driver.run(work);
                    },
                    self.qm_mask, views, &self.previous_index, special);
#ifdef ATV_HAS_POTENTIALS
                soft_run.success = true;
#endif
            },
            nb::arg("frame").none());

    // Force-field parameter types first: every driver binding takes them.
#ifdef ATV_HAS_POTENTIALS
    bind_potentials(m);
    nb::list ewald_columns;
    for (const auto& key : ATV::cpu::kAtomEwald)
        ewald_columns.append(key.key);
    m.attr("_ewald_columns") = nb::tuple(ewald_columns);
    ATV::python::bind_endpoint_energies<ATV::cpu::internal::HarmonicEndpointWork>(m, evaluate,
                                                                                  "_CpuHarmonicEndpointWork");
    // Local FEP only. Equal-order operations retain registration order, so
    // both pairs see the same neighbor rows and only B reaches the Frame.
    evaluate
        .def("_separate_endpoints",
             [](EvaluateHandle& self) {
                 struct EndpointEnergy final : ATV::cpu::Component
                 {
                     double& energy;
                     explicit EndpointEnergy(double& value) : energy(value) {}
                     [[nodiscard]] std::string name() const override { return "endpoint_energy"; }
                     void launch(const ATV::cpu::LaunchContext& ctx) override
                     {
                         energy = ctx.frame.meta.get(ATV::kEnergy);
                     }
                 };
                 auto slot = self.driver.on(ATV::evaluate::Phase::evaluate);
                 slot.add(EndpointEnergy{self.energy_a}, 0);
                 slot.add(ATV::cpu::ZeroForces{}, 0);
                 slot.add(ATV::cpu::ZeroEnergy{}, 0);
                 slot.add(ATV::cpu::ZeroStress{}, 0);
             })
        .def_ro("_energy_a", &EvaluateHandle::energy_a);
    auto install = [](EvaluateHandle& self, auto pair) { self.driver.set_evaluator(std::move(pair)); };
    ATV::python::bind_damped_pairs<true>(evaluate);
    ATV::python::bind_torsions<ATV::cpu::DihedralCharmm, ATV::cpu::DihedralFourier, ATV::cpu::ImproperCvff,
                               ATV::cpu::ImproperHarmonic>(evaluate, install);
    ATV::python::bind_radial_pairs<ATV::cpu::PairWCA, ATV::cpu::PairYukawa, ATV::cpu::PairBuck, ATV::cpu::PairMorse,
                                   ATV::cpu::PairDpd>(evaluate, install);
    ATV::python::bind_soft_pairs<ATV::cpu::PairLJSoft, ATV::cpu::PairCoulSoft>(
        evaluate, [](EvaluateHandle& self, auto& pair, bool coulomb) {
            self.driver.set_evaluator_ref(pair);
            self.requires_charge |= coulomb;
        });
    evaluate.def(
        "set_evaluator",
        [](EvaluateHandle& self, ATV::cpu::PairLJPirani& pair) { self.driver.set_evaluator_ref(pair); },
        nb::arg("evaluator"), nb::keep_alive<1, 2>());
    evaluate.def(
        "set_evaluator", [](EvaluateHandle& self, ATV::cpu::PairMieCut& pair) { self.driver.set_evaluator_ref(pair); },
        nb::arg("evaluator"), nb::keep_alive<1, 2>());
    evaluate.def(
        "set_evaluator", [](EvaluateHandle& self, ATV::cpu::PairZBL& pair) { self.driver.set_evaluator_ref(pair); },
        nb::arg("evaluator"), nb::keep_alive<1, 2>());
    evaluate.def(
        "set_evaluator", [](EvaluateHandle& self, ATV::cpu::PairSDK& pair) { self.driver.set_evaluator_ref(pair); },
        nb::arg("evaluator"), nb::keep_alive<1, 2>());
    evaluate.def(
        "set_evaluator",
        [](EvaluateHandle& self, ATV::cpu::PairBuffered147& pair) { self.driver.set_evaluator_ref(pair); },
        nb::arg("evaluator"), nb::keep_alive<1, 2>());
    evaluate.def(
        "set_evaluator",
        [](EvaluateHandle& self, ATV::cpu::PairE3B& pair) {
            self.driver.set_evaluator_ref(pair);
            self.water_tags = true;
        },
        nb::arg("evaluator"), nb::keep_alive<1, 2>());
    evaluate.def(
        "set_evaluator",
        [](EvaluateHandle& self, ATV::cpu::PairLJCutTip4pCut& pair) {
            self.driver.set_evaluator_ref(pair);
            self.requires_charge = true;
        },
        nb::arg("evaluator"), nb::keep_alive<1, 2>());
    evaluate.def(
        "set_evaluator",
        [](EvaluateHandle& self, ATV::cpu::PairLJDipoleCut& pair) {
            self.driver.set_evaluator_ref(pair);
            self.requires_charge = true;
        },
        nb::arg("evaluator"), nb::keep_alive<1, 2>());
    evaluate.def(
        "set_evaluator",
        [](EvaluateHandle& self, ATV::cpu::PairLJSFDipoleSF& pair) {
            self.driver.set_evaluator_ref(pair);
            self.requires_charge = true;
        },
        nb::arg("evaluator"), nb::keep_alive<1, 2>());
    evaluate.def(
        "set_evaluator",
        [](EvaluateHandle& self, ATV::cpu::PairLJCutTip4pLong& pair) {
            self.driver.set_evaluator_ref(pair);
            self.requires_charge = true;
        },
        nb::arg("evaluator"), nb::keep_alive<1, 2>());
#ifdef ATV_HAS_KSPACE
    evaluate.def(
        "set_evaluator",
        [](EvaluateHandle& self, ATV::cpu::MultilevelSummation& pair) {
            self.driver.set_evaluator_ref(pair);
            self.requires_charge = true;
        },
        nb::arg("evaluator"), nb::keep_alive<1, 2>());
    evaluate.def(
        "set_evaluator",
        [](EvaluateHandle& self, ATV::cpu::KSpacePPPM& pair) {
            self.driver.set_evaluator_ref(pair);
            self.requires_charge = true;
        },
        nb::arg("evaluator"), nb::keep_alive<1, 2>());
#endif
    evaluate.def(
        "set_evaluator",
        [](EvaluateHandle& self, const ATV::cpu::task::PairLJCutParams& p) {
            self.driver.set_evaluator(ATV::cpu::task::internal::make_pair_lj_cut(p));
            using ATV::cpu::internal::SpecialList;
            if (p.s12 != 1 || p.s13 != 1 || p.s14 != 1)
            {
                self.lj_special = SpecialList::build;
            }
            else if (!self.lj_special)
            {
                self.lj_special = SpecialList::omit;
            }
        },
        nb::arg("evaluator"));
    evaluate.def(
        "set_evaluator",
        [](EvaluateHandle& self, const ATV::cpu::task::PairCoulCutParams& p) {
            self.driver.set_evaluator(ATV::cpu::task::internal::make_pair_coul_cut(p));
        },
        nb::arg("evaluator"));
    evaluate.def(
        "set_evaluator",
        [](EvaluateHandle& self, const ATV::cpu::task::CoulLongParams& p) {
            self.driver.set_evaluator(ATV::cpu::task::internal::make_coul_long(p));
        },
        nb::arg("evaluator"));
    evaluate.def(
        "set_observer",
        [](EvaluateHandle& self, ATV::cpu::EwaldGroupGroup& observer) {
            self.driver.set_observer_ref(observer);
            self.requires_charge = true;
        },
        nb::arg("observer"), nb::keep_alive<1, 2>());
    evaluate.def(
        "set_evaluator",
        [](EvaluateHandle& self, ATV::cpu::Ewald2D& slab) {
            self.driver.set_evaluator_ref(slab);
            self.requires_charge = true;
        },
        nb::arg("evaluator"), nb::keep_alive<1, 2>());
    evaluate.def(
        "set_evaluator",
        [](EvaluateHandle& self, ATV::cpu::PeriodicFMM& fmm) {
            self.driver.set_evaluator_ref(fmm);
            self.requires_charge = true;
        },
        nb::arg("evaluator"), nb::keep_alive<1, 2>());
    evaluate.def(
        "set_evaluator",
        [](EvaluateHandle& self, const ATV::cpu::task::KSpaceEwaldParams& p, bool per_atom) {
            ATV::cpu::KSpaceEwald ewald{p.alpha, p.accuracy, per_atom};
            ewald.set_slab_factor(p.slab_factor);
            self.driver.set_evaluator(std::move(ewald));
            self.requires_charge = true;
        },
        nb::arg("evaluator"), nb::kw_only(), nb::arg("per_atom") = false);
    evaluate.def(
        "set_evaluator",
        [](EvaluateHandle& self, const ATV::cpu::task::BondFeneParams& p) {
            self.driver.set_evaluator(ATV::cpu::BondFene{p.K, p.R0});
        },
        nb::arg("evaluator"));
    evaluate.def(
        "set_evaluator",
        [](EvaluateHandle& self, const ATV::cpu::task::PairBornParams& p) {
            self.driver.set_evaluator(ATV::cpu::task::internal::make_pair_born(p));
        },
        nb::arg("evaluator"));
    evaluate.def(
        "set_evaluator",
        [](EvaluateHandle& self, const ATV::cpu::task::PairLJCutCoulLongParams& p) {
            self.driver.set_evaluator(ATV::cpu::task::internal::make_pair_lj_cut_coul_long(p));
        },
        nb::arg("evaluator"));
    evaluate.def(
        "set_evaluator",
        [](EvaluateHandle& self, const ATV::cpu::task::BondHarmonicParams& p) {
            self.driver.set_evaluator(ATV::cpu::BondHarmonic{p.K, p.r0});
            self.springs.push_back(p);
        },
        nb::arg("evaluator"));
    evaluate.def(
        "set_evaluator",
        [](EvaluateHandle& self, const ATV::cpu::task::AngleHarmonicParams& p) {
            self.driver.set_evaluator(ATV::cpu::AngleHarmonic{p.K, p.theta0});
        },
        nb::arg("evaluator"));
    evaluate.def(
        "set_evaluator",
        [](EvaluateHandle& self, const ATV::cpu::task::AngleCosineParams& p) {
            self.driver.set_evaluator(ATV::cpu::AngleCosine{p.K});
        },
        nb::arg("evaluator"));
    evaluate.def(
        "set_evaluator",
        [](EvaluateHandle& self, const ATV::cpu::task::DihedralMultiHarmonicParams& p) {
            self.driver.set_evaluator(ATV::cpu::DihedralMultiHarmonic{p.Cn});
        },
        nb::arg("evaluator"));
#ifdef ATV_HAS_KSPACE
    evaluate.def(
        "set_evaluator",
        [](EvaluateHandle& self, const ATV::python::LJPMEParams& p) { self.driver.set_evaluator(p.component()); },
        nb::arg("evaluator"));
    evaluate.def(
        "set_evaluator",
        [](EvaluateHandle& self, const ATV::cpu::task::KSpacePmeParams& p) {
            self.driver.set_evaluator(ATV::cpu::KSpacePME{p.alpha, p.grid_spacing, p.order});
        },
        nb::arg("evaluator"));
    evaluate.def(
        "set_evaluator",
        [](EvaluateHandle& self, const ATV::cpu::task::KSpacePppmParams& p) {
            self.driver.set_evaluator(p.component<ATV::cpu::KSpacePPPM>());
        },
        nb::arg("evaluator"));
#endif
#ifdef ATV_HAS_NEIGHBOR
    evaluate.def(
        "set_neighbor",
        [](EvaluateHandle& self, const ATV::cpu::task::NeighborListParams& p) {
            self.driver.set_neighbor(ATV::cpu::NeighborList<>{p.cutoff, p.skin});
        },
        nb::arg("comp"));
#endif
#endif
#ifdef ATV_HAS_MD
    bind_md(m);
    auto bind_wall = [&]<typename Wall> {
        evaluate.def(
            "set_evaluator", [](EvaluateHandle& self, Wall& wall) { self.driver.set_evaluator_ref(wall); },
            nb::arg("wall"), nb::keep_alive<1, 2>());
    };
    bind_wall.operator()<ATV::cpu::md::FixWallHarmonic>();
    bind_wall.operator()<ATV::cpu::md::FixWallLJ93>();
    bind_wall.operator()<ATV::cpu::md::FixWallLJ126>();
    bind_wall.operator()<ATV::cpu::md::FixWallMorse>();
    bind_wall.operator()<ATV::cpu::md::FixWallRegion>();
#ifdef ATV_HAS_PATH
    bind_hremd(m);
    bind_rest2(m);
    bind_remd(m);
    bind_pimd(m);
    bind_rpmd(m);
#endif
    evaluate.def(
        "set_evaluator",
        [](EvaluateHandle& self, ATV::cpu::electrodes::ChargingWork& work) {
            self.driver.set_evaluator_ref(work);
            self.charging_work = true;
            self.requires_charge = true;
        },
        nb::arg("evaluator"), nb::keep_alive<1, 2>());
    evaluate.def(
        "set_evaluator",
        [](EvaluateHandle& self, const ATV::cpu::task::FixEfieldParams& p) {
            self.driver.set_evaluator(ATV::cpu::md::FixEfield{p.Ex, p.Ey, p.Ez});
        },
        nb::arg("evaluator"));
#endif
#ifdef ATV_HAS_MC
    bind_mc(m);
#endif
#ifdef ATV_HAS_MINIMIZER
    bind_minimizer(m);
#endif
#ifdef ATV_HAS_PATH
    bind_path(m);
#endif
#ifdef ATV_HAS_VIB
    bind_vib(m);
#endif
#ifdef ATV_HAS_FEM
    bind_fem(m);
#endif
#if defined(ATV_HAS_HF) || defined(ATV_HAS_PW)
    bind_xc(m);
#endif
#ifdef ATV_HAS_GPW
    bind_gpw(m);
#endif
#if defined(ATV_HAS_FEM) && defined(ATV_HAS_MD)
    bind_continuum(m);
#endif
#ifdef ATV_HAS_PW
    bind_pw(m);
#ifdef ATV_HAS_CUDA
    bind_cuda_xc(m);
#endif
#endif
#ifdef ATV_HAS_SEMIEMPIRICAL
    bind_semiempirical(m);
#endif
#ifdef ATV_HAS_HF
    bind_scf(m);
#ifdef ATV_HAS_CUDA
    bind_cuda_scf(m);
#endif
#endif
// After every method it can mount.
#if defined(ATV_HAS_CUDA) && (defined(ATV_HAS_SEMIEMPIRICAL) || defined(ATV_HAS_MD) || defined(ATV_HAS_MINIMIZER) ||   \
                              (defined(ATV_HAS_POTENTIALS) && defined(ATV_HAS_EVALUATE)))
    bind_cuda(m);
#endif
}
