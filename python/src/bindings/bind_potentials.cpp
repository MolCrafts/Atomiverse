/// @file python/src/bindings/bind_potentials.cpp
/// @brief Real-space force-field and neighbor-list parameter types.
///
/// The pair, bonded and Coulomb styles (plus `NeighborList`) are bound as
/// their `cpu::task` wire mirrors: a Python object is a typed parameter set
/// that a driver facade hands to its `set_evaluator_*` / `set_neighbor`
/// setter. Every force-consuming driver (MD, Minimize, MC) shares these
/// types, so they register under `ATV_BUILD_POTENTIALS` rather than inside
/// one driver's binding — a minimize-only extension carries them too.

#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "atomiverse/core/internal/lj_force_switch.h"
#include "atomiverse/core/internal/lj_potential_switch.h"
#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/longrange/ewald.h"
#include "atomiverse/cpu/potentials/tersoff_modified.h"
#include "atomiverse/cpu/task/task_spec.h"
#include "bind_modules.h"
#include "damped_coulomb_setters.h"
#include "frame_guards.h"
#include "molpy_frame_bridge.h"
#include "obc_bindings.h"
#include "potential_headers.h"
#include "radial_setters.h"
#include "result_array.h"
#include "torsion_setters.h"
#include "units_binding.h"
#ifdef ATV_HAS_CLASS2
#include "atomiverse/cpu/potentials/class2/angle_class2.h"
#include "atomiverse/cpu/potentials/class2/bond_class2.h"
#include "atomiverse/cpu/potentials/class2/dihedral_class2.h"
#include "atomiverse/cpu/potentials/class2/improper_class2.h"
#include "atomiverse/cpu/potentials/class2/pair_lj_class2_coul_long.h"
#include "atomiverse/cpu/potentials/class2/pair_lj_class2_soft.h"
#endif
#ifdef ATV_HAS_KSPACE
#include "atomiverse/core/pppm_accuracy.h"
#include "atomiverse/cpu/longrange/multilevel_summation.h"
#include "atomiverse/cpu/longrange/pppm.h"
#include "lj_pme_params.h"
#endif

namespace nb = nanobind;
using namespace ATV;

namespace
{
using Weights = std::array<double, 3>;
using Samples = std::vector<std::vector<double>>;
using Slopes = std::vector<std::optional<std::array<double, 2>>>;

constexpr std::array<std::string_view, 3> kLJMixNames{"arithmetic", "geometric", "sixthpower"};

LJCutMix lj_mix(const std::vector<LJTypeCoeff>& rows, std::string_view name)
{
    if (rows.empty())
        throw nb::value_error("LJ mixing needs at least one coefficient row");
    const auto* const rule = std::ranges::find(kLJMixNames, name);
    if (rule == kLJMixNames.end())
        throw nb::value_error("mix must be arithmetic, geometric or sixthpower");
    return static_cast<LJCutMix>(rule - kLJMixNames.begin());
}

void init_colloid(cpu::PairColloid* self, const std::map<std::pair<int, int>, std::vector<double>>& coeffs,
                  double cutoff, bool shift, std::array<double, 3> special)
{
    std::map<std::pair<int, int>, cpu::PairColloid::Coefficient> rows;
    for (const auto& [key, v] : coeffs)
    {
        if (v.size() != 4 && v.size() != 5)
            throw std::invalid_argument("Colloid needs four or five values per pair");
        rows.try_emplace(key, v[0], v[1], v[2], v[3], v.size() == 5 ? std::optional(v[4]) : std::nullopt);
    }
    new (self) cpu::PairColloid(rows, cutoff, shift, special);
}

void validate_coulomb_weights(double s12, double s13, double s14)
{
    if (!std::isfinite(s12) || !std::isfinite(s13) || !std::isfinite(s14))
        throw nb::value_error("Coulomb shell weights must be finite");
}

void bind_angle_cosine_shift(nb::module_& m)
{
    using Shift = cpu::AngleCosineShift;
    nb::class_<Shift, cpu::Component>(
        m, "AngleCosineShift",
        "Displaced cosine on two nonzero minimum-image legs. Index scale (run energy units) and theta0 "
        "(radians) by raw angle type_id. For d = theta - theta0, shift uses -scale/2 (1 + cos d), "
        "delta uses scale (1 - cos d). Both floor sin(theta) at 0.001 in the force denominator, "
        "and shift also floors it in the energy.")
        .def(
            "__init__",
            [](Shift* p, std::vector<double> scale, std::vector<double> theta0, const std::string& convention) {
                if (convention != "shift" && convention != "delta")
                    throw std::invalid_argument("CosineShift: convention must be 'shift' or 'delta'");
                new (p) Shift(std::move(scale), std::move(theta0),
                              convention == "shift" ? Shift::Convention::shift : Shift::Convention::delta);
            },
            nb::arg("scale"), nb::arg("theta0"), nb::arg("convention") = "shift")
        .def_prop_ro("scale", &Shift::scale)
        .def_prop_ro("theta0", &Shift::theta0)
        .def_prop_ro("convention",
                     [](const Shift& p) { return p.convention() == Shift::Convention::shift ? "shift" : "delta"; });
}

void bind_eam(nb::module_& m)
{
    nb::class_<cpu::EAM>(m, "EAM",
                         "One-site concentration-dependent EAM for Evaluate and MD in metal units. "
                         "Pass complete cdeam text, an atomic_number to label mapping including the first "
                         "two labels A and B, and format='cdeam'. The B density fraction weights A-B pairs "
                         "only when both densities are nonzero. Embedding continues linearly above the density grid. "
                         "Donor densities and r*phi stay constant beyond the last radial knot up to the cutoff.")
        .def(nb::init<const std::string&, const std::map<int, std::string>&, std::string_view>(), nb::arg("text"),
             nb::arg("mapping"), nb::arg("format"))
        .def_prop_ro("neighbor_cutoff", &cpu::EAM::neighbor_cutoff, "Interaction cutoff in angstrom, excluding skin.")
        .def_prop_ro("device", [](const cpu::EAM&) { return "cpu"; });
}

void bind_rebo(nb::module_& m)
{
    nb::class_<cpu::REBO>(m, "REBO",
                          "Second-generation reactive C/H bond order in metal units. Supply atomic_number "
                          "and a neighbor list. Includes the internal dihedral, without dispersion.")
        .def(nb::init<>())
        .def_prop_ro("neighbor_cutoff", &cpu::REBO::neighbor_cutoff,
                     "Required interaction cutoff in angstrom, excluding skin.")
        .def_prop_ro("device", [](const cpu::REBO&) { return "cpu"; });
}

void bind_three_body_table(nb::module_& m)
{
    nb::class_<cpu::ThreeBodyTable>(m, "ThreeBodyTable",
                                    "Map type_id to labels and ordered label triples to (cut, N, rmin, rmax, rows). "
                                    "Supply (f11, f12, f21, f22, f31, f32, U) in run units, angle fastest. "
                                    "Use 2N angular bins per radial pair and the upper triangle for like neighbours.")
        .def(nb::init<const std::map<int, std::string>&, cpu::ThreeBodyTable::Tables>(), nb::arg("mapping"),
             nb::arg("tables"))
        .def_prop_ro("neighbor_cutoff", &cpu::ThreeBodyTable::neighbor_cutoff)
        .def_prop_ro("device", [](const cpu::ThreeBodyTable&) { return "cpu"; });
}

#ifdef ATV_HAS_KSPACE
void bind_multilevel_summation(nb::module_& m)
{
    using MSM = cpu::MultilevelSummation;
    nb::class_<MSM>(m, "MultilevelSummation",
                    "Open Coulomb sum for neutral point ions. Includes the short-range correction. "
                    "Use Evaluate with an open orthorhombic cell and a NeighborList covering cutoff.")
        .def(nb::init<double, std::array<int, 3>, int>(), nb::arg("cutoff"), nb::arg("mesh"), nb::arg("order") = 10)
        .def_prop_ro(
            "cutoff", [](const MSM& term) { return term.pair_cutoff(); }, "Split radius in run length units.")
        .def_prop_ro("mesh", &MSM::mesh, "Finest power-of-two interval counts.")
        .def_prop_ro("order", &MSM::order, "Interpolation order (4, 6, 8 or 10).");
}
#endif

void bind_ewald_group_group(nb::module_& m)
{
    using Group = cpu::EwaldGroupGroup;
    nb::class_<Group>(m, "EwaldGroupGroup",
                      "Direct Ewald interaction of atoms.group_mask bits 1 and 2. Mount with Evaluate.set_observer. "
                      "Writes ewald_group_energy and ewald_group_force (on bit 1 from bit 2) in run units. "
                      "Use a periodic 3D box and a covering half list. boundary includes background energy. "
                      "screening selects analytic erfc ('exact') or Abramowitz-Stegun 7.1.26 ('as26').")
        .def(
            "__init__",
            [](Group* self, double alpha, double cutoff, double accuracy, bool boundary, const std::string& screening) {
                if (screening != "exact" && screening != "as26")
                    throw nb::value_error("screening must be 'exact' or 'as26'");
                new (self) Group(alpha, cutoff, accuracy, boundary,
                                 screening == "exact" ? Group::Screening::exact : Group::Screening::as26);
            },
            nb::arg("alpha"), nb::arg("cutoff"), nb::arg("accuracy") = 1e-5, nb::kw_only(), nb::arg("boundary") = true,
            nb::arg("screening") = "exact")
        .def_prop_ro("alpha", &Group::alpha)
        .def_prop_ro("cutoff", &Group::neighbor_cutoff)
        .def_prop_ro("accuracy", &Group::accuracy)
        .def_prop_ro("boundary", &Group::boundary)
        .def_prop_ro("screening",
                     [](const Group& g) { return g.screening() == Group::Screening::exact ? "exact" : "as26"; })
        .def_prop_ro("device", [](const Group&) { return "cpu"; });
}
} // namespace

namespace ATV::python
{

SoftRun::SoftRun(SoftTerms& mounted) : terms(mounted)
{
    if (terms.running)
        throw std::runtime_error("soft pair is already running");
    terms.running = true;
    for (auto& term : terms.attachments)
        term->state = SoftAttachment::State::busy;
}

SoftRun::~SoftRun()
{
    terms.running = false;
    for (auto& term : terms.attachments)
        term->state = success ? SoftAttachment::State::ready : SoftAttachment::State::stale;
}

} // namespace ATV::python

namespace
{
// One function per family keeps each registration within the complexity limit: a new potential goes into the one it belongs to.
void bind_manybody_and_solvent(nb::module_& m)
{
    using Ion = cpu::AsphericalIon;
    nb::class_<cpu::DipolarShape>(m, "DipolarShape", "AIM/DAIM self energy scale D (Ha) and beta, zeta (inverse bohr).")
        .def(nb::init<double, double, double>(), nb::arg("D"), nb::arg("beta"), nb::arg("zeta"))
        .def_ro("D", &cpu::DipolarShape::D)
        .def_ro("beta", &cpu::DipolarShape::beta)
        .def_ro("zeta", &cpu::DipolarShape::zeta);
    nb::class_<cpu::IonRadial>(m, "IonRadial", "Exponential repulsion and damped C6, C8 dispersion in atomic units.")
        .def(nb::init<double, double, double, double, double, double>(), nb::arg("H"), nb::arg("h"), nb::arg("C6"),
             nb::arg("C8"), nb::arg("m6"), nb::arg("m8"))
        .def_ro("H", &cpu::IonRadial::H)
        .def_ro("h", &cpu::IonRadial::h)
        .def_ro("C6", &cpu::IonRadial::C6)
        .def_ro("C8", &cpu::IonRadial::C8)
        .def_ro("m6", &cpu::IonRadial::m6)
        .def_ro("m8", &cpu::IonRadial::m8);
    nb::class_<cpu::IonLigand>(m, "IonLigand", "Two gap exponentials (Ha, inverse bohr) and radial coefficients.")
        .def(nb::init<double, double, double, double, cpu::IonRadial>(), nb::arg("A"), nb::arg("a"), nb::arg("B"),
             nb::arg("k"), nb::arg("radial"))
        .def_ro("A", &cpu::IonLigand::A)
        .def_ro("a", &cpu::IonLigand::a)
        .def_ro("B", &cpu::IonLigand::B)
        .def_ro("k", &cpu::IonLigand::k)
        .def_ro("radial", &cpu::IonLigand::radial);
    nb::class_<Ion>(m, "AsphericalIon",
                    "Aspherical ion model for Evaluate. Supply positive finite eta (inverse bohr) for quadrupolar AIM "
                    "or omit it for dipolar DAIM. Use one deformable type_id and a nonempty dict of distinct "
                    "rigid types. All type indices must be nonnegative. Supply finite coefficients in atomic units. "
                    "Self and gap parameters must be positive. Radial H, C6 and C8 must be nonnegative, with positive "
                    "h, m6 and m8 even for disabled terms. Use positive finite cutoff (run length units) and tol "
                    "(Ha/bohr), and a positive max_iter. "
                    "Includes absolute self energy. Supply charge and polarization terms separately.")
        .def(nb::init<double, int, cpu::DipolarShape, cpu::IonRadial, std::map<int, cpu::IonLigand>, double, int,
                      std::optional<double>>(),
             nb::arg("cutoff"), nb::arg("ion_type"), nb::arg("shape"), nb::arg("radial"), nb::arg("ligands"),
             nb::arg("tol") = 1e-13, nb::arg("max_iter") = 50, nb::arg("eta") = nb::none())
        .def_prop_ro("cutoff", &Ion::cutoff)
        .def_prop_ro("ion_type", &Ion::ion_type)
        .def_prop_ro("shape", &Ion::shape)
        .def_prop_ro("radial", &Ion::radial)
        .def_prop_ro("ligands", &Ion::ligands, nb::rv_policy::copy, "Copy of the rigid type table.")
        .def_prop_ro("tol", &Ion::tol)
        .def_prop_ro("max_iter", &Ion::max_iter)
        .def_prop_ro("eta", &Ion::eta)
        .def_prop_ro(
            "radius_changes", [](const Ion& p) { return to_vector_array(p.radius_changes()); }, nb::rv_policy::move,
            "Signed radius changes (bohr) in Frame order from the last successful solve.")
        .def_prop_ro(
            "shape_vectors",
            [](const Ion& p) { return to_matrix_array(p.shape_vectors(), p.radius_changes().size(), 3); },
            nb::rv_policy::move, "Dipolar extensions (bohr), shape (N, 3), from the last successful solve.")
        .def_prop_ro(
            "shape_tensors",
            [](const Ion& p) { return to_matrix_array(p.shape_tensors(), p.radius_changes().size(), 6); },
            nb::rv_policy::move,
            "Last successful shape tensors in bohr (N, 6), xx, yy, zz, xy, xz, yz in Frame order. "
            "Rigid sites and DAIM return zeros.");
    nb::class_<cpu::PairZBL>(m, "PairZBL",
                             "Screened nuclear repulsion from atoms.atomic_number (1–118). Switch "
                             "from inner to outer in run length units.")
        .def(nb::init<double, double>(), nb::arg("inner"), nb::arg("outer"))
        .def_prop_ro("cutoff", &cpu::PairZBL::pair_cutoff);
    using Mie = cpu::PairMieCut;
    using Pirani = cpu::PairLJPirani;
    nb::class_<Pirani>(
        m, "PairLJPirani",
        "Improved Lennard-Jones well with n = beta + alpha (r/rm)^2. "
        "Supply scalar parameters or every zero-based {(i,j): [alpha, beta, gamma, rm, epsilon, optional cutoff]}. "
        "Use run length units for rm and cutoff and energy units for epsilon. "
        "Shift subtracts the cutoff energy. Special weights scale 1-2, 1-3 and 1-4 pairs.")
        .def(nb::init<double, double, double, double, double, double, bool, Weights>(), nb::arg("alpha"),
             nb::arg("beta"), nb::arg("gamma"), nb::arg("rm"), nb::arg("epsilon"), nb::arg("cutoff"),
             nb::arg("shift") = false, nb::arg("special") = Weights{1, 1, 1})
        .def(nb::init<const std::map<std::pair<int, int>, std::vector<double>>&, double, bool, Weights>(),
             nb::arg("coeffs"), nb::arg("cutoff"), nb::arg("shift") = false, nb::arg("special") = Weights{1, 1, 1})
        .def_prop_ro("coeffs", &Pirani::coeffs,
                     "Copy of each supplied type pair's [alpha, beta, gamma, rm, epsilon, resolved cutoff] in run "
                     "units. The uniform well uses (0, 0).")
        .def_prop_ro("shift", &Pirani::shift, "Whether each cutoff energy is subtracted.")
        .def_prop_ro("special", &Pirani::special, "Weights for 1-2, 1-3 and 1-4 pairs.")
        .def_prop_ro("cutoff", &Pirani::pair_cutoff, "Largest interaction radius in run length units.");
    nb::class_<Mie>(m, "PairMieCut",
                    "Normalized Mie well with n > m > 0. Epsilon in run energy units, "
                    "sigma and cutoff in run length units. Supply scalar parameters or "
                    "{(i,j): [epsilon, sigma, n, m, optional cutoff]} with diagonals "
                    "from type_id 0. Mix geometric, arithmetic or sixthpower. Shift "
                    "changes energy only. Special weights scale the shifted energy, "
                    "force and virial of 1-2, 1-3 and 1-4 pairs from frame bonds.")
        .def(nb::init<double, double, double, double, double, bool, Weights>(), nb::arg("epsilon"), nb::arg("sigma"),
             nb::arg("n"), nb::arg("m"), nb::arg("cutoff"), nb::arg("shift") = false,
             nb::arg("special") = Weights{1, 1, 1})
        .def(nb::init<const std::map<std::pair<int, int>, std::vector<double>>&, double, const std::string&, bool,
                      Weights>(),
             nb::arg("coeffs"), nb::arg("cutoff"), nb::arg("mix") = "geometric", nb::arg("shift") = false,
             nb::arg("special") = Weights{1, 1, 1})
        .def_prop_ro(
            "cutoff", [](const Mie& p) { return p.pair_cutoff(); }, "Largest interaction radius in run length units.");
    using SDKRow =
        std::variant<std::tuple<double, double>, std::tuple<double, double, double>,
                     std::tuple<std::string, double, double>, std::tuple<std::string, double, double, double>>;
    nb::class_<cpu::PairSDK>(m, "PairSDK",
                             "SDK wells in run units. Supply epsilon, sigma, cutoff for 9-6 or a complete "
                             "zero-based {(i,j): (label, epsilon, sigma[, cutoff])} table and default cutoff. "
                             "Choose lj9_6, lj12_4, lj12_5 or lj12_6 per row. Omitting the label selects lj9_6. "
                             "Shift subtracts the cutoff energy. Special weights scale energy, force and virial "
                             "for bonded 1-2, 1-3 and 1-4 pairs.")
        .def(nb::init<double, double, double, bool, Weights>(), nb::arg("epsilon"), nb::arg("sigma"), nb::arg("cutoff"),
             nb::arg("shift") = false, nb::arg("special") = Weights{1, 1, 1})
        .def(
            "__init__",
            [](cpu::PairSDK* self, const std::map<std::pair<int, int>, SDKRow>& coeffs, double cutoff, bool shift,
               Weights special) {
                using Coefficient = cpu::PairSDK::Coefficient;
                std::map<std::pair<int, int>, Coefficient> table;
                for (const auto& [key, row] : coeffs)
                {
                    table.emplace(
                        key,
                        std::visit([](const auto& values) { return std::make_from_tuple<Coefficient>(values); }, row));
                }
                new (self) cpu::PairSDK(table, cutoff, shift, special);
            },
            nb::arg("coeffs"), nb::arg("cutoff"), nb::arg("shift") = false, nb::arg("special") = Weights{1, 1, 1})
        .def_prop_ro(
            "cutoff", [](const cpu::PairSDK& p) { return p.pair_cutoff(); },
            "Largest interaction radius in run length units.");
    using Pim = cpu::PimInducedDipole;
    nb::class_<Pim>(m, "PimInducedDipole",
                    "Self-consistent polarization for local Evaluate and MD. Use the driver's length unit "
                    "for cutoff and its cube for polarizabilities indexed by atoms.type_id. Requires "
                    "atoms.charge and a covering neighbor list. The induced_dipole_x, induced_dipole_y "
                    "and induced_dipole_z atom columns use the input Frame's charge times length. "
                    "Add permanent charge interactions separately.")
        .def(nb::init<double, std::vector<double>>(), nb::arg("cutoff"), nb::arg("alpha_by_type"))
        .def_prop_ro("cutoff", &Pim::cutoff)
        .def_prop_ro("alpha_by_type", &Pim::alpha_by_type)
        .def("set_damping", &Pim::set_damping, nb::arg("thole_a").none(), nb::arg("tt_b") = nb::none(),
             "Set dimensionless Thole strength and Tang–Toennies inverse range (1/run length). None disables either.")
        .def_prop_ro("thole_a", &Pim::thole_a)
        .def_prop_ro("tt_b", &Pim::tt_b)
        .def("set_convergence", &Pim::set_convergence, nb::arg("tol"),
             "Set the dipole update tolerance in run charge times length.")
        .def_prop_ro("tol", &Pim::tol)
        .def("set_max_iter", &Pim::set_max_iter, nb::arg("max_iter"),
             "Raise RuntimeError if this many iterations fail.")
        .def_prop_ro("max_iter", &Pim::max_iter)
        .def_prop_ro("last_pol_energy", &Pim::last_pol_energy, "Polarization energy in run units.")
        .def_prop_ro("last_pol_iters", &Pim::last_pol_iters)
        .def_prop_ro("last_pol_converged", &Pim::last_pol_converged)
        .def_prop_ro(
            "last_mu", [](const Pim& term) { return to_matrix_array(term.last_mu(), term.dipole_tags().size(), 3); },
            nb::rv_policy::move,
            "Copy of the induced dipoles (N, 3) in run charge times length, aligned with dipole_tags.")
        .def_prop_ro(
            "dipole_tags",
            [](const Pim& term) {
                using Tags = nb::ndarray<nb::numpy, TagInt, nb::ndim<1>>;
                const auto tags = term.dipole_tags();
                return to_owned_array<Tags>(tags, {tags.size()});
            },
            nb::rv_policy::move, "Copy of the atom tags paired with last_mu.")
        .def_prop_ro("device", [](const Pim&) { return "cpu"; });

    using SW = cpu::StillingerWeber;
    nb::class_<SW>(m, "StillingerWeber",
                   "Stillinger-Weber for Evaluate, MD and Phonon in metal units. Si treats all atoms as "
                   "silicon. GaN requires atomic_number 31 (Ga) or 7 (N) on every atom. "
                   "Set threebody=False for the pair term alone. With threebody=True, angle_tables maps "
                   "every (centre, lower-tag neighbour, other neighbour) label triple to (angles_deg, "
                   "energies_eV, forces_eV_per_degree, points, interpolation, fp). Supply increasing angles "
                   "from 0 to 180, signed -dU/dangle, linear or spline interpolation and two endpoint "
                   "force slopes in eV/degree² or None for secants. U replaces the entire angular penalty.")
        .def(
            "__init__",
            [](SW* self, const std::string& name, bool threebody, const std::optional<SW::AngleTables>& angle_tables) {
                if (name == "Si")
                {
                    new (self) SW{cpu::SWPotential{molrs::Element::Si, "stillinger-weber"}, threebody, angle_tables};
                }
                else
                {
                    new (self) SW{name, threebody, angle_tables};
                }
            },
            nb::arg("name"), nb::arg("threebody") = true, nb::arg("angle_tables") = nb::none())
        .def_prop_ro("neighbor_cutoff", &SW::neighbor_cutoff,
                     "Required interaction cutoff in angstrom, excluding skin.")
        .def_prop_ro("device", [](const SW&) { return "cpu"; });
    using D3 = cpu::DispersionD3;
    nb::class_<D3>(m, "DispersionD3",
                   "Two-body D3 for PBE with bj, zero, bjm or zerom damping. Use metal units, atomic_number "
                   "and a half neighbor list on one rank. Both cutoffs are in angstrom. The list reach including "
                   "skin must exceed cn_cutoff, where a pair counts toward coordination with zero response.")
        .def(nb::init<std::string, const std::string&, double, double>(), nb::arg("damping") = "bj",
             nb::arg("functional") = "pbe", nb::arg("cutoff") = 12., nb::arg("cn_cutoff") = 6.)
        .def_prop_ro("damping", &D3::damping)
        .def_prop_ro("functional", [](const D3&) { return D3::functional(); })
        .def_prop_ro("cutoff", &D3::neighbor_cutoff)
        .def_prop_ro("cn_cutoff", &D3::cn_cutoff)
        .def_prop_ro("device", [](const D3&) { return "cpu"; });
    bind_rebo(m);
    nb::class_<cpu::AGNI>(m, "AGNI",
                          "Elemental AGNI force predictor for Evaluate and local MD in metal units. "
                          "Pass generation 1 or 2 model text and one atomic_number-to-label mapping. "
                          "Requires a neighbor list. Supplies no energy or stress.")
        .def(nb::init<const std::string&, const std::map<int, std::string>&>(), nb::arg("text"), nb::arg("mapping"))
        .def_prop_ro("neighbor_cutoff", &cpu::AGNI::neighbor_cutoff, "Fingerprint cutoff in angstrom, excluding skin.")
        .def_prop_ro("device", [](const cpu::AGNI&) { return "cpu"; });
    nb::class_<cpu::ADP>(m, "ADP",
                         "Angular-dependent potential for Evaluate and MD in metal units. Supply complete "
                         "ADP file text and a mapping from atomic_number to distinct element labels.")
        .def(nb::init<const std::string&, const std::map<int, std::string>&>(), nb::arg("text"), nb::arg("mapping"))
        .def_prop_ro("neighbor_cutoff", &cpu::ADP::neighbor_cutoff,
                     "Required interaction cutoff in angstrom, excluding skin.")
        .def_prop_ro("device", [](const cpu::ADP&) { return "cpu"; });
    bind_eam(m);
    nb::class_<cpu::ReaxFFBonds>(m, "ReaxFFBonds",
                                 "Corrected reactive bond orders and bond energy only. Supply real parameter text "
                                 "and an atomic number to label mapping. Use real or metal units on one rank.")
        .def(nb::init<const std::string&, const std::map<int, std::string>&>(), nb::arg("text"), nb::arg("mapping"))
        .def_prop_ro("neighbor_cutoff", &cpu::ReaxFFBonds::neighbor_cutoff, "Bond search radius in angstrom.")
        .def_prop_ro("device", [](const cpu::ReaxFFBonds&) { return "cpu"; })
        .def_prop_ro(
            "bond_orders", [](const cpu::ReaxFFBonds& term) { return to_vector_array(term.bond_orders()); },
            nb::rv_policy::move, "Positive corrected total orders aligned with bond_tags, copied after evaluation.")
        .def_prop_ro(
            "bond_tags",
            [](const cpu::ReaxFFBonds& term) {
                using Tags = nb::ndarray<nb::numpy, TagInt, nb::ndim<2>>;
                return to_owned_array<Tags>(term.bond_tags(), {term.bond_orders().size(), 2});
            },
            nb::rv_policy::move, "Copy of the endpoint tags, one row per undirected image pair.");
    nb::class_<cpu::Tersoff>(m, "Tersoff",
                             "Original Tersoff in metal units. File units must be metal if "
                             "declared. "
                             "Supply parameter file text, a "
                             "mapping from atomic_number to label and an optional radial shift in "
                             "angstrom.")
        .def(nb::init<const std::string&, const std::map<int, std::string>&, double>(), nb::arg("text"),
             nb::arg("mapping"), nb::arg("shift") = 0.0)
        .def_prop_ro("neighbor_cutoff", &cpu::Tersoff::neighbor_cutoff,
                     "Required interaction cutoff in angstrom, excluding skin.")
        .def_prop_ro("device", [](const cpu::Tersoff&) { return "cpu"; });

    nb::class_<cpu::TersoffModified, cpu::Component>(
        m, "TersoffModified",
        "Kumagai modified Tersoff in metal units. Supply table text with 17 coefficients per ordered "
        "triple, an atomic_number to label mapping and an optional radial shift in angstrom. "
        "For MODC append a signed offset c0 (eV) to every triple. It adds c0 times the cutoff per pair. "
        "The reader rejects tables that fit both widths. Use nonnumeric labels to avoid ambiguity.")
        .def(nb::init<const std::string&, const std::map<int, std::string>&, double>(), nb::arg("text"),
             nb::arg("mapping"), nb::arg("shift") = 0.0)
        .def_prop_ro("neighbor_cutoff", &cpu::TersoffModified::neighbor_cutoff,
                     "Required interaction cutoff in angstrom, excluding skin.")
        .def_prop_ro("device", [](const cpu::TersoffModified&) { return "cpu"; });

    bind_three_body_table(m);
    using Gauss = cpu::PairGauss;
    nb::class_<Gauss, cpu::Component>(
        m, "PairGauss",
        "Short-range -A exp(-B r²) inside the pair cutoff. A is signed energy, B positive inverse length squared. "
        "Shift subtracts the cutoff energy. Special weights scale 1-2, 1-3 and 1-4 pairs from frame bonds.")
        .def(nb::init<double, double, double, bool, Weights>(), nb::arg("amplitude"), nb::arg("B"), nb::arg("cutoff"),
             nb::arg("shift") = false, nb::arg("special") = Weights{1, 1, 1}, "Uniform well in run units.")
        .def(nb::init<const Gauss::Coeffs&, double, const std::string&, bool, Weights>(), nb::arg("coeffs"),
             nb::arg("cutoff"), nb::arg("mix") = "geometric", nb::arg("shift") = false,
             nb::arg("special") = Weights{1, 1, 1},
             "Map zero-based type pairs to [A, B, optional cutoff]. Supply all diagonals. "
             "Mix widths and radii by geometric, arithmetic or sixthpower.")
        .def_prop_ro("amplitude", &Gauss::amplitude, "Uniform signed energy A, or None for typed wells.")
        .def_prop_ro("B", &Gauss::B, "Uniform decay in inverse length squared, or None for typed wells.")
        .def_prop_ro("coeffs", &Gauss::coeffs, "Input rows by increasing type pair, (0, 0) for a uniform well.")
        .def_prop_ro("default_cutoff", &Gauss::default_cutoff, "Input radius before pair overrides in length units.")
        .def_prop_ro("mix", &Gauss::mix, "Width and cutoff mixing rule, geometric by default.")
        .def_prop_ro("shift", &Gauss::shift, "Whether to subtract each well's cutoff energy.")
        .def_prop_ro("special", &Gauss::special, "Weights for 1-2, 1-3 and 1-4 neighbors.")
        .def_prop_ro("cutoff", [](const Gauss& p) { return p.pair_cutoff(); }, "Largest radius in run length units.");

    nb::class_<cpu::UF3>(m, "UF3",
                         "Unified cubic B-spline tables in metal units (eV, angstrom). Map atomic "
                         "numbers to file labels. Set threebody=False for directed pairs alone.")
        .def(nb::init<const std::string&, const std::map<int, std::string>&, bool>(), nb::arg("text"),
             nb::arg("mapping"), nb::arg("threebody") = true)
        .def_prop_ro("neighbor_cutoff", &cpu::UF3::neighbor_cutoff,
                     "Required interaction cutoff in angstrom, excluding skin.")
        .def_prop_ro("device", [](const cpu::UF3&) { return "cpu"; });
    using Gaussian = cpu::PairGaussianCoul;
    nb::class_<Gaussian>(m, "PairGaussianCoul",
                         "Fixed-charge real-space Coulomb for Evaluate with a neighbor list. "
                         "In metal units cutoff is in Å and eta_by_type holds inverse widths "
                         "in Å⁻¹ indexed by type_id. Nonpositive entries denote points. "
                         "Cover every type or pass [] for all points. Gaussian self energy "
                         "is included by default. Charges come from the frame. Choose "
                         "device='cpu' or 'cuda' on Evaluate. Registration copies the "
                         "parameters. On CUDA, set_evaluator raises ValueError if a positive "
                         "inverse width becomes zero or nonfinite when converted to the force "
                         "precision (float in mixed and single builds).")
        .def(nb::init<double, std::vector<double>, bool>(), nb::arg("cutoff"), nb::arg("eta_by_type"),
             nb::arg("include_self") = true)
        .def_prop_ro("cutoff", [](const Gaussian& term) { return term.pair_cutoff(); })
        .def_prop_ro("eta_by_type", &Gaussian::eta_by_type)
        .def_prop_ro("include_self", &Gaussian::include_self);

    using Gb = cpu::GbObc2;
    auto gb =
        nb::class_<Gb>(m, "GbObc2",
                       "OBC-II with ACE for Evaluate. NoCutoff needs a half list spanning all pairs. "
                       "Kappa is nonnegative in inverse run lengths (default zero). Index radii (run lengths) and "
                       "screening scales by type_id. Cutoff uses run lengths, solute and "
                       "solvent are relative permittivities, gamma is always kJ/mol/nm². "
                       "Cutoff modes include the boundary. Use a half list with cutoff plus "
                       "skin strictly greater than the OBC-II cutoff. "
                       "Read results after a successful run and before the next evaluation.");
    nb::enum_<Gb::Mode>(gb, "Mode")
        .value("NoCutoff", Gb::Mode::NoCutoff)
        .value("CutoffNonPeriodic", Gb::Mode::CutoffNonPeriodic)
        .value("CutoffPeriodic", Gb::Mode::CutoffPeriodic);
    using Pb = cpu::PbMolecular;
    auto pb =
        nb::class_<Pb>(m, "PbMolecular",
                       "Linear molecular Poisson-Boltzmann polar energy on a fixed, isolated grid. "
                       "Index radii by type_id. Supply radii, both probes, origin and spacing in the "
                       "frame's length unit for calc_energy and single_point. Evaluate uses the driver's length unit. "
                       "Supply kappa in the corresponding inverse length unit. Match the driver and frame "
                       "unit styles to reuse the same instance. Permittivities are relative. "
                       "Origin is the lower halo corner. Shape counts interior nodes. "
                       "All settings are read-only. Evaluate adds energy only. Use separate instances "
                       "for concurrent solves and read diagnostics after the call returns.");
    nb::enum_<Pb::Boundary>(pb, "Boundary")
        .value("Grounded", Pb::Boundary::Grounded)
        .value("Screened", Pb::Boundary::Screened);
    pb.def(nb::init<std::vector<double>, std::array<int, 3>, std::array<double, 3>, double, double, double, double,
                    double, double, Pb::Boundary, double, int>(),
           nb::arg("radii"), nb::arg("shape"), nb::arg("origin"), nb::arg("spacing"), nb::kw_only(),
           nb::arg("solute_dielectric"), nb::arg("solvent_dielectric"), nb::arg("solvent_probe"), nb::arg("ion_probe"),
           nb::arg("kappa"), nb::arg("boundary") = Pb::Boundary::Grounded, nb::arg("tolerance") = 1e-12,
           nb::arg("max_iterations") = 500)
        .def_prop_ro("radii", &Pb::radii, "Intrinsic radii by type in run lengths.")
        .def_prop_ro("shape", &Pb::shape, "Interior node counts.")
        .def_prop_ro("origin", &Pb::origin, "Lower halo corner in run lengths.")
        .def_prop_ro("spacing", &Pb::spacing, "Mesh spacing in run lengths.")
        .def_prop_ro("solute_dielectric", &Pb::solute_dielectric, "Relative permittivity of the solute.")
        .def_prop_ro("solvent_dielectric", &Pb::solvent_dielectric, "Relative permittivity of the solvent.")
        .def_prop_ro("solvent_probe", &Pb::solvent_probe, "Solvent probe radius in run lengths.")
        .def_prop_ro("ion_probe", &Pb::ion_probe, "Ion probe radius in run lengths.")
        .def_prop_ro("kappa", &Pb::kappa, "Inverse screening length in inverse run lengths.")
        .def_prop_ro("boundary", &Pb::boundary, "Exterior potential rule.")
        .def_prop_ro("tolerance", &Pb::tolerance, "Maximum relative L1 residual per solve.")
        .def_prop_ro("max_iterations", &Pb::max_iterations, "Iteration limit per solve.")
        .def_prop_ro("iterations", &Pb::iterations, "Maximum iterations of either solve.")
        .def_prop_ro("residual", &Pb::residual, "Maximum relative L1 residual of either solve.")
        .def(
            "calc_energy",
            [](Pb& self, nb::handle frame) {
                auto ref = borrow_molpy_frame(frame);
                if (!has_molpy_column(*ref, "atoms", "charge") || !has_molpy_column(*ref, "atoms", "type_id"))
                    throw nb::value_error("PbMolecular requires atoms.charge and atoms.type_id");
                auto work = cpu::from_molpy(*ref);
                {
                    nb::gil_scoped_release release;
                    self.calc_energy(work);
                }
                cpu::to_molpy(work, *ref);
            },
            nb::arg("frame"), "Write the polar reaction to frame.meta['energy'] without computing forces.");
    nb::class_<cpu::PbSphere>(m, "PbSphere",
                              "Linearized Poisson-Boltzmann reaction energy and forces for an "
                              "isolated fixed sphere. Center and radius use run lengths, kappa "
                              "inverse run lengths and both dielectrics relative permittivities. "
                              "Order is the highest degree. Supply finite charges strictly inside. "
                              "Includes self reaction, excludes direct Coulomb and surface energy.")
        .def(nb::init<std::array<double, 3>, double, double, double, double, int>(), nb::arg("center"),
             nb::arg("radius"), nb::arg("solute_dielectric"), nb::arg("solvent_dielectric"), nb::arg("kappa"),
             nb::arg("order"));
    auto neck2 = nb::class_<cpu::GbN2>(
        m, "GbN2",
        "Zero-salt GB-Neck2 solvent with optional ACE. Supply intrinsic radii (1 to 2 Å in run lengths), "
        "signed scales and dimensionless alpha, beta and gamma by type_id. Use Evaluate with a half "
        "list covering the open solute or the strict cutoff in run lengths. Excludes vacuum Coulomb.");
    neck2.attr("Mode") = gb.attr("Mode");
    neck2.def(nb::init<std::vector<double>, std::vector<double>, std::vector<double>, std::vector<double>,
                       std::vector<double>, Gb::Mode, std::optional<double>, double, double, bool>(),
              nb::arg("radii"), nb::arg("scales"), nb::arg("alpha"), nb::arg("beta"), nb::arg("gamma"),
              nb::arg("mode") = Gb::Mode::NoCutoff, nb::arg("cutoff") = nb::none(), nb::arg("solute") = 1.,
              nb::arg("solvent") = 78.5, nb::arg("ace") = true);
    neck2.def_prop_ro("radii", &cpu::GbN2::radii, "Intrinsic radii in run lengths.");
    neck2.def_prop_ro("scales", &cpu::GbN2::scales, "Signed screening factors.");
    neck2.def_prop_ro("alpha", &cpu::GbN2::alpha, "Linear transform coefficients.");
    neck2.def_prop_ro("beta", &cpu::GbN2::beta, "Quadratic transform coefficients.");
    neck2.def_prop_ro("gamma", &cpu::GbN2::gamma, "Cubic transform coefficients.");
    neck2.def_prop_ro("cutoff", &cpu::GbN2::cutoff, "Interaction cutoff in run lengths, absent for NoCutoff.");
    neck2.def_prop_ro("solute", &cpu::GbN2::solute, "Relative solute permittivity.");
    neck2.def_prop_ro("solvent", &cpu::GbN2::solvent, "Relative solvent permittivity.");
    neck2.def_prop_ro("ace", &cpu::GbN2::ace, "Whether the ACE surface energy is included.");
    neck2.def_prop_ro("mode", &cpu::GbN2::mode, "Pair displacement convention.");
    python::bind_born_results(neck2);
    auto first = nb::class_<cpu::GbObc1>(m, "GbObc1",
                                         "OBC-I with ACE for Evaluate. NoCutoff needs a half list spanning all pairs. "
                                         "Kappa is nonnegative in inverse run lengths (default zero). Index intrinsic "
                                         "radii (run lengths) and screening scales by type_id. Cutoff uses run "
                                         "lengths and excludes the boundary. The half-list interaction cutoff "
                                         "must cover the OBC-I cutoff even with a skin. Zero skin is allowed. "
                                         "Solute and solvent are relative "
                                         "permittivities. Gamma is in kJ/mol/nm², zero disables ACE.");
    first.attr("Mode") = gb.attr("Mode");
    auto hct =
        nb::class_<cpu::GbHct>(m, "GbHct",
                               "Zero-salt HCT solvent with ACE for Evaluate. Index intrinsic radii (above 0.009 nm, "
                               "in run lengths) and dimensionless screens by type_id. Supply a half list covering "
                               "the whole solute for NoCutoff (cutoff=None). Both cutoff modes require a finite "
                               "positive cutoff in run lengths and exclude its boundary. The half list must cover "
                               "that cutoff. Solute and solvent are "
                               "relative permittivities. Gamma is in kJ/mol/nm², zero disables ACE.");
    hct.attr("Mode") = gb.attr("Mode");
    python::bind_obc<std::optional<double>>(hct, python::obc1_gamma);
    hct.def_prop_ro(
           "radii", [](const cpu::GbHct& term) { return to_vector_array(term.radii()); }, nb::rv_policy::move,
           "Copy of intrinsic radii by type in run lengths.")
        .def_prop_ro(
            "scales", [](const cpu::GbHct& term) { return to_vector_array(term.scales()); }, nb::rv_policy::move,
            "Copy of dimensionless screening factors by type.")
        .def_prop_ro("mode", &cpu::GbHct::mode, "Cutoff and periodicity convention.")
        .def_prop_ro("cutoff", &cpu::GbHct::cutoff, "Cutoff in run lengths, or None for NoCutoff.")
        .def_prop_ro("solute", &cpu::GbHct::solute, "Relative solute permittivity.")
        .def_prop_ro("solvent", &cpu::GbHct::solvent, "Relative solvent permittivity.")
        .def_prop_ro("gamma", &cpu::GbHct::gamma, "ACE coefficient in kJ/mol/nm².");
    auto neck = nb::class_<cpu::GbN>(m, "GbN",
                                     "Original zero-salt GB-neck solvent with ACE for Evaluate. Supply intrinsic radii "
                                     "(1 to 2 Å in run lengths) and dimensionless scales indexed by type_id. "
                                     "Mount a half list covering the whole solute for NoCutoff or at least the "
                                     "exclusive cutoff in run lengths. Solute and solvent are relative permittivities. "
                                     "Gamma is in kJ/mol/nm², zero disables ACE.");
    neck.attr("Mode") = gb.attr("Mode");
    python::bind_obc(neck, python::obc1_gamma);
    python::bind_obc(gb, python::obc2_gamma);
    python::bind_obc(first, python::obc1_gamma);
}

void bind_type_coefficients(nb::module_& m)
{
    nb::class_<LJTypeCoeff>(m, "LJTypeCoeff",
                            "One Lennard-Jones type-pair row, keyed by the frame's per-atom type "
                            "value.")
        .def(
            "__init__",
            [](LJTypeCoeff* c, int type_i, int type_j, double epsilon, double sigma, std::optional<double> cutoff) {
                new (c) LJTypeCoeff{type_i, type_j, epsilon, sigma, cutoff};
            },
            nb::arg("type_i"), nb::arg("type_j"), nb::arg("epsilon"), nb::arg("sigma"), nb::arg("cutoff") = nb::none(),
            "Construct with the two types, epsilon [energy], sigma [length] "
            "and an "
            "optional per-pair LJ cutoff [length]. Leave the cutoff unset for lj/cubic, which derives "
            "it from sigma. For lj/cut, listed rows default to the global cutoff and missing pairs "
            "mix diagonal cutoffs with the selected distance rule.")
        .def_ro("type_i", &LJTypeCoeff::type_i)
        .def_ro("type_j", &LJTypeCoeff::type_j)
        .def_ro("epsilon", &LJTypeCoeff::epsilon)
        .def_ro("sigma", &LJTypeCoeff::sigma)
        .def_ro("cutoff", &LJTypeCoeff::cutoff);

    nb::class_<R4TypeCoeff>(m, "R4TypeCoeff",
                            "One force-shifted r^-4 attraction row: U(r) = -S [ (sigma/r)^4 - "
                            "(sigma/rc)^4 + 4 (sigma/rc)^4 (r/rc - 1) ] for r < rc, else 0, so "
                            "U and F vanish at rc.")
        .def(
            "__init__",
            [](R4TypeCoeff* c, int type_i, int type_j, double strength, double sigma, double cutoff) {
                new (c) R4TypeCoeff{type_i, type_j, strength, sigma, cutoff};
            },
            nb::arg("type_i"), nb::arg("type_j"), nb::arg("strength"), nb::arg("sigma"), nb::arg("cutoff"),
            "Construct with the two types, strength S [energy] (S > 0 "
            "attracts), "
            "sigma [length] and the term's own cutoff rc [length].")
        .def_ro("type_i", &R4TypeCoeff::type_i)
        .def_ro("type_j", &R4TypeCoeff::type_j)
        .def_ro("strength", &R4TypeCoeff::strength)
        .def_ro("sigma", &R4TypeCoeff::sigma)
        .def_ro("cutoff", &R4TypeCoeff::cutoff);

    using Distance = cpu::ImproperDistanceHarmonic;
    nb::class_<Distance, cpu::Component>(
        m, "ImproperDistanceHarmonic",
        "Ordered I,J,K,L improper with energy K (q - target)^2. The distance coordinate is the signed "
        "height of I above JKL along JK cross KL. For squared_distance supply the target in length^2. "
        "Index both tables by zero-based improper type. K has units of energy per q squared.")
        .def(
            "__init__",
            [](Distance* p, std::vector<double> K, std::vector<double> target, const std::string& coordinate) {
                if (coordinate != "distance" && coordinate != "squared_distance")
                {
                    throw std::invalid_argument(
                        "DistanceHarmonic: coordinate must be 'distance' or 'squared_distance'");
                }
                new (p) Distance(std::move(K), std::move(target),
                                 coordinate == "distance" ? Distance::Coordinate::distance
                                                          : Distance::Coordinate::squared_distance);
            },
            nb::arg("K"), nb::arg("target"), nb::arg("coordinate") = "distance")
        .def_prop_ro("K", &Distance::K)
        .def_prop_ro("target", &Distance::target)
        .def_prop_ro("coordinate", [](const Distance& p) {
            return p.coordinate() == Distance::Coordinate::distance ? "distance" : "squared_distance";
        });

    nb::class_<cpu::ImproperUmbrella, cpu::Component>(
        m, "ImproperUmbrella",
        "Ordered I,J,K,L umbrella for local Evaluate and MD. IL is measured against plane IJK. "
        "Index equal nonempty K (run energy) and w0 (radians) tables by improper type_id. "
        "Zero w0 selects the planar law. Nonzero multiples of pi are singular.")
        .def(nb::init<std::vector<double>, std::vector<double>>(), nb::arg("K"), nb::arg("w0"))
        .def_prop_ro("K", &cpu::ImproperUmbrella::K)
        .def_prop_ro("w0", &cpu::ImproperUmbrella::w0);

#ifdef ATV_HAS_CLASS2
    nb::class_<BondClass2Coeff>(m, "BondClass2Coeff")
        .def(nb::init<int, double, double, double, double>(), nb::arg("type_id"), nb::arg("r0"), nb::arg("k2"),
             nb::arg("k3"), nb::arg("k4"))
        .def_ro("type_id", &BondClass2Coeff::type_id)
        .def_ro("r0", &BondClass2Coeff::r0)
        .def_ro("k2", &BondClass2Coeff::k2)
        .def_ro("k3", &BondClass2Coeff::k3)
        .def_ro("k4", &BondClass2Coeff::k4);
    nb::class_<cpu::BondClass2, cpu::Component>(m, "BondClass2")
        .def(nb::init<std::vector<BondClass2Coeff>>(), nb::arg("rows"))
        .def_prop_ro("rows", &cpu::BondClass2::rows);
    nb::class_<AngleClass2Coeff>(m, "AngleClass2Coeff",
                                 "Ordered class-II bend. Supply theta0 in radians, lengths in run units and k2 through "
                                 "k6 in run energy per radian to each power.")
        .def(nb::init<int, double, double, double, double, double, double, double, double, double, double, double,
                      double, double>(),
             nb::arg("type_id"), nb::arg("theta0"), nb::arg("k2"), nb::arg("k3"), nb::arg("k4"), nb::arg("bb_m"),
             nb::arg("bb_r1"), nb::arg("bb_r2"), nb::arg("ba_n1"), nb::arg("ba_n2"), nb::arg("ba_r1"), nb::arg("ba_r2"),
             nb::kw_only(), nb::arg("k5") = 0.0, nb::arg("k6") = 0.0)
        .def_ro("type_id", &AngleClass2Coeff::type_id)
        .def_ro("theta0", &AngleClass2Coeff::theta0)
        .def_ro("k2", &AngleClass2Coeff::k2)
        .def_ro("k3", &AngleClass2Coeff::k3)
        .def_ro("k4", &AngleClass2Coeff::k4)
        .def_ro("bb_m", &AngleClass2Coeff::bb_m)
        .def_ro("bb_r1", &AngleClass2Coeff::bb_r1)
        .def_ro("bb_r2", &AngleClass2Coeff::bb_r2)
        .def_ro("ba_n1", &AngleClass2Coeff::ba_n1)
        .def_ro("ba_n2", &AngleClass2Coeff::ba_n2)
        .def_ro("ba_r1", &AngleClass2Coeff::ba_r1)
        .def_ro("ba_r2", &AngleClass2Coeff::ba_r2)
        .def_ro("k5", &AngleClass2Coeff::k5)
        .def_ro("k6", &AngleClass2Coeff::k6);
    nb::class_<cpu::AngleClass2, cpu::Component>(
        m, "AngleClass2", "Bend through sixth order with bond-bond and bond-angle couplings, keyed by angle type ID.")
        .def(nb::init<std::vector<AngleClass2Coeff>>(), nb::arg("rows"))
        .def_prop_ro("rows", &cpu::AngleClass2::rows);
    using Harmonics = std::array<double, 3>;
    nb::class_<DihedralClass2Coeff>(m, "DihedralClass2Coeff")
        .def(nb::init<int, Harmonics, Harmonics, Harmonics, double, Harmonics, Harmonics, double, double, Harmonics,
                      Harmonics, double, double, double, double, double, double, double, double>(),
             nb::arg("type_id"), nb::arg("k"), nb::arg("phase"), nb::arg("mbt_a"), nb::arg("mbt_r2"), nb::arg("ebt_b"),
             nb::arg("ebt_c"), nb::arg("ebt_r1"), nb::arg("ebt_r3"), nb::arg("at_d"), nb::arg("at_e"),
             nb::arg("at_theta1"), nb::arg("at_theta2"), nb::arg("aat_m"), nb::arg("aat_theta1"), nb::arg("aat_theta2"),
             nb::arg("bb13_n"), nb::arg("bb13_r1"), nb::arg("bb13_r3"))
        .def_ro("type_id", &DihedralClass2Coeff::type_id)
        .def_ro("k", &DihedralClass2Coeff::k)
        .def_ro("phase", &DihedralClass2Coeff::phase)
        .def_ro("mbt_a", &DihedralClass2Coeff::mbt_a)
        .def_ro("mbt_r2", &DihedralClass2Coeff::mbt_r2)
        .def_ro("ebt_b", &DihedralClass2Coeff::ebt_b)
        .def_ro("ebt_c", &DihedralClass2Coeff::ebt_c)
        .def_ro("ebt_r1", &DihedralClass2Coeff::ebt_r1)
        .def_ro("ebt_r3", &DihedralClass2Coeff::ebt_r3)
        .def_ro("at_d", &DihedralClass2Coeff::at_d)
        .def_ro("at_e", &DihedralClass2Coeff::at_e)
        .def_ro("at_theta1", &DihedralClass2Coeff::at_theta1)
        .def_ro("at_theta2", &DihedralClass2Coeff::at_theta2)
        .def_ro("aat_m", &DihedralClass2Coeff::aat_m)
        .def_ro("aat_theta1", &DihedralClass2Coeff::aat_theta1)
        .def_ro("aat_theta2", &DihedralClass2Coeff::aat_theta2)
        .def_ro("bb13_n", &DihedralClass2Coeff::bb13_n)
        .def_ro("bb13_r1", &DihedralClass2Coeff::bb13_r1)
        .def_ro("bb13_r3", &DihedralClass2Coeff::bb13_r3);
    nb::class_<cpu::DihedralClass2, cpu::Component>(m, "DihedralClass2")
        .def(nb::init<std::vector<DihedralClass2Coeff>>(), nb::arg("rows"))
        .def_prop_ro("rows", &cpu::DihedralClass2::rows);
    nb::class_<ImproperClass2Coeff>(m, "ImproperClass2Coeff")
        .def(nb::init<int, double, double, double, double, double, double, double, double>(), nb::arg("type_id"),
             nb::arg("k"), nb::arg("chi0"), nb::arg("aa_k1"), nb::arg("aa_k2"), nb::arg("aa_k3"), nb::arg("aa_theta1"),
             nb::arg("aa_theta2"), nb::arg("aa_theta3"))
        .def_ro("type_id", &ImproperClass2Coeff::type_id)
        .def_ro("k", &ImproperClass2Coeff::k)
        .def_ro("chi0", &ImproperClass2Coeff::chi0)
        .def_ro("aa_k1", &ImproperClass2Coeff::aa_k1)
        .def_ro("aa_k2", &ImproperClass2Coeff::aa_k2)
        .def_ro("aa_k3", &ImproperClass2Coeff::aa_k3)
        .def_ro("aa_theta1", &ImproperClass2Coeff::aa_theta1)
        .def_ro("aa_theta2", &ImproperClass2Coeff::aa_theta2)
        .def_ro("aa_theta3", &ImproperClass2Coeff::aa_theta3);
    nb::class_<cpu::ImproperClass2, cpu::Component>(m, "ImproperClass2")
        .def(nb::init<std::vector<ImproperClass2Coeff>>(), nb::arg("rows"))
        .def_prop_ro("rows", &cpu::ImproperClass2::rows);
    nb::class_<cpu::PairLJClass2CoulLong, cpu::Component>(m, "PairLJClass2CoulLong")
        .def(nb::init<std::vector<LJTypeCoeff>, double, double, std::array<double, 3>, std::array<double, 3>, bool>(),
             nb::arg("rows"), nb::arg("alpha"), nb::arg("cutoff"), nb::arg("lj_weights"), nb::arg("coul_weights"),
             nb::arg("tail"));
    using Soft = cpu::PairLJClass2Soft;
    nb::class_<Soft, cpu::Component>(
        m, "PairLJClass2Soft",
        "Soft-core class-II 9-6 pair. Epsilon is the well depth and sigma the minimum distance at full coupling, "
        "in run units. Use lambda_ in [0,1] or {(i,j): [epsilon, sigma, lambda, optional cutoff]} with diagonals "
        "from type zero. Missing cross pairs mix by sixth powers and require equal couplings. "
        "Shift subtracts the cutoff energy. Special weights scale 1-2, 1-3 and 1-4 pairs.")
        .def(nb::init<double, double, double, double, double, double, bool, Weights>(), nb::arg("epsilon"),
             nb::arg("sigma"), nb::arg("cutoff"), nb::arg("alpha") = 0.5, nb::arg("n") = 2., nb::arg("lambda_") = 1.,
             nb::arg("shift") = false, nb::arg("special") = Weights{1, 1, 1})
        .def(nb::init<const Soft::Coeffs&, double, double, double, bool, Weights>(), nb::arg("coeffs"),
             nb::arg("cutoff"), nb::arg("alpha") = 0.5, nb::arg("n") = 2., nb::arg("shift") = false,
             nb::arg("special") = Weights{1, 1, 1})
        .def_prop_ro("epsilon", &Soft::epsilon, "Uniform depth in energy units, or None for typed wells.")
        .def_prop_ro("sigma", &Soft::sigma, "Uniform minimum distance in length units, or None for typed wells.")
        .def_prop_ro("lambda_", &Soft::lambda, "Uniform coupling, or None for typed wells.")
        .def_prop_ro("coeffs", &Soft::coeffs,
                     "Input rows keyed by (min type, max type), with (0, 0) for a uniform well.")
        .def_prop_ro("default_cutoff", &Soft::default_cutoff, "Input cutoff in length units before per-pair overrides.")
        .def_prop_ro("alpha", &Soft::alpha, "Dimensionless softness.")
        .def_prop_ro("n", &Soft::n, "Coupling exponent.")
        .def_prop_ro("shift", &Soft::shift, "Whether to subtract each well's cutoff energy.")
        .def_prop_ro("special", &Soft::special, "Weights for 1-2, 1-3 and 1-4 neighbors.")
        .def_prop_ro(
            "cutoff", [](const Soft& p) { return p.pair_cutoff(); }, "Largest interaction radius in run length units.");
#endif
}

void bind_pairs(nb::module_& m)
{
    nb::class_<cpu::task::PairLJCutParams>(m, "PairLJCut", "Lennard-Jones 12-6 pair potential.")
        .def(
            "__init__",
            [](cpu::task::PairLJCutParams* p, double epsilon, double sigma, double cutoff, double s12, double s13,
               double s14, bool energy_shift) {
                new (p) cpu::task::PairLJCutParams{epsilon, sigma, cutoff, s12, s13, s14, {}, {}, false, energy_shift};
            },
            nb::arg("epsilon"), nb::arg("sigma"), nb::arg("cutoff"), nb::arg("s12") = 1.0, nb::arg("s13") = 1.0,
            nb::arg("s14") = 1.0, nb::arg("energy_shift") = true,
            "Construct with epsilon [energy], sigma [length], and cutoff "
            "[length].\n\n"
            "s12, s13, s14 are the 1-2 / 1-3 / 1-4 pair weights. 0 drops that "
            "shell, a weight in (0, 1] scales that pair's energy and force. "
            "The default is (1, 1, 1). energy_shift subtracts V(cutoff) per "
            "pair; default on.")
        .def(
            "__init__",
            [](cpu::task::PairLJCutParams* p, std::vector<LJTypeCoeff> coeffs, double cutoff, double s12, double s13,
               double s14, bool energy_shift, std::string_view mix) {
                const auto rule = lj_mix(coeffs, mix);
                new (p) cpu::task::PairLJCutParams{0.0, 0.0,   cutoff,       s12, s13, s14, std::move(coeffs),
                                                   {},  false, energy_shift, rule};
            },
            nb::arg("coeffs"), nb::arg("cutoff"), nb::arg("s12") = 1.0, nb::arg("s13") = 1.0, nb::arg("s14") = 1.0,
            nb::arg("energy_shift") = true, nb::arg("mix") = "arithmetic",
            "Per-type form: a list of LJTypeCoeff rows (types are the frame's "
            "force-field type, molpy atoms.type_id) and the global cutoff "
            "[length]. Unlisted pairs use mix='arithmetic' (Lorentz-Berthelot), "
            "'geometric' or 'sixthpower' (Waldman-Hagler) for LJ parameters "
            "including the LJ cutoff. A type with no diagonal "
            "row has no LJ site. With energy_shift (default on) every pair is "
            "shifted at its own cutoff.")
        .def_prop_ro(
            "mix", [](const cpu::task::PairLJCutParams& p) { return kLJMixNames.at(static_cast<std::size_t>(p.mix)); },
            "Mixing rule for unlisted LJ pairs.")
        .def(
            "set_r4_attraction",
            [](cpu::task::PairLJCutParams& self, std::vector<R4TypeCoeff> rows) { self.r4 = std::move(rows); },
            nb::arg("rows"),
            "Replace the force-shifted r^-4 attraction rows (R4TypeCoeff). "
            "Needs the per-type form; the term is scaled by "
            "the same special-bond weight as LJ.")
        .def(
            "set_type_coeff",
            [](cpu::task::PairLJCutParams& self, const LJTypeCoeff& row) {
                if (!self.typed())
                {
                    throw std::logic_error("PairLJCut.set_type_coeff: this PairLJCut was built "
                                           "with a single epsilon/sigma and has no type table; "
                                           "construct it from a coefficient list instead");
                }
                self.coeffs.push_back(row);
            },
            nb::arg("row"),
            "Add or override one LJTypeCoeff row (a later row wins; a new "
            "type pair extends the table). Per-type form "
            "only, as cpu/cuda PairLJCut::set_type_coeff.")
        .def(
            "set_tail_correction", [](cpu::task::PairLJCutParams& self, bool on) { self.tail = on; }, nb::arg("on"),
            "Add the analytic LJ tail energy etail/V and pressure beyond "
            "each pair's cutoff (default off).");

    using Solvation = cpu::PairSolvationWindows;
    nb::class_<Solvation, cpu::Component>(m, "_PairSolvationWindows")
        .def(nb::init<double, double, double, double, const std::vector<std::array<double, 2>>&, std::array<double, 2>,
                      std::array<double, 2>>())
        .def("set_source", &Solvation::set_source)
        .def_prop_ro("results", &Solvation::results);

    using Cubic = cpu::PairLJCubic;
    nb::class_<Cubic, cpu::Component>(
        m, "PairLJCubic",
        "Lennard-Jones 12-6 with a cubic tail. Energy and force vanish at the derived cutoff. "
        "Supply epsilon and sigma or LJTypeCoeff rows without cutoffs. Missing crosses mix geometrically.")
        .def(nb::init<double, double, Weights>(), nb::arg("epsilon"), nb::arg("sigma"),
             nb::arg("special") = Weights{1, 1, 1})
        .def(nb::init<std::vector<LJTypeCoeff>, Weights>(), nb::arg("coeffs"), nb::arg("special") = Weights{1, 1, 1})
        .def_prop_ro("epsilon", &Cubic::epsilon, "Uniform depth in energy units, or None for typed wells.")
        .def_prop_ro("sigma", &Cubic::sigma, "Uniform zero crossing in length units, or None for typed wells.")
        .def_prop_ro("coeffs", &Cubic::coeffs, "Input rows before mixing, with one (0, 0) row for a uniform well.")
        .def_prop_ro("special", &Cubic::special, "Weights for 1-2, 1-3 and 1-4 neighbors.")
        .def_prop_ro("cutoff", &Cubic::pair_cutoff, "Largest interaction radius in run length units.");

    nb::class_<cpu::PairMartini3, cpu::Component>(m, "_PairMartini3")
        .def(nb::init<std::vector<LJTypeCoeff>, double, double, double>());

    using CutSoft = cpu::PairLJCutSoft;
    nb::class_<CutSoft, cpu::Component>(
        m, "PairLJCutSoft",
        "Soft-core LJ with independent couplings. Map every unordered zero-based type pair to "
        "[epsilon, sigma, lambda, optional cutoff] in run units. Use alpha > 0, amplitude exponent "
        "n >= 1 and special weights for 1-2, 1-3 and 1-4. Shift subtracts the coupled cutoff energy.")
        .def(nb::init<const std::map<std::pair<int, int>, std::vector<double>>&, double, double, double, bool,
                      Weights>(),
             nb::arg("coeffs"), nb::arg("cutoff"), nb::arg("alpha") = 0.5, nb::arg("n") = 1., nb::arg("shift") = false,
             nb::arg("special") = Weights{1, 1, 1})
        .def_prop_ro(
            "cutoff", [](const CutSoft& p) { return p.pair_cutoff(); }, "Largest pair cutoff [length].")
        .def("coupling", &CutSoft::coupling, nb::arg("i"), nb::arg("j"), "Dimensionless coupling of types i and j.")
        .def("dU_dlambda", &CutSoft::dU_dlambda, nb::arg("i"), nb::arg("j"),
             "Partial derivative [run energy] at fixed geometry and other couplings after evaluation.");

    nb::class_<cpu::PairLJExpand, cpu::Component>(
        m, "PairLJExpand",
        "Single-type LJ at r - delta in run units. Positive epsilon (energy), "
        "sigma and cutoff (length). Signed delta (length) requires cutoff + "
        "delta > 0. Excludes r >= cutoff + delta. The default shift subtracts "
        "ordinary LJ at that radius and can leave a jump. Singular at r = 0 "
        "or r = delta.")
        .def(nb::init<double, double, double, double, bool>(), nb::arg("epsilon"), nb::arg("sigma"), nb::arg("delta"),
             nb::arg("cutoff"), nb::arg("energy_shift") = true);

    using Colloid = cpu::PairColloid;
    nb::class_<Colloid, cpu::Component>(
        m, "PairColloid",
        "Integrated Lennard-Jones spheres and points. Map each unordered type pair to "
        "(Hamaker energy, sigma, diameter_i, diameter_j[, cutoff]) in run units. "
        "Zero diameter means a point. Center cutoffs must exceed contact. "
        "Shift subtracts the cutoff energy. Special weights scale 1-2, 1-3 and 1-4 pairs.")
        .def("__init__", &init_colloid, nb::arg("coeffs"), nb::arg("cutoff"), nb::arg("shift") = false,
             nb::arg("special") = Weights{1, 1, 1})
        .def_prop_ro(
            "cutoff", [](const Colloid& pair) { return pair.pair_cutoff(); }, "Largest center cutoff [length].");

    using Ufm = cpu::PairUhlenbeckFord;
    nb::class_<Ufm, cpu::Component>(
        m, "PairUhlenbeckFord",
        "Scaled Uhlenbeck–Ford repulsion -epsilon log(1-exp(-(r/sigma)^2)) for r < cutoff. "
        "Use energy and length in run units. Supply scalar parameters or a mapping from zero-based type "
        "pairs to [epsilon, sigma, optional cutoff]. Missing cross terms mix geometrically. Shift subtracts "
        "the cutoff energy. Special weights scale 1-2, 1-3 and 1-4 pairs. Active overlaps are singular.")
        .def(nb::init<double, double, double, bool, Weights>(), nb::arg("epsilon"), nb::arg("sigma"), nb::arg("cutoff"),
             nb::arg("shift") = false, nb::arg("special") = Weights{1, 1, 1})
        .def(nb::init<const Ufm::Coeffs&, double, bool, Weights>(), nb::arg("coeffs"), nb::arg("cutoff"),
             nb::arg("shift") = false, nb::arg("special") = Weights{1, 1, 1})
        .def_prop_ro("epsilon", &Ufm::epsilon, "Uniform strength in energy units or None for typed pairs.")
        .def_prop_ro("sigma", &Ufm::sigma, "Uniform range in length units or None for typed pairs.")
        .def_prop_ro("coeffs", &Ufm::coeffs, "Supplied rows in increasing type order.")
        .def_prop_ro("default_cutoff", &Ufm::default_cutoff, "Input radius in length units before overrides.")
        .def_prop_ro("shift", &Ufm::shift, "Whether to subtract the cutoff energy.")
        .def_prop_ro("special", &Ufm::special, "Weights for 1-2, 1-3 and 1-4 pairs.")
        .def_prop_ro(
            "cutoff", [](const Ufm& p) { return p.pair_cutoff(); }, "Largest resolved radius in length units.");

    nb::class_<cpu::PairLJSmooth, cpu::Component>(
        m, "PairLJSmooth",
        "Uniform LJ with unit weights and no tail correction. Use epsilon >= 0 (energy), "
        "sigma > 0 and 0 < inner <= cutoff (lengths). A cubic brings the radial force and "
        "its slope to zero across the shell. Equal radii give truncated LJ. Set energy_shift "
        "to remove the cutoff energy jump without changing the forces.")
        .def(nb::init<double, double, double, double, bool>(), nb::arg("epsilon"), nb::arg("sigma"), nb::arg("inner"),
             nb::arg("cutoff"), nb::arg("energy_shift") = false)
        .def_prop_ro("epsilon", &cpu::PairLJSmooth::epsilon)
        .def_prop_ro("sigma", &cpu::PairLJSmooth::sigma)
        .def_prop_ro("inner", &cpu::PairLJSmooth::inner)
        .def_prop_ro("cutoff", [](const cpu::PairLJSmooth& pair) { return pair.pair_cutoff(); })
        .def_prop_ro("energy_shift", &cpu::PairLJSmooth::energy_shift);

    using SmoothMorse = cpu::PairMorseSmoothLinear;
    nb::class_<SmoothMorse, cpu::Component>(
        m, "PairMorseSmoothLinear",
        "Morse well with its cutoff tangent subtracted, so both energy and force vanish at cutoff. "
        "Supply D >= 0 in energy, alpha > 0 in inverse length and positive r0 and cutoff in length. "
        "Alternatively supply every unordered zero-based type pair as (D, alpha, r0[, cutoff]). "
        "Register a NeighborList covering the largest cutoff. Special weights in [0,1] scale "
        "1-2, 1-3 and 1-4 pairs. Coincident sites with nonzero weight and depth raise RuntimeError.")
        .def(nb::init<double, double, double, double, Weights>(), nb::arg("D"), nb::arg("alpha"), nb::arg("r0"),
             nb::arg("cutoff"), nb::arg("special") = Weights{1, 1, 1})
        .def(nb::init<const std::map<std::pair<int, int>, std::vector<double>>&, double, Weights>(), nb::arg("coeffs"),
             nb::arg("cutoff"), nb::arg("special") = Weights{1, 1, 1})
        .def_prop_ro("coeffs", &SmoothMorse::coeffs, "Copy of the rows with resolved cutoffs, uniform at (0,0).")
        .def_prop_ro("special", &SmoothMorse::special, "Weights for 1-2, 1-3 and 1-4 pairs.")
        .def_prop_ro("cutoff", &SmoothMorse::pair_cutoff, "Largest interaction radius in run length units.");

    nb::class_<cpu::PairBornGauss, cpu::Component>(
        m, "PairBornGauss",
        "Bomont–Bretonnet A0 exp(-alpha r) - A1 exp(-beta (r-r0)^2). "
        "Supply amplitudes in energy, positive alpha in inverse length, positive beta in inverse "
        "length squared and r0 and cutoff in length. Alternatively map every unordered zero-based "
        "type pair to (A0, alpha, A1, beta, r0). energy_shift subtracts U(cutoff). "
        "Each special weight for 1-2, 1-3 and 1-4 interactions must be in [0, 1]. "
        "Zero weight excludes the pair. Other coincident sites raise RuntimeError if A0 != 0 "
        "or both A1 != 0 and r0 != 0. A pure Gaussian centered at zero has zero force there. "
        "Register a covering NeighborList.")
        .def(nb::init<double, double, double, double, double, double, bool, Weights>(), nb::arg("A0"), nb::arg("alpha"),
             nb::arg("A1"), nb::arg("beta"), nb::arg("r0"), nb::arg("cutoff"), nb::arg("energy_shift") = false,
             nb::arg("special") = Weights{1, 1, 1})
        .def(nb::init<const cpu::PairBornGauss::TypePairs&, double, bool, Weights>(), nb::arg("coeffs"),
             nb::arg("cutoff"), nb::arg("energy_shift") = false, nb::arg("special") = Weights{1, 1, 1})
        .def_prop_ro("coeffs", &cpu::PairBornGauss::coeffs,
                     "Copy of the uniform row or a dictionary of rows keyed by (i, j) with i <= j.")
        .def_prop_ro("energy_shift", &cpu::PairBornGauss::energy_shift, "Whether cutoff energy subtraction is enabled.")
        .def_prop_ro("special", &cpu::PairBornGauss::special, "Weights for 1-2, 1-3 and 1-4 interactions.")
        .def_prop_ro(
            "cutoff", [](const cpu::PairBornGauss& p) { return p.pair_cutoff(); },
            "Common interaction radius in run length units.");

    using Table = cpu::PairTable;
    using Column = std::vector<double>;
    nb::class_<Table, cpu::Component>(m, "PairTable",
                                      "Interpolate energy and F/r independently in squared distance with "
                                      "interpolation='linear' (default) or 'spline' (clamped cubic). "
                                      "Supply increasing radii, "
                                      "energies and radial forces in run units, or map every unordered type "
                                      "pair to (radii, energy, force, cutoff, fprime, rsq). Use None for "
                                      "the last radius and secant slopes. rsq regenerates radii uniformly "
                                      "in squared distance. Special weights apply to 1-2, 1-3 and 1-4.")
        .def(nb::init<Column, Column, Column, int, std::optional<double>, std::optional<std::array<double, 2>>, bool,
                      Weights, const std::string&>(),
             nb::arg("radii"), nb::arg("energy"), nb::arg("force"), nb::arg("length"), nb::arg("cutoff") = nb::none(),
             nb::arg("fprime") = nb::none(), nb::arg("rsq") = false, nb::arg("special") = Weights{1, 1, 1},
             nb::arg("interpolation") = "linear")
        .def(nb::init<const std::map<std::pair<int, int>, Table::Samples>&, int, Weights, const std::string&>(),
             nb::arg("coeffs"), nb::arg("length"), nb::arg("special") = Weights{1, 1, 1},
             nb::arg("interpolation") = "linear")
        .def_prop_ro("interpolation", &Table::interpolation, "Squared-distance lookup mode, 'linear' or 'spline'.")
        .def_prop_ro(
            "cutoff", [](const Table& p) { return p.pair_cutoff(); },
            "Largest interaction radius in run length units.");

    using Buffered = cpu::PairBuffered147;
    using Overrides = std::map<std::pair<int, int>, std::array<double, 2>>;
    nb::class_<Buffered>(
        m, "PairBuffered147",
        "Buffered 14-7 van der Waals energy. Map each type to (R-min diameter, well depth[, reduction]) "
        "in run units. A reduction in (0,1) moves a singly bonded site towards its parent. "
        "Supply Frame bonds and a bound on reduced bond lengths. Import builds the special list "
        "automatically. The switch starts at taper "
        "(default 0.9 cutoff). Special scales cover 1-2 through 1-5. Pair overrides give (R, depth).")
        .def(nb::init<const std::map<int, std::vector<double>>&, double, double, std::optional<double>,
                      std::array<double, 4>, const Overrides&>(),
             nb::arg("coeffs"), nb::arg("cutoff"), nb::kw_only(), nb::arg("bond_bound"), nb::arg("taper") = nb::none(),
             nb::arg("special") = std::array<double, 4>{0, 0, 1, 1}, nb::arg("overrides") = Overrides{})
        .def_prop_ro("coeffs", &Buffered::coeffs, "Supplied diameter, depth and optional reduction by type ID.")
        .def_prop_ro("overrides", &Buffered::overrides, "Supplied pair distances and depths by type pair.")
        .def_prop_ro("bond_bound", &Buffered::bond_bound, "Maximum reduced bond length in run length units.")
        .def_prop_ro("taper", &Buffered::taper, "Resolved switch onset in run length units.")
        .def_prop_ro("special", &Buffered::special, "Weights for 1-2 through 1-5 pairs.")
        .def_prop_ro("cutoff", &Buffered::cutoff, "Outer site cutoff in run length units.")
        .def_prop_ro("neighbor_cutoff", &Buffered::neighbor_cutoff, "Required atomic list reach before skin.");

    using Density = cpu::PairLocalDensity;
    nb::class_<Density, cpu::Component>(
        m, "PairLocalDensity",
        "Local execution with a covering NeighborList. Each window is (inner, outer, center_types, "
        "neighbor_types, rho_min, rho_max, energies). Use run lengths and energies, dimensionless "
        "density bounds and uniformly spaced samples with flat endpoint tangents.")
        .def(nb::init<std::vector<Density::Window>>(), nb::arg("windows"))
        .def_prop_ro("windows", &Density::windows, "Input windows in channel order.")
        .def_prop_ro(
            "cutoff", [](const Density& p) { return p.pair_cutoff(); }, "Largest outer length before skin.")
        .def_prop_ro("channel_energies", &Density::channel_energies, "Last site sums in run energy units.");

    using E3B = cpu::PairE3B;
    nb::class_<E3B>(
        m, "PairE3B",
        "Additive E3B water correction for consecutive O,H,H tags. Use preset 2011 or 2015 in real or metal "
        "units, or give energies, inverse-length decays and lengths in run units. Each O-H must stay within "
        "bond_bound.")
        .def(nb::init<int, int, int>(), nb::arg("type_O"), nb::arg("type_H"), nb::arg("preset"))
        .def(nb::init<int, int, double, double, double, double, double, double, double, double, double, double>(),
             nb::arg("type_O"), nb::arg("type_H"), nb::arg("ea"), nb::arg("eb"), nb::arg("ec"), nb::arg("e2"),
             nb::arg("k3"), nb::arg("k2"), nb::arg("rs"), nb::arg("rc3"), nb::arg("rc2"), nb::arg("bond_bound"))
        .def(
            "neighbor_cutoff", [](const E3B& pair) { return pair.neighbor_cutoff(); }, "Required reach before skin.")
        .def_prop_ro("type_O", &E3B::type_O, "Oxygen type ID.")
        .def_prop_ro("type_H", &E3B::type_H, "Hydrogen type ID.")
        .def_prop_ro("preset", &E3B::preset, "Publication year or None for explicit coefficients.")
        .def_prop_ro("ea", &E3B::ea, "Double donation coefficient (kJ/mol for presets, run units otherwise).")
        .def_prop_ro("eb", &E3B::eb, "Chain coefficient (kJ/mol for presets, run units otherwise).")
        .def_prop_ro("ec", &E3B::ec, "Double acceptance coefficient (kJ/mol for presets, run units otherwise).")
        .def_prop_ro("e2", &E3B::e2, "Oxygen pair prefactor (kJ/mol for presets, run units otherwise).")
        .def_prop_ro("k3", &E3B::k3, "Contact decay (inverse Å for presets, run units otherwise).")
        .def_prop_ro("k2", &E3B::k2, "Oxygen pair decay (inverse Å for presets, run units otherwise).")
        .def_prop_ro("rs", &E3B::rs, "Contact switch start (Å for presets, run units otherwise).")
        .def_prop_ro("rc3", &E3B::rc3, "Contact cutoff (Å for presets, run units otherwise).")
        .def_prop_ro("rc2", &E3B::rc2, "Oxygen pair cutoff (Å for presets, run units otherwise).")
        .def_prop_ro("bond_bound", &E3B::bond_bound, "Maximum O-H length (Å for presets, run units otherwise).")
        .def_prop_ro("two_body_energy", &E3B::two_body_energy, "Last oxygen pair energy in run units.")
        .def_prop_ro("donor_energy", &E3B::donor_energy, "Last double donation energy in run units.")
        .def_prop_ro("chain_energy", &E3B::chain_energy, "Last chain energy in run units.")
        .def_prop_ro("acceptor_energy", &E3B::acceptor_energy, "Last double acceptance energy in run units.");

    using LongWater = cpu::PairLJCutTip4pLong;
    nb::class_<LongWater>(m, "PairLJCutTip4pLong",
                          "Screened implicit TIP4P. Use radians and run units, g in inverse "
                          "length. Shell weights follow bond distance.")
        .def(nb::init<int, int, double, double, double, double, double, double, double, double, bool, Weights, Weights,
                      bool>(),
             nb::arg("type_O"), nb::arg("type_H"), nb::arg("qdist"), nb::arg("r_oh"), nb::arg("theta_hoh"),
             nb::arg("epsilon_OO"), nb::arg("sigma_OO"), nb::arg("cut_lj"), nb::arg("cut_coul"), nb::arg("g"),
             nb::arg("shift") = true, nb::arg("lj_weights") = Weights{1, 1, 1},
             nb::arg("coul_weights") = Weights{1, 1, 1}, nb::arg("isolated") = false)
        .def("neighbor_cutoff", [](const LongWater& pair) { return pair.neighbor_cutoff(); })
        .def_prop_ro("lj_energy", &LongWater::lj_energy, "Last LJ energy in run units.")
        .def_prop_ro("coul_energy", &LongWater::coul_energy, "Last screened energy in run units.");
#ifdef ATV_HAS_KSPACE
    nb::class_<cpu::KSpacePPPM>(m, "KSpacePPPMTip4p",
                                "Local ik mesh using geometry and splitting from pair. For a neutral "
                                "orthorhombic film periodic in xy and open in z, set slab_factor > 1 "
                                "and include the padding in mesh[2]. Slab stress is unsupported.")
        .def(nb::init<const LongWater&, std::array<int, 3>, int, std::optional<double>>(), nb::arg("pair"),
             nb::arg("mesh"), nb::arg("order") = 5, nb::arg("slab_factor") = nb::none())
        .def_prop_ro("slab_factor", &cpu::KSpacePPPM::slab_factor, "Reciprocal z multiplier or None for 3D.");
#endif
    const auto bind_point_pair = []<class PairType>(nb::class_<PairType>& cls) {
        cls.def_prop_ro("cut_lj", [](const PairType& pair) { return pair.cut_lj(); })
            .def_prop_ro("cut_coul", [](const PairType& pair) { return pair.cut_coul(); })
            .def_prop_ro("neighbor_cutoff", [](const PairType& pair) { return pair.neighbor_cutoff(); })
            .def_prop_ro(
                "special_bonds", [](const PairType& pair) { return pair.special_bonds(); },
                "LJ then electrostatic weights for shells 1-2 to 1-4.")
            .def(
                "set_special_bonds",
                [](PairType& pair, double lj12, double lj13, double lj14, double c12, double c13, double c14) {
                    pair.set_special_bonds(lj12, lj13, lj14, c12, c13, c14);
                },
                nb::arg("lj12"), nb::arg("lj13"), nb::arg("lj14"), nb::arg("c12"), nb::arg("c13"), nb::arg("c14"),
                "Before build, set LJ and electrostatic shell weights (default zero).");
    };
    using Dipole = cpu::PairLJDipoleCut;
    nb::class_<Dipole> dipole(
        m, "PairLJDipoleCut",
        "LJ and permanent point dipoles. Supply charge and mux, muy, muz (charge times length). "
        "Returns tqx, tqy, tqz in energy units. Local Evaluate and MD keep moments fixed during each run. "
        "Edit moment values between MD calls to refresh forces and torques before the next kick.");
    bind_point_pair(dipole);
    dipole
        .def(nb::init<std::vector<LJTypeCoeff>, double, std::optional<double>>(), nb::arg("coeffs"), nb::arg("cut_lj"),
             nb::arg("cut_coul") = nb::none())
        .def_prop_ro("energy_shift", &Dipole::energy_shift)
        .def("set_energy_shift", &Dipole::set_energy_shift, nb::arg("on"), "Before build, shift only the LJ energy.");

    using ShiftedDipole = cpu::PairLJSFDipoleSF;
    nb::class_<ShiftedDipole> shifted_dipole(
        m, "PairLJSFDipoleSF",
        "Force-shifted LJ and fixed point dipoles. Supply charge and mux, muy, muz (charge times length). "
        "Evaluate and local MD return tqx, tqy, tqz in energy units. A row cutoff sets both radii.");
    bind_point_pair(shifted_dipole);
    shifted_dipole
        .def(nb::init<std::vector<LJTypeCoeff>, double, std::optional<double>, double>(), nb::arg("coeffs"),
             nb::arg("cut_lj"), nb::arg("cut_coul") = nb::none(), nb::arg("scale") = 1.)
        .def_prop_ro("scale", &ShiftedDipole::scale)
        .def("electrostatics", &ShiftedDipole::electrostatics, nb::arg("i"), nb::arg("j"),
             "Return the effective (scale, cut_coul) tuple for either order of the type pair.")
        .def("set_electrostatics", &ShiftedDipole::set_electrostatics, nb::arg("i"), nb::arg("j"), nb::arg("scale"),
             nb::arg("cut_coul") = nb::none(),
             "Override the scale and optionally the radius for a symmetric type pair.");

    using Tip4p = cpu::PairLJCutTip4pCut;
    nb::class_<Tip4p>(m, "PairLJCutTip4pCut",
                      "Implicit TIP4P for local Evaluate. Use run-style lengths, energies "
                      "and charges, and theta_hoh in radians. An oxygen with tag t needs "
                      "hydrogens tagged t+1 and t+2. Without cut_coul the Coulomb cutoff is cut_lj.")
        .def(nb::init<int, int, double, double, double, double, double, double, std::optional<double>>(),
             nb::arg("type_O"), nb::arg("type_H"), nb::arg("qdist"), nb::arg("r_oh"), nb::arg("theta_hoh"),
             nb::arg("epsilon_OO"), nb::arg("sigma_OO"), nb::arg("cut_lj"), nb::arg("cut_coul") = nb::none())
        .def("set_special_bonds", &Tip4p::set_special_bonds, nb::arg("s12"), nb::arg("s13"), nb::arg("s14"),
             "Set shared LJ and Coulomb shell weights.")
        .def("neighbor_cutoff", &Tip4p::neighbor_cutoff, "Required neighbor reach before skin.")
        .def("alpha", &Tip4p::alpha, "Dimensionless bisector coefficient.")
        .def("qdist", &Tip4p::qdist, "Equilibrium O to M distance in run length units.");
}

void bind_charged_and_soft_pairs(nb::module_& m)
{
    nb::class_<cpu::task::PairLJCutCoulLongParams>(
        m, "PairLJCutCoulLong",
        "Fused typed Lennard-Jones + Ewald real-space Coulomb, on CPU and CUDA "
        "MD.\n\n"
        "The real-space half of an Ewald split: the run must also install "
        "a reciprocal solver at the same alpha. Defaults match the C++ class: Amber "
        "special bonds (LJ 0/0/0.5, Coulomb 0/0/5/6) and LJ shifted at each "
        "pair's own cutoff.")
        .def(
            "__init__",
            [](cpu::task::PairLJCutCoulLongParams* p, std::vector<LJTypeCoeff> coeffs, double alpha, double cutoff,
               std::string_view mix) {
                const auto rule = lj_mix(coeffs, mix);
                new (p) cpu::task::PairLJCutCoulLongParams{
                    .coeffs = std::move(coeffs), .alpha = alpha, .cutoff = cutoff, .mix = rule};
            },
            nb::arg("coeffs"), nb::arg("alpha"), nb::arg("cutoff"), nb::arg("mix") = "arithmetic",
            "Construct from LJTypeCoeff rows, the Ewald alpha [1/length] and "
            "the Coulomb (and global LJ) cutoff [length]. Unlisted pairs mix "
            "by 'arithmetic' (default), 'geometric' or 'sixthpower', including their LJ cutoffs.")
        .def_prop_ro(
            "mix",
            [](const cpu::task::PairLJCutCoulLongParams& p) { return kLJMixNames.at(static_cast<std::size_t>(p.mix)); },
            "Mixing rule for unlisted LJ pairs.")
        .def(
            "set_special_bonds",
            [](cpu::task::PairLJCutCoulLongParams& self, double lj12, double lj13, double lj14, double c12, double c13,
               double c14) {
                self.lj12 = lj12;
                self.lj13 = lj13;
                self.lj14 = lj14;
                self.c12 = c12;
                self.c13 = c13;
                self.c14 = c14;
            },
            nb::arg("lj12"), nb::arg("lj13"), nb::arg("lj14"), nb::arg("c12"), nb::arg("c13"), nb::arg("c14"),
            "Set the 1-2 / 1-3 / 1-4 LJ and Coulomb weights.")
        .def(
            "set_special_bonds_amber",
            [](cpu::task::PairLJCutCoulLongParams& self) {
                self.lj12 = self.lj13 = 0.0;
                self.lj14 = 0.5;
                self.c12 = self.c13 = 0.0;
                self.c14 = 5.0 / 6.0;
            },
            "Set the Amber 1-4 weights (the default).")
        .def(
            "set_force_switch",
            [](cpu::task::PairLJCutCoulLongParams& self, double inner) {
                self.switch_inner = ATV::internal::LJForceSwitch::checked_inner(inner);
            },
            nb::arg("inner"),
            "Force switch of the LJ term from inner [length] to each pair's "
            "LJ cutoff; bonded pairs keep plain LJ; 0 disables it. "
            "Incompatible with set_tail_correction.")
        .def(
            "set_potential_switch",
            [](cpu::task::PairLJCutCoulLongParams& self, double inner) {
                self.potential_switch = ATV::internal::checked_lj_potential_switch(inner);
            },
            nb::arg("inner"),
            "Multiply the LJ energy by 1 - 10x^3 + 15x^4 - 6x^5, x = (r - inner)/(cutoff - inner), "
            "from inner [length] to each pair's LJ cutoff; bonded pairs keep plain LJ; 0 disables it. "
            "Incompatible with set_force_switch and set_tail_correction.")
        .def(
            "set_energy_shift", [](cpu::task::PairLJCutCoulLongParams& self, bool on) { self.energy_shift = on; },
            nb::arg("on"), "Shift the LJ energy to zero at the cutoff (default on).")
        .def(
            "set_r4_attraction",
            [](cpu::task::PairLJCutCoulLongParams& self, std::vector<R4TypeCoeff> rows) { self.r4 = std::move(rows); },
            nb::arg("rows"),
            "Replace the force-shifted r^-4 attraction rows (R4TypeCoeff); "
            "scaled by the LJ special weight.")
        .def(
            "set_type_coeff",
            [](cpu::task::PairLJCutCoulLongParams& self, const LJTypeCoeff& row) { self.coeffs.push_back(row); },
            nb::arg("row"),
            "Add or override one LJTypeCoeff row (a later row wins; a new "
            "type pair extends the table).")
        .def(
            "set_tail_correction", [](cpu::task::PairLJCutCoulLongParams& self, bool on) { self.tail = on; },
            nb::arg("on"),
            "Add the analytic LJ tail energy etail/V and pressure beyond "
            "each pair's own LJ cutoff (default off).");

    auto soft_properties = [](auto& cls) {
        using Params = std::decay_t<decltype(cls)>::Type;
        cls.def("_unmounted_copy", [](Params p) {
            p.mounted.reset();
            return p;
        });
        cls.def_prop_ro(
               "lambda_", [](const Params& p) { return p.coupling; }, "Dimensionless coupling in [0, 1].")
            .def_ro("cross_only", &Params::cross_only,
                    "Couple only unlike atoms.group_mask labels (1 or 2), keeping like pairs hard.")
            .def("set_lambda", &Params::set_lambda, nb::arg("lambda_"),
                 "Set the dimensionless coupling, in [0, 1] and below 1 when p < 1, between runs.")
            .def(
                "dU_dlambda", [](const Params& p) { return p.derivative(); },
                "Extensive derivative in run energy units after a successful "
                "run at this coupling.");
    };
    auto lj_soft = nb::class_<python::LJSoftParams>(m, "PairLJSoft",
                                                    "Beutler soft-core LJ in run units. "
                                                    "Coupling lambda_ is dimensionless.")
                       .def(nb::init<double, double, double, double, double, double, bool>(), nb::arg("epsilon"),
                            nb::arg("sigma"), nb::arg("cutoff"), nb::arg("alpha") = 0.5, nb::arg("p") = 1.,
                            nb::arg("lambda_") = 1., nb::arg("cross_only") = false);
    soft_properties(lj_soft);
    auto coul_soft =
        nb::class_<python::CoulSoftParams>(m, "PairCoulSoft",
                                           "Beutler soft-core Coulomb in run "
                                           "units. Requires per-atom charges.")
            .def(nb::init<double, double, double, double, double, bool>(), nb::arg("cutoff"), nb::arg("sigma_c"),
                 nb::arg("alpha") = 0.5, nb::arg("p") = 1., nb::arg("lambda_") = 1., nb::arg("cross_only") = false);

    soft_properties(coul_soft);

    nb::class_<cpu::task::PairMorseParams>(m, "PairMorse",
                                           "Morse pair potential V = D(1 - exp(-alpha(r - r0)))^2, shifted to "
                                           "zero at the cutoff.\n\n"
                                           "The textbook model of a chemical bond: a minimum at r0, harmonic for "
                                           "small displacements, and — unlike a spring — flattening out to the "
                                           "finite dissociation energy D as r grows, so the bond can break. "
                                           "alpha sets how fast that flattening happens; a large alpha is a "
                                           "narrow, stiff well.\n\n"
                                           "Install a NeighborList covering the cutoff for bulk systems.")
        .def(
            "__init__",
            [](cpu::task::PairMorseParams* p, double D, double alpha, double r0, double cutoff) {
                new (p) cpu::task::PairMorseParams{D, alpha, r0, cutoff};
            },
            nb::arg("D"), nb::arg("alpha"), nb::arg("r0"), nb::arg("cutoff"),
            "Construct with well depth D [energy], width alpha [1/length], "
            "equilibrium separation r0 [length], and cutoff [length].");

    nb::class_<cpu::task::PairBuckParams>(m, "PairBuck",
                                          "Buckingham pair potential U = A exp(-r/rho) - C/r^6, shifted at the "
                                          "cutoff .\n\n"
                                          "The two terms are the two physical effects of a closed-shell pair. "
                                          "The Born-Mayer exponential is Pauli repulsion — the energy cost of "
                                          "forcing two filled electron clouds to overlap, falling off over the "
                                          "softness length rho. The -C/r^6 term is London dispersion, the "
                                          "attraction between the instantaneous dipoles two polarizable atoms "
                                          "induce in each other.\n\n"
                                          "Single-type: one (A, rho, C) applies to every pair. Mind the "
                                          "short-range limit — the Born-Mayer wall is finite while -C/r^6 is "
                                          "not, so Buckingham has a spurious attractive collapse as r -> 0 that "
                                          "PairBorn's +D/r^8 term cures.")
        .def(
            "__init__",
            [](cpu::task::PairBuckParams* p, double A, double rho, double C, double cutoff) {
                new (p) cpu::task::PairBuckParams{A, rho, C, cutoff};
            },
            nb::arg("A"), nb::arg("rho"), nb::arg("C"), nb::arg("cutoff"),
            "Construct with Born-Mayer prefactor A [energy], softness length "
            "rho [length], dispersion coefficient C [energy*length^6], and "
            "cutoff [length].");

    nb::class_<cpu::task::PairBornParams>(m, "PairBorn",
                                          "Born-Mayer-Huggins pair table U = A exp((sigma - r)/rho) - C/r^6 + "
                                          "D/r^8, shifted at the cutoff unless energy_shift=False — the "
                                          "Fumi-Tosi short-range half of a molten-salt model. Add the Coulomb "
                                          "term as a separate evaluator. Tosi-Fumi tables write the r^-8 term as "
                                          "-D/r^8, so pass -D.\n\n"
                                          "The table is per TYPE PAIR and the keys are FORCE-FIELD TYPES: the "
                                          "frame's per-atom type column is filled from the molpy `atoms.type_id` "
                                          "column (u64), not from `atomic_number` (the species), and the keys "
                                          "are used as-is.\n\n"
                                          "Every interacting pair must be listed, and the table is symmetric in "
                                          "(i, j). An unlisted pair does NOT interact: Fumi-Tosi parameters are "
                                          "not Lorentz-Berthelot, so there is no mixing rule to fall back on.")
        .def(
            "__init__",
            [](cpu::task::PairBornParams* p, std::vector<int> type_i, std::vector<int> type_j, std::vector<double> A,
               std::vector<double> rho, std::vector<double> sigma, std::vector<double> C, std::vector<double> D,
               double cutoff, bool energy_shift) {
                new (p) cpu::task::PairBornParams{std::move(type_i), std::move(type_j), std::move(A), std::move(rho),
                                                  std::move(sigma),  std::move(C),      std::move(D), cutoff,
                                                  energy_shift};
            },
            nb::arg("type_i"), nb::arg("type_j"), nb::arg("A"), nb::arg("rho"), nb::arg("sigma"), nb::arg("C"),
            nb::arg("D"), nb::arg("cutoff"), nb::arg("energy_shift") = true,
            "Construct from PARALLEL sequences, one entry per table row: "
            "type_i / type_j (force-field types, atoms.type_id), A [energy], "
            "rho [length], sigma [length], C [energy*length^6], D "
            "[energy*length^8], plus the one shared cutoff [length].\n\n"
            "All seven sequences are one table seen column-wise and must have "
            "the same length. A single-type model is one row, e.g. "
            "type_i=[18], type_j=[18], A=[1000.0], ...\n\n"
            "This object is a plain parameter record and validates nothing; "
            "the table is transposed into coefficient rows when the evaluator "
            "is installed, so a length mismatch raises ValueError from "
            "MD.set_evaluator(...), not from here — the same arrangement as "
            "XYZ and MD.set_record(...).\n\n"
            "energy_shift: subtract U(r_c) per pair (default True; forces are "
            "unaffected).")
        .def(
            "set_tail_correction", [](cpu::task::PairBornParams& self, bool on) { self.tail = on; }, nb::arg("on"),
            "Add the analytic homogeneous-fluid tail energy and pressure "
            "beyond the cutoff for every type pair (default off).");

    nb::class_<cpu::task::PairYukawaParams>(m, "PairYukawa",
                                            "Screened-Coulomb (Yukawa) pair potential U = A exp(-kappa r)/r, "
                                            "shifted at the cutoff.\n\n"
                                            "SCREENING is what a cloud of mobile opposite charges — counter-ions "
                                            "around a colloid, electrons in a plasma — does to a bare charge: it "
                                            "neutralizes it beyond a distance 1/kappa, turning the 1/r Coulomb "
                                            "tail into an exponentially cut one. kappa = 0 recovers unscreened "
                                            "A/r.\n\n"
                                            "Despite the name it reads NO per-atom charge column: the amplitude A "
                                            "is the whole interaction strength, which is what makes this a "
                                            "colloid / screened-plasma model rather than an electrostatic one. "
                                            "For real charges use PairCoulCut, or CoulLong + KSpacePME.")
        .def(
            "__init__",
            [](cpu::task::PairYukawaParams* p, double A, double kappa, double cutoff) {
                new (p) cpu::task::PairYukawaParams{A, kappa, cutoff};
            },
            nb::arg("A"), nb::arg("kappa"), nb::arg("cutoff"),
            "Construct with amplitude A [energy*length] (positive is "
            "repulsive), "
            "screening wavenumber kappa [1/length], and cutoff [length].");

    nb::class_<cpu::task::PairWcaParams>(m, "PairWCA",
                                         "Weeks-Chandler-Andersen pair potential: Lennard-Jones 12-6 cut and "
                                         "shifted at r_c = 2^(1/6) sigma, so U(r_c) = F(r_c) = 0 and the style "
                                         "is purely repulsive.\n\n"
                                         "There is no cutoff argument, deliberately: the cutoff is DERIVED "
                                         "from sigma (the LJ minimum), not chosen — that is the definition of "
                                         "the style. Beyond it the contribution is exactly zero, not merely "
                                         "small.")
        .def(
            "__init__",
            [](cpu::task::PairWcaParams* p, double epsilon, double sigma) {
                new (p) cpu::task::PairWcaParams{epsilon, sigma};
            },
            nb::arg("epsilon"), nb::arg("sigma"),
            "Construct with the parent LJ well depth epsilon [energy] and "
            "length "
            "scale sigma [length].");

    nb::class_<cpu::task::PairDpdParams>(m, "PairDpd",
                                         "Groot-Warren dissipative particle dynamics (DPD).\n\n"
                                         "One amplitude a applies to all pairs. Inside the cutoff, w = 1 - "
                                         "r/cutoff. The soft repulsion a w acts along r_i - r_j and contributes "
                                         "energy a cutoff w^2 / 2. Stress includes only its conservative "
                                         "virial.\n\n"
                                         "DPD supplies a pairwise thermostat with sigma^2 = 2 gamma k_B T. "
                                         "Use it with an integrator and omit other thermostats. MD uses the "
                                         "integrator timestep for the 1/sqrt(dt) noise scale. Single points "
                                         "use the constructor dt.\n\n"
                                         "The random draw repeats for the same seed, step and sorted global "
                                         "atom tags, even after row reordering. Set gamma = 0 to disable "
                                         "drag and noise and make the force independent of step.")
        .def(
            "__init__",
            [](cpu::task::PairDpdParams* p, double a, double gamma, double temperature, double cutoff, double dt,
               std::uint64_t seed) { new (p) cpu::task::PairDpdParams{a, gamma, temperature, cutoff, dt, seed}; },
            nb::arg("a"), nb::arg("gamma"), nb::arg("temperature"), nb::arg("cutoff"), nb::arg("dt"),
            nb::arg("seed") = static_cast<std::uint64_t>(1),
            "Use run units for a [force], gamma [energy*time/length^2], "
            "temperature [temperature], cutoff [length] and dt [time]. "
            "The random seed is dimensionless.");
}

void bind_bonds_and_torsions(nb::module_& m)
{
    nb::class_<cpu::BondFeneExpand, cpu::Component>(m, "BondFeneExpand",
                                                    "FENE spring and repulsive LJ core at signed r - delta. Per-type K "
                                                    "(energy/length²), R0 (length), epsilon (energy), sigma and delta "
                                                    "(length). Exclude bonded LJ pairs. Clamps q below 0.1 and rejects "
                                                    "q <= -3, r = 0 or r = delta. Local Evaluate and MD only. Device "
                                                    "clamp warnings are reported at retrieval. "
                                                    "Omit delta for zero offset.")
        .def(nb::init<std::vector<double>, std::vector<double>, std::vector<double>, std::vector<double>>(),
             nb::arg("K"), nb::arg("R0"), nb::arg("epsilon"), nb::arg("sigma"))
        .def(nb::init<std::vector<double>, std::vector<double>, std::vector<double>, std::vector<double>,
                      std::vector<double>>(),
             nb::arg("K"), nb::arg("R0"), nb::arg("epsilon"), nb::arg("sigma"), nb::arg("delta"));

    nb::class_<cpu::DihedralCosineShiftExp, cpu::Component>(
        m, "DihedralCosineShiftExp",
        "Exponential shifted-cosine torsion. Supply umin (run energy), phi0 (radians) and a (dimensionless) "
        "per zero-based type. At a=0 the energy is -umin*(1+cos(phi-phi0))/2. Requires defined planes.")
        .def(nb::init<std::vector<double>, std::vector<double>, std::vector<double>>(), nb::arg("umin"),
             nb::arg("phi0"), nb::arg("a"))
        .def_prop_ro("umin", &cpu::DihedralCosineShiftExp::umin)
        .def_prop_ro("phi0", &cpu::DihedralCosineShiftExp::phi0)
        .def_prop_ro("a", &cpu::DihedralCosineShiftExp::a);

    nb::class_<cpu::BondFeneNM, cpu::Component>(
        m, "BondFeneNM",
        "FENE with an unshifted n-m core for r < r0. Supply K [energy/length²], R0 [length], "
        "E0 [energy], r0 [length] and distinct positive exponents n, m per zero-based bond type. "
        "Clamps q = 1 - (r/R0)**2 below 0.02 and rejects q <= -0.21 or coincidence. "
        "Exclude directly bonded LJ pairs on the pair evaluator.")
        .def(nb::init<const std::vector<double>&, const std::vector<double>&, const std::vector<double>&,
                      const std::vector<double>&, const std::vector<double>&, const std::vector<double>&>(),
             nb::arg("K"), nb::arg("R0"), nb::arg("E0"), nb::arg("r0"), nb::arg("n"), nb::arg("m"))
        .def_prop_ro("K", &cpu::BondFeneNM::K)
        .def_prop_ro("R0", &cpu::BondFeneNM::R0)
        .def_prop_ro("E0", &cpu::BondFeneNM::E0)
        .def_prop_ro("r0", &cpu::BondFeneNM::r0)
        .def_prop_ro("n", &cpu::BondFeneNM::n)
        .def_prop_ro("m", &cpu::BondFeneNM::m);

    nb::class_<cpu::DihedralHelix, cpu::Component>(
        m, "DihedralHelix",
        "Guo–Thirumalai torsion A(1-cos φ) + B(1+cos 3φ) + C(1+cos(φ+π/4)). "
        "Supply finite energies per zero-based type. Local Evaluate and MD use a positive "
        "1e-5 denominator when abs(sin φ) < 1e-5. No endpoint pair energy.")
        .def(nb::init<std::vector<double>, std::vector<double>, std::vector<double>>(), nb::arg("A"), nb::arg("B"),
             nb::arg("C"))
        .def_prop_ro("A", &cpu::DihedralHelix::A)
        .def_prop_ro("B", &cpu::DihedralHelix::B)
        .def_prop_ro("C", &cpu::DihedralHelix::C);

    nb::class_<cpu::DihedralCosineSquaredRestricted, cpu::Component>(
        m, "DihedralCosineSquaredRestricted",
        "Restricted torsion K(cos(phi)-cos(phi0))²/sin²(phi). Supply K in run energy units and phi0 in radians "
        "per zero-based type. Undefined planes and zero denominators raise a run error. "
        "If either adjacent bond angle has a sine below 0.001, the denominator is 1-c² using the "
        "torsion cosine c computed with that sine raised to 0.001. An exactly planar torsion can then pass.")
        .def(nb::init<std::vector<double>, std::vector<double>>(), nb::arg("K"), nb::arg("phi0"))
        .def_prop_ro("K", &cpu::DihedralCosineSquaredRestricted::K)
        .def_prop_ro("phi0", &cpu::DihedralCosineSquaredRestricted::phi0);
    nb::class_<cpu::DihedralQuadratic, cpu::Component>(
        m, "DihedralQuadratic",
        "Signed proper torsion K*(phi-phi0)^2. Supply K (energy/rad^2) and phi0 (rad) per zero-based type. "
        "Correct differences strictly outside [-pi, pi] by one turn.")
        .def(nb::init<std::vector<double>, std::vector<double>>(), nb::arg("K"), nb::arg("phi0"))
        .def_prop_ro("K", &cpu::DihedralQuadratic::K, "Copy of the per-type stiffnesses in run energy/rad².")
        .def_prop_ro("phi0", &cpu::DihedralQuadratic::phi0, "Copy of the supplied per-type angles in radians.");
    nb::class_<cpu::SphericalTerm>(
        m, "SphericalTerm",
        "C times three offset-minus-cosine factors for torsion and bends. Shifts a, b, c in radians.")
        .def(nb::init<double, double, double, double, double, double, double, double, double, double>(), nb::arg("C"),
             nb::arg("K"), nb::arg("a"), nb::arg("u"), nb::arg("L"), nb::arg("b"), nb::arg("v"), nb::arg("M"),
             nb::arg("c"), nb::arg("w"))
        .def_ro("C", &cpu::SphericalTerm::C)
        .def_ro("K", &cpu::SphericalTerm::K)
        .def_ro("a", &cpu::SphericalTerm::a)
        .def_ro("u", &cpu::SphericalTerm::u)
        .def_ro("L", &cpu::SphericalTerm::L)
        .def_ro("b", &cpu::SphericalTerm::b)
        .def_ro("v", &cpu::SphericalTerm::v)
        .def_ro("M", &cpu::SphericalTerm::M)
        .def_ro("c", &cpu::SphericalTerm::c)
        .def_ro("w", &cpu::SphericalTerm::w);
    nb::class_<cpu::DihedralSpherical, cpu::Component>(
        m, "DihedralSpherical",
        "Couple the ordered torsion in [0, 2*pi) and both interior bends. Supply one sequence of "
        "SphericalTerm per type_id. Only unused types may have empty rows.")
        .def(nb::init<std::vector<std::vector<cpu::SphericalTerm>>>(), nb::arg("terms"))
        .def_prop_ro("terms", &cpu::DihedralSpherical::terms);
    nb::class_<cpu::DihedralTable, cpu::Component>(m, "DihedralTable",
                                                   "Periodic linear or cubic spline tables per type (rad, energy, "
                                                   "energy/rad). "
                                                   "An empty torque row selects the negative grid energy derivative "
                                                   "(centered for linear).")
        .def(nb::init<Samples, Samples, Samples, int, bool>(), nb::arg("angles"), nb::arg("energies"),
             nb::arg("torques"), nb::arg("points"), nb::arg("spline") = false);
    nb::class_<cpu::DihedralTableCut, cpu::DihedralTable>(
        m, "DihedralTableCut",
        "Periodic Table times two quadratic bend weights. Supply dimensionless K per bend, "
        "onset theta_lo and zero theta_hi in radians per type. The quadratic continues above theta_hi. "
        "The torsional force scales by min(1, abs(sin(phi)) / 1e-7) near planar tuples.")
        .def(nb::init<Samples, Samples, Samples, int, std::vector<double>, std::vector<double>, std::vector<double>,
                      bool>(),
             nb::arg("angles"), nb::arg("energies"), nb::arg("torques"), nb::arg("points"), nb::arg("K"),
             nb::arg("theta_lo"), nb::arg("theta_hi"), nb::arg("spline") = false)
        .def_prop_ro("K", &cpu::DihedralTableCut::K)
        .def_prop_ro("theta_lo", &cpu::DihedralTableCut::theta_lo)
        .def_prop_ro("theta_hi", &cpu::DihedralTableCut::theta_hi);
    nb::class_<cpu::BondTable, cpu::Component>(
        m, "BondTable",
        "Independent linear or clamped spline lookup of energy and outward force in distance. "
        "Supply rows per zero-based type in run units and optional endpoint "
        "force derivatives (None per row uses secants).")
        .def(nb::init<Samples, Samples, Samples, int, Slopes, const std::string&>(), nb::arg("radii"),
             nb::arg("energies"), nb::arg("forces"), nb::arg("points"), nb::arg("fp") = Slopes{},
             nb::arg("interpolation") = "linear")
        .def_prop_ro("interpolation", &cpu::BondTable::interpolation, "Distance lookup mode, linear or spline.");

    nb::class_<cpu::BondHarmonicRestrain, cpu::Component>(
        m, "BondHarmonicRestrain",
        "K[type] * (r - r0)**2. Capture Cartesian positions by tag on first use and image both lengths in the current "
        "cell. Reuse this object across runs to retain the reference.")
        .def(nb::init<std::vector<double>>(), nb::arg("K"))
        .def_prop_ro("K", &cpu::BondHarmonicRestrain::K, "Per-type energy/length**2 including the half factor.");

    nb::class_<cpu::BondHarmonicShift, cpu::Component>(
        m, "BondHarmonicShift",
        "Shifted harmonic energy Umin*((r-r0)**2/(r0-rc)**2 - 1) per zero-based bond type. "
        "Supply distinct r0 and rc. Truncation sets energy and force to zero only for r > rc. "
        "At coincidence the force is zero.")
        .def(nb::init<std::vector<double>, std::vector<double>, std::vector<double>, bool>(), nb::arg("Umin"),
             nb::arg("r0"), nb::arg("rc"), nb::arg("truncate") = false)
        .def_prop_ro("Umin", &cpu::BondHarmonicShift::Umin, "Signed well depths in run energy units.")
        .def_prop_ro("r0", &cpu::BondHarmonicShift::r0, "Stationary distances in run length units.")
        .def_prop_ro("rc", &cpu::BondHarmonicShift::rc, "Zero crossings in run length units.")
        .def_prop_ro("truncate", &cpu::BondHarmonicShift::truncate, "Whether r > rc disables the bond.");

    nb::class_<cpu::BondGaussian, cpu::Component>(
        m, "BondGaussian",
        "Gaussian-mixture bond free energy -kBT log(sum A exp(-2((r-r0)/w)**2)/(w sqrt(pi/2))). "
        "Supply rows=[(T, [(A, w, r0), ...]), ...] by zero-based bond type. All parameters must be "
        "finite and positive. T is fixed in run temperature units. A, w and r0 are lengths. "
        "Weights are absolute. Coincident atoms have zero force.")
        .def(nb::init<std::vector<cpu::BondGaussian::Row>>(), nb::arg("rows"))
        .def_prop_ro("rows", &cpu::BondGaussian::rows, "Original temperatures and peak triples by bond type.");

    nb::class_<cpu::BondSquaredDistance, cpu::Component>(
        m, "BondSquaredDistance",
        "Bond energy K*(r**2-r0**2)**2. Supply finite K [energy/length**4] including any quarter "
        "factor and nonnegative r0 [length] per zero-based bond type. Force vanishes at overlap.")
        .def(nb::init<const std::vector<double>&, const std::vector<double>&>(), nb::arg("K"), nb::arg("r0"))
        .def_prop_ro("K", &cpu::BondSquaredDistance::K, "Per-type coefficients in run units of energy/length**4.")
        .def_prop_ro("r0", &cpu::BondSquaredDistance::r0, "Per-type equilibrium distances in run length units.");

    nb::class_<cpu::BondMM3, cpu::Component>(
        m, "BondMM3",
        "MM3 stretch K*d**2*(1-u+7*u**2/12) with d=r-r0 and u=2.55*d/angstrom. Supply finite K "
        "[energy/length**2] including any half factor and nonnegative r0 [length] per zero-based "
        "bond type. Requires a physical length scale. Force vanishes at overlap.")
        .def(nb::init<std::vector<double>, std::vector<double>>(), nb::arg("K"), nb::arg("r0"))
        .def_prop_ro("K", &cpu::BondMM3::K, "Per-type stiffnesses in run units of energy/length**2.")
        .def_prop_ro("r0", &cpu::BondMM3::r0, "Per-type equilibrium distances in run length units.");

    nb::class_<cpu::BondMorse, cpu::Component>(m, "BondMorse",
                                               "Unshifted Morse bonds D0*(1-exp(-alpha*(r-r0)))**2. Supply finite "
                                               "positive D0 [energy], alpha [inverse length] and r0 [length] per "
                                               "zero-based bond type in run units. At overlap the force is zero. "
                                               "On topology rebuild, each owned atom's num_bond must lie in "
                                               "[0, bond_per_atom] inclusive. Otherwise RuntimeError reports the "
                                               "row, count and allowed range before any bond is read.")
        .def(nb::init<std::vector<double>, std::vector<double>, std::vector<double>>(), nb::arg("D0"), nb::arg("alpha"),
             nb::arg("r0"));

    nb::class_<cpu::BondNanotubeStretch, cpu::Component>(
        m, "BondNanotubeStretch",
        "Axial energy K*(r-r0)**2 per nanotube segment. Supply one (n, m, r0) carbon or (K, r0) custom "
        "row per raw bond type starting at zero. Use run units for r0 [length] and K [energy/length²], "
        "both finite and positive. Carbon indices must be nonnegative integers, not both zero, and require "
        "a physical unit scale. The force is zero at overlap.")
        .def(nb::init<const std::vector<cpu::BondNanotubeStretch::Row>&>(), nb::arg("rows"));

    nb::class_<cpu::BondNonlinear, cpu::Component>(
        m, "BondNonlinear",
        "Nonlinear spring epsilon*s**2/(lambda_**2-s**2), s=r-r0. Supply finite epsilon [energy], "
        "nonnegative r0 and positive lambda_ [length] per zero-based type. Use abs(s) < lambda_ "
        "for physical springs. The law continues beyond the poles. Coincidence and poles raise RuntimeError.")
        .def(nb::init<std::vector<double>, std::vector<double>, std::vector<double>>(), nb::arg("epsilon"),
             nb::arg("r0"), nb::arg("lambda_"))
        .def_prop_ro("epsilon", &cpu::BondNonlinear::epsilon, "Per-type energy scales in run energy units.")
        .def_prop_ro("r0", &cpu::BondNonlinear::r0, "Per-type equilibrium distances in run length units.")
        .def_prop_ro("lambda_", &cpu::BondNonlinear::lambda, "Per-type extension limits in run length units.");

    // Keep the pure spring on its two-vector task wire. The bonded core
    // uses the local expanded component at zero offset, including its stretch limits.
    nb::class_<cpu::task::BondFeneParams>(
        m, "BondFene",
        "Fene(K, R0) is a pure spring with energy -K R0^2 ln(1 - (r/R0)^2) / 2. "
        "It raises RuntimeError at r >= R0. Supply K [energy/length^2] and R0 [length] per bond type.\n\n"
        "Fene(K, R0, epsilon, sigma) constructs FeneExpand at zero offset for local Evaluate and MD. "
        "The bonded WCA core uses epsilon [energy] and sigma [length] per type. Exclude bonded LJ pairs. "
        "This form clamps 1 - (r/R0)^2 below 0.1 and rejects r = 0 or r >= 2 R0.")
        .def(nb::new_([](std::vector<double> K, std::vector<double> R0) {
                 return cpu::task::BondFeneParams{std::move(K), std::move(R0)};
             }),
             nb::arg("K"), nb::arg("R0"))
        .def(
            nb::new_([](const std::vector<double>& K, const std::vector<double>& R0, const std::vector<double>& epsilon,
                        const std::vector<double>& sigma) { return cpu::BondFeneExpand{K, R0, epsilon, sigma}; }),
            nb::arg("K"), nb::arg("R0"), nb::arg("epsilon"), nb::arg("sigma"));

    nb::class_<TorsionTerm>(m, "TorsionTerm", "One K [energy], n (0..6), delta [rad] Fourier term.")
        .def(nb::init<double, int, double>(), nb::arg("K"), nb::arg("n"), nb::arg("delta"))
        .def_ro("K", &TorsionTerm::K)
        .def_ro("n", &TorsionTerm::n)
        .def_ro("delta", &TorsionTerm::delta);
    // Mixed compiler output borrows live components. Ordinary constructors
    // below still return the transportable parameter mirrors.
    using Values = std::vector<double>;
    nb::class_<cpu::BondHarmonic, cpu::Component>(m, "_BondHarmonic").def(nb::init<Values, Values>());
    nb::class_<cpu::AngleHarmonic, cpu::Component>(m, "_AngleHarmonic").def(nb::init<Values, Values>());
    nb::class_<cpu::DihedralMultiHarmonic, cpu::Component>(m, "_DihedralMultiHarmonic")
        .def(nb::init<std::vector<Values>>());
    nb::class_<cpu::DihedralFourier, cpu::Component>(m, "_DihedralFourier")
        .def(nb::init<std::vector<std::vector<TorsionTerm>>>());
    nb::class_<cpu::ImproperHarmonic, cpu::Component>(m, "_ImproperHarmonic").def(nb::init<Values, Values>());
    nb::class_<cpu::ImproperCvff, cpu::Component>(m, "_ImproperCvff")
        .def(nb::init<Values, std::vector<int>, std::vector<int>>());
    using Types = cpu::internal::BondedTypes;
    nb::class_<Types>(m, "_BondedTypes")
        .def(nb::init<std::vector<std::array<int, 3>>>())
        .def("assign", &Types::assign<cpu::BondHarmonic>)
        .def("assign", &Types::assign<cpu::AngleHarmonic>)
        .def("assign", &Types::assign<cpu::DihedralMultiHarmonic>)
        .def("assign", &Types::assign<cpu::DihedralFourier>)
        .def("assign", &Types::assign<cpu::ImproperHarmonic>)
#ifdef ATV_HAS_CLASS2
        .def("assign", &Types::assign<cpu::BondClass2>)
        .def("assign", &Types::assign<cpu::AngleClass2>)
        .def("assign", &Types::assign<cpu::DihedralClass2>)
        .def("assign", &Types::assign<cpu::ImproperClass2>)
#endif
        .def("assign", &Types::assign<cpu::ImproperCvff>);
    nb::class_<python::DihedralFourierParams>(m, "DihedralFourier",
                                              "Sum K(1 + cos(n phi - delta)) over TorsionTerm rows indexed by "
                                              "dihedral type_id. An empty row disables that type.")
        .def(nb::init<std::vector<std::vector<TorsionTerm>>>(), nb::arg("terms"))
        .def_ro("terms", &python::DihedralFourierParams::terms);

    nb::class_<cpu::task::DihedralCharmmParams>(m, "DihedralCharmm",
                                                "CHARMM periodic torsion V = K(1 + cos(n phi - delta)).\n\n"
                                                "Positive weights add cutoff-free LJ14 and Coulomb terms and require "
                                                "zero ordinary 1-4 scales. The C++ class also "
                                                "exposes a stress-skipping performance switch (`set_compute_stress`); "
                                                "it is not bound and stays at its default, so the torsion always "
                                                "contributes to the virial.")
        .def(
            "__init__",
            [](cpu::task::DihedralCharmmParams* p, std::vector<double> K, std::vector<int> n,
               std::vector<double> delta) {
                new (p) cpu::task::DihedralCharmmParams{std::move(K), std::move(n), std::move(delta)};
            },
            nb::arg("K"), nb::arg("n"), nb::arg("delta"),
            "Construct with force constants K [energy], multiplicities n "
            "(integers >= 1) and phase shifts delta [rad] per dihedral type, "
            "entry t for `type_id` t (raw id; 1-based ids need a placeholder "
            "entry 0 with n >= 1). "
            "n is the number of minima per full turn, so n = 3 is the "
            "threefold barrier of an sp3-sp3 bond; delta shifts where those "
            "minima sit.")
        .def(
            "__init__",
            [](cpu::task::DihedralCharmmParams* p, std::vector<double> K, std::vector<int> n, std::vector<double> delta,
               std::vector<double> weights, std::vector<LJTypeCoeff> lj14) {
                if (weights.size() != K.size())
                    throw std::invalid_argument("DihedralCharmm: supply one weight per type");
                new (p) cpu::task::DihedralCharmmParams{std::move(K), std::move(n), std::move(delta),
                                                        std::move(weights), std::move(lj14)};
            },
            nb::arg("K"), nb::arg("n"), nb::arg("delta"), nb::arg("weights"), nb::arg("lj14"),
            "Add one weight in [0, 1] per torsion type and unique LJTypeCoeff "
            "rows (epsilon in run energy units, sigma in run length units). "
            "Positive weights require charges and a three-bond path. The "
            "total weight for each endpoint pair must be at most one.");

    nb::class_<cpu::ImproperCosineSquared, cpu::Component>(
        m, "ImproperCosineSquared",
        "Ordered I→J and K→L bonds with unsigned angle theta. Supply K in run energy units and chi0 "
        "in radians per zero-based type. For q = cos(theta - chi0), U = K*q*q/2 and forces are "
        "-K*q times the gradient of cos(theta). For nonzero chi0 these forces are generally nonconservative. "
        "If roundoff takes |cos(theta)| above 1, its magnitude is reduced by 0.001 before computing q. "
        "Even at chi0=0 this can change U from K/2 to about 0.998001*K/2.")
        .def(nb::init<std::vector<double>, std::vector<double>>(), nb::arg("K"), nb::arg("chi0"))
        .def_prop_ro("K", &cpu::ImproperCosineSquared::K)
        .def_prop_ro("chi0", &cpu::ImproperCosineSquared::chi0);

    nb::class_<cpu::ImproperDistance, cpu::Component>(
        m, "ImproperDistance",
        "K2*d^2 + K4*d^4 for the distance from A to the plane BCD. Supply finite coefficients by raw type in run "
        "energy/length^2 and energy/length^4.")
        .def(nb::init<std::vector<double>, std::vector<double>>(), nb::arg("K2"), nb::arg("K4"))
        .def_prop_ro("K2", &cpu::ImproperDistance::K2)
        .def_prop_ro("K4", &cpu::ImproperDistance::K4);

    nb::class_<cpu::task::ImproperHarmonicParams>(m, "ImproperHarmonic",
                                                  "Harmonic improper torsion V = K(chi - chi0)^2 with signed chi in "
                                                  "[-pi, pi] and unwrapped displacement. Conventions with an unsigned "
                                                  "angle differ for chi0 != 0.\n\n"
                                                  "Reads the frame's IMPROPER topology — a separate block from "
                                                  "`dihedrals`, holding the out-of-plane tuples that keep a group "
                                                  "planar (an sp2 centre, an aromatic ring).")
        .def(
            "__init__",
            [](cpu::task::ImproperHarmonicParams* p, std::vector<double> K, std::vector<double> chi0) {
                new (p) cpu::task::ImproperHarmonicParams{std::move(K), std::move(chi0)};
            },
            nb::arg("K"), nb::arg("chi0"),
            "Construct with force constants K [energy/rad^2] and equilibrium "
            "angles chi0 [rad] per improper type.");

    nb::class_<cpu::ImproperInversionHarmonic, cpu::Component>(
        m, "ImproperInversionHarmonic",
        "K times the mean squared deviation of three unsigned elevations about the first atom. "
        "Supply K [energy/rad²] and omega0 [rad] by zero-based improper type.")
        .def(nb::init<std::vector<double>, std::vector<double>>(), nb::arg("K"), nb::arg("omega0"))
        .def_prop_ro("K", &cpu::ImproperInversionHarmonic::K)
        .def_prop_ro("omega0", &cpu::ImproperInversionHarmonic::omega0);
}

void bind_coulomb(nb::module_& m)
{
    auto damped = [&]<class Pair>(const char* name, const char* doc) {
        nb::class_<ATV::python::DampedParams<Pair>>(m, name, doc)
            .def(nb::init<double, double, double, double, double, std::optional<double>>(), nb::arg("alpha"),
                 nb::arg("cutoff"), nb::arg("s12") = 1., nb::arg("s13") = 1., nb::arg("s14") = 1.,
                 nb::arg("coulomb") = nb::none(),
                 "Finite alpha >= 0 [inverse length], cutoff > 0 [length], "
                 "shell weights in [0,1]. Use a finite positive Coulomb "
                 "constant or None for run units. Evaluate and MD require "
                 "charges and a neighbor list. Includes isolated self energy.");
    };
    damped.template operator()<cpu::PairCoulDSF>("PairCoulDSF", "Damped shifted force Coulomb, including self energy.");
    damped.template operator()<cpu::PairCoulWolf>("PairCoulWolf", "Wolf Coulomb, with independent shifts and self "
                                                                  "energy.");

    using Slater = ATV::python::DampedParams<cpu::PairCoulSlaterCut>;
    nb::class_<Slater>(m, "PairCoulSlaterCut",
                       "Hard-cut Slater electrostatics for Evaluate and local MD. Requires atoms.charge and a "
                       "covering NeighborList. No shift or self energy.")
        .def(nb::init<double, double, double, double, double, std::optional<double>>(), nb::arg("decay_length"),
             nb::arg("cutoff"), nb::arg("s12") = 1., nb::arg("s13") = 1., nb::arg("s14") = 1.,
             nb::arg("coulomb") = nb::none(),
             "Positive finite decay length and cutoff in run lengths. Shell weights in [0,1] scale the full "
             "interaction. Supply a positive Coulomb constant or None for run units.")
        .def_ro("decay_length", &Slater::alpha)
        .def_ro("cutoff", &Slater::cutoff)
        .def_prop_ro(
            "special_bonds", [](const Slater& p) { return nb::make_tuple(p.s12, p.s13, p.s14); },
            "Shell weights in 1–2, 1–3, 1–4 order.")
        .def_ro("coulomb", &Slater::coulomb, "Explicit Coulomb constant or None for run units.");

    nb::class_<cpu::task::PairCoulCutParams>(m, "PairCoulCut",
                                             "Truncated Coulomb pair style.\n\n"
                                             "The bare q_i q_j / r sum over the neighbor list, hard-cut at cutoff. "
                                             "It is self-contained: unlike CoulLong it takes no reciprocal-space "
                                             "partner, so it is the whole electrostatic model of the run that "
                                             "installs it. Charges come from the per-atom 'charge' column [e] of "
                                             "the molpy.Frame; a frame without that column is rejected by run() "
                                             "instead of being read as neutral.")
        .def(
            "__init__",
            [](cpu::task::PairCoulCutParams* p, double cutoff, double s12, double s13, double s14,
               std::optional<double> coulomb) {
                if (coulomb && !(*coulomb > 0.0))
                    throw nb::value_error("PairCoulCut: coulomb must be finite and > 0");
                validate_coulomb_weights(s12, s13, s14);
                new (p) cpu::task::PairCoulCutParams{cutoff, s12, s13, s14, coulomb};
            },
            nb::arg("cutoff"), nb::arg("s12") = 1.0, nb::arg("s13") = 1.0, nb::arg("s14") = 1.0,
            nb::arg("coulomb") = nb::none(),
            "Construct with the real-space cutoff [length]. The neighbor "
            "list must be built with a cutoff >= this value. s12, s13, s14 "
            "are the 1-2 / 1-3 / 1-4 Coulomb weights. coulomb is the "
            "constant k in k q_i q_j / r, in the run's units; None (default) "
            "uses the run's Coulomb constant (real: 332.06371, metal: "
            "14.399645, lj: 1).");

    nb::class_<cpu::task::ImproperCvffParams>(m, "ImproperCvff",
                                              "Amber/GAFF improper torsion V = K(1 + d cos(n phi)), d = +/-1.")
        .def(
            "__init__",
            [](cpu::task::ImproperCvffParams* p, std::vector<double> K, std::vector<int> d, std::vector<int> n) {
                new (p) cpu::task::ImproperCvffParams{std::move(K), std::move(d), std::move(n)};
            },
            nb::arg("K"), nb::arg("d"), nb::arg("n"),
            "Per improper type: K [energy], d (+1 or -1), n (0..6). phi is the "
            "torsion angle of the improper 4-tuple in its frame order (Amber "
            "puts the central atom third).");

    nb::class_<cpu::task::CoulLongParams>(m, "CoulLong",
                                          "Real-space half of an Ewald/PME split.\n\n"
                                          "Sums erfc(alpha r) q_i q_j / r over the neighbor list; the "
                                          "complementary smooth part is summed in reciprocal space by the "
                                          "matched KSpacePME evaluator of the same run. alpha is therefore not "
                                          "a private knob — it must equal the reciprocal partner's alpha, and "
                                          "build() refuses a run that installs only one of the two halves.")
        .def(
            "__init__",
            [](cpu::task::CoulLongParams* p, double alpha, double cutoff, double s12, double s13, double s14) {
                validate_coulomb_weights(s12, s13, s14);
                new (p) cpu::task::CoulLongParams{alpha, cutoff, s12, s13, s14};
            },
            nb::arg("alpha"), nb::arg("cutoff"), nb::arg("s12") = 1.0, nb::arg("s13") = 1.0, nb::arg("s14") = 1.0,
            "s12, s13 and s14 weight the full Coulomb interaction for pairs "
            "one, two and three bonds apart inside the cutoff. Construct with "
            "the Ewald splitting parameter alpha [1/length] — which must equal "
            "the KSpacePME alpha — and the real-space cutoff [length]. The "
            "neighbor list must be built with a cutoff >= this value.\n\n"
            "alpha sets where the split between the two halves falls: larger "
            "alpha screens the real-space term harder and moves work out of "
            "the neighbor-list sum into the reciprocal one. The rule of "
            "thumb is alpha ~ 3.5 / cutoff, at which the screened pair term "
            "has fallen to erfc(3.5) ~ 7e-7 of the bare one at the cutoff.");
}

void bind_long_range(nb::module_& m)
{
#ifdef ATV_HAS_KSPACE
    bind_multilevel_summation(m);

    using longrange::LJMix;
    using longrange::LJPart;
    nb::enum_<LJMix>(m, "LJMix", "Sigma mixing rule for missing cross rows.")
        .value("geometric", LJMix::geometric)
        .value("arithmetic", LJMix::arithmetic);
    nb::enum_<LJPart>(m, "LJPart", "LJ-PME contribution to energy, force and virial.")
        .value("full", LJPart::full)
        .value("real", LJPart::real)
        .value("reciprocal", LJPart::reciprocal);
    nb::class_<python::LJPMEParams>(m, "PairLJPME",
                                    "Periodic 12-6 LJ with dispersion PPPM for Evaluate or "
                                    "local MD. In a tilted cell each face height must exceed twice the cutoff. "
                                    "Supply a diagonal LJTypeCoeff per zero-based type and optional cross "
                                    "overrides. "
                                    "Epsilon mixes geometrically. Use a common cutoff [length], positive "
                                    "alpha "
                                    "[inverse length], fixed mesh dimensions >= order (3..7) and special "
                                    "weights "
                                    "for 1-2, 1-3 and 1-4 pairs. Keep atom types and topology fixed. "
                                    "Requires a NeighborList, no charges.")
        .def(nb::init<std::vector<LJTypeCoeff>, double, double, std::array<int, 3>, int, LJMix, LJPart,
                      std::array<double, 3>>(),
             nb::arg("rows"), nb::arg("cutoff"), nb::arg("alpha"), nb::arg("mesh"), nb::arg("order") = 5,
             nb::arg("mix") = LJMix::geometric, nb::arg("part") = LJPart::full,
             nb::arg("special") = std::array<double, 3>{1, 1, 1});
    nb::class_<cpu::task::KSpacePmeParams>(m, "KSpacePME",
                                           "Reciprocal-space half of the same Ewald/PME split — smooth "
                                           "Particle-Mesh Ewald (Essmann et al., J. Chem. Phys. 103, 8577 "
                                           "(1995)).\n\n"
                                           "Rather than a direct O(N^2) double sum, each charge is spread onto "
                                           "nearby points of a mesh with B-spline weights, the mesh is "
                                           "Fourier-transformed (FFT), multiplied point-by-point by an influence "
                                           "function fixed by the cell, alpha and order, and transformed back — "
                                           "O(N log N). It is not a Hamiltonian on its own: install it together "
                                           "with CoulLong at the SAME alpha, or build() raises.\n\n"
                                           "This type exists only in an extension built with ATV_BUILD_KSPACE=ON "
                                           "(the solver needs an FFT library).")
        .def(
            "__init__",
            [](cpu::task::KSpacePmeParams* p, double alpha, double grid_spacing, int order) {
                new (p) cpu::task::KSpacePmeParams{alpha, grid_spacing, order};
            },
            nb::arg("alpha"), nb::arg("grid_spacing") = static_cast<double>(1), nb::arg("order") = 6,
            "Construct with the Ewald splitting parameter alpha [1/length], "
            "which "
            "must equal the CoulLong alpha.\n\n"
            "  grid_spacing  target real-space mesh spacing [length] (default "
            "1.0). The mesh is derived from the box and rounded to "
            "FFT-friendly sizes, so a smaller spacing buys a finer mesh and "
            "a more accurate — costlier — reciprocal sum.\n"
            "  order         B-spline interpolation order [count, >= 3; "
            "default 6] — the width of the charge-spreading stencil per "
            "dimension.");

    nb::class_<cpu::task::KSpacePppmParams>(m, "KSpacePPPM",
                                            "Reciprocal-space half of an Ewald split evaluated as Hockney-Eastwood "
                                            "PPPM with ik differentiation.\n\n"
                                            "Charge is spread with cardinal B-splines on a centred stencil (for "
                                            "odd orders the nearest grid point is the centre; smooth PME's "
                                            "one-sided stencil sits half a cell away). The mesh is multiplied by "
                                            "the ik Green's function G(k) (alias sum, not the Essmann Euler "
                                            "modulus), the energy is coulomb/(2V) * |rho|^2 * G, and the force is "
                                            "q times the Cartesian field i*k*V gathered with the spreading "
                                            "weights. Install it with CoulLong at the SAME alpha. The MD task wire "
                                            "carries the mesh and charge threshold for ordinary PPPM only.\n\n"
                                            "This type exists only in an extension built with ATV_BUILD_KSPACE=ON.")
        .def(
            "__init__",
            [](cpu::task::KSpacePppmParams* p, double alpha, double grid_spacing, int order,
               std::optional<std::array<int, 3>> mesh, std::optional<double> charge_threshold, bool staggered) {
                if (staggered && (order < 3 || order > 7))
                    throw nb::value_error("Staggered PPPM: order must be in [3, 7]");
                if (mesh)
                {
                    for (int v : *mesh)
                    {
                        if (v <= 0)
                            throw nb::value_error("KSpacePPPM: every mesh entry must be > 0");
                    }
                }
                new (p) cpu::task::KSpacePppmParams{alpha,
                                                    grid_spacing,
                                                    order,
                                                    mesh.value_or(std::array<int, 3>{0, 0, 0}),
                                                    cpu::internal::pppm_charge_threshold(charge_threshold),
                                                    staggered};
            },
            nb::arg("alpha"), nb::arg("grid_spacing") = static_cast<double>(1), nb::arg("order") = 6,
            nb::arg("mesh") = nb::none(), nb::arg("charge_threshold") = nb::none(), nb::arg("staggered") = false,
            "Construct with alpha [1/length], which must equal the CoulLong "
            "alpha.\n\n"
            "  grid_spacing  target mesh spacing [length] (default 1.0). "
            "Rounded to sizes whose factors are 2, 3 and 5.\n"
            "  order         B-spline order [count, 3..12; default 6].\n"
            "  mesh          explicit (K0, K1, K2) grid points; overrides "
            "grid_spacing. Raised to 2-3-5 sizes and to at least order + 1.\n"
            "  charge_threshold  Assign and gather only abs(q) > abs(threshold) in run charge units. "
            "None keeps all sites. Self and background terms and CoulLong use all charges.\n"
            "  staggered     average two grids offset by half a step on all axes "
            "(local periodic orthorhombic point charges, orders 3..7). "
            "The background enters the energy only.")
        .def_static(
            "from_accuracy",
            [](nb::handle frame_obj, std::optional<double> accuracy, std::optional<double> cutoff, int order,
               std::optional<double> alpha, std::optional<std::array<int, 3>> mesh,
               const std::optional<std::string>& units_style, std::optional<double> charge_threshold,
               std::optional<double> absolute_force, bool return_estimate) -> nb::object {
                if (!cutoff)
                    throw nb::type_error("KSpacePPPM.from_accuracy: cutoff is required");
                if (accuracy.has_value() == absolute_force.has_value())
                {
                    throw nb::value_error(
                        "KSpacePPPM.from_accuracy: specify exactly one of accuracy and absolute_force");
                }
                auto frame = borrow_molpy_frame(frame_obj);
                if (!has_molpy_column(*frame, "atoms", "charge"))
                {
                    throw nb::value_error("KSpacePPPM.from_accuracy: the frame has no 'charge' "
                                          "column");
                }
                longrange::PppmAccuracyRequest req;
                req.unit_system = units::from_style(ATV::python::resolve_units(units_style));
                const cpu::Frame work = cpu::from_molpy_for_run(*frame, req.unit_system.name());
                if (absolute_force)
                {
                    req.kind = longrange::PppmAccuracyKind::absolute;
                    req.accuracy = *absolute_force;
                }
                else
                {
                    req.accuracy = *accuracy;
                }
                req.cutoff = *cutoff;
                req.order = order;
                for (int r = 0; r < 3; ++r)
                {
                    for (int c = 0; c < 3; ++c)
                        req.cell[3 * r + c] = work.box.cell()(r, c);
                }
                req.natoms = work.nlocal();
                const StorageReal* q = work.span(kAtom_charge);
                for (int i = 0; i < work.nlocal(); ++i)
                    req.qsqsum += static_cast<double>(q[i]) * static_cast<double>(q[i]);
                if (alpha)
                    req.alpha = *alpha;
                if (mesh)
                    std::ranges::copy(*mesh, req.mesh);
                const auto r = longrange::pppm_from_accuracy(req);
                auto params =
                    nb::cast(cpu::task::KSpacePppmParams{r.alpha,
                                                         1.0,
                                                         r.order,
                                                         {r.mesh[0], r.mesh[1], r.mesh[2]},
                                                         cpu::internal::pppm_charge_threshold(charge_threshold)});
                if (return_estimate)
                    return nb::make_tuple(params, r.accuracy_absolute);
                return params;
            },
            nb::arg("frame"), nb::arg("accuracy") = nb::none(), nb::arg("cutoff") = nb::none(), nb::arg("order") = 6,
            nb::arg("alpha") = nb::none(), nb::arg("mesh") = nb::none(), nb::arg("units") = nb::none(),
            nb::arg("charge_threshold") = nb::none(), nb::kw_only(), nb::arg("absolute_force") = nb::none(),
            nb::arg("return_estimate") = false,
            "Choose PPPM parameters for a charged periodic frame and required real-space cutoff. "
            "Give exactly one positive RMS target, accuracy (relative, at most one) or absolute_force "
            "(in run force units). Match units to the driver, defaulting to atomiverse.units.units_style(). "
            "The cell and charges are converted to run units. Fix alpha or mesh independently. "
            "Automatic selection raises ValueError if the target gives no finite positive initial alpha. "
            "A fixed positive alpha bypasses that estimate. Mesh counts stay fixed as the cell changes. "
            "Install CoulLong(params.alpha, cutoff) alongside the returned params. "
            "With return_estimate=True, return (params, estimated RMS force error) in run force units "
            "for the selection frame. This estimate can differ from the target. "
            "Selection and estimation use all charges regardless of charge_threshold. "
            "The estimate excludes the error from omitting sites on the mesh.")
        .def_ro("charge_threshold", &cpu::task::KSpacePppmParams::charge_threshold,
                "Exclusive mesh threshold in run charge units, or None for dense assignment.")
        .def_ro("alpha", &cpu::task::KSpacePppmParams::alpha, "Ewald alpha [1/length].")
        .def_ro("grid_spacing", &cpu::task::KSpacePppmParams::grid_spacing,
                "Target mesh spacing [length] (unused when mesh is set).")
        .def_ro("staggered", &cpu::task::KSpacePppmParams::staggered, "Average two interlaced grids.")
        .def_ro("order", &cpu::task::KSpacePppmParams::order, "Charge-assignment order.")
        .def_prop_ro(
            "mesh",
            [](const cpu::task::KSpacePppmParams& p) -> nb::object {
                if (p.mesh[0] <= 0)
                    return nb::none();
                return nb::cast(p.mesh);
            },
            "Explicit (K0, K1, K2), or None when derived from grid_spacing.");
#endif

    nb::class_<cpu::PeriodicFMM>(m, "PeriodicFMM",
                                 "Complete neutral periodic Coulomb interaction. Use once without other "
                                 "Coulomb terms.")
        .def(nb::init<int, int, std::array<double, 3>, int>(), nb::arg("order") = 32, nb::arg("shells") = 4,
             nb::arg("special") = std::array<double, 3>{1, 1, 1}, nb::arg("leaf_capacity") = 96)
        .def_prop_ro("device", [](const cpu::PeriodicFMM&) { return "cpu"; });
    bind_ewald_group_group(m);

    nb::class_<cpu::Ewald2D>(m, "Ewald2D",
                             "Complete Coulomb interaction for a neutral orthorhombic slab, "
                             "periodic in xy and open in z. Use once with a half neighbor list "
                             "in local Evaluate or fixed-cell MD. No CoulLong or k-space partner.")
        .def(nb::init<double, double, double>(), nb::arg("alpha"), nb::arg("cutoff"), nb::arg("accuracy") = 1e-16,
             "Screening alpha [inverse run length], real cutoff [run length] "
             "and dimensionless reciprocal Gaussian tail threshold.")
        .def_prop_ro("device", [](const cpu::Ewald2D&) { return "cpu"; });

    const auto set_slab_factor = [](cpu::task::KSpaceEwaldParams& p, std::optional<double> factor) {
        cpu::KSpaceEwald{p.alpha, p.accuracy}.set_slab_factor(factor);
        p.slab_factor = factor;
    };
    nb::class_<cpu::task::KSpaceEwaldParams>(
        m, "KSpaceEwald",
        "Reciprocal-space half of an Ewald split evaluated as the direct "
        "k-space sum, conducting (tinfoil) boundary: E = coulomb (2 pi / V) "
        "sum_{k != 0} exp(-k^2 / 4 alpha^2) / k^2 |S(k)|^2 plus the self and "
        "net-charge terms. O(N k) and FFT-free, so it exists in every build; "
        "in 3D it supplies the curvature the configurational temperature needs "
        "(KSpacePME and KSpacePPPM do not). Install it with CoulLong or PairLJCutCoulLong at the "
        "SAME alpha. It is not carried by the MPI task wire. "
        "Evaluate.set_evaluator(method, per_atom=True) writes ewald_energy "
        "and six ewald_virial_* columns in energy units for a local 3D cell.")
        .def(
            "__init__",
            [set_slab_factor](cpu::task::KSpaceEwaldParams* p, double alpha, double accuracy,
                              std::optional<double> slab_factor) {
                if (!(alpha > 0.0))
                    throw nb::value_error("KSpaceEwald: alpha must be > 0");
                if (!(accuracy > 0.0 && accuracy < 1.0))
                    throw nb::value_error("KSpaceEwald: accuracy must be in (0, 1)");
                cpu::task::KSpaceEwaldParams params{alpha, accuracy};
                set_slab_factor(params, slab_factor);
                new (p) cpu::task::KSpaceEwaldParams(params);
            },
            nb::arg("alpha"), nb::arg("accuracy") = 1e-5, nb::kw_only(), nb::arg("slab_factor") = nb::none(),
            "Construct with alpha [1/length], which must equal the real-space "
            "alpha, and the relative accuracy that sets the spherical "
            "reciprocal cutoff |k| <= 2 alpha sqrt(-ln accuracy) (default "
            "1e-5). Set slab_factor > 1 for an orthorhombic cell with periodic x,y and open z. "
            "None selects fully periodic 3D.")
        .def("set_slab_factor", set_slab_factor, nb::arg("factor").none(),
             "Set a finite z padding factor above one or None for 3D. Applies to future registrations.")
        .def_ro("slab_factor", &cpu::task::KSpaceEwaldParams::slab_factor, "Reciprocal height multiplier or None.")
        .def_static("recommend_alpha", &cpu::KSpaceEwald::recommend_alpha, nb::arg("cutoff"),
                    nb::arg("accuracy") = 1e-5,
                    "Heuristic alpha = (1.35 - 0.15 ln accuracy) / cutoff "
                    "[1/length].")
        .def_ro("alpha", &cpu::task::KSpaceEwaldParams::alpha, "Ewald alpha [1/length].")
        .def_ro("accuracy", &cpu::task::KSpaceEwaldParams::accuracy, "Relative accuracy target.");
}

void bind_list_and_angles(nb::module_& m)
{
    nb::class_<cpu::task::NeighborListParams>(m, "NeighborList", "Cell-list based neighbor list component.")
        .def(
            "__init__",
            [](cpu::task::NeighborListParams* p, double cutoff, std::optional<double> skin) {
                new (p) cpu::task::NeighborListParams{cutoff, skin};
            },
            nb::arg("cutoff"), nb::arg("skin") = nb::none(),
            "Construct with cutoff and optional skin distance, in the run's "
            "length unit. Without a skin the default of the run's unit style "
            "applies (lj 0.3, real/metal/electron 2.0, si 0.001, "
            "cgs/micro/nano 0.1).");

    nb::class_<cpu::task::BondHarmonicParams>(m, "BondHarmonic",
                                              "Harmonic bond potential V = K(r - r0)^2. For r0 = 0 the force on "
                                              "i is -2K times the minimum-image displacement xi - xj. At coincidence "
                                              "evaluation gives zero force and virial and retains K*r0^2. "
                                              "CPU Evaluate.set_evaluator requires equal lengths for K and r0. "
                                              "run requires 0 <= type_id < len(K) for every bond.")
        .def(
            "__init__",
            [](cpu::task::BondHarmonicParams* p, std::vector<double> K, std::vector<double> r0) {
                new (p) cpu::task::BondHarmonicParams{std::move(K), std::move(r0)};
            },
            nb::arg("K"), nb::arg("r0"),
            "Construct with force constants K [energy/length^2] and "
            "equilibrium distances r0 [length]. Entry t is used for bonds "
            "whose `bonds` block `type_id` equals t (the raw id, no offset): "
            "1-based ids (LAMMPS data files, molpy readers) leave entry 0 "
            "unused but it must be present. CPU and CUDA alike.");

    nb::class_<cpu::task::AngleHarmonicParams>(m, "AngleHarmonic", "Harmonic angle potential V = K(theta - theta0)^2.")
        .def(
            "__init__",
            [](cpu::task::AngleHarmonicParams* p, std::vector<double> K, std::vector<double> theta0) {
                new (p) cpu::task::AngleHarmonicParams{std::move(K), std::move(theta0)};
            },
            nb::arg("K"), nb::arg("theta0"),
            "Construct with force constants K [energy/rad^2] and equilibrium "
            "angles theta0 [rad]. Entry t is used for angles whose `angles` "
            "block `type_id` equals t (the raw id, no offset): 1-based ids "
            "leave entry 0 unused but it must be present. Supply equal-length "
            "finite tables. K includes the half factor. Forces use the "
            "minimum image of each leg and a sine floor of 0.001.");

    using Buck6D = cpu::AngleCosineBuck6D;
    nb::class_<Buck6D, cpu::Component>(
        m, "AngleCosineBuck6D",
        "K (1 + cos(n theta - phase)) per angle type (phase in radians). Supply coeffs as a full "
        "unordered type-pair map to (A, kappa, C, D, cutoff) in run units. Register a NeighborList "
        "covering every cutoff and exclude ordinary 1-3 dispersion. Each replica needs a complete Frame. "
        "Use a single rank or run serially per replica with spatial decomposition disabled. "
        "smooth < 1 selects a nonconservative "
        "switch starting at smooth times cutoff. energy_shift applies only at smooth=1.")
        .def(nb::init<std::vector<double>, std::vector<int>, std::vector<double>, Buck6D::TypePairs, double, bool>(),
             nb::arg("K"), nb::arg("n"), nb::arg("phase"), nb::arg("coeffs"), nb::arg("smooth") = 1.,
             nb::arg("energy_shift") = false)
        .def_prop_ro("K", &Buck6D::K)
        .def_prop_ro("n", &Buck6D::n)
        .def_prop_ro("phase", &Buck6D::phase)
        .def_prop_ro("coeffs", &Buck6D::coeffs)
        .def_prop_ro("smooth", &Buck6D::smooth)
        .def_prop_ro("energy_shift", &Buck6D::energy_shift)
        .def_prop_ro("cutoff", &Buck6D::neighbor_cutoff);

    nb::class_<cpu::AngleCosinePeriodic, cpu::Component>(
        m, "AngleCosinePeriodic",
        "2 C [1 - B (-1)^n cos(n theta)] / n^2 on nonzero minimum-image legs. "
        "Supply finite C in run energy units, signs B (+1 or -1) and positive integer n per raw angle type_id.")
        .def(nb::init<std::vector<double>, std::vector<int>, std::vector<int>>(), nb::arg("C"), nb::arg("B"),
             nb::arg("n"))
        .def_prop_ro("C", &cpu::AngleCosinePeriodic::C)
        .def_prop_ro("B", &cpu::AngleCosinePeriodic::B)
        .def_prop_ro("n", &cpu::AngleCosinePeriodic::n);

    bind_angle_cosine_shift(m);

    nb::class_<cpu::AngleCosineShiftExp, cpu::Component>(
        m, "AngleCosineShiftExp",
        "Exponentially shaped cosine bend for Evaluate or MD. Supply per-type Umin (energy), "
        "theta0 (radians) and signed dimensionless a. Uses the linear expansion for abs(a) < 0.001 "
        "and a sine floor of 0.001 in both energy and force.")
        .def(nb::init<std::vector<double>, std::vector<double>, std::vector<double>>(), nb::arg("Umin"),
             nb::arg("theta0"), nb::arg("a"))
        .def_prop_ro("Umin", &cpu::AngleCosineShiftExp::Umin)
        .def_prop_ro("theta0", &cpu::AngleCosineShiftExp::theta0)
        .def_prop_ro("a", &cpu::AngleCosineShiftExp::a);

    nb::class_<cpu::AngleCross, cpu::Component>(
        m, "AngleCross",
        "Stretch–stretch and stretch–bend coupling on ordered nonzero i-j and k-j legs. "
        "Supply six finite tables by raw angle type in run units. Kss has energy/length², "
        "Kbs0 and Kbs1 energy/(length rad), r00 and r01 length, theta0 radians. "
        "Only the angular force uses a sine floor of 0.001.")
        .def(nb::init<std::vector<double>, std::vector<double>, std::vector<double>, std::vector<double>,
                      std::vector<double>, std::vector<double>>(),
             nb::arg("Kss"), nb::arg("Kbs0"), nb::arg("Kbs1"), nb::arg("r00"), nb::arg("r01"), nb::arg("theta0"))
        .def_prop_ro("Kss", &cpu::AngleCross::Kss)
        .def_prop_ro("Kbs0", &cpu::AngleCross::Kbs0)
        .def_prop_ro("Kbs1", &cpu::AngleCross::Kbs1)
        .def_prop_ro("r00", &cpu::AngleCross::r00)
        .def_prop_ro("r01", &cpu::AngleCross::r01)
        .def_prop_ro("theta0", &cpu::AngleCross::theta0);

    nb::class_<cpu::AngleCosineSquared, cpu::Component>(
        m, "AngleCosineSquared",
        "K (cos(theta) - cos(theta0))^2. Supply K in run energy units and "
        "theta0 in radians per angle type.")
        .def(nb::init<std::vector<double>, std::vector<double>>(), nb::arg("K"), nb::arg("theta0"));
    nb::class_<cpu::AngleCosineSquaredRestricted, cpu::Component>(
        m, "AngleCosineSquaredRestricted",
        "K (cos(theta) - cos(theta0))^2 / sin(theta)^2 on minimum-image legs. "
        "Index K (run energy units, half factor included) and theta0 (radians) by raw angle type. "
        "Zero-length or collinear legs and cosines rounded to +/-1 raise RuntimeError.")
        .def(nb::init<std::vector<double>, std::vector<double>>(), nb::arg("K"), nb::arg("theta0"))
        .def_prop_ro("K", &cpu::AngleCosineSquaredRestricted::K)
        .def_prop_ro("theta0", &cpu::AngleCosineSquaredRestricted::theta0);
    nb::class_<cpu::AngleDipole, cpu::Component>(
        m, "AngleDipole",
        "Ordered (dipole, reference, dummy) angles. K in energy units and gamma0 in radians per raw type. "
        "Fixed laboratory moments, zero angle virial and no energy for a vanishing force couple.")
        .def(nb::init<std::vector<double>, std::vector<double>>(), nb::arg("K"), nb::arg("gamma0"))
        .def_prop_ro("K", &cpu::AngleDipole::K)
        .def_prop_ro("gamma0", &cpu::AngleDipole::gamma0);
    nb::class_<cpu::AngleCharmm, cpu::Component>(
        m, "AngleCharmm",
        "Local CHARMM angle for Evaluate or MD. Supply K (energy/rad²), theta0 "
        "(rad), Kub "
        "(energy/length²), r0 (length) per type, including half factors.")
        .def(nb::init<std::vector<double>, std::vector<double>, std::vector<double>, std::vector<double>>(),
             nb::arg("K"), nb::arg("theta0"), nb::arg("Kub"), nb::arg("r0"));

    nb::class_<cpu::AngleSDK, cpu::Component>(m, "AngleSDK",
                                              "SDK bend K (energy/rad²), theta0 (rad) and 1-3 repulsion. "
                                              "Map each unordered type pair to (LJ label, epsilon, sigma). "
                                              "Any positive repscale enables full repulsion for all angle types. "
                                              "A zero-length leg with nonzero K or coincident endpoints with "
                                              "active repulsion raise RuntimeError during evaluation.")
        .def(nb::init<std::vector<double>, std::vector<double>, const cpu::AngleSDK::Coefficients&,
                      const std::vector<double>&>(),
             nb::arg("K"), nb::arg("theta0"), nb::arg("coeffs"), nb::arg("repscale") = std::vector<double>{});

    nb::class_<cpu::AngleWormLikeChain, cpu::Component>(
        m, "AngleWormLikeChain",
        "Meltable wormlike chain bending, zero at a straight angle. Supply equal nonempty finite tables "
        "indexed by angles.type_id from zero. K1 (intact), K2 (melted) and mu (melting cost) have run "
        "energy units. The positive reference temperature is fixed in run temperature units.")
        .def(nb::init<std::vector<double>, std::vector<double>, std::vector<double>, std::vector<double>>(),
             nb::arg("K1"), nb::arg("K2"), nb::arg("mu"), nb::arg("temperature"))
        .def_prop_ro("K1", &cpu::AngleWormLikeChain::K1)
        .def_prop_ro("K2", &cpu::AngleWormLikeChain::K2)
        .def_prop_ro("mu", &cpu::AngleWormLikeChain::mu)
        .def_prop_ro("temperature", &cpu::AngleWormLikeChain::temperature);

    nb::class_<cpu::AngleFourier, cpu::Component>(m, "AngleFourier",
                                                  "Local Fourier angle K(C0 + C1 cos(theta) + C2 cos(2 theta)). "
                                                  "Supply equal nonempty finite lists per zero-based angle type. "
                                                  "K has energy units and C0, C1, C2 are dimensionless.")
        .def(nb::init<std::vector<double>, std::vector<double>, std::vector<double>, std::vector<double>>(),
             nb::arg("K"), nb::arg("C0"), nb::arg("C1"), nb::arg("C2"));

    nb::class_<cpu::AngleFourierSimple, cpu::Component>(
        m, "AngleFourierSimple",
        "Local Evaluate or MD bend K(1 + C cos(n theta)). Give one finite triple per zero-based angle type. "
        "K uses run energy units, C and n are dimensionless. Active noninteger modes have no gradient at pi.")
        .def(nb::init<std::vector<double>, std::vector<double>, std::vector<double>>(), nb::arg("K"), nb::arg("C"),
             nb::arg("n"))
        .def_prop_ro("rows", &cpu::AngleFourierSimple::rows, "Signed (K, C, n) triples in angle type order.");

    nb::class_<cpu::AngleGaussian, cpu::Component>(
        m, "AngleGaussian",
        "Gaussian mixture bending energy -kBT log(sum of densities). For each zero-based angle type "
        "supply a fixed positive temperature in run units and one or more (area, width, center) triples "
        "in radians. Area and width must be positive. The standard deviation is width/2. "
        "Forces use a sine floor of 0.001.")
        .def(nb::init<std::vector<double>, std::vector<std::vector<std::array<double, 3>>>>(), nb::arg("temperature"),
             nb::arg("peaks"))
        .def_prop_ro("temperature", &cpu::AngleGaussian::temperature)
        .def_prop_ro("peaks", &cpu::AngleGaussian::peaks);

    nb::class_<cpu::AngleMM3, cpu::Component>(
        m, "AngleMM3",
        "MM3 bend with independent energy and force polynomials. Supply K (energy/rad², half factor included) "
        "and theta0 (rad) per raw angle type. Forces are nonconservative with a sine floor of 0.001.")
        .def(nb::init<std::vector<double>, std::vector<double>>(), nb::arg("K"), nb::arg("theta0"))
        .def_prop_ro("K", &cpu::AngleMM3::K,
                     "Copy of the coefficients by raw type (energy/rad², half factor included).")
        .def_prop_ro("theta0", &cpu::AngleMM3::theta0, "Copy of the equilibrium angles by raw type (rad).");

    using Bend = cpu::AngleNanotubeBend;
    auto bend = nb::class_<Bend, cpu::Component>(
        m, "AngleNanotubeBend",
        "Nanotube bending about a straight chain. Per zero-based type supply (n,m,L,Mode) "
        "in physical run lengths, harmonic H, or (H,B,beta) in run energy and radians. "
        "At and beyond beta the moment is B. Forces use a sine floor of 0.001.");
    nb::enum_<Bend::Mode>(bend, "Mode").value("harmonic", Bend::Mode::harmonic).value("buckling", Bend::Mode::buckling);
    bend.def(nb::init<std::vector<Bend::Row>>(), nb::arg("rows"))
        .def_prop_ro("rows", &Bend::rows, "Copy of the input coefficient rows.");

    nb::class_<cpu::AngleTable, cpu::Component>(m, "AngleTable",
                                                "Tabulated bending for local Evaluate and MD. Supply one row per "
                                                "zero-based angle type, from 0 to 180 degrees, energy in run units "
                                                "and signed force in energy/degree. Optional fp pairs give force "
                                                "slopes in energy/degree² (None uses secants). Clamped splines "
                                                "resample each column before linear or spline lookup.")
        .def(nb::init<Samples, Samples, Samples, int, std::string, Slopes>(), nb::arg("angles_deg"),
             nb::arg("energies"), nb::arg("forces_per_degree"), nb::arg("points"), nb::arg("interpolation") = "linear",
             nb::arg("fp") = Slopes{});

    nb::class_<cpu::task::AngleCosineParams>(m, "AngleCosine",
                                             "Cosine angle potential V = K(1 + cos theta).\n\n"
                                             "Minimal at theta = pi: the bending stiffness of a semiflexible "
                                             "Kremer-Grest chain. There is no equilibrium-angle parameter.")
        .def(
            "__init__",
            [](cpu::task::AngleCosineParams* p, std::vector<double> K) {
                new (p) cpu::task::AngleCosineParams{std::move(K)};
            },
            nb::arg("K"),
            "Construct with the stiffness K [energy], one entry per angle type "
            "(the frame's `angles` block `type_id` column).");

    nb::class_<cpu::task::DihedralMultiHarmonicParams>(
        m, "DihedralMultiHarmonic",
        "Multi-harmonic (Ryckaert-Bellemans) dihedral potential V = sum_n C_n "
        "cos^n(phi), where phi is the torsion angle about the central bond of "
        "the 4-tuple.")
        .def(
            "__init__",
            [](cpu::task::DihedralMultiHarmonicParams* p, std::vector<std::vector<double>> Cn) {
                new (p) cpu::task::DihedralMultiHarmonicParams{std::move(Cn)};
            },
            nb::arg("Cn"),
            "Construct with the coefficients Cn [energy] — one inner "
            "sequence per dihedral type, its k-th entry multiplying "
            "cos^k(phi). Row t is used for dihedrals whose `dihedrals` block "
            "`type_id` equals t (the raw id, no offset): 1-based ids leave "
            "row 0 unused but it must be present. Supply a row for every "
            "referenced raw ID. Empty and all-zero rows contribute zero. The "
            "CUDA kernel takes at most five entries (cos^0..cos^4).");
}
} // namespace

void bind_potentials(nb::module_& m)
{
    bind_manybody_and_solvent(m);
    bind_type_coefficients(m);
    bind_pairs(m);
    bind_charged_and_soft_pairs(m);
    bind_bonds_and_torsions(m);
    bind_coulomb(m);
    bind_long_range(m);
    bind_list_and_angles(m);
}
