/// @file python/src/bindings/bind_vib.cpp
/// @brief Harmonic vibrational analysis: the central finite-difference Hessian driver
///        `cpu::vib::Hessian` and its result.
///
/// Public surface mirrors the C++ preset:
///
/// @code
///   driver = Hessian()                       # standard conditions
///   driver.set_evaluator(PairLJCut(eps, sigma, cutoff))
///   driver.set_neighbor(NeighborList(cutoff, skin))
///   result = driver.run(frame)               # molpy.Frame in, result out
///   result.frequencies                       # [cm^-1], 3N-6 / 3N-5 entries
/// @endcode
///
/// 1. **No file output by default.** The C++ preset writes `"frequencies.tsv"` and
///    mode files with the prefix `"mode"`; the Python defaults are the empty path and prefix, which
///    disable the two Recorders (`frequency_report.cpp`, `normal_mode_writer.cpp`).
/// 2. **No launcher task.** A Hessian run is local to this process; the displacement loop is
///    deterministic, so ranks that each run it agree.
/// 3. **Lazy build.** `Driver::validate_components()` needs the force source, so the plan is
///    compiled by `run()` or `run_partial()`. Building it locks the setters.
///
/// Whole body gated on `ATV_HAS_VIB` (emitted by `AtvProductModules.cmake` for
/// `ATV_BUILD_VIB=ON`), matching the `bind.cpp` dispatch line.

#ifdef ATV_HAS_VIB

#include "atomiverse/cpu/longrange/ewald.h"
#include "bind_modules.h"
#include "evaluator_setters.h"
#include "hessian_handle.h"
#ifdef ATV_HAS_POTENTIALS
#include "atomiverse/cpu/potentials/angle_harmonic.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#endif
#include "result_array.h"

#include <nanobind/ndarray.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>

#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/vibration/hessian.h"
#include "atomiverse/cpu/vibration/hessian_result.h"
#include "atomiverse/cpu/vibration/ir_intensities.h"
#include "atomiverse/cpu/vibration/nist_constants.h"
#include "atomiverse/cpu/vibration/thermochem.h"

#ifdef ATV_HAS_NEIGHBOR
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#endif
#ifdef ATV_HAS_POTENTIALS
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#endif
#ifdef ATV_HAS_SEMIEMPIRICAL
#include "atomiverse/cpu/semiempirical/am1.h"
#include "atomiverse/cpu/semiempirical/ipea.h"
#endif
#include "atomiverse/cpu/task/internal/potential_builders.h"
#include "atomiverse/cpu/task/task_spec.h"

using namespace ATV;

namespace
{

/// @brief Whole contiguous storage of a tensor as a read-only span.
/// @tparam Rank Tensor rank (1 for `frequencies`, 2 for `hessian`).
/// @param tensor Row-major tensor owned by the result object.
/// @return A span over its elements; empty when the tensor is empty.
template <std::size_t Rank>
std::span<const double> tensor_span(const xt::xtensor<double, Rank>& tensor)
{
    return std::span<const double>(tensor.data(), tensor.size());
}

struct VibHandle final : python::HessianHandle<cpu::vib::Hessian>
{
    using HessianHandle::HessianHandle;

    /// @brief Append a live component or nested method that Python owns.
    /// @param evaluator Force source, borrowed.
    template <typename Evaluator>
    void set_local_evaluator(Evaluator& evaluator, const char* /*name*/)
    {
        require_configurable_("set_evaluator");
        driver().set_evaluator_ref(evaluator);
    }

#ifdef ATV_HAS_POTENTIALS
    /// @brief Append a Lennard-Jones energy/force source (plural slot).
    /// @param p Lennard-Jones parameters, as the shared task mirror.
    void set_evaluator_lj(const cpu::task::PairLJCutParams& p)
    {
        require_configurable_("set_evaluator");
        driver().set_evaluator(cpu::task::internal::make_pair_lj_cut(p));
    }
#endif

#ifdef ATV_HAS_SEMIEMPIRICAL
    /// @brief Append the AM1 semiempirical method as the force source.
    ///
    /// Handed the method itself; an idle copy with its settings is
    /// mounted as the nested force source (the Hessian's force phase
    /// requests gradients).
    ///
    /// @param method The method whose settings are copied in.
    void set_evaluator_am1(const cpu::semiempirical::AM1& method)
    {
        require_configurable_("set_evaluator");
        driver().set_evaluator(cpu::semiempirical::AM1(method));
    }

    /// @brief Mount an independent ground-state IPEA force evaluator.
    /// @param method Source of charge, multiplicity and SCC controls.
    void set_evaluator_ipea(const cpu::semiempirical::IPEA& method)
    {
        require_configurable_("set_evaluator");
        cpu::semiempirical::IPEA evaluator{method.charge(), method.multiplicity()};
        evaluator.set_convergence(method.tol());
        evaluator.set_max_iter(method.max_iter());
        evaluator.set_mixing(method.mix_beta());
        driver().set_evaluator(std::move(evaluator));
    }
#endif

#ifdef ATV_HAS_NEIGHBOR
    /// @brief Install the neighbor list in its finite-difference form.
    ///
    /// `every=1, delay=0, check=yes`: the displacement loop is not a trajectory, so a number of steps
    /// since the last rebuild bounds nothing. The half-skin test still decides, so displacements of
    /// ±1e-3 Å cost one build, not 6N.
    ///
    /// @param p Cutoff [A] and skin [A], as the shared task mirror.
    void set_neighbor(const cpu::task::NeighborListParams& p)
    {
        require_configurable_("set_neighbor");
        driver().set_neighbor(cpu::NeighborList<>{p.cutoff, p.skin, 1, 0, true});
    }
#endif
};

} // namespace

/// @brief Register the vibrational-analysis surface on the `_atomiverse`
///        module.
/// @param m The extension module under construction.
void bind_vib(nb::module_& m)
{
    bind_phonon(m);
    using cpu::vib::HessianResult;

    using cpu::vib::PartialHessianResult;
    nb::class_<PartialHessianResult>(
        m, "PartialHessianResult",
        "Mobile curvature and mass-weighted modes with the environment held fixed. Arrays are independent copies.")
        .def_ro("n_atoms", &PartialHessianResult::n_atoms)
        .def_ro("n_imaginary", &PartialHessianResult::n_imaginary)
        .def_prop_ro("units", [](const PartialHessianResult&) { return PartialHessianResult::units; })
        .def_prop_ro(
            "mobile_coordinates",
            [](const PartialHessianResult& r) {
                using Offsets = nb::ndarray<nb::numpy, std::size_t, nb::ndim<1>>;
                return to_owned_array<Offsets>(std::span(r.mobile_coordinates), {r.mobile_coordinates.size()});
            },
            nb::rv_policy::move, "Mobile xyz offsets, 3 * Frame row + axis, in ascending order.")
        .def_prop_ro(
            "frequencies", [](const PartialHessianResult& r) { return to_vector_array(tensor_span(r.frequencies)); },
            nb::rv_policy::move, "All D signed wavenumbers in cm^-1. Negative values indicate imaginary modes.")
        .def_prop_ro(
            "hessian",
            [](const PartialHessianResult& r) {
                return to_matrix_array(tensor_span(r.hessian), r.hessian.shape(0), r.hessian.shape(1));
            },
            nb::rv_policy::move, "Symmetric D by D curvature in eV/Å² in mobile_coordinates order.")
        .def_prop_ro(
            "normal_modes",
            [](const PartialHessianResult& r) {
                return to_matrix_array(tensor_span(r.normal_modes), r.normal_modes.shape(0), r.normal_modes.shape(1));
            },
            nb::rv_policy::move, "Mass-weighted [3N,D] columns with zero rows on fixed coordinates.");

    using Matrix = nb::ndarray<nb::numpy, const double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
    m.def(
        "ir_intensities",
        [](const nb::object& frame, const Matrix& modes, const Matrix& derivatives) {
            auto fref = borrow_molpy_frame(frame);
            const auto work = cpu::from_molpy(*fref);
            std::vector<double> intensities;
            {
                nb::gil_scoped_release release;
                intensities = cpu::vib::ir_intensities(
                    work, {modes.data(), modes.size()}, {modes.shape(0), modes.shape(1)},
                    {derivatives.data(), derivatives.size()}, {derivatives.shape(0), derivatives.shape(1)});
            }
            return to_vector_array(intensities);
        },
        nb::arg("frame"), nb::arg("normal_modes").noconvert(), nb::arg("dipole_derivatives").noconvert(),
        "Return harmonic IR intensities [km/mol] in mode order. Supply C-contiguous float64 arrays "
        "of orthonormal mass-weighted columns (3N, p) and dipole derivatives (3N, 3) [e] "
        "in the same atom-major xyz frame. Uses standard masses from atomic numbers.");

    // ── Result ──

    nb::class_<HessianResult>(m, "HessianResult",
                              "Output of a harmonic vibrational analysis: the Cartesian Hessian (the "
                              "matrix of second derivatives of the energy with respect to the atomic "
                              "coordinates), the normal modes, and the rigid-rotor / "
                              "harmonic-oscillator (RRHO) thermochemistry — the finite-temperature "
                              "energies and entropies that follow from treating the molecule as a "
                              "rigid body translating and rotating freely while its normal modes "
                              "oscillate independently.\n\n"
                              "TRANSLATIONS AND ROTATIONS ARE PROJECTED OUT before the mass-weighted "
                              "Hessian is diagonalized. `frequencies` therefore has exactly 3N-6 "
                              "entries — 3N-5 for a linear molecule, and NONE at all (an empty "
                              "array) for a lone atom, which has no vibration to report. A diatomic "
                              "reports ONE frequency. It never contains five or six near-zero "
                              "entries for you to filter out.\n\n"
                              "An IMAGINARY mode — a direction in which the energy curves DOWN, so "
                              "the geometry is a saddle point rather than a minimum — is reported as "
                              "a NEGATIVE wavenumber (the universal `imaginary_freq=False` chemistry "
                              "convention), and `n_imaginary` counts them.\n\n"
                              "Units: frequencies [cm^-1]; Hessian [eV/A^2]; energies [Hartree]; "
                              "entropies [Hartree/K]. The energies are Hartree because the "
                              "thermochemistry reports in atomic units; 1 Hartree = 27.211386 eV.\n\n"
                              "THE ELECTRONIC ENERGY E0 IS CARRIED AS ZERO. Nothing here adds the "
                              "potential energy of the equilibrium geometry, so `u_tot`, `h_tot` and "
                              "`g_tot` are the THERMAL parts of U, H and G — add your own E0 (in "
                              "Hartree) to get an absolute energy. One visible consequence: `g_tot` "
                              "and `g_thermal` carry the same number.\n\n"
                              "Every array property returns a FRESH numpy array that owns its "
                              "buffer, so it is unaffected by a later run() on the same driver.")
        // `nb::rv_policy::move` on every array property: the default for a property getter,
        // `reference_internal`, is refused for an ndarray that has its own capsule owner, as these
        // copies do.
        .def_prop_ro(
            "frequencies", [](const HessianResult& r) { return to_vector_array(tensor_span(r.frequencies)); },
            nb::rv_policy::move,
            "Harmonic wavenumbers [cm^-1], ascending — a 1-D array of the "
            "PROJECTED mode count (3N-6, or 3N-5 for a linear molecule; "
            "empty for a lone atom). A wavenumber is a frequency divided by "
            "the speed of light, the unit vibrational spectra are quoted in. "
            "Negative entries are imaginary modes.")
        .def_prop_ro(
            "hessian",
            [](const HessianResult& r) {
                return to_matrix_array(tensor_span(r.hessian), r.hessian.shape(0), r.hessian.shape(1));
            },
            nb::rv_policy::move,
            "Cartesian Hessian d^2E / dR_i dR_j as a dense symmetric "
            "[3N, 3N] array [eV/A^2]. Row/column c is atom c//3, axis c%3 "
            "(x, y, z). This is the raw matrix BEFORE mass-weighting and "
            "before the translation/rotation projection — all 3N coordinates "
            "are present.")
        .def_prop_ro(
            "normal_modes",
            [](const HessianResult& r) {
                return to_matrix_array(tensor_span(r.normal_modes), r.normal_modes.shape(0), r.normal_modes.shape(1));
            },
            nb::rv_policy::move,
            "Normal-mode eigenvectors as a [3N, n_modes] array "
            "(dimensionless): column k is mode k of `frequencies`, lifted "
            "back to the full 3N Cartesian basis. The vectors are "
            "MASS-WEIGHTED, so the Cartesian displacement of atom i along "
            "mode k is column[3i:3i+3] / sqrt(m_i) with m_i [amu] — the same "
            "un-weighting the XYZ animations apply.")
        .def_prop_ro(
            "reduced_masses",
            [](const HessianResult& r) {
                const auto& modes = r.normal_modes;
                // Keep the snapshot alive while NumPy reads its columns without copying the matrix.
                nb::ndarray<nb::numpy, const double, nb::ndim<2>, nb::c_contig> view(
                    modes.data(), {modes.shape(0), modes.shape(1)}, nb::cast(&r, nb::rv_policy::reference));
                return nb::module_::import_("atomiverse.vibration")
                    .attr("_reduced_masses")(view, to_vector_array(r.mass_amu));
            },
            "Reduced masses [amu] for unit Cartesian displacements, in frequency order. "
            "Includes zero and imaginary modes. Empty for one atom.")
        .def_prop_ro(
            "force_constants",
            [](const HessianResult& r) {
                namespace nist = cpu::vib::nist;
                return nb::module_::import_("atomiverse.vibration")
                    .attr("_force_constants")(nb::cast(&r, nb::rv_policy::reference), nist::au2wavenumber(),
                                              nist::EV_PER_ANG2_TO_HARTREE_PER_BOHR2);
            },
            "Harmonic curvatures [eV/Å²] along unit Cartesian displacements, in frequency order. "
            "Negative for imaginary modes and zero at zero frequency. Empty for one atom.")
        .def_prop_ro(
            "n_atoms", [](const HessianResult& r) { return r.n_atoms; },
            "Number of atoms N in the analysed frame (the Hessian is "
            "3N x 3N).")
        .def_prop_ro(
            "n_imaginary", [](const HessianResult& r) { return r.n_imaginary; },
            "Number of negative wavenumbers in `frequencies`. "
            "0 at a genuine minimum, 1 at a first-order saddle "
            "point such as a transition state.")
        .def_prop_ro(
            "is_linear", [](const HessianResult& r) { return r.is_linear; },
            "True when the molecule was classified as a linear rotor, which "
            "is what makes the mode count 3N-5 instead of 3N-6.")
        .def_prop_ro(
            "cv_tot",
            [](const HessianResult& r) {
                return cpu::vib::Thermochem::heat_capacities(r, r.temperature.value()).first;
            },
            "Total constant-volume heat capacity in Hartree/K per molecule at the configured positive temperature.")
        .def_prop_ro(
            "cp_tot",
            [](const HessianResult& r) {
                return cpu::vib::Thermochem::heat_capacities(r, r.temperature.value()).second;
            },
            "Total constant-pressure heat capacity in Hartree/K per molecule at the configured positive temperature.")
        .def("heat_capacities", &cpu::vib::Thermochem::heat_capacities, nb::arg("temperature"),
             "Return ideal-gas (Cv, Cp) in Hartree/K per molecule at a finite positive temperature in K. "
             "Uses classical translation and rotation and only positive harmonic modes. "
             "Works after run or run_from_cartesian without changing stored thermochemistry.")
        .def_prop_ro(
            "zpe", [](const HessianResult& r) { return r.zpe; },
            "Harmonic zero-point energy (ZPE) [Hartree] — the vibrational "
            "energy the molecule still carries at 0 K, because a quantum "
            "harmonic oscillator cannot be brought to rest. It is "
            "0.5 * sum_i h c nu_i over the REAL modes, where h is the Planck "
            "constant, c the speed of light and nu_i the wavenumber [cm^-1] "
            "of mode i. Imaginary modes are excluded from the sum.")
        .def_prop_ro(
            "u_tot", [](const HessianResult& r) { return r.u_tot; },
            "Internal energy U = ZPE + thermal vibrational + translational + "
            "rotational contributions [Hartree], at the configured "
            "temperature. The electronic energy E0 is carried as ZERO, so "
            "this is the thermal part of U and not an absolute internal "
            "energy; add your own E0 [Hartree] for that.")
        .def_prop_ro(
            "h_tot", [](const HessianResult& r) { return r.h_tot; },
            "Enthalpy H = U + PV [Hartree]; the +k_B T PV term of an ideal "
            "gas (k_B = Boltzmann constant, T = configured temperature) sits "
            "in the translational part. Same E0 = 0 convention as `u_tot`.")
        .def_prop_ro(
            "g_tot", [](const HessianResult& r) { return r.g_tot; },
            "Gibbs free energy G = H - T S [Hartree] (S = `s_tot`). Same "
            "E0 = 0 convention as `u_tot`, so this is NOT an absolute free "
            "energy and it equals `g_thermal` exactly.")
        .def_prop_ro(
            "g_thermal", [](const HessianResult& r) { return r.g_thermal; },
            "Thermal correction to the Gibbs free energy, G_tot - E0 "
            "[Hartree]. Because E0 is carried as zero it is numerically "
            "`g_tot`; it is published under its own name because the "
            "correction — not the absolute G — is what compares across codes "
            "without first matching electronic energies.")
        .def_prop_ro(
            "s_tot", [](const HessianResult& r) { return r.s_tot; },
            "Total entropy S = S_elec + S_trans + S_rot + S_vib "
            "[Hartree/K].")
        .def_prop_ro(
            "s_trans", [](const HessianResult& r) { return r.s_trans; },
            "Translational entropy [Hartree/K] of the molecule moving freely "
            "through space, from the Sackur-Tetrode equation (the ideal-gas "
            "expression for that entropy). This is the ONLY term the "
            "configured pressure enters.")
        .def_prop_ro(
            "s_rot", [](const HessianResult& r) { return r.s_rot; },
            "Rotational entropy [Hartree/K] of the molecule treated as a "
            "RIGID ROTOR — a rigid body whose moments of inertia are those "
            "of the equilibrium geometry. Depends on the configured "
            "rotational symmetry number.")
        .def_prop_ro(
            "s_vib", [](const HessianResult& r) { return r.s_vib; },
            "Vibrational entropy [Hartree/K], one independent quantum "
            "harmonic oscillator per real mode.")
        .def_prop_ro(
            "s_elec", [](const HessianResult& r) { return r.s_elec; },
            "Electronic entropy R ln(M) [Hartree/K], where M is the "
            "configured spin multiplicity and R is the gas constant in "
            "Hartree/K — every entropy here is a PER-MOLECULE quantity, so "
            "that constant is numerically the Boltzmann constant in those "
            "units. Zero for a closed-shell singlet (M = 1, ln 1 = 0): this "
            "term only counts the degeneracy of the electronic ground "
            "state.")
        .def_prop_ro(
            "units", [](const HessianResult& r) { return r.units; },
            "Physical unit tag of `hessian` — always 'eV/Angstrom^2'.")
        .def("__repr__", [](const HessianResult& r) {
            return "HessianResult(n_atoms=" + std::to_string(r.n_atoms) +
                   ", n_modes=" + std::to_string(r.frequencies.size()) +
                   ", n_imaginary=" + std::to_string(r.n_imaginary) + (r.is_linear ? ", linear)" : ")");
        });

    // ── Driver ──

    nb::class_<VibHandle> hessian(m, "Hessian",
                                  "Harmonic vibrational analysis by central finite differences (CPU).\n\n"
                                  "HARMONIC means the energy is approximated by its second-order Taylor "
                                  "expansion about a stationary point — the molecule as a set of "
                                  "coupled springs. Diagonalizing that quadratic form splits it into "
                                  "independent oscillations, the NORMAL MODES, each with one "
                                  "characteristic frequency. That is what this class computes, together "
                                  "with the thermodynamics those frequencies imply.\n\n"
                                  "run(frame) displaces every Cartesian coordinate by +/- h "
                                  "(h = 1e-3 A, fixed), differences the forces the registered evaluator "
                                  "produces, symmetrizes the resulting matrix, mass-weights it with the "
                                  "IUPAC-2013 standard atomic weights, projects out the translations "
                                  "and rotations and diagonalizes the rest. That is 6N displaced force "
                                  "evaluations for N atoms (plus one more at the restored geometry on "
                                  "the final pass) — the cost scales with the force source, so an "
                                  "electronic-structure evaluator on a large molecule is expensive by "
                                  "construction.\n\n"
                                  "Use harmonic bonds and angles, LJ or CoulLong with Ewald "
                                  "(with a NeighborList), or any other bound force source, such as "
                                  "the semiempirical methods. There is "
                                  "no default — a run with nothing registered raises RuntimeError, "
                                  "because a Hessian of no potential is not a physical zero.\n\n"
                                  "Mass weighting ignores `mass` and uses isotope-averaged IUPAC 2013 "
                                  "weights from `atomic_number` (Z = 1–42, 44–60, 62–83 or 90–92). "
                                  "Unsupported numbers raise ValueError naming Z. Force models may "
                                  "cover fewer elements.\n\n"
                                  "The first run() or run_partial() that builds the force plan locks "
                                  "all setters, even if mask validation later fails. Calling "
                                  "run_from_cartesian() alone leaves the driver configurable.\n\n"
                                  "run_partial(frame) keeps every mobile mode of an anchored system. "
                                  "The molecular calls project out translations and rotations. Use Phonon for "
                                  "periodic crystals.");
    python::bind_cartesian_modes(hessian);
    hessian.def("set_units", [](VibHandle& self, const std::string& style) {
        self.require_configurable_("set_units");
        self.driver().set_units(style);
    });
    hessian.def(
        "__init__",
        [](VibHandle* self, double temperature, double pressure, int multiplicity, int symmetry_number,
           const std::string& frequency_tsv, const std::string& mode_xyz_prefix) {
            new (self) VibHandle(temperature, pressure, multiplicity, symmetry_number, frequency_tsv, mode_xyz_prefix);
        },
        nb::arg("temperature") = 298.15, nb::arg("pressure") = 1.01325, nb::arg("multiplicity") = 1,
        nb::arg("symmetry_number") = 1, nb::arg("frequency_tsv") = "", nb::arg("mode_xyz_prefix") = "",
        "Construct the driver. Every argument configures the "
        "rigid-rotor/harmonic-oscillator thermochemistry or the optional file "
        "output; the finite-difference step itself is not tunable.\n\n"
        "  temperature      [K, default 298.15] of the thermal corrections.\n"
        "  pressure         [run pressure units, default 1.01325 bar = 1 atm] "
        "— enters the "
        "translational entropy (the Sackur-Tetrode ideal-gas expression) and "
        "nothing else.\n"
        "  multiplicity     spin multiplicity M = 2S+1 (dimensionless, "
        "default 1 = closed-shell singlet). It contributes the electronic "
        "entropy R ln(M) and nothing else.\n"
        "  symmetry_number  rotational symmetry number sigma (dimensionless, "
        "default 1) — the number of indistinguishable orientations the "
        "molecule has under rotation (2 for H2O, 3 for NH3, 12 for benzene). "
        "It divides the rotational partition function (the count of thermally "
        "accessible rotational states), so leaving it at 1 for a symmetric "
        "molecule OVERESTIMATES the rotational entropy by R ln(sigma) and "
        "under-estimates the free energy; nothing derives it for you.\n"
        "  frequency_tsv    optional TSV path. The trailer gives mode counts "
        "for run_partial() and adds thermochemistry for run().\n"
        "  mode_xyz_prefix  optional prefix for '<prefix>_mode<k>.xyz'. "
        "Only strictly positive frequencies produce animations. "
        "Both paths default to empty strings, disabling file output.");

#ifdef ATV_HAS_POTENTIALS
    python::bind_hessian_forces<cpu::BondHarmonic, cpu::AngleHarmonic, cpu::CoulLong>(hessian);
    python::bind_hessian_ewald<cpu::KSpaceEwald>(hessian);
    hessian.def("set_evaluator", &VibHandle::set_evaluator_lj, nb::arg("comp"),
                "Append an energy/force source (plural slot: each call adds "
                "another term and the forces are summed).\n\n"
                "PairLJCut needs a NeighborList whose cutoff is at least the "
                "LJ cutoff, or pairs inside the potential's range are never "
                "enumerated. Pair distances are taken under the "
                "minimum-image convention, so cutoff + skin must stay below "
                "half the shortest box edge — and for an isolated molecule "
                "the cell must be larger than twice the cutoff, or the "
                "molecule interacts with its own periodic image and the "
                "frequencies are not the free-molecule ones.");
#endif

#ifdef ATV_HAS_SEMIEMPIRICAL
    hessian.def("set_evaluator", &VibHandle::set_evaluator_am1, nb::arg("comp"),
                "Append the AM1 semiempirical method as the force source — "
                "one self-consistent-field solve per displaced geometry, so "
                "6N solves in total. Takes no NeighborList (AM1 is molecular, "
                "not a pair style) and reads the frame's 'atomic_number' "
                "column [Z].\n\n"
                "The driver installs a FRESH gradient-enabled copy of the "
                "five SCF settings: the object you pass keeps its own state, "
                "so its last_result() is NOT populated by this run.");
    hessian.def("set_evaluator", &VibHandle::set_evaluator_ipea, nb::arg("comp"),
                "Differentiate analytic IPEA forces for open- or closed-shell H/C/N/O "
                "molecules. Copies charge, multiplicity and SCC controls into "
                "a fresh evaluator with forces enabled and VIP/VEA disabled. "
                "Leaves the supplied method and its results unchanged.");
#endif
    // After AM1 and IPEA, whose overloads copy the settings.
    bind_live_evaluators(hessian);

#ifdef ATV_HAS_NEIGHBOR
    hessian.def("set_neighbor", &VibHandle::set_neighbor, nb::arg("comp"),
                "Install the neighbor list — the cached list of pairs closer "
                "than cutoff + skin, which is what makes a force evaluation "
                "cost O(N) instead of O(N^2). The SKIN [A] is the extra "
                "margin beyond the interaction cutoff that keeps the same "
                "list valid while atoms move a little.\n\n"
                "Built here in the finite-difference form (every=1, delay=0, "
                "check=yes): the displacement loop is not a trajectory, so "
                "the MD default of deferring the rebuild check by ten steps "
                "bounds nothing. Needed only by pair styles; an "
                "electronic-structure force source takes none.");
#endif

    hessian
        .def("run_partial", &VibHandle::run_partial, nb::arg("frame"),
             "Displace the D coordinates left free by atoms.fixed and fixed_axes on a private Frame. "
             "The step is 0.001 Å (0.0001 nm in nano units). Requires 0 < D < 3N. "
             "Return PartialHessianResult without projecting rigid motion, "
             "computing thermochemistry or replacing last_result(). Building the force plan locks "
             "all setters, even if the mobile coordinate check then fails.")
        .def("run", &VibHandle::run, nb::arg("frame"),
             "Assemble the Hessian at the frame's current geometry and return "
             "a HessianResult. GIL released during the 6N force loop.\n\n"
             "Displacements and force evaluations use a private copy. "
             "Minimize first for physically meaningful harmonic modes. "
             "Running on a non-stationary geometry does not fail; it silently "
             "returns the curvature of a slope, usually with spurious "
             "imaginary modes.\n\n"
             "Once run() or run_partial() builds the force plan, setters raise "
             "RuntimeError. You can repeat the analysis on another frame.\n\n"
             "Raises RuntimeError when no force source was registered, and "
             "ValueError naming the atomic number when an atom's Z is outside "
             "the IUPAC 2013 standard weight table.")
        .def("last_result", &VibHandle::last_result,
             "The HessianResult of the most recent run or run_from_cartesian — the same values, "
             "returned as an independent copy. Raises RuntimeError before the "
             "first successful analysis: there is no zero-filled placeholder "
             "result.");
#if defined(ATV_HAS_CUDA) && !defined(ATV_GPU_HIP) && defined(ATV_HAS_POTENTIALS)
    bind_cuda_vib(m);
#endif
}

#endif // ATV_HAS_VIB
