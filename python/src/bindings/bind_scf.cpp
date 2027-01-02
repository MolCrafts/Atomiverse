/// @file python/src/bindings/bind_scf.cpp
/// @brief Gaussian SCF single-point bindings: the concrete mean-field methods
///        `RHF` / `UHF` / `ROHF` / `GHF` / `RKS` / `UKS` / `ROKS`.
///
/// Two axes: **R**estricted methods share one set of spatial orbitals between the α and β
/// electrons, **U**nrestricted ones give each spin its own. **HF** (Hartree–Fock) has exact exchange
/// and no correlation; **KS** (Kohn–Sham) uses the exchange–correlation functional of the `xc`
/// argument.
///
/// One Python class per method. Parameters are constructor arguments whose keywords match the C++
/// parameter names; the identity (basis, charge, α / β counts, functional) is read-only afterwards.
/// Basis and functional names are strings resolved against the C++ enums; an unknown name throws
/// `ValueError` listing the supported ones.
///
/// `calc_energy(frame)` writes the total energy [eV] to the borrowed molpy.Frame's
/// typed meta and leaves fx/fy/fz untouched; `calc_forces(frame)` additionally
/// returns an (N, 3) array [eV/Å] and writes fx/fy/fz back. Both are
/// local by default. With an MPI build and `mpi=True`, every initialized
/// MPI_COMM_WORLD rank must call with the same full frame; J/K is collective.
/// This does not dispatch tasks to launcher workers.
///
/// Error surface seen from Python: `ValueError` for an unknown basis /
/// functional name (at construction) and for an α/β occupation the electron
/// count cannot support (at `calc_energy` / `calc_forces`); `RuntimeError` from the
/// molpy.Frame boundary when a required column is missing or has the wrong
/// dtype.

#include "bind_modules.h"
#include "energy_result.h"
#include "force_array.h"
#include "molpy_frame_bridge.h"
#include "result_array.h"

#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#ifdef ATV_HAS_HF
// The functional-name table is shared with the plane-wave binding (`PW.xc`),
// so it lives in its own header rather than twice in this file.
#include "basis_names.h"
#include "bind_adiabatic_propagation.h"
#include "bind_amplitude_iteration.h"
#include "bind_density_grid.h"
#include "bind_dhf.h"
#include "bind_gks.h"
#include "bind_kpoint_hf.h"
#include "bind_mbd.h"
#include "bind_orbital_projection.h"
#include "bind_restricted_mp.h"
#include "bind_rhf_polarizability.h"
#include "bind_rt_td.h"
#include "bind_tkatchenko_scheffler.h"
#include "bind_uccsd.h"
#include "bind_xdm.h"
#include "method_entry.h"
#include "npa.h"
#include "path_handle.h"
#include "reference_run.h"
#include "scf_headers.h"
#include "xc_names.h"
#include "xc_provider.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>

#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/frame/molpy_exchange.h"
#if defined(ATV_HAS_HF) && defined(ATV_HAS_SEMIEMPIRICAL) && defined(ATV_HAS_POTENTIALS)
#include "atomiverse/cpu/multiscale/qmmm_mechanical.h"
#include "atomiverse/cpu/multiscale/qmmm_oniom.h"
#include "atomiverse/cpu/multiscale/qmmm_polarizable.h"
#endif
#include "atomiverse/cpu/observe/multipole.h"
#include "atomiverse/cpu/observe/resp_charges.h"
#include "atomiverse/cpu/xc/xc_functional.h"
#include <omp.h>

namespace
{

ATV::cpu::scf::SlaterDeterminant::Spin parse_spin(const std::string& name)
{
    if (name == "alpha")
        return ATV::cpu::scf::SlaterDeterminant::Spin::alpha;
    if (name == "beta")
        return ATV::cpu::scf::SlaterDeterminant::Spin::beta;
    throw std::invalid_argument("spin must be alpha or beta");
}

template <typename Method>
struct MethodOptions
{
};

template <>
struct MethodOptions<ATV::cpu::scf::UHF>
{
    bool delta_scf_lowdin = false;
};

template <typename Method>
    requires(std::is_same_v<Method, ATV::cpu::scf::RKS> || std::is_same_v<Method, ATV::cpu::scf::UKS>)
struct MethodOptions<Method>
{
    // The shared_ptr caster retains the Python provider once per constructor.
    // Borrow that same reference for GC without doing a lookup during traversal.
    nb::handle provider;
};

/// @brief Python-side owner of one concrete mean-field method.
///
/// Holds the C++ method by value; its identity (basis, charge, occupation,
/// functional) is fixed by the constructor and its knobs are its own members.
/// @tparam Method Concrete C++ method owned by value (`RHF` / `UHF` / `RKS`
///         / `UKS`).
template <typename Method>
class MethodHandle : public ATV::cpu::DriverNode
{
  public:
    Method method; ///< Concrete C++ method; parameters are members.

    [[no_unique_address]] MethodOptions<Method> options;
    // Invalidate before borrowing the next Frame, which can itself fail.
    bool completed = false;
    const std::vector<ATV::cpu::scf::basis_data::AtomEcp>* solved_ecp = nullptr;

    std::shared_ptr<const ATV::cpu::internal::LowdinAnalysis> lowdin;

    // Damping and level shifts can leave the SCF density different from
    // the published determinant. Cache only its per-atom populations.
    std::optional<ATV::cpu::internal::Mulliken> mulliken;

    void mark_completed()
    {
        lowdin.reset();
        mulliken.reset();
        // Retain the static table for this determinant even if the caller
        // changes the ECP family before requesting populations.
        using namespace ATV::cpu::scf;
        std::string_view family = method.ecp();
        if (family.empty())
            family = internal::default_orbital_ecp(method.basis());
        solved_ecp = family.empty() ? nullptr : &EcpPotential::family_table(family);
        completed = true;
    }

    [[nodiscard]] bool provides_energy() const override { return method.provides_energy(); }
    [[nodiscard]] bool provides_force() const override { return method.provides_force(); }
    [[nodiscard]] ATV::BigInt default_budget() const override { return method.default_budget(); }
    [[nodiscard]] bool requires_tag_index() const override { return method.requires_tag_index(); }
    ATV::cpu::TimestepConsumer* timestep_consumer() override { return &method; }
    void build_on(ATV::cpu::Runtime& runtime) override
    {
        completed = false;
        method.build_on(runtime);
    }
    ATV::BigInt run_nested_erased(ATV::cpu::Context& context, ATV::cpu::Frame& frame, ATV::BigInt budget) override
    {
        completed = false;
        const ATV::BigInt steps = method.run_nested_erased(context, frame, budget);
        mark_completed();
        return steps;
    }
    void destroy_on(ATV::cpu::Runtime& runtime) override { method.destroy_on(runtime); }

    /// @brief Construct the owned method in place from its C++ ctor args.
    ///        Constrained so it never hijacks copy / move construction.
    /// @param args Arguments forwarded verbatim to the `Method` constructor.
    template <typename... Args>
        requires std::is_constructible_v<Method, Args...>
    explicit MethodHandle(Args&&... args) : method(std::forward<Args>(args)...)
    {
    }

    // Validate while construction can still unwind the owned method and its XC provider.
    template <typename... Args>
        requires std::is_constructible_v<Method, Args...>
    MethodHandle(double tol, int max_iter, Args&&... args) : MethodHandle(std::forward<Args>(args)...)
    {
        method.set_convergence(tol);
        method.set_max_iter(max_iter);
        options.provider = nb::find(dynamic_cast<const ATV::python::PythonXc&>(*method.xc_functional())).ptr();
    }

    int traverse(visitproc visit, void* arg) const
    {
        Py_VISIT(options.provider.ptr());
        return 0;
    }
    // PythonXc clears the callback that closes the cycle. Its shared_ptr
    // stays valid until the method and any native copies are destroyed.
    void clear() {}

    [[nodiscard]] ATV::python::MolecularDensity density_grid(const nb::object& frame, const std::vector<int>& shape,
                                                             double padding) const
    {
        if (!completed || !method.has_result() || !method.converged() || !std::isfinite(method.energy()))
            throw std::runtime_error("density_grid requires a converged solve: call calc_energy(frame) first");
        if (method.basis() != ATV::cpu::scf::BasisSet::STO3G)
            throw std::invalid_argument("density_grid requires an STO-3G calculation");
        if constexpr (std::is_same_v<Method, ATV::cpu::scf::RHF>)
        {
            if (method.periodic())
                throw std::invalid_argument("density_grid requires molecular RHF");
        }
        return ATV::python::sample_density(frame, method.result_handle(), shape, padding);
    }

    /// @brief Return owned cold-start arrays, optionally including the AO metric.
    [[nodiscard]] nb::object initial_density(const nb::object& frame, bool with_overlap) const
    {
        auto fref = borrow_molpy_frame(frame);
        auto work = ATV::cpu::from_molpy(*fref);
        ATV::cpu::scf::RealMatrix overlap;
        auto seed = [&] {
            nb::gil_scoped_release release;
            return method.initial_density(work, with_overlap ? &overlap : nullptr);
        }();
        auto array = [](const auto& matrix) {
            return to_matrix_array({matrix.data(), matrix.size()}, matrix.shape(0), matrix.shape(1));
        };
        if constexpr (std::is_same_v<Method, ATV::cpu::scf::RHF>)
        {
            if (with_overlap)
                return nb::make_tuple(array(seed), array(overlap));
            return nb::cast(array(seed));
        }
        else
        {
            if (with_overlap)
                return nb::make_tuple(array(seed.P_alpha), array(seed.P_beta), array(overlap));
            return nb::make_tuple(array(seed.P_alpha), array(seed.P_beta));
        }
    }

    /// @brief Run one SCF on a borrowed molpy.Frame.
    /// @param frame_obj A `molpy.Frame`; total energy [eV] lands on its meta.
    ///        Forces are not computed here — fx/fy/fz round-trip unchanged.
    /// @return Total energy [Hartree] and convergence record.
    /// @throws std::runtime_error (Python `RuntimeError`) from the Frame
    ///         boundary on a missing / wrong-dtype column.
    /// @throws std::invalid_argument (Python `ValueError`) when the α / β
    ///         occupation does not sum to the electron count ΣZ − charge.
    ATV::electronic::EnergyResult run(const nb::object& frame_obj)
    {
        completed = false;
        auto fref = borrow_molpy_frame(frame_obj);
        ATV::cpu::Frame work = ATV::cpu::from_molpy(*fref);
        const auto result = [&] {
            const nb::gil_scoped_release release;
            return method.calc_energy(work);
        }();
        ATV::cpu::to_molpy(work, *fref);
        mark_completed();
        return result;
    }

    /// @brief Run one SCF and return the analytic nuclear forces
    ///        F = −∂E/∂R (analytic = differentiated integrals, not a finite
    ///        difference of energies).
    ///
    /// Same error surface as `run`.
    /// @param frame_obj A `molpy.Frame`; energy [eV] and fx/fy/fz [eV/Å] land
    ///                  on it.
    /// @return Forces [eV/Å], shape (n_atoms, 3).
    ForceArray forces(const nb::object& frame_obj)
    {
        completed = false;
        auto fref = borrow_molpy_frame(frame_obj);
        ATV::cpu::Frame work = ATV::cpu::from_molpy(*fref);
        ATV::cpu::scf::GradientResult result;
        {
            nb::gil_scoped_release release;
            result = method.calc_forces(work);
        }
        ATV::cpu::to_molpy(work, *fref);

        // `result.forces` is a row-major [n_atoms, 3] container, so its flat
        // storage is already the (fx0, fy0, fz0, …) layout to_force_array
        // copies from.
        auto forces = to_force_array(std::span<const double>(result.forces.data(), result.forces.size()));
        mark_completed();
        return forces;
    }
};

template <typename Method>
void bind_density_fitting(nb::class_<MethodHandle<Method>, ATV::cpu::DriverNode>& cls)
{
    using Handle = MethodHandle<Method>;
    using ATV::cpu::scf::aux_basis_name;
    using ATV::cpu::scf::AuxBasis;
    using ATV::cpu::scf::RI;
    cls.def_prop_ro(
           "density_fitting",
           [](const Handle& self) {
               const auto mode = self.method.density_fitting();
               return mode == RI::None ? "none" : mode == RI::J ? "J" : "JK";
           },
           "Fitted matrices: 'none', 'J' or 'JK'.")
        .def_prop_ro(
            "aux_basis", [](const Handle& self) { return aux_basis_name(self.method.aux_basis()); },
            "Auxiliary basis of fitted HF, RI-MP2, restricted DF-CASCI and DF-UCCSD.")
        .def(
            "set_density_fitting",
            [](Handle& self, const std::string& mode, const std::string& aux_basis) {
                if (aux_basis != aux_basis_name(AuxBasis::Def2JKFIT))
                {
                    throw std::invalid_argument(std::string("aux_basis must be ") +
                                                aux_basis_name(AuxBasis::Def2JKFIT));
                }
                if (mode == "none")
                {
                    self.method.set_density_fitting(RI::None);
                }
                else if (mode == "J")
                {
                    self.method.set_density_fitting(RI::J);
                }
                else if (mode == "JK")
                {
                    self.method.set_density_fitting(RI::JK);
                }
                else
                {
                    throw std::invalid_argument("density fitting mode must be 'none', 'J' or 'JK'");
                }
            },
            nb::arg("mode"), nb::arg("aux_basis") = aux_basis_name(AuxBasis::Def2JKFIT),
            "Use exact integrals ('none', default), fit Coulomb ('J') or fit "
            "Coulomb and exchange ('JK'). Analytic fitted forces require 'JK'. Both fits enable RI-MP2 energies "
            "for RHF and UHF and DF-CASCI energies for RHF. For UHF, 'JK' selects fitted ground-state UCCSD. "
            "After changing the fit, repeat calc_energy(frame) before using the UHF reference for response "
            "calculations.");
}

/// @brief Bind the concrete methods' shared single-point surface.
/// @tparam Method Concrete C++ method the handle owns.
/// @param cls Class binding of a `MethodHandle` specialization.
template <typename Method>
void bind_single_point(nb::class_<MethodHandle<Method>, ATV::cpu::DriverNode>& cls)
{
    using Handle = MethodHandle<Method>;
    using ATV::cpu::scf::InitGuess;
    using Guess = std::pair<const char*, InitGuess>;
    static constexpr Guess guesses[] = {{"auto", InitGuess::Auto},
                                        {"hcore", InitGuess::Hcore},
                                        {"minao", InitGuess::MINAO},
                                        {"huckel", InitGuess::Hueckel},
                                        {"sap", InitGuess::SAP}};
    cls.def("calc_energy", &Handle::run, nb::arg("frame"),
            "Iterate the SCF (self-consistent field) loop to convergence at "
            "the frame's geometry. Writes the total energy [eV] to "
            "frame.meta['energy'] and returns an EnergyResult: energy_ha is the "
            "same number in Hartree, the atomic unit the solver works in (1 Ha = "
            "27.211386 eV), also on energy(). A run that stops at max_iter returns "
            "converged = False. "
            "Forces are NOT computed here: fx/fy/fz stay as they were, absent "
            "if the frame had none — call calc_forces(frame) for those. "
            "The GIL is released during the solve. Local to this process — "
            "a mean-field method has no MPI launcher task, so nothing is "
            "dispatched to worker ranks. Raises RuntimeError when the frame "
            "lacks a required column (atoms.x/y/z/atomic_number) and, for "
            "open shells, ValueError when n_alpha + n_beta does not equal the "
            "electron count N_e = sum(Z - N_core) - charge.")
        .def("density_grid", &Handle::density_grid, nb::arg("frame"), nb::arg("shape"), nb::arg("padding"),
             "Sample the latest converged molecular STO-3G determinant on the same Frame geometry. "
             "Supply (nx, ny, nz) and padding in Å. Returns a DensityGrid with z fastest, "
             "including the lower corner and excluding the upper corner.")
        .def("calc_forces", &Handle::forces, nb::arg("frame"),
             "Run one SCF and return the analytic nuclear forces "
             "F = -dE/dR — the negative gradient of the total energy with "
             "respect to the nuclear positions, obtained from differentiated "
             "integrals rather than a finite difference — as an "
             "(n_atoms, 3) array [eV/Å]; the same values are written back to "
             "the frame's fx/fy/fz columns and the energy [eV] to "
             "frame.meta['energy']. Same input requirements as calc_energy(frame).")
        .def(
            "energy", [](const Handle& self) { return self.method.energy(); },
            std::is_same_v<Method, ATV::cpu::scf::RKS> ? "Total KS energy (electronic + nuclear repulsion) [Hartree]. "
                                                         "After b2plyp(frame), energy() retains the hybrid KS "
                                                         "reference "
                                                         "and frame.meta['energy'] holds the correlated total (e_tot) "
                                                         "in the frame's units. 0.0 before the first run."
                                                       : "Total energy (electronic + nuclear repulsion) of the most "
                                                         "recent "
                                                         "run [Hartree]; frame.meta['energy'] carries the same number "
                                                         "in "
                                                         "eV. 0.0 before the first run.")
        .def(
            "converged", [](const Handle& self) { return self.method.converged(); },
            "True when the most recent SCF loop met BOTH thresholds: the "
            "energy change between iterations |dE| below tol [Hartree], and "
            "the Frobenius norm of the DIIS error matrix (DIIS = direct "
            "inversion of the iterative subspace, the standard SCF "
            "accelerator; its error matrix measures the distance from "
            "self-consistency) below sqrt(tol). False before the first run "
            "and when max_iter was reached first.")
        .def(
            "iterations", [](const Handle& self) { return self.method.iterations(); },
            "SCF iterations performed by the most recent run "
            "(dimensionless count); 0 before the first run.")
        .def_prop_ro(
            "basis", [](const Handle& self) { return std::string(ATV::cpu::scf::basis_set_name(self.method.basis())); },
            "Basis-set name fixed at construction (read-only).")
        .def_prop_ro(
            "charge", [](const Handle& self) { return self.method.charge(); },
            "Molecular charge [e] fixed at construction (read-only).")
        .def_prop_ro(
            "tol", [](const Handle& self) { return self.method.tol(); }, "Energy threshold [Hartree].")
        .def_prop_ro(
            "residual_tol", [](const Handle& self) { return self.method.residual_tol(); },
            "DIIS error threshold [Hartree] in any Frame unit style. Defaults to sqrt(tol).")
        .def_prop_ro(
            "max_iter", [](const Handle& self) { return self.method.max_iter(); }, "Iteration cap.")
        .def(
            "set_max_iter", [](Handle& self, int n) { self.method.set_max_iter(n); }, nb::arg("n"),
            "Cap the SCF iterations (at least 1).")
        .def_prop_ro(
            "level_shift", [](const Handle& self) { return self.method.level_shift(); },
            "Virtual level shift [Hartree].")
        .def(
            "set_level_shift", [](Handle& self, double shift) { self.method.set_level_shift(shift); }, nb::arg("shift"),
            "Raise the virtual orbitals [Hartree] after Fock mixing. RHF skips "
            "magnitudes at or below 1e-4 and reports the physical energy.")
        .def_prop_ro(
            "max_memory_mb", [](const Handle& self) { return self.method.max_memory_mb(); },
            "Process memory budget in MB.")
        .def(
            "set_max_memory_mb", [](Handle& self, double mb) { self.method.set_max_memory_mb(mb); }, nb::arg("mb"),
            "Set the process memory budget in MB (>= 0). Exact-ERI execution is "
            "selected automatically.")
        .def(
            "set_threads", [](Handle& self, int n) { self.method.set_threads(n); }, nb::arg("threads"),
            "Override the default OpenMP thread count.")
        .def_prop_ro(
            "mpi", [](const Handle& self) { return self.method.mpi(); }, "Whether J/K is distributed over MPI.")
        .def(
            "set_mpi", [](Handle& self, bool enabled) { self.method.set_mpi(enabled); }, nb::arg("enabled"),
            "Collective HF J/K on initialized MPI_COMM_WORLD; all ranks must "
            "participate.")
        .def_prop_ro(
            "ecp", [](const Handle& self) { return self.method.ecp(); },
            "Effective core potential family, empty for the default of the basis.")
        .def(
            "set_ecp", [](Handle& self, const std::string& family) { self.method.set_ecp(family); }, nb::arg("family"),
            "Effective core potential family for the next solve. Set "
            "'def2-ECP' or 'def2-ECP+Stuttgart-RSC' (the def2-mTZVP default). "
            "An empty string restores the basis default. Real heavy centers "
            "in def2-mTZVP require the matching core, including on override.")
        .def_prop_ro(
            "electron_count", [](const Handle& self) { return self.method.determinant().n_electrons_total(); },
            "Electron count of the last determinant after core removal "
            "and molecular charge, zero before the first solve.")
        .def_prop_ro(
            "init_guess",
            [](const Handle& self) {
                const auto* const entry = std::ranges::find(guesses, self.method.init_guess(), &Guess::second);
                if (entry == std::end(guesses))
                    throw std::logic_error("unknown initial density policy");
                return entry->first;
            },
            "Cold-start density policy: auto, hcore, minao, huckel or sap.")
        .def(
            "set_init_guess",
            [](Handle& self, const std::string& guess) {
                const auto* const entry = std::ranges::find(guesses, guess, &Guess::first);
                if (entry == std::end(guesses))
                    throw std::invalid_argument("init_guess must be auto, hcore, minao, huckel or sap");
                self.method.set_init_guess(entry->second);
            },
            nb::arg("guess"),
            "Choose a cold start when no compatible density is available. "
            "'hcore' uses the core Hamiltonian. 'minao' projects neutral atomic "
            "occupations without trace rescaling and refuses systems that it does not support. "
            "'auto' uses 'minao' where it is supported and 'hcore' elsewhere. "
            "'huckel' uses full-AO extended Hückel (H through Ar, s/p/d). "
            "'sap' superposes atomic potentials on the molecular grid (Z=1..86). "
            "Both require all-electron centers. GHF requires 'hcore'.")
        .def_prop_ro(
            "damping", [](const Handle& self) { return self.method.damping(); },
            "Fraction of the previous density that is kept until DIIS starts.")
        .def(
            "set_damping", [](Handle& self, double fraction) { self.method.set_damping(fraction); },
            nb::arg("fraction"),
            "Keep this fraction of the previous density, in [0, 1), until DIIS "
            "has two vectors. 0 mixes nothing.")
        .def_prop_ro(
            "diis_history", [](const Handle& self) { return self.method.diis_history(); },
            "Number of stored DIIS vectors, 0 when DIIS is off.")
        .def_prop_ro(
            "diis_start", [](const Handle& self) { return self.method.diis_start(); },
            "Zero-based first cycle that DIIS stores.")
        .def(
            "set_diis", [](Handle& self, int history, int start) { self.method.set_diis(history, start); },
            nb::arg("history"), nb::arg("start") = 1,
            "Store at most `history` DIIS vectors (0 turns DIIS off) from the "
            "zero-based cycle `start`. Each run starts with an empty history, "
            "and extrapolation needs two vectors.");
    if constexpr (std::is_same_v<Method, ATV::cpu::scf::RHF>)
    {
        cls.def_prop_ro(
               "diis_error",
               [](const Handle& self) {
                   if (!self.completed)
                       throw std::runtime_error("DIIS error requires a completed, converged SCF iteration");
                   return self.method.diis_error();
               },
               "Frobenius norm of the orthonormal Fock-density commutator at the last "
               "accepted SCF check, in Hartree regardless of the Frame unit style. "
               "Raises RuntimeError without a converged solve.")
            .def_prop_ro(
                "density_tol", [](const Handle& self) { return self.method.density_tol(); },
                "Threshold of the density change, None when it is not checked.")
            .def(
                "set_convergence",
                [](Handle& self, double tol, std::optional<double> residual, std::optional<double> density) {
                    self.method.set_convergence(tol, residual, density);
                },
                nb::arg("tol"), nb::arg("residual") = nb::none(), nb::arg("density") = nb::none(),
                "Set the thresholds of the energy change [Hartree] and of the "
                "DIIS error Frobenius norm [Hartree] (sqrt(tol) by default). `density` adds a "
                "limit on the Frobenius norm of the total AO density change in "
                "electrons.");
    }
    else
    {
        cls.def(
            "set_convergence",
            [](Handle& self, double tol, std::optional<double> residual) {
                self.method.set_convergence(tol, residual);
            },
            nb::arg("tol"), nb::arg("residual") = nb::none(),
            "Set the thresholds of the energy change [Hartree] and of the "
            "DIIS error Frobenius norm [Hartree] (sqrt(tol) by default).");
    }
    if constexpr (std::is_same_v<Method, ATV::cpu::scf::RHF> || std::is_same_v<Method, ATV::cpu::scf::UHF>)
    {
        bind_density_fitting(cls);
        cls.def_prop_ro(
               "ghost_atoms", [](const Handle& self) { return self.method.ghost_atoms(); },
               "Zero-based indices of the atoms that carry only basis functions, as a copy.")
            .def(
                "set_ghost_atoms",
                [](Handle& self, std::vector<int> indices) {
                    self.completed = false;
                    self.method.set_ghost_atoms(std::move(indices));
                },
                nb::arg("indices"), "Keep only the basis functions of these atoms (zero-based indices).");
        cls.def("initial_density", &Handle::initial_density, nb::arg("frame"), nb::kw_only(),
                nb::arg("with_overlap") = false,
                "Return the owned cold-start AO density (RHF) or (alpha, beta) densities (UHF). "
                "With with_overlap=True append the AO overlap S to the returned tuple. "
                "No SCF iterations, history reuse or changes to the frame or last result.");
        cls.def(
            "mulliken",
            [](Handle& self) {
                if (!self.completed)
                    throw std::runtime_error("Mulliken analysis requires a converged solve");
                if (!self.mulliken)
                    self.mulliken.emplace(self.method);
                const auto& result = *self.mulliken;
                return nb::make_tuple(to_vector_array(result.charges), to_vector_array(result.spins));
            },
            "Return (charges in e, alpha minus beta populations in electrons) "
            "from the current determinant as independent float64 arrays "
            "in Frame atom order. RHF spin is "
            "zero. A method that reruns HF refreshes this reference. Raises "
            "RuntimeError if that run failed or HF did not converge.");
        using Analysis = ATV::cpu::internal::LowdinAnalysis;
        const auto bind_lowdin = [&](const char* name, auto observe, const char* doc) {
            cls.def(
                name,
                [observe](Handle& self, const nb::object& frame) {
                    const auto& method = self.method;
                    if (!self.completed || !method.has_result() || !method.converged() ||
                        !std::isfinite(method.energy()))
                        throw std::runtime_error("Löwdin analysis requires a converged solve");
                    if (observe == &Analysis::charge && !method.ghost_atoms().empty())
                        throw std::invalid_argument("Löwdin charges do not support ghost atoms");
                    auto ref = borrow_molpy_frame(frame);
                    auto work = ATV::cpu::from_molpy(*ref);
                    if (!self.lowdin)
                        self.lowdin = std::make_shared<Analysis>(method.result_handle(), self.solved_ecp);
                    const auto analysis = self.lowdin;
                    std::vector<double> values;
                    {
                        nb::gil_scoped_release release;
                        values = ((*analysis).*observe)(work);
                    }
                    return to_vector_array(values);
                },
                nb::arg("frame"), doc);
        };
        bind_lowdin("lowdin_charge", &Analysis::charge,
                    "Return ordinary Löwdin charges in Frame charge units as a "
                    "fresh float64 array in atom order. ECP centers use the retained "
                    "effective nuclear charge. Pass the same geometry "
                    "and species as the latest converged solve. Ghost atoms raise "
                    "ValueError.");
        bind_lowdin("lowdin_spin", &Analysis::spin,
                    "Return ordinary Löwdin alpha minus beta populations in "
                    "electrons as a fresh float64 array in atom order. Pass the "
                    "same geometry and species as the latest converged solve.");
    }
    if constexpr (std::is_same_v<Method, ATV::cpu::scf::UHF> || std::is_same_v<Method, ATV::cpu::scf::UKS>)
    {
        const auto spin_square = [](const Handle& self) {
            const auto& method = self.method;
            if (!self.completed || !method.converged() || !std::isfinite(method.energy()))
                throw std::runtime_error("spin diagnostic requires a converged solve");
            // The cached term is N_beta - ||C_alpha^T S C_beta||^2,
            // so m must stay signed unless the empty-channel shortcut ran.
            const double m = 0.5 * (method.n_alpha() - method.n_beta());
            if (method.n_alpha() == 0 || method.n_beta() == 0)
                return std::abs(m) * (std::abs(m) + 1);
            const double s2 = m * (m + 1) + method.determinant().spin_contamination();
            if (!std::isfinite(s2))
                throw std::runtime_error("spin_square is not finite");
            return s2;
        };
        cls.def("spin_square", spin_square,
                "Return the dimensionless determinant expectation <S^2> as a "
                "float. "
                "Raises RuntimeError unless the latest solve completed and "
                "converged.");
        cls.def(
            "spin_contamination",
            [spin_square](const Handle& self) {
                const double s2 = spin_square(self);
                const double spin = 0.5 * std::abs(self.method.n_alpha() - self.method.n_beta());
                return s2 - spin * (spin + 1);
            },
            "Return <S^2> - S(S+1) for S = abs(n_alpha - n_beta)/2. "
            "Raises RuntimeError unless the latest solve completed and "
            "converged.");
    }
}

/// The Python Hessian keeps its reference alive via nb::keep_alive.
template <typename... Methods>
struct ScfHessian
{
    std::variant<MethodHandle<Methods>*...> reference;

    const bool grid_response;

    template <typename Method>
    explicit ScfHessian(MethodHandle<Method>& ref, bool moving = true) : reference(&ref), grid_response(moving)
    {
    }

    [[nodiscard]] auto run(const nb::object& frame, bool return_dipole_derivatives) const
    {
        return std::visit(
            [&]<typename Method>(MethodHandle<Method>* ref) -> nb::object {
                ref->completed = false;
                auto fref = borrow_molpy_frame(frame);
                auto work = ATV::cpu::from_molpy(*fref);
                ATV::cpu::vib::HessianResult result;
                {
                    nb::gil_scoped_release release;
                    result = ATV::cpu::scf::Hessian<Method>{ref->method, grid_response}.run(work);
                    if (!ref->method.converged())
                        throw std::runtime_error("Hessian::run: restored SCF did not converge");
                }
                // Displaced forces belong only to the private work frame.
                frame.attr("meta")["energy"] = work.meta.get(ATV::kEnergy);
                const auto& h = result.hessian;
                auto matrix = to_matrix_array({h.data(), h.size()}, h.shape()[0], h.shape()[1]);
                nb::object output = nb::cast(matrix);
                if (return_dipole_derivatives)
                {
                    const auto& d = result.dipole_derivatives;
                    output = nb::make_tuple(output, to_matrix_array({d.data(), d.size()}, d.shape()[0], d.shape()[1]));
                }
                ref->mark_completed();
                return output;
            },
            reference);
    }
};

template <typename Method>
void bind_exact_exchange(nb::class_<MethodHandle<Method>, ATV::cpu::DriverNode>& cls)
{
    using Handle = MethodHandle<Method>;
    cls.def_prop_ro(
           "exact_exchange", [](const Handle& self) { return self.method.exact_exchange(); },
           "Dimensionless full-range exchange override, or None for the functional default.")
        .def(
            "set_exact_exchange",
            [](Handle& self, std::optional<double> fraction) { self.method.set_exact_exchange(fraction); },
            nb::arg("fraction").none(),
            "Set a finite nonnegative full-range exact-exchange coefficient. Zero removes that term. "
            "Semilocal weights and the range-separated correction stay fixed. None restores the default. "
            "After changing the override, call calc_energy(frame) again before solving for excited states. "
            "VV10 rejects any override and custom functionals reject positive values at solve time.");
}

template <typename Method>
void bind_dispersion(nb::class_<MethodHandle<Method>, ATV::cpu::DriverNode>& cls)
{
    using Handle = MethodHandle<Method>;
    using ATV::cpu::scf::D4;
    cls.def(
           "set_dispersion",
           [](Handle& self, std::optional<D4> dispersion) {
               self.method.set_dispersion(dispersion);
               self.completed = false;
           },
           nb::arg("dispersion").none(),
           "Copy a D4 correction into subsequent energies and forces, or pass None to clear it. "
           "Attaching, replacing or clearing D4 preserves the last energy() and energy_disp() "
           "but requires a new converged solve before reading grid or spin diagnostics. "
           "Use D4.set_charge to match the molecular charge [e]. A mismatch raises ValueError "
           "and leaves the correction and diagnostics unchanged. Incompatible with VV10.")
        .def_prop_ro(
            "dispersion", [](const Handle& self) { return self.method.dispersion(); },
            "Independent snapshot of the attached D4 parameters, or None.")
        .def(
            "energy_disp", [](const Handle& self) { return self.method.energy_disp(); },
            "D4 contribution to the last run's total energy [Hartree], zero if that run omitted D4.");
}

template <typename Method>
void bind_vv10(nb::class_<MethodHandle<Method>, ATV::cpu::DriverNode>& cls)
{
    using Handle = MethodHandle<Method>;
    cls.def_prop_ro(
           "vv10", [](const Handle& self) { return self.method.vv10(); },
           "Whether the VV10 nonlocal correlation is included (read-only; see set_vv10).")
        .def(
            "set_vv10", [](Handle& self, bool enabled) { self.method.set_vv10(enabled); }, nb::arg("enabled"),
            "Add the VV10 nonlocal correlation to xc='WB97M', which gives the complete "
            "wB97M-V functional. Ground-state energies only: calc_energy raises ValueError "
            "together with a solvent, D4, SOSCF or MOM, and forces, Hessians, excited "
            "states and use inside a driver raise too. Raises ValueError for another "
            "functional.")
        .def(
            "nonlocal_energy", [](const Handle& self) { return self.method.nonlocal_energy(); },
            "VV10 part of energy() of the converged run [Hartree]; zero without set_vv10.");
}

/// Molecular quadrature for exchange-correlation and the SAP guess.
/// Keep the native defaults; callers can explicitly match an oracle grid.
template <typename Handle, typename... Bases>
void bind_molecular_grid(nb::class_<Handle, Bases...>& cls)
{
    constexpr auto method = [](auto& self) -> auto& {
        if constexpr (requires { self.solvent.mf(); })
        {
            return self.solvent.mf();
        }
        else
        {
            return self.method;
        }
    };
    const auto set_grid = [method](Handle& self, auto... args) {
        method(self).set_grid(args...);
        if constexpr (requires { self.solvent.mf(); })
        {
            self.completed = false;
        }
    };
    using ATV::cpu::scf::GridLevel;
    cls.def_prop_ro(
           "grid",
           [method](const Handle& self) {
               switch (method(self).grid_level())
               {
               case GridLevel::SG0:
                   return "SG0";
               case GridLevel::SG1:
                   return "SG1";
               case GridLevel::Fine:
                   return "Fine";
               }
               throw std::logic_error("unknown molecular grid policy");
           },
           "Name of the molecular quadrature: SG0, SG1 or Fine (the default).")
        .def(
            "set_grid",
            [set_grid](Handle& self, const std::string& level) {
                if (level == "SG0")
                {
                    set_grid(self, GridLevel::SG0);
                }
                else if (level == "SG1")
                {
                    set_grid(self, GridLevel::SG1);
                }
                else if (level == "Fine")
                {
                    set_grid(self, GridLevel::Fine);
                }
                else
                {
                    throw std::invalid_argument("grid must be SG0, SG1 or Fine");
                }
            },
            nb::arg("level"),
            "Atom-centered XC and SAP quadrature for the next solve: SG0, SG1 or Fine "
            "(level-3 grid with angular pruning and the Treutler "
            "radial/partition policy).")
        .def(
            "set_grid", [set_grid](Handle& self, int radial, int angular) { set_grid(self, radial, angular); },
            nb::arg("n_radial"), nb::arg("n_angular"),
            "Use an unpruned SG0 grid with n_radial >= 1 shells per atom and exactly n_angular "
            "Lebedev points per shell (6, 38, 50, 86, 110, 194, 266, 302, 350, 434, 590, 770 or 1454). "
            "Invalid counts raise ValueError and leave the grid unchanged. "
            "Changing the grid requires a fresh SCF before response solves.")
        .def_prop_ro(
            "n_radial", [method](const Handle& self) { return method(self).n_radial(); },
            "Number of radial shells per atom for SG0.")
        .def_prop_ro(
            "n_angular", [method](const Handle& self) { return method(self).n_angular(); },
            "Number of Lebedev points per shell for SG0.");
}

using ATV::python::PythonXc;

template <typename Method>
nb::object molecular_xc(const MethodHandle<Method>& self, XCScope scope)
{
    if (self.method.xc() != ATV::cpu::xc::XCType::Custom)
        return nb::cast(xc_name(self.method.xc(), scope));
    const auto& provider = dynamic_cast<const PythonXc&>(*self.method.xc_functional());
    return nb::cast(&provider, nb::rv_policy::reference);
}

template <XCScope Scope, typename Method>
void bind_open_shell_ks(nb::class_<MethodHandle<Method>, ATV::cpu::DriverNode>& cls)
{
    using Handle = MethodHandle<Method>;
    cls.def(
           "__init__",
           [](Handle* self, const std::string& basis, int n_alpha, int n_beta, const std::string& xc, int charge,
              double tol, int max_iter) {
               new (self) Handle(basis_from_name(basis), n_alpha, n_beta, xc_from_name(xc, Scope), charge);
               self->method.set_convergence(tol);
               self->method.set_max_iter(max_iter);
           },
           nb::arg("basis"), nb::arg("n_alpha"), nb::arg("n_beta"), nb::arg("xc") = "LSDA", nb::arg("charge") = 0,
           nb::arg("tol") = 1.0e-8, nb::arg("max_iter") = 100,
           "Construct with basis-set name, spin-up (alpha) and spin-down "
           "(beta) electron counts, exchange-correlation functional name, "
           "molecular charge [e], SCF tolerance on the energy change per "
           "iteration [Hartree] and the iteration cap. As for UHF, "
           "n_alpha + n_beta must equal N_e = sum(Z - N_core) - charge at "
           "run() / forces().")
        .def_prop_ro(
            "n_alpha", [](const Handle& self) { return self.method.n_alpha(); },
            "Spin-up electron count fixed at construction (read-only).")
        .def_prop_ro(
            "n_beta", [](const Handle& self) { return self.method.n_beta(); },
            "Spin-down electron count fixed at construction (read-only).")
        .def_prop_ro(
            "xc", [](const Handle& self) { return molecular_xc(self, Scope); },
            "Exchange-correlation functional fixed at construction "
            "(read-only).");
    bind_single_point(cls);
    bind_molecular_grid(cls);
}

void bind_kohn_sham(nb::module_& m);
} // namespace

void mount_rhf_multipoles(ATV::cpu::Evaluate& driver, ATV::cpu::DriverNode& node)
{
    auto& rhf = dynamic_cast<MethodHandle<ATV::cpu::scf::RHF>&>(node).method;
    if (!rhf.ghost_atoms().empty() || !rhf.ecp().empty() ||
        !ATV::cpu::scf::internal::default_orbital_ecp(rhf.basis()).empty())
    {
        throw std::invalid_argument("Multipoles require all-electron RHF "
                                    "without ghosts or ECP defaults");
    }
    driver.set_evaluator_ref(node);
    driver.on(ATV::evaluate::Phase::finalize).add(ATV::cpu::MultipoleObserver{rhf.result_handle()});
}
#endif // ATV_HAS_HF

/// @brief Register the Gaussian SCF classes on the `_atomiverse` module.
///        This translation unit is added to the extension only when
///        `ATV_BUILD_HF=ON`, so on any other build the module carries no
///        `RHF` attribute — which is exactly what `atomiverse.scf` probes
///        for before populating its `__all__`.
/// @param m The extension module under construction.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): a list of bindings, read from top to bottom
void bind_scf(nb::module_& m)
{

#ifdef ATV_HAS_HF
    bind_energy_result(m);
    ATV::python::bind_density_grid(m);
    bind_gks(m);
    bind_dhf(m);
    bind_kpoint_hf(m);
    using ATV::cpu::scf::MP2Result;
    using ATV::cpu::scf::MP3Result;
    using ATV::cpu::scf::MP4Result;
    using ATV::cpu::scf::RHF;
    using ATV::cpu::scf::RKS;
    using ATV::cpu::scf::UHF;
    using ATV::cpu::scf::UKS;

    using ATV::cpu::scf::HF3c;
    using ATV::cpu::scf::HF3cResult;
    nb::class_<HF3cResult, ATV::electronic::EnergyResult>(m, "HF3cResult", "HF-3c decomposition in Hartree.")
        .def_ro("e_hf", &HF3cResult::e_hf, "HF/MINIX including nuclear repulsion.")
        .def_ro("e_d3", &HF3cResult::e_d3, "Pairwise D3(BJ) dispersion.")
        .def_ro("e_gcp", &HF3cResult::e_gcp, "Geometric counterpoise without SRB.")
        .def_ro("e_srb", &HF3cResult::e_srb, "Short-range basis correction.")
        .def_prop_ro("e_tot", &HF3cResult::e_tot, "Total energy in Hartree.");
    nb::class_<HF3c>(m, "HF3c",
                     "Isolated HF/MINIX with fixed D3(BJ), gCP and SRB. H through Xe. "
                     "Omit occupations for RHF or give (n_alpha, n_beta) for UHF. "
                     "Cutoffs in Bohr are 40 for D3 coordination numbers, 60 for gCP and SRB, "
                     "and sqrt(9000) for D3 pairs. More distant pairs contribute no dispersion.")
        .def(nb::init<int, std::optional<std::array<int, 2>>, double, int>(), nb::arg("charge") = 0,
             nb::arg("occupations") = nb::none(), nb::arg("tol") = 1e-9, nb::arg("max_iter") = 100)
        .def_prop_ro("charge", &HF3c::charge)
        .def_prop_ro("occupations", &HF3c::occupations)
        .def_prop_ro("tol", &HF3c::tol)
        .def_prop_ro("max_iter", &HF3c::max_iter)
        .def(
            "calc_energy",
            [](HF3c& self, const nb::object& frame) {
                auto ref = borrow_molpy_frame(frame);
                auto work = ATV::cpu::from_molpy(*ref);
                const auto result = [&] {
                    const nb::gil_scoped_release release;
                    return self.calc_energy(work);
                }();
                ATV::cpu::to_molpy(work, *ref);
                return result;
            },
            nb::arg("frame"),
            "Return HF3cResult in Hartree and write the total to frame.meta['energy'] and "
            "frame.meta['energy_electronic'] in Frame units (eV for electronic). "
            "An unconverged reference raises RuntimeError and leaves both values unchanged.");

    using ATV::cpu::scf::D4;
    nb::class_<D4>(m, "D4",
                   "Isolated D4 with BJ damping. Requires distinct atomic positions. "
                   "Starts with the PBE parameters and without three-body terms.")
        .def(nb::init<>())
        .def("set_damping", &D4::set_damping, nb::arg("s6"), nb::arg("s8"), nb::arg("a1"), nb::arg("a2"),
             "Set the damping of one functional: the C6 and C8 scales, the slope and the offset [Bohr].")
        .def("set_three_body", &D4::set_three_body, nb::arg("s9"),
             "Scale the three-body (ATM) term. 0 leaves it out, 1 is D4-ATM.")
        .def("set_charge", &D4::set_charge, nb::arg("charge"), "Set the molecular charge [e].")
        .def("set_reference_weighting", &D4::set_reference_weighting, nb::arg("ga"), nb::arg("gc"), nb::arg("wf"),
             "Set the height and steepness of the charge scaling (>= 0) and "
             "the width factor of the coordination Gaussians (> 0).")
        .def_prop_ro("s6", &D4::s6)
        .def_prop_ro("s8", &D4::s8)
        .def_prop_ro("a1", &D4::a1)
        .def_prop_ro("a2", &D4::a2)
        .def_prop_ro("s9", &D4::s9)
        .def_prop_ro("charge", &D4::charge)
        .def_prop_ro("ga", &D4::ga)
        .def_prop_ro("gc", &D4::gc)
        .def_prop_ro("wf", &D4::wf)
        .def(
            "calc_energy",
            [](const D4& d4, const nb::object& frame) {
                auto ref = borrow_molpy_frame(frame);
                auto work = ATV::cpu::from_molpy_for_run(*ref, "electronic");
                nb::gil_scoped_release release;
                return d4.calc_energy(work);
            },
            nb::arg("frame"),
            "Dispersion energy [Ha] for atomic numbers and Å coordinates. "
            "Ignores the box.")
        .def(
            "calc_forces",
            [](const D4& d4, const nb::object& frame) {
                auto ref = borrow_molpy_frame(frame);
                auto work = ATV::cpu::from_molpy_for_run(*ref, "electronic");
                std::vector<double> values;
                {
                    nb::gil_scoped_release release;
                    const auto forces = d4.calc_forces(work);
                    values.reserve(3 * forces.size());
                    for (const auto& row : forces)
                        values.insert(values.end(), row.begin(), row.end());
                }
                return to_matrix_array(values, work.nlocal(), 3);
            },
            nb::arg("frame"),
            "Analytic forces [Ha/Bohr] in Frame order as a new (N, 3) array. "
            "Leaves the Frame unchanged.");

    using ATV::cpu::scf::GCP;
    nb::class_<GCP, ATV::cpu::Component> gcp(
        m, "GCP",
        "Molecular geometrical counterpoise energy and forces only. Supply atomic_number and a "
        "neighbor list covering 60 Bohr with positive skin or extra reach.");
    nb::enum_<GCP::Method>(gcp, "Method", "Basis and method fit for geometrical counterpoise.")
        .value("HF3c", GCP::Method::HF3c)
        .value("PBEh3c", GCP::Method::PBEh3c);
    gcp.def(nb::init<GCP::Method>(), nb::arg("method"))
        .def_prop_ro("method", &GCP::method)
        .def_prop_ro("device", [](const GCP&) { return "cpu"; });

    nb::class_<ATV::cpu::scf::D3BJ, ATV::cpu::Component>(
        m, "D3BJ",
        "Isolated D3(BJ) with PBE defaults. Mount on Evaluate to add energy "
        "and analytic forces in run units. Requires atomic_number (Z=1..103). "
        "s6, s8, a1 and s9 are dimensionless. a2, cn_cutoff (coordination) and "
        "pair_cutoff (dispersion) are in Bohr. All arguments must be finite. "
        "s6, s8, a1, a2 and s9 must be nonnegative. At least one of a1 and a2 must "
        "be positive. Both cutoffs must be positive. Positive s9 scales the ATM "
        "correction (40 Bohr per edge) and requires a NeighborList covering all "
        "cutoffs with positive skin at equality or a larger cutoff. No periodic images or stress.")
        .def(nb::init<double, double, double, double, double, double, double>(), nb::arg("s6") = 1.0,
             nb::arg("s8") = 0.7875, nb::arg("a1") = 0.4289, nb::arg("a2") = 4.4407, nb::arg("cn_cutoff") = 40.0,
             nb::arg("pair_cutoff") = 60.0, nb::arg("s9") = 0.0)
        .def_prop_ro("s9", &ATV::cpu::scf::D3BJ::s9)
        .def_prop_ro("device", [](const ATV::cpu::scf::D3BJ&) { return "cpu"; });

    nb::class_<ATV::cpu::scf::D3Zero, ATV::cpu::Component>(
        m, "D3Zero",
        "Isolated D3(0) energy and analytic forces in physical run units. "
        "PBE defaults, elemental Z=1..103, cutoffs in Bohr. Nonnegative s9 scales "
        "the optional ATM correction (40 Bohr per edge), which requires a "
        "NeighborList covering all cutoffs. Use positive skin at equality or a larger cutoff. "
        "No periodic images or stress.")
        .def(nb::init<double, double, double, double, double, double, double>(), nb::arg("s6") = 1.0,
             nb::arg("s8") = 0.722, nb::arg("rs6") = 1.217, nb::arg("rs8") = 1.0, nb::arg("cn_cutoff") = 40.0,
             nb::arg("pair_cutoff") = 60.0, nb::arg("s9") = 0.0)
        .def_prop_ro("s9", &ATV::cpu::scf::D3Zero::s9)
        .def_prop_ro("device", [](const ATV::cpu::scf::D3Zero&) { return "cpu"; });

    nb::class_<ATV::cpu::RESPCharges>(m, "RESPCharges",
                                      "One- or two-stage RESP on one molecule. qwt is the first restraint "
                                      "weight in atomic units. ihfree exempts hydrogen.")
        .def(nb::init<double, bool>(), nb::arg("qwt") = 0.0005, nb::arg("ihfree") = true)
        .def(
            "fit_potential",
            [](const ATV::cpu::RESPCharges& fit, const std::vector<double>& values,
               const std::vector<std::array<double, 3>>& grid, const nb::object& frame, double q_tot) {
                auto ref = borrow_molpy_frame(frame);
                auto work = ATV::cpu::from_molpy(*ref);
                nb::gil_scoped_release release;
                return fit.fit_potential(values, grid, work, q_tot);
            },
            nb::arg("values"), nb::arg("grid"), nb::arg("frame"), nb::arg("q_tot"),
            "Fit one charge per atom with total q_tot in Frame units. "
            "Supply one potential per probe in the declared Frame units. "
            "Use a Frame without the resp block. Returns charges in Frame order.")
        .def(
            "fit_two_stage",
            [](const ATV::cpu::RESPCharges& fit, const std::vector<double>& values,
               const std::vector<std::array<double, 3>>& grid, const nb::object& frame, double q_tot,
               double second_qwt) {
                using Fit = ATV::cpu::RESPCharges;
                auto ref = borrow_molpy_frame(frame);
                constexpr std::array<std::string_view, 1> blocks{"resp"};
                auto work = ATV::cpu::from_molpy(*ref, blocks);
                if (!molrs::frame_has_block(*ref, "resp") || molrs::frame_block_columns(*ref, "resp").size() != 4 ||
                    molrs::frame_block_n_rows(*ref, "resp") != work.nlocal())
                    throw std::invalid_argument("Supply four resp columns in atom order");
                auto& block = work.blocks.try_emplace("resp", work.nlocal()).first->second;
                for (const auto key : {Fit::group_1, Fit::frozen_1, Fit::group_2, Fit::frozen_2})
                {
                    auto data = molrs::frame_column_i32(*ref, "resp", key.key);
                    if (data.size() != static_cast<std::size_t>(work.nlocal()))
                        throw std::invalid_argument("Supply scalar int32 resp columns");
                    block.insert(key.key, {.dtype = key.dtype});
                    std::ranges::copy(data, work.span(key).data());
                }
                nb::gil_scoped_release release;
                return fit.fit_two_stage(values, grid, work, q_tot, second_qwt);
            },
            nb::arg("values"), nb::arg("grid"), nb::arg("frame"), nb::arg("q_tot"), nb::arg("second_qwt") = .001,
            "Return both unrounded fits in Frame order and units. Supply int32 resp.group_1, frozen_1, "
            "group_2 and frozen_2 in atom order. Positive labels tie sites, zero is independent. "
            "Stage one starts from atoms.charge (zero if absent, required for frozen sites). "
            "Stage two starts from the first fit rounded to six decimals in e. A freeze flag of 1 "
            "holds the starting charge. Declare units_style for the samples and positions. "
            "For each of qwt and second_qwt in atomic units, zero removes the restraint. "
            "For 0 < weight <= 1e-11 only the harmonic solve centered on the starting charges runs, "
            "even with all labels zero. Larger weights use hyperbolic updates. Independent "
            "fit_potential uses those updates for every positive weight on a restrained site.");

    m.def(
        "hirshfeld_charge",
        [](const nb::object& frame,
           const nb::ndarray<nb::numpy, const double, nb::ndim<3>, nb::c_contig, nb::device::cpu>& rho,
           const std::array<double, 3>& origin, const std::array<double, 3>& lengths, const std::vector<double>& beta) {
            auto ref = borrow_molpy_frame(frame);
            auto work = ATV::cpu::from_molpy(*ref);
            const ATV::cpu::internal::OpenPositions open(work);
            const auto dims = ATV::python::density_dimensions(std::array{rho.shape(0), rho.shape(1), rho.shape(2)});
            const auto count = rho.size();
            const ATV::cpu::DensityGrid grid{
                dims[0],   dims[1],    dims[2],    origin[0],  origin[1],
                origin[2], lengths[0], lengths[1], lengths[2], {rho.data(), rho.data() + count}};
            std::vector<double> charges;
            {
                nb::gil_scoped_release release;
                charges = ATV::cpu::hirshfeld_charge(work, grid, beta);
            }
            return to_vector_array(charges);
        },
        nb::arg("frame"), nb::arg("rho").noconvert(), nb::arg("origin"), nb::arg("lengths"), nb::arg("beta"),
        "Return Gaussian Hirshfeld charges as a new float64 vector in Frame order and charge units. "
        "The molpy.Frame needs units_style, x, y, z and atomic_number and stays unchanged. "
        "Image flags unwrap the nuclei as in density_grid. "
        "rho is a C-contiguous float64 array (nx, ny, nz) of spin-summed density in e/bohr³. "
        "The nonperiodic grid starts at origin and excludes origin + lengths (both triples in Å). "
        "Supply a positive finite beta[Z] in bohr⁻² for each species. "
        "Invalid density, bounds or exponents raise ValueError. Wrong array layout or dtype raises TypeError.");

    nb::class_<MethodHandle<RHF>, ATV::cpu::DriverNode> rhf(
        m, "RHF",
        "Restricted Hartree-Fock (RHF): the closed-shell mean-field method. "
        "Every electron moves in the averaged field of all the others, "
        "electron exchange is treated exactly and correlation is omitted, and "
        "'restricted' means the spin-up (alpha) and spin-down (beta) "
        "electrons share one set of spatial orbitals — so every occupied "
        "orbital holds exactly two electrons. Use it when the system has no "
        "unpaired electrons; see UHF otherwise.");
    rhf.def(
        "__init__",
        [](MethodHandle<RHF>* self, const std::string& basis, int charge, double tol, int max_iter, bool x2c) {
            new (self) MethodHandle<RHF>(basis_from_name(basis), charge, tol, max_iter);
            self->method.set_x2c(x2c);
        },
        nb::arg("basis"), nb::arg("charge") = 0, nb::arg("tol") = 1.0e-9, nb::arg("max_iter") = 100,
        nb::arg("x2c") = false,
        "Construct with basis-set name (the fixed set of Gaussian functions "
        "the orbitals are expanded in — a bigger set is more accurate and "
        "more expensive), molecular charge [e], SCF tolerance on the "
        "energy change per iteration [Hartree], and the iteration cap. "
        "Set x2c=True for contracted spin-free X2C-1e energies and analytic "
        "forces and Hessians on all-electron systems. "
        "An unknown basis name raises ValueError listing the supported ones.");
    rhf.def_prop_ro(
        "x2c", [](const MethodHandle<RHF>& self) { return self.method.x2c(); },
        "Whether the core Hamiltonian uses spin-free X2C-1e.");

    auto solved_symmetry = [](const MethodHandle<RHF>& self) -> const RHF& {
        if (!self.completed)
            throw std::runtime_error("A completed RHF calculation is required");
        return self.method;
    };
    rhf.def(
           "set_symmetry",
           [](MethodHandle<RHF>& self, const std::string& group, const nb::dict& counts) {
               std::map<std::string, int> fixed;
               for (auto [key, value] : counts)
               {
                   if (!nb::isinstance<nb::int_>(value) || nb::isinstance<nb::bool_>(value))
                       throw nb::type_error("Irrep electron counts must be integers");
                   fixed.emplace(nb::cast<std::string>(key), nb::cast<int>(value));
               }
               self.method.set_symmetry(group, std::move(fixed));
               self.completed = false;
           },
           nb::arg("group"), nb::arg("irrep_electrons") = nb::dict(),
           "Set an Abelian group and optional nonnegative even electron counts. Zero excludes an irrep.")
        .def(
            "clear_symmetry",
            [](MethodHandle<RHF>& self) {
                self.method.clear_symmetry();
                self.completed = false;
            },
            "Disable symmetry and clear the result.")
        .def_prop_ro(
            "symmetry_group", [](const MethodHandle<RHF>& self) { return self.method.symmetry_group(); },
            "Requested group or None.")
        .def_prop_ro(
            "irrep_electrons", [](const MethodHandle<RHF>& self) { return self.method.irrep_electrons(); },
            "Fixed electron counts.")
        .def_prop_ro(
            "irrep_populations",
            [solved_symmetry](const MethodHandle<RHF>& self) { return solved_symmetry(self).irrep_populations(); },
            "Converged electron counts.")
        .def_prop_ro(
            "orbital_irreps",
            [solved_symmetry](const MethodHandle<RHF>& self) { return solved_symmetry(self).orbital_irreps(); },
            "Irrep labels in determinant order.")
        .def(
            "irrep_projector",
            [solved_symmetry](const MethodHandle<RHF>& self, const std::string& name, bool occupied_only) {
                const xt::xtensor<double, 2> matrix = solved_symmetry(self).irrep_projector(name, occupied_only);
                return to_matrix_array({matrix.data(), matrix.size()}, matrix.shape(0), matrix.shape(1));
            },
            nb::arg("name"), nb::arg("occupied_only") = false,
            "Return the AO coefficient projector C C.T S as an owned array.");

    using ATV::cpu::scf::EDA;
    using ATV::cpu::scf::EDAResult;
    nb::class_<EDAResult>(m, "EDAResult", "ALMO levels and signed interaction terms in Hartree.")
        .def_ro("e0", &EDAResult::e0, "Sum of isolated monomer energies.")
        .def_ro("e_product", &EDAResult::e_product, "Product without exchange between fragments.")
        .def_ro("e_frozen", &EDAResult::e_frozen, "Antisymmetrized frozen determinant.")
        .def_ro("e_block", &EDAResult::e_block, "Polarized fragment-local determinant.")
        .def_ro("e_relaxed", &EDAResult::e_relaxed, "Fully relaxed dimer.")
        .def_prop_ro("electrostatic", &EDAResult::electrostatic)
        .def_prop_ro("pauli", &EDAResult::pauli)
        .def_prop_ro("polarization", &EDAResult::polarization)
        .def_prop_ro("charge_transfer", &EDAResult::charge_transfer)
        .def_prop_ro("frozen_interaction", &EDAResult::frozen_interaction)
        .def_prop_ro("interaction", &EDAResult::interaction)
        .def_ro("iterations", &EDAResult::iterations, "Constrained SCF cycles.")
        .def_ro("residual", &EDAResult::residual, "Allowed gradient norm in atomic units.");
    nb::class_<EDA>(m, "EDA", "Fixed-geometry ALMO decomposition for two neutral closed-shell fragments.")
        .def(
            "__init__",
            [](EDA* self, const std::string& basis, double tol, int max_iter) {
                new (self) EDA(basis_from_name(basis), tol, max_iter);
            },
            nb::arg("basis"), nb::arg("tol") = 1e-11, nb::arg("max_iter") = 200)
        .def_prop_ro("basis", [](const EDA& self) { return basis_set_name(self.basis()); })
        .def_prop_ro("tol", &EDA::tol)
        .def_prop_ro("max_iter", &EDA::max_iter)
        .def(
            "calc_energy",
            [](const EDA& self, const nb::object& frame) {
                auto ref = borrow_molpy_frame(frame);
                const auto work = ATV::cpu::from_molpy_for_run(*ref, "electronic");
                nb::gil_scoped_release release;
                return self.calc_energy(work);
            },
            nb::arg("frame"),
            "Set atoms.group_mask to 1 for A or 2 for B. Return uncorrected RHF energies in Hartree "
            "without changing the Frame. Requires a full-rank all-electron basis. No forces.");

    using ATV::cpu::scf::Counterpoise;
    using ATV::cpu::scf::CounterpoiseResult;
    nb::class_<CounterpoiseResult>(m, "CounterpoiseResult", "Fixed-geometry Boys–Bernardi energies in Hartree.")
        .def_ro("e_dimer", &CounterpoiseResult::e_dimer, "Dimer energy [Hartree].")
        .def_ro("e_a", &CounterpoiseResult::e_a, "Free A energy [Hartree].")
        .def_ro("e_b", &CounterpoiseResult::e_b, "Free B energy [Hartree].")
        .def_ro("e_a_ghost", &CounterpoiseResult::e_a_ghost, "A in dimer basis [Hartree].")
        .def_ro("e_b_ghost", &CounterpoiseResult::e_b_ghost, "B in dimer basis [Hartree].")
        .def_ro("e_int_raw", &CounterpoiseResult::e_int_raw, "Raw interaction [Hartree].")
        .def_ro("e_int_cp", &CounterpoiseResult::e_int_cp, "Corrected interaction [Hartree].")
        .def_ro("bsse", &CounterpoiseResult::bsse, "Signed basis-set superposition error [Hartree].")
        .def_ro("iterations", &CounterpoiseResult::iterations, "Cycles for AB, A, B, A with ghost B, B with ghost A.");
    nb::class_<Counterpoise>(m, "Counterpoise",
                             "Fixed-geometry counterpoise correction for two closed-shell fragments.")
        .def(nb::init<>())
        .def(
            "run",
            [](const Counterpoise& cp, const nb::object& frame, MethodHandle<RHF>& reference,
               std::array<int, 2> charges, std::array<int, 2> multiplicities) {
                reference.completed = false;
                auto ref = borrow_molpy_frame(frame);
                const auto work = ATV::cpu::from_molpy(*ref);
                nb::gil_scoped_release release;
                return cp.run(work, reference.method, charges, multiplicities);
            },
            nb::arg("frame"), nb::arg("rhf"), nb::arg("charges") = nb::make_tuple(0, 0),
            nb::arg("multiplicities") = nb::make_tuple(1, 1),
            "Set atoms.group_mask to 1 for A or 2 for B. Charges in (A, B) order must sum to rhf.charge. "
            "Both fragments must be singlets with positive even electron counts. Return energies in Hartree "
            "with e_int_cp = e_int_raw - bsse. The frame is unchanged. Charge and ghost rows are restored on exit. RHF "
            "diagnostics describe the last attempted leg.");

    bind_single_point(rhf);
    bind_molecular_grid(rhf);
    bind_npa<ATV::cpu::scf::NPA>(rhf);
#if defined(ATV_HAS_SEMIEMPIRICAL) && defined(ATV_HAS_POTENTIALS)
    using ATV::cpu::QmmmOniom;
    nb::borrow<nb::class_<QmmmOniom, ATV::cpu::Component>>(m.attr("QmmmOniom"))
        .def(
            "set_middle_evaluators",
            [](QmmmOniom& self, MethodHandle<RHF>& intermediate, MethodHandle<RHF>& model) -> QmmmOniom& {
                self.set_middle_evaluators_ref(intermediate.method, model.method);
                return self;
            },
            nb::arg("intermediate"), nb::arg("model"), nb::rv_policy::reference_internal, nb::keep_alive<1, 2>(),
            nb::keep_alive<1, 3>(),
            "Borrow two distinct RHF engines for atoms.qm_intermediate and its "
            "subset atoms.qm. Use the same basis. Charges may differ.")
        .def(
            "set_evaluator",
            [](QmmmOniom& self, MethodHandle<RHF>& engine) -> QmmmOniom& {
                self.set_evaluator_ref(engine.method);
                return self;
            },
            nb::arg("engine"), nb::rv_policy::reference_internal, nb::keep_alive<1, 2>(),
            "Borrow a restricted Hartree-Fock engine for the vacuum model.");
#endif
    bind_rhf_polarizability(rhf, [](RHF& method, ATV::cpu::Frame& work) {
        method.calc_energy(work);
        return ATV::cpu::scf::Polarizability<RHF>{method}.run();
    });
#if defined(ATV_HAS_HF) && defined(ATV_HAS_SEMIEMPIRICAL) && defined(ATV_HAS_POTENTIALS)
    using ATV::cpu::QmmmMechanical;
    auto mechanical = nb::class_<QmmmMechanical, ATV::cpu::Component>(
        m, "QmmmMechanical",
        "Vacuum RHF or RKS plus shifted LJ and bare Coulomb across atoms.qm. "
        "Use with Evaluate and a NeighborList that covers lj_cutoff. "
        "Energies and cutoff follow run units. "
        "Coordinates and classical charges must be finite on every row. "
        "Periodic QM regions must fit in the nearest images around the first "
        "QM atom. Each link uses the nearest MM image to its QM host. "
        "Link bonds must have nonzero length after imaging. "
        "Each vacuum evaluation clears embedding sites on the retained engine.");
    mechanical.def(nb::init<std::vector<ATV::LJTypeCoeff>, double>(), nb::arg("cross_lj"), nb::arg("lj_cutoff"))
        .def(
            "set_evaluator",
            [](QmmmMechanical& self, MethodHandle<RHF>& engine) { self.set_evaluator_ref(engine.method); },
            nb::arg("engine"), nb::keep_alive<1, 2>(), "Borrow an RHF method and retain it for the coupling lifetime.")
        .def_prop_ro("link_scale", &QmmmMechanical::link_scale)
        .def("set_link_scale", &QmmmMechanical::set_link_scale, nb::arg("g"),
             "Place each link hydrogen the fraction g (0 < g < 1) from its QM atom to its MM partner.")
        .def("last_qm_energy", &QmmmMechanical::last_qm_energy, "Vacuum energy of the capped QM region.")
        .def("last_mm_energy", &QmmmMechanical::last_mm_energy, "Sum of classical cross energies.")
        .def("last_coul_energy", &QmmmMechanical::last_coul_energy, "Classical cross Coulomb energy.")
        .def("last_n_links", &QmmmMechanical::last_n_links, "Number of link hydrogens.");
#endif
    auto bind_esp = [&]<class Model>(const char* name, const char* doc) {
        nb::class_<Model>(m, name, doc)
            .def(nb::init<>())
            .def(
                "grid",
                [](const Model& model, const nb::object& frame) {
                    auto ref = borrow_molpy_frame(frame);
                    auto work = ATV::cpu::from_molpy(*ref);
                    nb::gil_scoped_release release;
                    return model.grid(work);
                },
                nb::arg("frame"),
                "Return ordered probe triples in Frame length units. "
                "Nonfinite coordinates or missing Bondi radii raise "
                "ValueError.")
            .def(
                "fit",
                [](const Model& model, const MethodHandle<RHF>& reference, const nb::object& frame) {
                    if (!reference.completed || !reference.method.converged() || !reference.method.has_result())
                        throw std::runtime_error("ESP fit requires a completed, converged RHF run");
                    if (!reference.method.ghost_atoms().empty())
                        throw std::invalid_argument("ESP fits do not support ghost atoms");
                    auto ref = borrow_molpy_frame(frame);
                    auto work = ATV::cpu::from_molpy(*ref);
                    auto outputs = reference.method.result_handle();
                    nb::gil_scoped_release release;
                    return model.fit(outputs, work);
                },
                nb::arg("rhf"), nb::arg("frame"),
                "Fit charges in Frame order and charge units from the latest "
                "converged RHF density. Supply the same geometry, species and "
                "atom order as the solve. This is not checked. Ghost atoms "
                "raise ValueError.");
    };
    bind_esp.operator()<ATV::cpu::MKCharges>("MKCharges", "Merz-Kollman ESP fit on nested Bondi shells.");
    bind_esp.operator()<ATV::cpu::ChelpgCharges>("ChelpgCharges", "CHELPG ESP fit on a 0.3 angstrom cubic grid.");

    const auto bind_cpcm = [&]<class Method>(const char* name, const char* description) {
        struct CPCM
        {
            ATV::cpu::scf::WithSolvent<Method> solvent;
            // Frame conversion can fail before the native solve starts.
            bool completed = false;

            [[nodiscard]] bool converged() const
            {
                return completed && solvent.mf().has_result() && solvent.mf().converged();
            }

            const ATV::cpu::scf::WithSolvent<Method>& result() const
            {
                if (!converged())
                    throw std::runtime_error("CPCM requires a converged run");
                return solvent;
            }
        };
        nb::class_<CPCM> cls(m, name, description);
        if constexpr (std::is_same_v<Method, RHF>)
        {
            cls.def(
                   "__init__",
                   [](CPCM* self, const std::string& basis, double eps, int charge, double tol, int max_iter) {
                       new (self) CPCM{{RHF{basis_from_name(basis), charge, tol, max_iter},
                                        ATV::cpu::scf::SolventModel::CPCM, eps}};
                   },
                   nb::arg("basis"), nb::arg("eps") = 78.4, nb::arg("charge") = 0, nb::arg("tol") = 1e-9,
                   nb::arg("max_iter") = 100)
                .def_prop_ro(
                    "eps_optical", [](const CPCM& self) { return self.solvent.eps_optical(); },
                    "Optical dielectric constant (dimensionless), or None at equilibrium.")
                .def(
                    "set_nonequilibrium",
                    [](CPCM& self, const CPCM& reference, double eps_optical) {
                        self.solvent.set_nonequilibrium(reference.result(), eps_optical);
                        self.completed = false;
                    },
                    nb::arg("reference"), nb::arg("eps_optical"),
                    "Freeze slow polarization from a converged equilibrium CPCM. Match static eps, radii scale "
                    "and ordered geometry. Require 1 <= eps_optical <= eps. Solve again for energies only.")
                .def(
                    "calc_forces",
                    [](CPCM& self, const nb::object& frame) {
                        self.completed = false;
                        auto fref = borrow_molpy_frame(frame);
                        auto work = ATV::cpu::from_molpy(*fref);
                        ATV::cpu::scf::GradientResult result;
                        {
                            nb::gil_scoped_release release;
                            result = self.solvent.calc_forces(work);
                        }
                        ATV::cpu::to_molpy(work, *fref);
                        auto forces = to_force_array({result.forces.data(), result.forces.size()});
                        self.completed = true;
                        return forces;
                    },
                    nb::arg("frame"),
                    "Solve self-consistently and return the forces of the total free energy, "
                    "an (n_atoms, 3) array [eV/Å]. They are also written to fx/fy/fz of the frame.");
        }
        else if constexpr (std::is_same_v<Method, UHF>)
        {
            cls.def(
                "__init__",
                [](CPCM* self, const std::string& basis, int n_alpha, int n_beta, double eps, int charge, double tol,
                   int max_iter) {
                    new (self) CPCM{{UHF{basis_from_name(basis), n_alpha, n_beta, charge, tol, max_iter},
                                     ATV::cpu::scf::SolventModel::CPCM, eps}};
                },
                nb::arg("basis"), nb::arg("n_alpha"), nb::arg("n_beta"), nb::arg("eps") = 78.4, nb::arg("charge") = 0,
                nb::arg("tol") = 1e-11, nb::arg("max_iter") = 200);
        }
        else
        {
            const auto init = [](CPCM* self, Method method, double eps, double tol, int max_iter) {
                method.set_convergence(tol);
                method.set_max_iter(max_iter);
                new (self) CPCM{{std::move(method), ATV::cpu::scf::SolventModel::CPCM, eps}};
            };
            if constexpr (std::is_same_v<Method, RKS>)
            {
                cls.def(
                    "__init__",
                    [init](CPCM* self, const std::string& basis, const std::string& xc, double eps, int charge,
                           double tol, int max_iter) {
                        init(self, RKS{basis_from_name(basis), xc_from_name(xc, XCScope::CpuMolecular), charge}, eps,
                             tol, max_iter);
                    },
                    nb::arg("basis"), nb::arg("xc"), nb::arg("eps") = 78.4, nb::arg("charge") = 0,
                    nb::arg("tol") = 1e-11, nb::arg("max_iter") = 200);
            }
            else
            {
                cls.def(
                    "__init__",
                    [init](CPCM* self, const std::string& basis, int n_alpha, int n_beta, const std::string& xc,
                           double eps, int charge, double tol, int max_iter) {
                        init(self,
                             UKS{basis_from_name(basis), n_alpha, n_beta, xc_from_name(xc, XCScope::CpuMolecular),
                                 charge},
                             eps, tol, max_iter);
                    },
                    nb::arg("basis"), nb::arg("n_alpha"), nb::arg("n_beta"), nb::arg("xc"), nb::arg("eps") = 78.4,
                    nb::arg("charge") = 0, nb::arg("tol") = 1e-11, nb::arg("max_iter") = 200);
            }
            cls.def_prop_ro(
                "xc", [](const CPCM& self) { return xc_name(self.solvent.mf().xc(), XCScope::CpuMolecular); },
                "Exchange-correlation functional name.");
            bind_molecular_grid(cls);
        }
        if constexpr (std::is_same_v<Method, UHF> || std::is_same_v<Method, UKS>)
        {
            cls.def_prop_ro(
                   "n_alpha", [](const CPCM& self) { return self.solvent.mf().n_alpha(); }, "Spin-up electron count.")
                .def_prop_ro(
                    "n_beta", [](const CPCM& self) { return self.solvent.mf().n_beta(); }, "Spin-down electron count.");
        }
        cls.def_prop_ro(
               "basis",
               [](const CPCM& self) { return std::string(ATV::cpu::scf::basis_set_name(self.solvent.mf().basis())); },
               "Basis-set name.")
            .def_prop_ro(
                "charge", [](const CPCM& self) { return self.solvent.mf().charge(); }, "Molecular charge [e].")
            .def_prop_ro(
                "max_iter", [](const CPCM& self) { return self.solvent.mf().max_iter(); }, "SCF iteration cap.")
            .def_prop_ro(
                "tol", [](const CPCM& self) { return self.solvent.mf().tol(); }, "Energy threshold [Hartree].")
            .def_prop_ro(
                "residual_tol", [](const CPCM& self) { return self.solvent.mf().residual_tol(); },
                "Orbital-gradient threshold, sqrt(tol) unless explicitly set.")
            .def_prop_ro(
                "damping", [](const CPCM& self) { return self.solvent.mf().damping(); },
                "Fraction of the previous density retained before DIIS.")
            .def_prop_ro(
                "diis_history", [](const CPCM& self) { return self.solvent.mf().diis_history(); },
                "Maximum number of DIIS vectors, zero when disabled.")
            .def_prop_ro(
                "diis_start", [](const CPCM& self) { return self.solvent.mf().diis_start(); },
                "Zero-based first cycle stored by DIIS.");
        cls.def(
               "set_convergence",
               [](CPCM& self, double tol, std::optional<double> residual) {
                   self.solvent.mf().set_convergence(tol, residual);
                   self.completed = false;
               },
               nb::arg("tol"), nb::arg("residual") = nb::none(),
               "Set energy change [Hartree] and orbital-gradient thresholds.")
            .def(
                "set_damping",
                [](CPCM& self, double fraction) {
                    self.solvent.mf().set_damping(fraction);
                    self.completed = false;
                },
                nb::arg("fraction"), "Fraction of the previous density retained before DIIS.")
            .def(
                "set_diis",
                [](CPCM& self, int history, int start) {
                    self.solvent.mf().set_diis(history, start);
                    self.completed = false;
                },
                nb::arg("history"), nb::arg("start") = 1, "DIIS history size and zero-based start cycle.")
            .def(
                "set_radii_scale",
                [](CPCM& self, double radii_scale) {
                    self.solvent.set_radii_scale(radii_scale);
                    self.completed = false;
                },
                nb::arg("radii_scale"), "Scale the Bondi radii of the cavity (finite, > 0, 1.2).")
            .def_prop_ro(
                "eps", [](const CPCM& self) { return self.solvent.eps(); }, "Dielectric constant (dimensionless).")
            .def_prop_ro(
                "radii_scale", [](const CPCM& self) { return self.solvent.radii_scale(); }, "Scale of the Bondi radii.")
            .def(
                "calc_energy",
                [](CPCM& self, const nb::object& frame) {
                    self.completed = false;
                    auto fref = borrow_molpy_frame(frame);
                    auto work = ATV::cpu::from_molpy(*fref);
                    const auto result = [&] {
                        const nb::gil_scoped_release release;
                        return self.solvent.calc_energy(work);
                    }();
                    ATV::cpu::to_molpy(work, *fref);
                    self.completed = true;
                    return result;
                },
                nb::arg("frame"),
                "Solve self-consistently, write the total energy in Frame units and return the EnergyResult.")
            .def(
                "e_solvent", [](const CPCM& self) { return self.result().e_solvent(); },
                "Electrostatic solvation free energy (Hartree). Raises "
                "RuntimeError without a converged run.")
            .def(
                "energy", [](const CPCM& self) { return self.result().mf().energy(); },
                "Total energy including solvent (Hartree). Raises RuntimeError "
                "without a converged run.")
            .def("converged", &CPCM::converged, "Whether the latest run completed and converged.")
            .def(
                "iterations", [](const CPCM& self) { return self.completed ? self.solvent.mf().iterations() : 0; },
                "Latest iteration count, or zero before a run or after an "
                "exception.");
    };
    bind_cpcm.operator()<RHF>(
        "CPCM", "Molecular RHF with C-PCM (x=0). Equilibrium energies and forces or vertical energies. "
                "Each scaled modified Bondi sphere has 302 smoothly switched Gaussian charges. "
                "The cavity supports H, He, C, N, O, F, Ne, P, S, Cl and Br. Other elements raise ValueError.");
    bind_cpcm.operator()<UHF>(
        "UHFCPCM", "Molecular UHF energies in equilibrium C-PCM (x=0). "
                   "Both spins see the field of the total density. n_alpha + n_beta must equal the electron count. "
                   "Uses the same Gaussian cavity and element limits as CPCM. No forces.");

    bind_cpcm.operator()<RKS>("RKSCPCM",
                              "Restricted Kohn-Sham energies in the Gaussian cavity of CPCM. "
                              "Select the molecular functional with xc and its quadrature with set_grid. No forces.");
    bind_cpcm.operator()<UKS>(
        "UKSCPCM", "Unrestricted Kohn-Sham energies in the Gaussian cavity of CPCM. "
                   "Both spins see the reaction field of the total density. n_alpha + n_beta must equal the "
                   "electron count. Select the functional with xc and its quadrature with set_grid. No forces.");

    using ATV::cpu::scf::ExcitationChannel;
    using ATV::cpu::scf::ExcitedStatesResult;
    using CIS = ATV::cpu::scf::TDA<RHF>;
    nb::enum_<ExcitationChannel>(m, "ExcitationChannel", "Closed-shell spin channel.")
        .value("singlet", ExcitationChannel::singlet)
        .value("triplet", ExcitationChannel::triplet);
    using Amplitudes = ExcitedStatesResult::Amplitudes;
    const auto spin_blocks = [](const ExcitedStatesResult& r, auto direction) -> nb::object {
        if (!r.amplitudes)
            return nb::none();
        const auto& blocks = (*r.amplitudes).*direction;
        const auto copy = [](const auto& block) {
            using Array = nb::ndarray<nb::numpy, double, nb::ndim<3>>;
            const auto& shape = block.shape();
            return to_owned_array<Array>(std::span(block.data(), block.size()), {shape[0], shape[1], shape[2]});
        };
        return nb::make_tuple(copy(blocks[0]), copy(blocks[1]));
    };
    nb::class_<ExcitedStatesResult>(m, "ExcitedStatesResult",
                                    "Excitations in ascending energy order. Array properties return "
                                    "independent float64 copies.")
        .def_prop_ro(
            "x", [spin_blocks](const ExcitedStatesResult& r) { return spin_blocks(r, &Amplitudes::x); },
            "Forward (alpha, beta) arrays [root, occupied, virtual], or None. Unit X² − Y² across spins.")
        .def_prop_ro(
            "y", [spin_blocks](const ExcitedStatesResult& r) { return spin_blocks(r, &Amplitudes::y); },
            "Backward arrays with the same shapes as x, zero in TDA, or None when x is absent.")
        .def_ro("channel", &ExcitedStatesResult::channel,
                "For unrestricted response, singlet labels spin conservation and triplet labels "
                "dark spin flips. Neither specifies spin purity or flip direction.")
        .def_prop_ro(
            "residual_norm_ha", [](const ExcitedStatesResult& r) { return to_vector_array(r.residual_norm_ha); },
            nb::rv_policy::move, "Owned full residual norms in Hartree, empty when unavailable.")
        .def_ro("tda", &ExcitedStatesResult::tda, "Whether the Tamm-Dancoff approximation was used.")
        .def_ro("alda", &ExcitedStatesResult::alda, "Whether the ALDA kernel was applied.")
        .def_prop_ro(
            "energy_ev", [](const ExcitedStatesResult& r) { return to_vector_array(r.energy_ev); }, nb::rv_policy::move,
            "Excitation energies in eV, shape (n_states,).")
        .def_prop_ro(
            "oscillator_strength", [](const ExcitedStatesResult& r) { return to_vector_array(r.oscillator_strength); },
            nb::rv_policy::move, "Dimensionless length-gauge strengths, shape (n_states,).")
        .def_prop_ro(
            "transition_dipole_au",
            [](const ExcitedStatesResult& r) {
                const auto& mu = r.transition_dipole_au;
                return to_matrix_array({mu.data(), mu.size()}, r.energy_ev.size(), 3);
            },
            nb::rv_policy::move, "Cartesian transition moments in e Bohr, shape (n_states, 3).");
    nb::class_<CIS>(m, "TDA",
                    "CIS on a retained RHF reference. Call rhf.calc_energy(frame) "
                    "before TDA.solve.")
        .def(
            "__init__", [](CIS* self, MethodHandle<RHF>& ref) { new (self) CIS(ref.method); }, nb::arg("rhf"),
            nb::keep_alive<1, 2>())
        .def("solve", &CIS::solve, nb::arg("n_states"), nb::arg("channel") = ExcitationChannel::singlet,
             nb::call_guard<nb::gil_scoped_release>(),
             "Return the lowest n_states roots (1 to n_occ * n_virt) of the "
             "selected channel.")
        .def(
            "nac_vectors",
            [](const CIS& self, const nb::object& frame, int i, int j) {
                auto fref = borrow_molpy_frame(frame);
                auto work = ATV::cpu::from_molpy(*fref);
                std::vector<double> d;
                {
                    nb::gil_scoped_release release;
                    d = self.nac_vectors(work, i, j);
                }
                return to_matrix_array({d.data(), d.size()}, d.size() / 3, 3);
            },
            nb::arg("frame"), nb::arg("state_i") = 0, nb::arg("state_j") = 1,
            "Owned (N, 3) singlet derivative coupling in inverse Frame length. "
            "Distinct zero-based roots, first significant entry positive for i "
            "< j.")
        .def(
            "nac_strength",
            [](const CIS& self, const nb::object& frame, int i, int j) {
                auto fref = borrow_molpy_frame(frame);
                auto work = ATV::cpu::from_molpy(*fref);
                nb::gil_scoped_release release;
                return self.nac_strength(work, i, j);
            },
            nb::arg("frame"), nb::arg("state_i") = 0, nb::arg("state_j") = 1,
            "Euclidean norm of nac_vectors in inverse Frame length.")
        .def(
            "calc_forces",
            [](const CIS& self, const nb::object& frame, int state, double h, bool analytic) {
                auto ref = borrow_molpy_frame(frame);
                auto work = ATV::cpu::from_molpy(*ref);
                std::vector<double> values;
                {
                    nb::gil_scoped_release release;
                    values = self.calc_forces(work, state, h, analytic);
                }
                return to_force_array(values);
            },
            nb::arg("frame"), nb::arg("state") = 0, nb::arg("h") = 1e-3, nb::arg("analytic") = true,
            "Compute total RHF plus singlet excitation forces for an isolated "
            "zero-based root. "
            "Returns an owned (N,3) float64 array in Frame force units without "
            "writing Frame fields. "
            "A fresh RHF is solved. Set analytic=False for central differences "
            "with h in Frame length units.");
    using TDHF = ATV::cpu::scf::TDHF<RHF>;
    nb::class_<TDHF>(m, "TDHF",
                     "Full TDHF on a retained RHF reference. Call "
                     "rhf.calc_energy(frame) first.")
        .def(
            "__init__", [](TDHF* self, MethodHandle<RHF>& ref) { new (self) TDHF(ref.method); }, nb::arg("rhf"),
            nb::keep_alive<1, 2>())
        .def("solve", &TDHF::solve, nb::arg("n_states"), nb::arg("channel") = ExcitationChannel::singlet,
             nb::call_guard<nb::gil_scoped_release>(),
             "Return the lowest n_states roots (1 to n_occ * n_virt) in eV, "
             "transition dipoles in atomic units and dimensionless strengths. "
             "An unstable channel raises RuntimeError.");
    using RHFHessian = ScfHessian<RHF>;
    nb::class_<RHFHessian>(
        m, "RHFHessian",
        "Analytic nuclear Hessian for Cartesian or spherical all-electron AOs. Keeps the RHF reference alive.")
        .def(nb::init<MethodHandle<RHF>&>(), nb::arg("rhf"), nb::keep_alive<1, 2>())
        .def("run", &RHFHessian::run, nb::arg("frame"), nb::kw_only(), nb::arg("return_dipole_derivatives") = false,
             "Run fresh RHF and nuclear CPHF with the selected core, including contracted spin-free X2C-1e. "
             "Density fitting is excluded. Return an independent float64 "
             "(3N, 3N) array in eV/Å², atom-major xyz order. Write the RHF "
             "energy to frame.meta['energy'] in the Frame units. With return_dipole_derivatives=True "
             "return (H, D) from the same solve. D is an independent float64 (3N, 3) array in e, "
             "nuclear coordinate by dipole axis.");

    using Stability = ATV::cpu::scf::Stability<RHF>;
    using ATV::cpu::scf::StabilityResult;
    nb::class_<StabilityResult>(m, "StabilityResult",
                                "Lowest real singlet and triplet A+B roots in Hartree. "
                                "A root below -1e-8 Ha indicates instability.")
        .def_ro("internal_eigenvalue", &StabilityResult::internal_eigenvalue)
        .def_ro("external_eigenvalue", &StabilityResult::external_eigenvalue)
        .def_ro("internal_stable", &StabilityResult::internal_stable)
        .def_ro("external_stable", &StabilityResult::external_stable)
        .def_prop_ro(
            "rotated_C",
            [](const StabilityResult& result) {
                const xt::xtensor<double, 2, xt::layout_type::row_major> c = result.rotated_C;
                return to_matrix_array({c.data(), c.size()}, c.shape()[0], c.shape()[1]);
            },
            nb::rv_policy::move,
            "Owned AO-by-MO alpha seed, unchanged for a stable triplet "
            "channel.");
    nb::class_<Stability>(m, "Stability", "Real closed-shell RHF orbital stability.")
        .def(
            "__init__", [](Stability* self, MethodHandle<RHF>& ref) { new (self) Stability(ref.method); },
            nb::arg("rhf"), nb::keep_alive<1, 2>())
        .def("run", &Stability::run, nb::call_guard<nb::gil_scoped_release>(),
             "Analyze the most recent converged determinant without rerunning "
             "RHF.");

    using ATV::cpu::scf::F12PairResult;
    using PairHandle = ReferenceRun<ATV::cpu::scf::F12Pairs, MethodHandle<RHF>>;
    const auto pair_array = [](const xt::xtensor<double, 4>& values) {
        const auto o = values.shape(0);
        auto buffer = to_owned_array<nb::ndarray<nb::numpy, const double, nb::ndim<4>>>(
            std::span<const double>(values.data(), values.size()), {o, o, o, o});
        auto array = nb::cast(buffer, nb::rv_policy::reference);
        array.attr("setflags")(false);
        return array;
    };
    nb::class_<F12PairResult>(m, "F12PairResult", "Occupied spatial tensors (ij|kl) in chemists' order.")
        .def_prop_ro(
            "slater", [pair_array](const F12PairResult& r) { return pair_array(r.slater); }, nb::rv_policy::move,
            "Read-only exp(-zeta r12) matrix elements, dimensionless.")
        .def_prop_ro(
            "yukawa", [pair_array](const F12PairResult& r) { return pair_array(r.yukawa); }, nb::rv_policy::move,
            "Read-only exp(-zeta r12)/r12 matrix elements in Hartree.");
    using ATV::cpu::scf::F12PairTerms;
    nb::class_<F12PairTerms>(m, "F12PairTerms", "Fixed-amplitude contributions in Hartree.")
        .def_ro("yukawa", &F12PairTerms::yukawa)
        .def_ro("kinetic", &F12PairTerms::kinetic)
        .def_ro("orbital", &F12PairTerms::orbital)
        .def_ro("complement", &F12PairTerms::complement)
        .def_prop_ro("total", &F12PairTerms::total);
    const auto checked_pairs = [](const PairHandle& self) -> const ATV::cpu::scf::F12Pairs& {
        if (!self.reference.completed)
            throw std::runtime_error("F12Pairs requires a completed, converged RHF calculation");
        return self.solver;
    };
    nb::class_<PairHandle>(m, "F12Pairs", "Retain a molecular RHF reference and a positive zeta in inverse Bohr.")
        .def(nb::init<MethodHandle<RHF>&, double>(), nb::arg("rhf"), nb::arg("zeta"), nb::keep_alive<1, 2>())
        .def_prop_ro("zeta", [](const PairHandle& self) { return self.solver.zeta(); })
        .def(
            "run",
            [checked_pairs](const PairHandle& self) {
                const auto& pairs = checked_pairs(self);
                nb::gil_scoped_release release;
                return pairs.run();
            },
            "Use the latest converged integer occupations. Return two owned (o,o,o,o) tensors without changing "
            "energy.")
        .def(
            "pair_terms",
            [checked_pairs](const PairHandle& self, const std::string& auxiliary) {
                const auto& pairs = checked_pairs(self);
                const auto basis = basis_from_name(auxiliary);
                nb::gil_scoped_release release;
                return pairs.pair_terms(basis);
            },
            nb::arg("auxiliary"),
            "Projected linear and bare kinetic contributions in Hartree. Requires full-rank Cartesian molecular "
            "RHF without ghosts and a Cartesian auxiliary basis with an independent complement.");

    nb::class_<MP2Result>(m, "MP2Result", "Canonical or fitted MP2 energies in Hartree.")
        .def_ro("e_tot", &MP2Result::e_tot)
        .def_ro("e_corr", &MP2Result::e_corr)
        .def_ro("e_corr_os", &MP2Result::e_corr_os)
        .def_ro("e_corr_ss", &MP2Result::e_corr_ss)
        .def_ro("e_corr_singles", &MP2Result::e_corr_singles, "Unscaled singles energy in Hartree.")
        .def_ro("frozen", &MP2Result::frozen)
        .def_ro("ri", &MP2Result::ri);
    using ATV::cpu::scf::MP2DensityResult;
    nb::class_<MP2DensityResult>(m, "MP2DensityResult", "Unrelaxed AO energy densities. RHF returns spin sums.")
        .def_ro("energy", &MP2DensityResult::energy, "MP2Result in Hartree.")
        .def_prop_ro(
            "rdm1",
            [](const MP2DensityResult& result) -> nb::object {
                const auto& blocks = result.rdm1;
                const auto n = blocks.at(0).shape(0);
                const auto matrix = [&](std::size_t i) {
                    const auto& x = blocks.at(i);
                    return to_matrix_array({x.data(), x.size()}, n, n);
                };
                if (blocks.size() == 1)
                    return nb::cast(matrix(0));
                return nb::make_tuple(matrix(0), matrix(1));
            },
            "Dimensionless one-body density, (alpha, beta) for UHF.")
        .def_prop_ro(
            "rdm2",
            [](const MP2DensityResult& result) -> nb::object {
                if (!result.rdm2)
                    return nb::none();
                const auto n = result.rdm1.at(0).shape(0);
                const auto tensor = [&](std::size_t i) {
                    const auto& x = result.rdm2->at(i);
                    if (x.size() != n * n * n * n)
                        throw std::invalid_argument("MP2 pair density has inconsistent AO dimensions");
                    return to_owned_array<nb::ndarray<nb::numpy, double, nb::ndim<4>>>(
                        std::span<const double>(x.data(), x.size()), {n, n, n, n});
                };
                if (result.rdm2->size() == 1)
                    return nb::cast(tensor(0));
                return nb::make_tuple(tensor(0), tensor(1), tensor(2));
            },
            "Dimensionless pair energy density in (pq|rs) order, (aa, ab, bb) for UHF. None for order 1.");

    using ATV::scf::RTSample;
    using ATV::scf::RTTrajectory;
    nb::class_<RTSample>(m, "RTSample", "A dipole and density diagnostics in atomic units.")
        .def_ro("time", &RTSample::time)
        .def_ro("dipole", &RTSample::dipole)
        .def_ro("electrons", &RTSample::electrons)
        .def_ro("spin_electrons", &RTSample::spin_electrons,
                "Measured alpha and beta electron counts for UHF, None for RHF.")
        .def_ro("hermiticity", &RTSample::hermiticity)
        .def_ro("idempotency", &RTSample::idempotency)
        .def_ro("density", &RTSample::density, "Column-major total complex AO density, empty between snapshots.");
    nb::class_<RTTrajectory>(m, "RTTrajectory", "Pre-kick, post-kick and completed-step samples.")
        .def_ro("nao", &RTTrajectory::nao)
        .def_ro("samples", &RTTrajectory::samples);
    ATV::python::bind_adiabatic_propagation(m);
    bind_restricted_mp<ATV::cpu::scf::MP2<RHF>, MethodHandle<RHF>>(
        m, "MP2",
        "Closed-shell MP2. e_corr = os_scale * e_corr_os + ss_scale * "
        "e_corr_ss. Call rhf.set_density_fitting('J' or 'JK') to reuse the RHF fit for "
        "RI-MP2.");

    using Adc = ATV::cpu::scf::ADC<RHF>;
    using ATV::cpu::scf::ADC2Result;
    nb::class_<ADC2Result>(m, "ADC2Result", "Neutral singlet excitations and MP2 correlation.")
        .def_ro("energy_ev", &ADC2Result::energy_ev, "Ascending singlet excitation energies in eV.")
        .def_ro("e_corr_mp2_ha", &ADC2Result::e_corr_mp2_ha, "MP2 correlation energy in Hartree.");
    using ATV::cpu::scf::EAADC2Result;
    nb::class_<EAADC2Result>(m, "EAADC2Result", "Strict electron attachment on a closed-shell reference.")
        .def_ro("energy_ev", &EAADC2Result::energy_ev, "Signed E(N+1) - E(N) in eV, in ascending order.")
        .def_ro("spec_factor", &EAADC2Result::spec_factor, "Dimensionless spin-summed pole strengths in energy order.")
        .def_ro("e_corr_mp2_ha", &EAADC2Result::e_corr_mp2_ha, "MP2 correlation energy in Hartree.");
    using ATV::cpu::scf::EAADC3Result;
    nb::class_<EAADC3Result>(m, "EAADC3Result", "Third-order attachments with full transition moments.")
        .def_ro("energy_ev", &EAADC3Result::energy_ev, "Signed E(N+1) - E(N) in eV, ascending.")
        .def_ro("spec_factor", &EAADC3Result::spec_factor, "Dimensionless spin-summed strengths in energy order.")
        .def_ro("residual_norm_ha", &EAADC3Result::residual_norm_ha, "Metric norms of the full residuals in Hartree.");
    using ATV::cpu::scf::IPADC2Result;
    nb::class_<IPADC2Result>(m, "IPADC2Result", "Ionization energies and all-electron MP2 correlation.")
        .def_ro("energy_ev", &IPADC2Result::energy_ev, "Ascending ionization energies in eV.")
        .def_ro("e_corr_mp2_ha", &IPADC2Result::e_corr_mp2_ha, "MP2 correlation energy in Hartree.");
    using ATV::cpu::scf::IPADC2DensityResult;
    nb::class_<IPADC2DensityResult>(m, "IPADC2DensityResult", "Unrelaxed ionized-state densities in IP order.")
        .def_ro("spectrum", &IPADC2DensityResult::spectrum, "Ionizations in eV and MP2 correlation in Hartree.")
        .def_ro("residual_norm_ha", &IPADC2DensityResult::residual_norm_ha, "Full right residual norms in Hartree.")
        .def_prop_ro(
            "mo_coeff",
            [](const IPADC2DensityResult& result) {
                const auto& c = result.mo_coeff;
                auto array =
                    nb::cast(to_matrix_array({c.data(), c.size()}, c.shape(0), c.shape(1)), nb::rv_policy::reference);
                array.attr("setflags")(false);
                return array;
            },
            "Canonical reference orbitals [AO, MO].")
        .def_prop_ro(
            "density_mo",
            [](const IPADC2DensityResult& result) {
                const auto& d = result.density_mo;
                using Densities = nb::ndarray<nb::numpy, double, nb::ndim<3>>;
                auto array = nb::cast(
                    to_owned_array<Densities>(std::span(d.data(), d.size()), {d.shape(0), d.shape(1), d.shape(2)}),
                    nb::rv_policy::reference);
                array.attr("setflags")(false);
                return array;
            },
            "Spin-summed one-particle densities [root, MO, MO] with trace N-1.");
    nb::class_<Adc>(m, "ADC",
                    "ADC using the latest run of a retained closed-shell "
                    "RHF reference.")
        .def(
            "__init__", [](Adc* self, MethodHandle<RHF>& reference) { new (self) Adc(reference.method); },
            nb::arg("rhf"), nb::keep_alive<1, 2>())
        .def("adc2", &Adc::adc2, nb::arg("n_states") = 1, nb::call_guard<nb::gil_scoped_release>(),
             "Return the lowest n_states ADC(2) singlet excitations.")
        .def("adc2x", &Adc::adc2x, nb::arg("n_states") = 1, nb::call_guard<nb::gil_scoped_release>(),
             "Return the lowest n_states ADC(2)-x singlet excitations.")
        .def("ea_adc3", &Adc::ea_adc3, nb::arg("n_states") = 1, nb::call_guard<nb::gil_scoped_release>(),
             "Return 1 to v + o*v*v lowest signed attachments with full pole strengths on canonical RHF. "
             "EA-ADC(3) correlates all explicit electrons. An effective core potential (ECP) in the RHF "
             "reference continues to represent the core electrons it replaces.")
        .def("ea_adc2", &Adc::ea_adc2, nb::arg("n_states") = 1, nb::call_guard<nb::gil_scoped_release>(),
             "Return the lowest n_states signed attachments and pole strengths. "
             "For o occupied and v virtual orbitals request 1 to v + o*v*v "
             "roots.")
        .def("ip_adc2", &Adc::ip_adc2, nb::arg("n_states") = 1, nb::call_guard<nb::gil_scoped_release>(),
             "Return the lowest n_states ionizations, up to the occupied "
             "orbital count.")
        .def("ip_adc2_density", &Adc::ip_adc2_density, nb::arg("n_states") = 1,
             nb::call_guard<nb::gil_scoped_release>(),
             "Return the lowest n_states IPs and unrelaxed N-1 MO densities on converged integer RHF.")
        .def("cvs_ip_adc2", &Adc::cvs_ip_adc2, nb::arg("n_core"), nb::arg("n_states") = 1,
             nb::call_guard<nb::gil_scoped_release>(),
             "Return the lowest n_states roots with a hole in the lowest "
             "n_core occupied orbitals.")
        .def("cvs_ip_adc2x", &Adc::cvs_ip_adc2x, nb::arg("n_core"), nb::arg("n_states") = 1,
             nb::call_guard<nb::gil_scoped_release>(),
             "Return CVS-IP-ADC(2)-x roots in eV and all-electron MP2 correlation in Ha. "
             "Select c = n_core lowest occupied orbitals (1 to o) and request 1 to "
             "c + v*c*(2*o-c) roots including satellites for v virtuals.");

    nb::class_<MP3Result>(m, "MP3Result", "Canonical RMP3 energies in Hartree.")
        .def_ro("e_tot", &MP3Result::e_tot)
        .def_ro("e_corr", &MP3Result::e_corr)
        .def_ro("e_corr_mp2", &MP3Result::e_corr_mp2)
        .def_ro("e_corr_mp3", &MP3Result::e_corr_mp3)
        .def_ro("frozen", &MP3Result::frozen);

    nb::class_<MP4Result>(m, "MP4Result", "Canonical RMP4 energies in Hartree.")
        .def_ro("e_tot", &MP4Result::e_tot)
        .def_ro("e_corr", &MP4Result::e_corr)
        .def_ro("e_corr_mp2", &MP4Result::e_corr_mp2)
        .def_ro("e_corr_mp3", &MP4Result::e_corr_mp3)
        .def_ro("e_corr_mp4", &MP4Result::e_corr_mp4)
        .def_ro("e_corr_s", &MP4Result::e_corr_s)
        .def_ro("e_corr_d", &MP4Result::e_corr_d)
        .def_ro("e_corr_t", &MP4Result::e_corr_t)
        .def_ro("e_corr_q", &MP4Result::e_corr_q)
        .def_ro("frozen", &MP4Result::frozen);
    bind_restricted_mp<ATV::cpu::scf::MP3<RHF>, MethodHandle<RHF>>(m, "MP3", "Canonical MP3 on a CPU RHF reference.");
    bind_restricted_mp<ATV::cpu::scf::MP4<RHF>, MethodHandle<RHF>>(m, "MP4",
                                                                   "Canonical MP4(SDTQ) on a CPU RHF reference.");

    using CC2 = ReferenceRun<ATV::cpu::scf::CC2<RHF>, MethodHandle<RHF>>;
    using ATV::cpu::scf::CC2Result;
    nb::class_<CC2Result>(m, "CC2Result", "Closed-shell CC2 energies in Hartree and amplitude convergence.")
        .def_ro("e_corr", &CC2Result::e_corr)
        .def_ro("e_tot", &CC2Result::e_tot)
        .def_ro("iterations", &CC2Result::iterations)
        .def_ro("converged", &CC2Result::converged);
    nb::class_<CC2> cc2(m, "CC2", "Closed-shell RHF CC2 energy without gradients.");
    bind_amplitude_iteration(cc2);
    cc2.def(nb::init<MethodHandle<RHF>&>(), nb::arg("rhf"), nb::keep_alive<1, 2>())
        .def("converged", [](const CC2& self) { return self.solver.converged(); })
        .def("calc_energy", &CC2::run<>, nb::arg("frame"),
             "Run fresh RHF and CC2. Return CC2Result in Hartree and write "
             "the total to frame.meta['energy'] in Frame units. Raises "
             "ValueError if amplitudes fail to converge.");

    using Nevpt = ReferenceRun<ATV::cpu::scf::NEVPT2<RHF>, MethodHandle<RHF>>;
    using ATV::cpu::scf::NEVPT2Result;
    nb::class_<NEVPT2Result>(m, "NEVPT2Result", "SC-NEVPT2 energies in Hartree and active-space dimensions.")
        .def_ro("e_casscf", &NEVPT2Result::e_casscf)
        .def_ro("e_corr", &NEVPT2Result::e_corr)
        .def_ro("e_nevpt2", &NEVPT2Result::e_nevpt2)
        .def_ro("ncore", &NEVPT2Result::ncore)
        .def_ro("ncas", &NEVPT2Result::ncas)
        .def_ro("nelecas", &NEVPT2Result::nelecas)
        .def_ro("nvirt", &NEVPT2Result::nvirt)
        .def_ro("converged", &NEVPT2Result::converged);
    nb::class_<Nevpt>(m, "NEVPT2", "State-specific strongly contracted NEVPT2 on closed-shell RHF.")
        .def(nb::init<MethodHandle<RHF>&>(), nb::arg("rhf"), nb::keep_alive<1, 2>())
        .def("calc_energy", &Nevpt::run<int, int>, nb::arg("frame"), nb::arg("ncas"), nb::arg("nelecas"),
             "Run fresh RHF and CASSCF with ncas orbitals and nelecas "
             "electrons (even). Return energies in Hartree, e_corr relative to "
             "CASSCF. Frame retains RHF energy in its units.");

    using QdNevpt = ReferenceRun<ATV::cpu::scf::QDNEVPT2<RHF>, MethodHandle<RHF>>;
    using ATV::cpu::scf::QDNEVPT2Result;
    nb::class_<QDNEVPT2Result>(m, "QDNEVPT2Result", "Selected CAS and mixed totals in Hartree.")
        .def_ro("root_energies", &QDNEVPT2Result::root_energies)
        .def_prop_ro(
            "effective_hamiltonian",
            [](const QDNEVPT2Result& result) {
                const auto& h = result.effective_hamiltonian;
                return to_matrix_array({h.data(), h.size()}, h.shape(0), h.shape(1));
            },
            nb::rv_policy::move, "Copy of the symmetric matrix in selected CAS root order [Hartree].")
        .def_ro("energies", &QDNEVPT2Result::energies);
    nb::class_<QdNevpt>(m, "QDNEVPT2", "Hermitian strongly contracted QD-NEVPT2 on closed-shell RHF.")
        .def(nb::init<MethodHandle<RHF>&, int, int, std::vector<double>>(), nb::arg("rhf"), nb::arg("ncas"),
             nb::arg("nelecas"), nb::arg("weights"), nb::keep_alive<1, 2>(),
             "Average the lowest Ms=0 roots with nonnegative weights summing to one. Zero weights skip roots.")
        .def_prop_ro("ncas", [](const QdNevpt& self) { return self.solver.ncas(); })
        .def_prop_ro("nelecas", [](const QdNevpt& self) { return self.solver.nelecas(); })
        .def_prop_ro("weights", [](const QdNevpt& self) { return self.solver.weights(); })
        .def("calc_energy", &QdNevpt::run<>, nb::arg("frame"),
             "Return selected CAS totals, effective Hamiltonian and sorted energies in Hartree. Frame retains RHF "
             "energy.");

    using ATV::cpu::scf::CASCIResult;
    using RestrictedCASCI = ReferenceRun<ATV::cpu::scf::CASCI<RHF>, MethodHandle<RHF>>;
    nb::class_<CASCIResult>(m, "CASCIResult", "Closed-shell CASCI energies in Hartree and orbital counts.")
        .def_ro("e_cas", &CASCIResult::e_cas, "Total minus nuclear repulsion and frozen-core energy [Ha].")
        .def_ro("e_casci", &CASCIResult::e_casci, "Total energy including nuclei and core [Ha].")
        .def_ro("root_energies", &CASCIResult::root_energies,
                "Ordered total energies [Ha], including the ground state.")
        .def_ro("multiplicities", &CASCIResult::multiplicities, "Spin multiplicities (2S+1) in root order.")
        .def_ro("e_corr", &CASCIResult::e_corr, "Total minus RHF energy [Ha].")
        .def_ro("ncas", &CASCIResult::ncas)
        .def_ro("nelecas", &CASCIResult::nelecas)
        .def_ro("ncore", &CASCIResult::ncore);
    nb::class_<RestrictedCASCI>(m, "CASCI",
                                "Dense active-space CI on fixed RHF orbitals. With RHF fitting mode J or JK, "
                                "reuse its factors for both Coulomb and exchange in the core and active space.")
        .def(nb::init<MethodHandle<RHF>&>(), nb::arg("rhf"), nb::keep_alive<1, 2>())
        .def(
            "set_n_states", [](RestrictedCASCI& self, int n_states) { self.solver.set_n_states(n_states); },
            nb::arg("n_states"), "Set the root count for calc_energy, including the ground state.")
        .def_prop_ro(
            "n_states", [](const RestrictedCASCI& self) { return self.solver.n_states(); },
            "Configured number of roots (default one).")
        .def("calc_energy", &RestrictedCASCI::run<int, int, std::optional<int>>, nb::arg("frame"), nb::arg("ncas"),
             nb::arg("nelecas"), nb::arg("n_states") = nb::none(),
             "An explicit n_states overrides the configured count for this call only. "
             "Converge RHF and return the lowest n_states roots for an even active electron count in up to "
             "14 spatial orbitals and 2000 determinants. Return energies in "
             "Hartree and leave the RHF energy in Frame units.")
        .def(
            "calc_forces",
            [](RestrictedCASCI& self, const nb::object& frame, int ncas, int nelecas) {
                auto result =
                    self.invoke(frame, [&](auto& work) { return self.solver.calc_forces(work, ncas, nelecas); });
                return to_force_array(std::span<const double>(result.forces.data(), result.forces.size()));
            },
            nb::arg("frame"), nb::arg("ncas"), nb::arg("nelecas"),
            "Return ground-state nuclear forces (N by 3, eV/Å), including canonical RHF response. "
            "Requires isolated all-electron Cartesian RHF. Writes CASCI energy and forces in Frame units.");

    using MolecularDMET = ReferenceRun<ATV::cpu::scf::DMET, MethodHandle<RHF>>;
    using ATV::cpu::scf::DMETResult;
    using ATV::cpu::scf::HubbardDMET;
    nb::class_<DMETResult>(m, "DMETResult", "One-shot energies in Hartree, sorted by fragment bit.")
        .def_ro("e_tot", &DMETResult::e_tot, "Total including nuclei [Ha].")
        .def_ro("fragment_ids", &DMETResult::fragment_ids, "Group mask values.")
        .def_ro("fragment_energies", &DMETResult::fragment_energies, "Electronic shares excluding nuclei [Ha].")
        .def_ro("bath_counts", &DMETResult::bath_counts, "Bath orbitals per fragment.")
        .def_ro("core_counts", &DMETResult::core_counts, "Frozen pairs per fragment.")
        .def_ro("max_residual", &DMETResult::max_residual, "Maximum normalized CI residual [Ha].");
    nb::class_<MolecularDMET>(m, "DMET", "One-shot interacting-bath embedding of isolated molecular RHF.")
        .def(nb::init<MethodHandle<RHF>&>(), nb::arg("rhf"), nb::keep_alive<1, 2>())
        .def("calc_energy", &MolecularDMET::run<>, nb::arg("frame"),
             "Run RHF and embedded CI with one group_mask bit per atom. Return DMETResult and publish the total in "
             "Frame units.");
    nb::class_<HubbardDMET>(m, "HubbardDMET",
                            "Half-filled one-shot embedding with hopping t > 0 and interaction u [Ha].")
        .def(nb::init<double, double>(), nb::arg("t"), nb::arg("u"))
        .def_prop_ro("t", &HubbardDMET::t)
        .def_prop_ro("u", &HubbardDMET::u)
        .def("calc_energy", &method_energy<HubbardDMET>, nb::arg("frame"),
             "Use one bond per edge and one group_mask bit per site. Return DMETResult and publish the total in Frame "
             "units.");

    using FullCI = ReferenceRun<ATV::cpu::scf::FCI<RHF>, MethodHandle<RHF>>;
    using ATV::cpu::scf::FCIResult;
    nb::class_<FCIResult>(m, "FCIResult", "Full CI total and correlation energies in Hartree.")
        .def_ro("e_fci", &FCIResult::e_fci)
        .def_ro("root_energies", &FCIResult::root_energies, "Ordered total energies [Ha], including the ground state.")
        .def_ro("multiplicities", &FCIResult::multiplicities, "Spin multiplicities (2S+1) in root order.")
        .def_ro("e_corr", &FCIResult::e_corr);
    nb::class_<FullCI>(m, "FCI", "Full configuration interaction on a closed-shell RHF reference.")
        .def(nb::init<MethodHandle<RHF>&>(), nb::arg("rhf"), nb::keep_alive<1, 2>())
        .def(
            "set_n_states", [](FullCI& self, int n_states) { self.solver.set_n_states(n_states); }, nb::arg("n_states"),
            "Retain this many lowest roots on subsequent calls, including the ground state.")
        .def_prop_ro(
            "n_states", [](const FullCI& self) { return self.solver.n_states(); },
            "Configured number of roots (default one).")
        .def("calc_energy", &FullCI::run<std::optional<int>>, nb::arg("frame"), nb::arg("n_states") = nb::none(),
             "An explicit n_states overrides the configured count for this call only. "
             "Run fresh RHF and find the lowest n_states full CI roots. Return FCIResult in Hartree and leave "
             "the RHF energy in frame.meta['energy'] in Frame units. "
             "rhf.mulliken() reads the resulting RHF determinant.");

    using ATV::cpu::scf::CASSCFResult;
    nb::class_<CASSCFResult>(m, "CASSCFResult",
                             "Optimized total and correlation energies in "
                             "Hartree, active space and macroiteration count.")
        .def_prop_ro(
            "density",
            [](const CASSCFResult& r) {
                const auto& d = r.density;
                return to_matrix_array({d.data(), d.size()}, d.shape(0), d.shape(1));
            },
            nb::rv_policy::move,
            "Spin-summed AO one-particle density (copy). Tr(P S) counts "
            "electrons.")
        .def_ro("root_energies", &CASSCFResult::root_energies)
        .def_ro("orbital_gradient_norm", &CASSCFResult::orbital_gradient_norm)
        .def_ro("lowest_curvature", &CASSCFResult::lowest_curvature,
                "Lowest eigenvalue of the orbital Hessian with the CI relaxed "
                "[Hartree/rad^2]. Negative: a saddle point, not a minimum. "
                "None for ROHF or when no orbital rotation changes the energy.")
        .def_ro("e_casscf", &CASSCFResult::e_casscf)
        .def_ro("e_corr", &CASSCFResult::e_corr)
        .def_ro("ncas", &CASSCFResult::ncas)
        .def_ro("nelecas", &CASSCFResult::nelecas)
        .def_ro("ncore", &CASSCFResult::ncore)
        .def_ro("iterations", &CASSCFResult::iterations)
        .def_ro("converged", &CASSCFResult::converged);

    using SelectedCI = ReferenceRun<ATV::cpu::scf::SelectedCI, MethodHandle<RHF>>;
    using ATV::cpu::scf::SelectedCIResult;
    using Masks = nb::ndarray<nb::numpy, std::uint64_t, nb::ndim<1>>;
    nb::class_<SelectedCIResult>(m, "SelectedCIResult",
                                 "Variational state. Energies and residual in "
                                 "Hartree. Arrays are independent copies.")
        .def_ro("e_tot", &SelectedCIResult::e_tot)
        .def_ro("e_corr", &SelectedCIResult::e_corr)
        .def_ro("residual", &SelectedCIResult::residual)
        .def_ro("macrocycles", &SelectedCIResult::macrocycles)
        .def_ro("matvecs", &SelectedCIResult::matvecs)
        .def_ro("workspace_bytes", &SelectedCIResult::workspace_bytes)
        .def_ro("converged", &SelectedCIResult::converged)
        .def_prop_ro(
            "alpha",
            [](const SelectedCIResult& r) { return to_owned_array<Masks>(std::span(r.alpha), {r.alpha.size()}); },
            nb::rv_policy::move, "Sorted alpha masks. Bit zero is the lowest MO.")
        .def_prop_ro(
            "beta", [](const SelectedCIResult& r) { return to_owned_array<Masks>(std::span(r.beta), {r.beta.size()}); },
            nb::rv_policy::move, "Sorted beta masks. Bit zero is the lowest MO.")
        .def_prop_ro(
            "coefficients",
            [](const SelectedCIResult& r) { return to_matrix_array(r.coefficients, r.alpha.size(), r.beta.size()); },
            nb::rv_policy::move, "Normalized amplitudes with alpha rows and beta columns.");

    nb::class_<SelectedCI>(m, "SelectedCI",
                           "One variational ground state on molecular RHF. Selection, tolerances "
                           "and shift in Hartree. Pruning uses spin marginal norms.")
        .def(nb::init<MethodHandle<RHF>&>(), nb::arg("rhf"), nb::keep_alive<1, 2>())
        .def(
            "set_selection",
            [](SelectedCI& self, double select, double prune) { self.solver.set_selection(select, prune); },
            nb::arg("select_cutoff"), nb::arg("ci_coeff_cutoff"),
            "Set the integral threshold that adds determinants (>= 0, 1e-3) and "
            "the spin norm that drops them ([0, 1), 1e-4).")
        .def(
            "set_convergence", [](SelectedCI& self, double tol) { self.solver.set_convergence(tol); }, nb::arg("tol"),
            "Set the energy tolerance of the last solve ((0, 1), 1e-12).")
        .def(
            "set_start_tolerance",
            [](SelectedCI& self, double start, double decay) { self.solver.set_start_tolerance(start, decay); },
            nb::arg("start"), nb::arg("decay"),
            "Set the tolerance before the first solve (> 0, 3e-4) and its factor per selection ((0, 1], 0.3).")
        .def(
            "set_davidson", [](SelectedCI& self, int space, double shift) { self.solver.set_davidson(space, shift); },
            nb::arg("max_space"), nb::arg("level_shift"),
            "Set the largest basis (2 to 1024, 12) and the denominator shift (> 0, 1e-3).")
        .def(
            "set_max_iter", [](SelectedCI& self, int max_iter) { self.solver.set_max_iter(max_iter); },
            nb::arg("max_iter"), "Set the iteration cap of one diagonalization (>= 1, 100).")
        .def(
            "set_max_strings", [](SelectedCI& self, int strings) { self.solver.set_max_strings(strings); },
            nb::arg("max_strings"), "Set the string capacity per spin (1 to 4096, 512).")
        .def_prop_ro("select_cutoff", [](const SelectedCI& self) { return self.solver.select_cutoff(); })
        .def_prop_ro("ci_coeff_cutoff", [](const SelectedCI& self) { return self.solver.ci_coeff_cutoff(); })
        .def_prop_ro("tol", [](const SelectedCI& self) { return self.solver.tol(); })
        .def_prop_ro("start_tol", [](const SelectedCI& self) { return self.solver.start_tol(); })
        .def_prop_ro("tol_decay_rate", [](const SelectedCI& self) { return self.solver.tol_decay_rate(); })
        .def_prop_ro("level_shift", [](const SelectedCI& self) { return self.solver.level_shift(); })
        .def_prop_ro("max_space", [](const SelectedCI& self) { return self.solver.max_space(); })
        .def_prop_ro("max_iter", [](const SelectedCI& self) { return self.solver.max_iter(); })
        .def_prop_ro("max_strings", [](const SelectedCI& self) { return self.solver.max_strings(); })
        .def("calc_energy", &SelectedCI::run<>, nb::arg("frame"),
             "Run fresh RHF and adaptive CI. Return a SelectedCIResult and "
             "publish the total in Frame units.");

    using ATV::cpu::scf::DirectRPAResult;
    nb::class_<DirectRPAResult>(m, "DirectRPAResult",
                                "Read-only correlation energy, total energy, singlet A trace and "
                                "complete ascending singlet spectrum, all in Hartree.")
        .def_ro("e_corr", &DirectRPAResult::e_corr)
        .def_ro("e_tot", &DirectRPAResult::e_tot)
        .def_ro("tr_A", &DirectRPAResult::tr_A)
        .def_ro("omega_ha", &DirectRPAResult::omega_ha);

    struct DirectResponse
    {
        MethodHandle<RHF>& rhf;
    };
    nb::class_<DirectResponse>(m, "DirectRPA", "Retain a closed-shell RHF reference for exact Coulomb direct RPA.")
        .def(nb::init<MethodHandle<RHF>&>(), nb::arg("rhf"), nb::keep_alive<1, 2>())
        .def(
            "run",
            [](const DirectResponse& self) {
                if (!self.rhf.completed)
                    throw std::runtime_error("DirectRPA::run requires a completed RHF solve");
                return ATV::cpu::scf::DirectRPA<RHF>{self.rhf.method}.run();
            },
            nb::call_guard<nb::gil_scoped_release>(),
            "Return DirectRPAResult without changing the Frame. The latest "
            "rhf.calc_energy(frame) must have completed and converged.");

    struct GW
    {
        const bool& completed;
        ATV::cpu::scf::G0W0<RHF> solver;

        GW(const MethodHandle<RHF>& rhf, bool linearized) : completed(rhf.completed), solver(rhf.method, linearized) {}

        void require_result() const
        {
            if (!completed)
                throw std::runtime_error("G0W0: no SCF result — call calc_energy(frame) first");
        }
    };
    using ATV::cpu::scf::G0W0Result;
    nb::class_<G0W0Result>(m, "G0W0Result",
                           "RHF and quasiparticle spectra in MO order (Hartree). Gap, IP "
                           "(-HOMO) and EA (+LUMO) are in eV. Check converged before use.")
        .def_ro("qp_energy_ha", &G0W0Result::qp_energy_ha)
        .def_ro("mf_energy_ha", &G0W0Result::mf_energy_ha)
        .def_ro("z_factors", &G0W0Result::z_factors,
                "Dimensionless Z at RHF energies in MO order, or None for nonlinear roots.")
        .def_ro("n_occ", &G0W0Result::n_occ)
        .def_ro("converged", &G0W0Result::converged)
        .def_ro("gap_ev", &G0W0Result::gap_ev)
        .def_ro("ip_ev", &G0W0Result::ip_ev)
        .def_ro("ea_ev", &G0W0Result::ea_ev);
    using ATV::cpu::scf::BSEResult;
    nb::class_<BSEResult>(m, "BSEResult", "Singlet BSE spectrum with length-gauge transition properties.")
        .def_ro("tda", &BSEResult::tda)
        .def_ro("channel", &BSEResult::channel)
        .def_ro("gw", &BSEResult::gw, "Spectral G0W0 result used for the gaps and static screening.")
        .def_prop_ro(
            "energy_ev", [](const BSEResult& r) { return to_vector_array(r.energy_ev); }, nb::rv_policy::move,
            "Ascending excitation energies in eV.")
        .def_prop_ro(
            "oscillator_strength", [](const BSEResult& r) { return to_vector_array(r.oscillator_strength); },
            nb::rv_policy::move, "Dimensionless oscillator strengths in energy order.")
        .def_prop_ro(
            "transition_dipole_au",
            [](const BSEResult& r) {
                const auto& mu = r.transition_dipole_au;
                return to_matrix_array({mu.data(), mu.size()}, r.energy_ev.size(), 3);
            },
            nb::rv_policy::move, "Cartesian moments in e Bohr, shape (n_states, 3), arbitrary sign per state.");
    struct BSE
    {
        const MethodHandle<RHF>& rhf;
    };
    nb::class_<BSE>(
        m, "BSE",
        "Static singlet BSE on a retained RHF reference with integer Aufbau occupations after calc_energy(frame).")
        .def(nb::init<const MethodHandle<RHF>&>(), nb::arg("rhf"), nb::keep_alive<1, 2>())
        .def(
            "solve",
            [](const BSE& self, int n_states, bool tda) {
                if (!self.rhf.completed)
                    throw std::runtime_error("BSE: no SCF result — call calc_energy(frame) first");
                return ATV::cpu::scf::BSE<RHF>{self.rhf.method}.solve(n_states, tda);
            },
            nb::arg("n_states") = 1, nb::arg("tda") = false, nb::call_guard<nb::gil_scoped_release>(),
            "Return the lowest n_states singlets with spectral G0W0 and exact static screening. "
            "Use tda=True to omit de-excitations.");

    nb::class_<GW>(m, "G0W0", "Spectral or contour-deformation G0W0 on a closed-shell RHF reference.")
        .def(nb::init<MethodHandle<RHF>&, bool>(), nb::arg("rhf"), nb::arg("linearized") = false,
             nb::keep_alive<1, 2>())
        .def_prop_ro("linearized", [](const GW& self) { return self.solver.linearized(); })
        .def_prop_ro("nw", [](const GW& self) { return self.solver.nw(); })
        .def_prop_ro("eta_ha", [](const GW& self) { return self.solver.eta_ha(); })
        .def(
            "set_contour", [](GW& self, int nw, double eta_ha) { self.solver.set_contour(nw, eta_ha); }, nb::arg("nw"),
            nb::arg("eta_ha"),
            "Set the positive Legendre node count and finite positive broadening (Hartree) for contour solves.")
        .def(
            "solve_cd",
            [](const GW& self, const std::vector<int>& orbitals) {
                self.require_result();
                const auto solver = self.solver;
                const nb::gil_scoped_release release;
                return solver.solve_cd(orbitals);
            },
            nb::arg("orbitals"),
            "Return nonlinear contour-deformation energies (Hartree) in requested zero-based MO order. "
            "Requires converged unfitted molecular RHF. Configure nw and eta_ha with set_contour. "
            "Raises RuntimeError for an unconverged root.")
        .def(
            "run",
            [](const GW& self) {
                self.require_result();
                return self.solver.run();
            },
            nb::call_guard<nb::gil_scoped_release>(),
            "Reuse the converged RHF determinant without changing the Frame. "
            "Solve for the strongest root by default. With linearized=True, expand at each RHF "
            "energy (broadening 1e-8 Hartree) and return Z factors. A Z denominator within "
            "machine epsilon of zero or a nonfinite linearization raises RuntimeError.");

    using ATV::cpu::scf::GF2Result;
    using GF2 = ReferenceRun<ATV::cpu::scf::GF2<RHF>, MethodHandle<RHF>>;
    nb::class_<GF2Result>(m, "GF2Result",
                          "One-shot Dyson poles, MO energies and correlation and total energies in Hartree. "
                          "IP (-HOMO), addition energy (+LUMO) and gap in eV. electron_count_error is "
                          "the target minus the integrated removal weight in electrons. "
                          "converged requires an absolute count error below 1e-6 electrons.")
        .def_ro("mf_energy_ha", &GF2Result::mf_energy_ha)
        .def_ro("qp_energy_ha", &GF2Result::qp_energy_ha)
        .def_ro("pole_energy_ha", &GF2Result::pole_energy_ha)
        .def_ro("n_occ", &GF2Result::n_occ)
        .def_ro("ip_ev", &GF2Result::ip_ev)
        .def_ro("ea_ev", &GF2Result::ea_ev)
        .def_ro("gap_ev", &GF2Result::gap_ev)
        .def_ro("e_corr", &GF2Result::e_corr)
        .def_ro("e_tot", &GF2Result::e_tot)
        .def_ro("electron_count_error", &GF2Result::electron_count_error)
        .def_ro("converged", &GF2Result::converged);
    nb::class_<GF2>(m, "GF2", "One-shot uncompressed second-order Green's function on closed-shell RHF.")
        .def(nb::init<MethodHandle<RHF>&>(), nb::arg("rhf"), nb::keep_alive<1, 2>())
        .def(
            "solve",
            [](const GF2& self) {
                if (!self.reference.completed)
                    throw std::runtime_error("GF2::solve requires a completed RHF solve");
                nb::gil_scoped_release release;
                return self.solver.solve();
            },
            "Reuse the latest converged RHF determinant without changing the Frame. "
            "A failed Dyson eigensolve raises RuntimeError. Return all poles, including "
            "satellites, even when the electron count misses tolerance.");

    nb::class_<MethodHandle<UHF>, ATV::cpu::DriverNode> uhf(
        m, "UHF",
        "Unrestricted Hartree-Fock (UHF): the same exact-exchange mean-field "
        "model as RHF, but the spin-up (alpha) and spin-down (beta) electrons "
        "get independent spatial orbitals. That freedom is what an open-shell "
        "system needs — one with unpaired electrons, such as a radical or a "
        "singly ionized molecule — because there the two spin channels really "
        "do see different fields.");
    uhf.def(
           "__init__",
           [](MethodHandle<UHF>* self, const std::string& basis, int n_alpha, int n_beta, int charge, double tol,
              int max_iter, bool x2c) {
               new (self) MethodHandle<UHF>(basis_from_name(basis), n_alpha, n_beta, charge, tol, max_iter);
               self->method.set_x2c(x2c);
           },
           nb::arg("basis"), nb::arg("n_alpha"), nb::arg("n_beta"), nb::arg("charge") = 0, nb::arg("tol") = 1.0e-8,
           nb::arg("max_iter") = 100, nb::arg("x2c") = false,
           "Construct with basis-set name, the spin-up (alpha) and spin-down "
           "(beta) electron counts, molecular charge [e], SCF tolerance on "
           "the energy change per iteration [Hartree] and the iteration cap. "
           "Set x2c=True for contracted spin-free X2C-1e energies and analytic "
           "forces on all-electron systems. "
           "n_alpha - n_beta = 2 M_s, with either sign allowed. "
           "n_alpha + n_beta must equal N_e = sum(Z - N_core) - charge. "
           "An occupation mismatch raises ValueError at calc_energy(frame) "
           "or calc_forces(frame). An unknown basis name raises ValueError here.")
        .def_prop_ro(
            "x2c", [](const MethodHandle<UHF>& self) { return self.method.x2c(); },
            "Whether both spin channels use the spin-free X2C-1e core Hamiltonian.")
        .def_prop_ro(
            "n_alpha", [](const MethodHandle<UHF>& self) { return self.method.n_alpha(); },
            "Spin-up electron count fixed at construction (read-only).")
        .def_prop_ro(
            "n_beta", [](const MethodHandle<UHF>& self) { return self.method.n_beta(); },
            "Spin-down electron count fixed at construction (read-only).");
    uhf.def(
        "set_lowdin", [](MethodHandle<UHF>& self, bool enabled) { self.options.delta_scf_lowdin = enabled; },
        nb::arg("enabled") = true,
        "Whether delta_scf also returns the excited-state Löwdin charge and spin "
        "(default False).");
    bind_single_point(uhf);
    bind_orbital_projection(m, rhf, uhf);
    bind_rt_td<ATV::cpu::scf::RTTDHF, MethodHandle<RHF>, nullptr, MethodHandle<UHF>>(m, "RTTDHF");
    bind_molecular_grid(uhf);
    bind_rhf_polarizability(uhf, [](UHF& method, ATV::cpu::Frame& work) {
        method.calc_energy(work);
        return ATV::cpu::scf::Polarizability<UHF>{method}.run();
    });
    bind_npa<ATV::cpu::scf::NPA>(uhf);

    using UHFHessian = ScfHessian<UHF>;
    nb::class_<UHFHessian>(
        m, "UHFHessian",
        "Analytic nuclear Hessian for Cartesian or spherical all-electron AOs. Keeps the UHF reference alive. "
        "Each spin channel (alpha and beta) needs at least one occupied and one virtual orbital.")
        .def(nb::init<MethodHandle<UHF>&>(), nb::arg("uhf"), nb::keep_alive<1, 2>())
        .def(
            "run", [](const UHFHessian& self, const nb::object& frame) { return self.run(frame, false); },
            nb::arg("frame"),
            "Run fresh UHF and nuclear UCPHF. Return an independent float64 "
            "(3N, 3N) array in eV/Å², atom-major xyz order. Write the UHF "
            "energy to frame.meta['energy'] in the Frame units. Forces are unchanged. "
            "RuntimeError on SCF or response failure, coupled residual norm above "
            "1e-12 * max(1, norm(rhs)), nonfinite results or raw asymmetry above 1e-6 Ha/Bohr².");

    using ATV::cpu::scf::ADC3Result;
    using Uadc = ATV::cpu::scf::ADC<UHF>;
    nb::class_<ADC3Result>(m, "ADC3Result", "Neutral spin-conserving ADC(3) spectrum.")
        .def_ro("energy_ev", &ADC3Result::energy_ev, "Signed excitation energies in ascending order, in eV.")
        .def_ro("residual_norm_ha", &ADC3Result::residual_norm_ha, "Full residual norms in Hartree.");
    using ATV::cpu::scf::UIPADC3Result;
    nb::class_<UIPADC3Result>(m, "UIPADC3Result",
                              "Signed IP-ADC(3) energies and spin labels in ascending energy order.")
        .def_prop_ro(
            "energy_ev", [](const UIPADC3Result& r) { return to_vector_array(r.energy_ev); }, nb::rv_policy::move,
            "E(N-1) - E(N) in eV.")
        .def_ro("removed_spin", &UIPADC3Result::removed_spin, "Removed electron spin, alpha or beta.")
        .def_prop_ro(
            "residual_norm_ha", [](const UIPADC3Result& r) { return to_vector_array(r.residual_norm_ha); },
            nb::rv_policy::move, "Normalized eigenpair residuals in Hartree.");
    const auto init_uadc = [](Uadc* self, const MethodHandle<UHF>& mf) { new (self) Uadc(mf.method); };
    nb::class_<Uadc>(m, "UADC3", "Neutral ADC(3), IP-ADC(2) and IP-ADC(3) on canonical UHF.")
        .def("__init__", init_uadc, nb::arg("mf"), nb::keep_alive<1, 2>())
        .def("__init__", init_uadc, nb::arg("uhf"), nb::keep_alive<1, 2>())
        .def("cvs_ip_adc2", &Uadc::cvs_ip_adc2, nb::arg("n_core").none(), nb::arg("n_states") = 1,
             nb::call_guard<nb::gil_scoped_release>(),
             "Select n_core lowest occupied orbitals per spin or None for all. Return ascending roots "
             "of both spin sectors in eV and all-electron MP2 correlation in Hartree.")
        .def("ip_adc3", &Uadc::ip_adc3, nb::arg("n_states") = 1, nb::call_guard<nb::gil_scoped_release>(),
             "Lowest signed IP-ADC(3) roots across both spins. Repeat calc_energy(frame) after changing UHF settings.")
        .def("solve", &Uadc::solve, nb::arg("n_states") = 1, nb::call_guard<nb::gil_scoped_release>(),
             "Return the lowest signed roots at fixed spin projection with residual norms at most 1e-9 Ha.");

    using UHFStability = ATV::cpu::scf::Stability<UHF>;
    using ATV::cpu::scf::UHFStabilityResult;
    nb::class_<UHFStabilityResult>(m, "UHFStabilityResult",
                                   "Lowest curvatures in Hartree. A minimum below -1e-5 Ha is unstable.")
        .def_ro("internal_eigenvalue", &UHFStabilityResult::internal_eigenvalue)
        .def_ro("real_to_complex_eigenvalue", &UHFStabilityResult::real_to_complex_eigenvalue)
        .def_ro("uhf_to_ghf_eigenvalue", &UHFStabilityResult::uhf_to_ghf_eigenvalue)
        .def_prop_ro("internal_stable", &UHFStabilityResult::internal_stable)
        .def_prop_ro("real_to_complex_stable", &UHFStabilityResult::real_to_complex_stable)
        .def_prop_ro("uhf_to_ghf_stable", &UHFStabilityResult::uhf_to_ghf_stable);
    nb::class_<UHFStability>(m, "UHFStability", "Orbital stability of a real, integer-occupied UHF determinant.")
        .def(
            "__init__", [](UHFStability* self, const MethodHandle<UHF>& mf) { new (self) UHFStability(mf.method); },
            nb::arg("mf"), nb::keep_alive<1, 2>())
        .def("run", &UHFStability::run, nb::call_guard<nb::gil_scoped_release>(),
             "Diagnose real, complex and spin-mixing rotations of the latest converged UHF reference.");

    using UBSE = ATV::cpu::scf::BSE<UHF>;
    using ATV::cpu::scf::UBSEResult;
    nb::class_<UBSEResult>(m, "UBSEResult", "Spin-conserving excitations and spectral G0W0 poles.")
        .def_ro("tda", &UBSEResult::tda)
        .def_prop_ro(
            "energy_ev", [](const UBSEResult& r) { return to_vector_array(r.energy_ev); }, nb::rv_policy::move,
            "Ascending excitation energies in eV.")
        .def_prop_ro(
            "qp_energy_ha",
            [](const UBSEResult& r) {
                const auto& qp = r.qp_energy_ha;
                return to_matrix_array({qp.data(), qp.size()}, 2, qp.shape(1));
            },
            nb::rv_policy::move, "Quasiparticle energies in Hartree, alpha and beta rows in original orbital order.");
    nb::class_<UBSE>(m, "UBSE", "Spin-conserving BSE on converged exact UHF with def2-universal-jkfit screening.")
        .def(
            "__init__", [](UBSE* self, const MethodHandle<UHF>& mf) { new (self) UBSE(mf.method); }, nb::arg("mf"),
            nb::keep_alive<1, 2>())
        .def("solve", &UBSE::solve, nb::arg("n_states"), nb::arg("tda") = false,
             nb::call_guard<nb::gil_scoped_release>(),
             "Return the lowest n_states roots. Repeat mf.calc_energy(frame) after changing UHF stage settings. "
             "Set tda=True to omit de-excitations.");

    using UHFTDA = ATV::cpu::scf::TDA<UHF>;
    nb::class_<UHFTDA>(m, "UHFTDA",
                       "Spin-conserving CIS on a retained UHF reference. Run "
                       "mf.calc_energy(frame) "
                       "before requesting roots.")
        .def(
            "__init__", [](UHFTDA* self, const MethodHandle<UHF>& mf) { new (self) UHFTDA(mf.method); }, nb::arg("mf"),
            nb::keep_alive<1, 2>())
        .def("solve", &UHFTDA::solve, nb::arg("n_states"), nb::call_guard<nb::gil_scoped_release>(),
             "Return the lowest n_states roots above 0.001 Ha as an "
             "ExcitedStatesResult. Dense limit of 512 singles across both "
             "spins.");

    using ATV::cpu::scf::CCSDDensityResult;
    nb::class_<CCSDDensityResult>(m, "CCSDDensityResult", "Fixed-orbital CCSD densities and energies in Hartree.")
        .def_ro("e_tot", &CCSDDensityResult::e_tot)
        .def_ro("e_corr", &CCSDDensityResult::e_corr)
        .def_ro("t_residual", &CCSDDensityResult::t_residual, "Packed norm of the final unmixed T increment.")
        .def_ro("lambda_residual", &CCSDDensityResult::lambda_residual,
                "Packed norm of the final unmixed Lambda increment.")
        .def_prop_ro(
            "rdm1",
            [](const CCSDDensityResult& r) {
                const auto n = r.rdm1.shape(0);
                return to_matrix_array({r.rdm1.data(), r.rdm1.size()}, n, n);
            },
            nb::rv_policy::move, "Owned spin-summed AO density D[p,q], including frozen electrons.")
        .def_prop_ro(
            "rdm2",
            [](const CCSDDensityResult& r) {
                const auto n = r.rdm1.shape(0);
                if (r.rdm2.shape() != std::array<std::size_t, 4>{n, n, n, n})
                    throw std::invalid_argument("Inconsistent two-body density dimensions");
                using Array = nb::ndarray<nb::numpy, double, nb::ndim<4>>;
                return to_owned_array<Array, double>({r.rdm2.data(), r.rdm2.size()}, {n, n, n, n});
            },
            nb::rv_policy::move, "Owned spin-summed AO pair density in chemist order (pq|rs).");
    using SfTDA = ATV::cpu::scf::SfTDA<UHF>;
    nb::class_<SfTDA>(m, "SfTDA", "Majority-to-minority spin-flip CIS on a retained, converged UHF reference.")
        .def(
            "__init__", [](SfTDA* self, const MethodHandle<UHF>& mf) { new (self) SfTDA(mf.method); }, nb::arg("mf"),
            nb::keep_alive<1, 2>())
        .def("solve", &SfTDA::solve, nb::arg("n_states"), nb::call_guard<nb::gil_scoped_release>(),
             "Return the lowest signed energies in eV, including zero. Above 512 forward singles use block Davidson.");

    using SfTDHF = ATV::cpu::scf::SfTDHF<UHF>;
    nb::class_<SfTDHF>(m, "SfTDHF",
                       "Spin-flip response with reverse amplitudes on a retained, converged UHF reference.")
        .def(
            "__init__", [](SfTDHF* self, const MethodHandle<UHF>& mf) { new (self) SfTDHF(mf.method); }, nb::arg("mf"),
            nb::keep_alive<1, 2>())
        .def("solve", &SfTDHF::solve, nb::arg("n_states"), nb::call_guard<nb::gil_scoped_release>(),
             "Return positive, real, positive-norm forward poles in eV. Above 256 forward singles use block Davidson.");

    using ATV::cpu::scf::CCSDResult;
    using Uccsd = ATV::cpu::scf::CCSD<UHF>;
    nb::class_<CCSDResult>(m, "CCSDResult", "CCSD energies in Hartree.")
        .def_ro("e_corr", &CCSDResult::e_corr)
        .def_ro("e_tot", &CCSDResult::e_tot)
        .def_ro("iterations", &CCSDResult::iterations)
        .def_ro("converged", &CCSDResult::converged);
    using ATV::cpu::scf::EOMEACCSDResult;
    nb::class_<EOMEACCSDResult>(m, "EOMEACCSDResult")
        .def_ro("energy_ev", &EOMEACCSDResult::energy_ev)
        .def_ro("residual_norm_ha", &EOMEACCSDResult::residual_norm_ha)
        .def_ro("e_corr_ha", &EOMEACCSDResult::e_corr_ha)
        .def_ro("e_ccsd_ha", &EOMEACCSDResult::e_ccsd_ha)
        .def_ro("ccsd_iterations", &EOMEACCSDResult::ccsd_iterations)
        .def_ro("converged", &EOMEACCSDResult::converged);
    using ATV::cpu::scf::EOMEECCSDResult;
    nb::class_<EOMEECCSDResult>(
        m, "EOMEECCSDResult", "Singlet excitations in eV, neutral energies and normalized right residuals in Hartree.")
        .def_ro("energy_ev", &EOMEECCSDResult::energy_ev)
        .def_ro("residual_norm_ha", &EOMEECCSDResult::residual_norm_ha)
        .def_ro("e_corr_ha", &EOMEECCSDResult::e_corr_ha)
        .def_ro("e_ccsd_ha", &EOMEECCSDResult::e_ccsd_ha)
        .def_ro("ccsd_iterations", &EOMEECCSDResult::ccsd_iterations)
        .def_ro("converged", &EOMEECCSDResult::converged);
    using ATV::cpu::scf::CCSDTResult;
    nb::class_<CCSDTResult>(m, "CCSDTResult", "Restricted CCSD(T) energies in Hartree.")
        .def_ro("e_t", &CCSDTResult::e_t)
        .def_ro("e_corr_ccsd", &CCSDTResult::e_corr_ccsd)
        .def_ro("e_corr", &CCSDTResult::e_corr)
        .def_ro("e_tot", &CCSDTResult::e_tot)
        .def_ro("iterations", &CCSDTResult::iterations)
        .def_ro("converged", &CCSDTResult::converged);
    using ATV::cpu::scf::EOMIPCCSDResult;
    nb::class_<EOMIPCCSDResult>(m, "EOMIPCCSDResult")
        .def_ro("energy_ev", &EOMIPCCSDResult::energy_ev)
        .def_ro("residual_norm_ha", &EOMIPCCSDResult::residual_norm_ha)
        .def_ro("e_corr_ha", &EOMIPCCSDResult::e_corr_ha)
        .def_ro("e_ccsd_ha", &EOMIPCCSDResult::e_ccsd_ha)
        .def_ro("ccsd_iterations", &EOMIPCCSDResult::ccsd_iterations)
        .def_ro("converged", &EOMIPCCSDResult::converged);
    using RestrictedCCSD = ReferenceRun<ATV::cpu::scf::CCSD<RHF>, MethodHandle<RHF>>;
    nb::class_<RestrictedCCSD> ccsd(m, "CCSD", "Closed-shell CCSD.");
    bind_amplitude_iteration(ccsd);
    ccsd.def(nb::init<MethodHandle<RHF>&>(), nb::arg("rhf"), nb::keep_alive<1, 2>())
        .def(
            "set_pno_threshold",
            [](RestrictedCCSD& self, std::optional<double> threshold) { self.solver.set_pno_threshold(threshold); },
            nb::arg("threshold").none(),
            "Select fixed MP2 pair domains for molecular RHF energies. Zero retains all virtuals, None restores "
            "canonical CCSD.")
        .def_prop_ro("pno_threshold", [](const RestrictedCCSD& self) { return self.solver.pno_threshold(); })
        .def_prop_ro(
            "pno_ranks", [](const RestrictedCCSD& self) { return self.solver.pno_ranks(); },
            "Retained ranks by lower triangular occupied pair, excluding frozen orbitals.")
        .def_prop_ro(
            "pno_first_residual", [](const RestrictedCCSD& self) { return self.solver.pno_first_residual(); },
            "Initial maxima of absolute singles and projected doubles residuals in Hartree.")
        .def_prop_ro(
            "pno_residual", [](const RestrictedCCSD& self) { return self.solver.pno_residual(); },
            "Final maxima of absolute singles and projected doubles residuals in Hartree.")
        .def(
            "set_frozen", [](RestrictedCCSD& self, int frozen) { self.solver.set_frozen(frozen); }, nb::arg("frozen"),
            "Exclude the lowest occupied orbitals from the correlation (>= 0, 0). EOM needs 0.")
        .def_prop_ro("frozen", [](const RestrictedCCSD& self) { return self.solver.frozen(); })
        .def(
            "calc_density",
            [](RestrictedCCSD& self, const nb::object& frame) {
                return self.invoke(frame, [&](auto& work) { return self.solver.calc_density(work); });
            },
            nb::arg("frame"),
            "Solve restricted CCSD and Lambda at fixed molecular RHF orbitals. Return both full AO densities "
            "and energies in Ha. Publish the total in Frame units only on success. Requires quartic storage "
            "and disabled pair domains (set_pno_threshold(None)).")
        .def(
            "calc_forces",
            [](RestrictedCCSD& self, const nb::object& frame, bool triples) {
                auto result = self.invoke(frame, [&](auto& work) { return self.solver.calc_forces(work, triples); });
                return to_force_array(std::span<const double>(result.forces.data(), result.forces.size()));
            },
            nb::arg("frame"), nb::kw_only(), nb::arg("triples") = false,
            "Return N by 3 forces in eV/Å and publish energy and forces in Frame units. "
            "Default CCSD uses central differences. triples=True gives analytic CCSD(T) forces "
            "for isolated canonical all-electron Cartesian RHF with exact integrals.")
        .def(
            "ccsd_t",
            [](RestrictedCCSD& self, const nb::object& frame) {
                return self.invoke(frame, [&](auto& work) { return self.solver.ccsd_t(work); });
            },
            nb::arg("frame"),
            "Run fresh RHF and CCSD(T), publish the corrected Frame energy and "
            "return energies in Hartree.")
        .def("converged", [](const RestrictedCCSD& self) { return self.solver.converged(); })
        .def(
            "eom_ee_ccsd",
            [](RestrictedCCSD& self, const nb::object& frame, int states) {
                return self.invoke(frame, [&](auto& work) { return self.solver.eom_ee_ccsd(work, states); });
            },
            nb::arg("frame"), nb::arg("n_states") = 1,
            "Run molecular all-electron RHF and CCSD with exact integrals. Return the lowest real singlet "
            "excitations in eV with right residuals <= 1e-9 Ha. Publish the neutral CCSD total in Frame units "
            "only on success.")
        .def(
            "eom_ea_ccsd",
            [](RestrictedCCSD& self, const nb::object& frame, int states) {
                return self.invoke(frame, [&](auto& work) { return self.solver.eom_ea_ccsd(work, states); });
            },
            nb::arg("frame"), nb::arg("n_states") = 1,
            "Return the lowest spatial E(N+1) - E(N) roots in eV and right "
            "residuals in Hartree. Publish the neutral total in Frame units.")
        .def(
            "eom_ip_ccsd",
            [](RestrictedCCSD& self, const nb::object& frame, int states) {
                return self.invoke(frame, [&](auto& work) { return self.solver.eom_ip_ccsd(work, states); });
            },
            nb::arg("frame"), nb::arg("n_states") = 1,
            "Return the lowest spatial E(N-1) - E(N) roots in eV and right "
            "residuals in Hartree. Publish the neutral total in Frame units.")
        .def(
            "cvs_eom_ip_ccsd",
            [](RestrictedCCSD& self, const nb::object& frame, int core, int states) {
                return self.invoke(frame, [&](auto& work) { return self.solver.cvs_eom_ip_ccsd(work, core, states); });
            },
            nb::arg("frame"), nb::arg("n_core"), nb::arg("n_states") = 1,
            "Ionize from the lowest n_core occupied orbitals. Return spatial "
            "roots in eV and projected right residuals in Hartree.")
        .def("calc_energy", &RestrictedCCSD::run<>, nb::arg("frame"),
             "Run fresh RHF and CCSD. Return CCSDResult in Hartree and publish "
             "the total in Frame units.");
    bind_uccsd<Uccsd, MethodHandle<UHF>>(m, "UCCSD");

    using ATV::cpu::scf::DeltaScfResult;
    using ATV::cpu::scf::MomStyle;
    nb::enum_<MomStyle>(m, "MomStyle").value("IMOM", MomStyle::IMOM).value("MOM", MomStyle::MOM);
    nb::class_<DeltaScfResult>(m, "DeltaScfResult", nb::dynamic_attr(),
                               "Ground and excited energies [Ha], gap [eV], excited convergence and "
                               "iteration counts. UKS reports particle and hole projections. UHF "
                               "adds lowdin_charge and lowdin_spin arrays or None.")
        .def_ro("e_ground", &DeltaScfResult::e_ground)
        .def_ro("e_excited", &DeltaScfResult::e_excited)
        .def_ro("delta_e_ev", &DeltaScfResult::delta_e_ev)
        .def_ro("converged", &DeltaScfResult::converged)
        .def_ro("ground_iterations", &DeltaScfResult::ground_iterations)
        .def_ro("particle_character", &DeltaScfResult::particle_character)
        .def_ro("hole_character", &DeltaScfResult::hole_character)
        .def_ro("iterations", &DeltaScfResult::iterations);
    uhf.def(
        "delta_scf",
        [](MethodHandle<UHF>& self, const nb::object& frame, int from, int to, const nb::object& style,
           std::optional<bool> request_lowdin) {
            self.completed = false;
            const bool lowdin = request_lowdin.value_or(self.options.delta_scf_lowdin);
            MomStyle selection{};
            if (nb::isinstance<nb::str>(style))
            {
                const auto name = nb::cast<std::string>(style);
                if (name == "imom")
                {
                    selection = MomStyle::IMOM;
                }
                else if (name == "mom")
                {
                    selection = MomStyle::MOM;
                }
                else
                {
                    throw std::invalid_argument("style must be 'imom' or 'mom'");
                }
            }
            else
            {
                selection = nb::cast<MomStyle>(style);
            }
            auto fref = borrow_molpy_frame(frame);
            auto work = ATV::cpu::from_molpy(*fref);
            DeltaScfResult result;
            std::vector<double> charge;
            std::vector<double> spin;
            {
                nb::gil_scoped_release release;
                result = self.method.delta_scf(work, from, to, selection);
                if (!(result.e_excited > result.e_ground))
                    throw std::runtime_error("UHF.delta_scf: excited root collapsed");
            }
            self.mark_completed();
            if (lowdin)
            {
                const auto analysis =
                    std::make_shared<ATV::cpu::internal::LowdinAnalysis>(self.method.result_handle(), self.solved_ecp);
                self.lowdin = analysis;
                nb::gil_scoped_release release;
                charge = analysis->charge(work);
                spin = analysis->spin(work);
            }
            auto out = nb::cast(result);
            out.attr("lowdin_charge") = lowdin ? nb::cast(to_vector_array(charge)) : nb::none();
            out.attr("lowdin_spin") = lowdin ? nb::cast(to_vector_array(spin)) : nb::none();
            ATV::cpu::to_molpy(work, *fref);
            return out;
        },
        nb::arg("frame"), nb::arg("from_mo"), nb::arg("to_mo"), nb::arg("style") = "imom", nb::kw_only(),
        nb::arg("lowdin") = nb::none(),
        "Promote one alpha electron (zero-based occupied to virtual MO). "
        "Use 'imom' for a frozen reference or 'mom' to update it each cycle. "
        "Each call starts a fresh ground-state solve. ECP charges use the "
        "valence nuclear charge. "
        "Return DeltaScfResult and publish the excited energy on success. "
        "lowdin=None uses the set_lowdin setting (off by default). "
        "An explicit bool overrides it for this call only. "
        "lowdin=True adds normalized excited-state charges in frame units and "
        "alpha minus beta electron counts per atom. Invalid promotions raise "
        "ValueError. Failed convergence or root collapse raises RuntimeError.");

    using ATV::cpu::scf::ROHF;
    nb::class_<MethodHandle<ROHF>, ATV::cpu::DriverNode> rohf(
        m, "ROHF", "Restricted open-shell Hartree-Fock, Guest-Saunders convention.");
    rohf.def(
            "__init__",
            [](MethodHandle<ROHF>* self, const std::string& basis, int n_alpha, int n_beta, int charge, double tol,
               int max_iter) {
                new (self) MethodHandle<ROHF>(basis_from_name(basis), n_alpha, n_beta, charge);
                self->method.set_convergence(tol);
                self->method.set_max_iter(max_iter);
            },
            nb::arg("basis"), nb::arg("n_alpha"), nb::arg("n_beta"), nb::arg("charge") = 0, nb::arg("tol") = 1e-10,
            nb::arg("max_iter") = 200)
        .def_prop_ro("n_alpha", [](const MethodHandle<ROHF>& self) { return self.method.n_alpha(); })
        .def_prop_ro("n_beta", [](const MethodHandle<ROHF>& self) { return self.method.n_beta(); });
    bind_single_point(rohf);
    bind_molecular_grid(rohf);

    using ROHFStability = ATV::cpu::scf::Stability<ROHF>;
    using ATV::cpu::scf::ROHFStabilityResult;
    nb::class_<ROHFStabilityResult>(m, "ROHFStabilityResult", "Lowest real internal ROHF curvature in Hartree.")
        .def_ro("internal_eigenvalue", &ROHFStabilityResult::internal_eigenvalue)
        .def_prop_ro("internal_stable", &ROHFStabilityResult::internal_stable);
    nb::class_<ROHFStability>(m, "ROHFStability", "Internal stability under real shared spatial rotations.")
        .def(
            "__init__", [](ROHFStability* self, const MethodHandle<ROHF>& mf) { new (self) ROHFStability(mf.method); },
            nb::arg("rohf"), nb::keep_alive<1, 2>())
        .def("run", &ROHFStability::run, nb::call_guard<nb::gil_scoped_release>(),
             "Analyze the latest converged vacuum ROHF solution with exact J/K. A minimum below -1e-5 Ha is unstable.");

    auto bind_casscf = [&m]<class Ref>(const char* name) {
        using CasscfHandle = ReferenceRun<ATV::cpu::scf::CASSCF<Ref>, MethodHandle<Ref>>;
        nb::class_<CasscfHandle>(m, name,
                                 "Restricted orbital-optimized active-space energy. Keeps the reference alive.")
            .def(nb::init<MethodHandle<Ref>&, int, int>(), nb::arg("rhf"), nb::arg("ncas"), nb::arg("nelecas"),
                 nb::keep_alive<1, 2>())
            .def(nb::init<MethodHandle<Ref>&, int, int, std::vector<double>>(), nb::arg("rhf"), nb::arg("ncas"),
                 nb::arg("nelecas"), nb::arg("weights"), nb::keep_alive<1, 2>(),
                 "RHF only. Optimize a weighted average of the lowest Ms=0 roots (possibly "
                 "different spins). "
                 "Finite nonnegative weights must sum to one. Energies and packed "
                 "orbital gradient norm use Hartree.")
            .def(
                "set_convergence", [](CasscfHandle& self, double tol) { self.solver.set_convergence(tol); },
                nb::arg("tol"),
                "Set the tolerance on the orbital gradient [Hartree] (> 0). Not "
                "set, it is max(rhf.tol, 1e-8), or 1e-8 with weights.")
            .def(
                "set_max_iter", [](CasscfHandle& self, int max_iter) { self.solver.set_max_iter(max_iter); },
                nb::arg("max_iter"), "Set the macro-iteration cap (>= 1). Not set, it is 50, or 500 with weights.")
            .def_prop_ro("ncas", [](const CasscfHandle& self) { return self.solver.ncas(); })
            .def_prop_ro("nelecas", [](const CasscfHandle& self) { return self.solver.nelecas(); })
            .def_prop_ro("weights", [](const CasscfHandle& self) { return self.solver.weights(); })
            .def_prop_ro("tol", [](const CasscfHandle& self) { return self.solver.tol(); })
            .def_prop_ro("max_iter", [](const CasscfHandle& self) { return self.solver.max_iter(); })
            .def(
                "calc_forces",
                [](CasscfHandle& self, const nb::object& frame) {
                    auto result = self.invoke(frame, [&](auto& work) { return self.solver.calc_forces(work); });
                    return to_force_array(std::span<const double>(result.forces.data(), result.forces.size()));
                },
                nb::arg("frame"),
                "Stationary single-root nuclear forces (eV/Å), Cartesian RHF only. "
                "Writes energy and forces in Frame units.")
            .def("calc_energy", &CasscfHandle::template run<>, nb::arg("frame"),
                 "Solve RHF or ROHF afresh and optimize the orbitals. Write the correlated "
                 "total in Frame units and return CASSCFResult. Reference populations "
                 "refer to the new reference determinant after success. Invalid "
                 "active spaces or unconverged orbital iterations raise "
                 "ValueError.");
    };
    bind_casscf.operator()<RHF>("CASSCF");
    bind_casscf.operator()<ROHF>("_OpenCASSCF");

    bind_restricted_mp<ATV::cpu::scf::MP2<UHF>, MethodHandle<UHF>>(
        m, "UMP2", "All-electron UMP2 on UHF. J and JK reuse the fit for energies only [Hartree].", "uhf");
    using RestrictedMP = ReferenceRun<ATV::cpu::scf::MP2<RHF>, MethodHandle<RHF>>;
    using UnrestrictedMP = ReferenceRun<ATV::cpu::scf::MP2<UHF>, MethodHandle<UHF>>;
    struct MP2Hessian
    {
        explicit MP2Hessian(RestrictedMP& mp) : reference(&mp) {}
        explicit MP2Hessian(UnrestrictedMP& mp) : reference(&mp) {}
        std::variant<RestrictedMP*, UnrestrictedMP*> reference;
    };
    nb::class_<MP2Hessian>(m, "MP2Hessian",
                           "Cartesian all-electron MP2 energy Hessian on RHF or UHF. "
                           "UHF requires at least one virtual orbital per spin even when the UMP2 energy is available.")
        .def(nb::init<RestrictedMP&>(), nb::arg("mp2"), nb::keep_alive<1, 2>())
        .def(nb::init<UnrestrictedMP&>(), nb::arg("mp2"), nb::keep_alive<1, 2>())
        .def(
            "run",
            [](MP2Hessian& self, const nb::object& frame_obj) {
                const auto result = std::visit(
                    [&](auto* mp) {
                        return mp->invoke(frame_obj,
                                          [&](auto& work) { return ATV::cpu::scf::Hessian{mp->solver}.run(work); });
                    },
                    self.reference);
                const auto& h = result.hessian;
                return to_matrix_array(std::span<const double>(h.data(), h.size()), h.shape()[0], h.shape()[1]);
            },
            nb::arg("frame"),
            "Return the symmetric atom-major energy Hessian in eV/Å² and write "
            "the undisplaced total energy in Frame units.");
    bind_restricted_mp<ATV::cpu::scf::MP2<ROHF>, MethodHandle<ROHF>>(
        m, "ROMP2",
        "ROHF MP2 with diagonal doubles by default. Use set_semicanonical(True) for rotated doubles and singles.",
        "rohf");

    using ATV::cpu::scf::ComplexGHF;
    nb::class_<ComplexGHF>(m, "ComplexGHF",
                           "Direct complex spinor Hartree-Fock. Use contracted X2C-1e with spin-orbit coupling "
                           "or x2c=False for a nonrelativistic core. The full molecule is required. "
                           "Two changes below tol and a current occupied-virtual Fock norm below residual "
                           "(default sqrt(tol)) are required, both in Hartree. Energy only.")
        .def(
            "__init__",
            [](ComplexGHF* self, const std::string& basis, int charge, double tol, int max_iter, bool x2c,
               std::optional<double> residual) {
                new (self) ComplexGHF(basis_from_name(basis), charge, tol, max_iter, x2c, residual);
            },
            nb::arg("basis"), nb::arg("charge") = 0, nb::arg("tol") = 1e-10, nb::arg("max_iter") = 80,
            nb::arg("x2c") = true, nb::arg("residual") = nb::none())
        .def_prop_ro("basis", [](const ComplexGHF& method) { return ATV::cpu::scf::basis_set_name(method.basis()); })
        .def_prop_ro("charge", &ComplexGHF::charge)
        .def_prop_ro("tol", &ComplexGHF::tol)
        .def_prop_ro("residual_tol", &ComplexGHF::residual_tol)
        .def_prop_ro("max_iter", &ComplexGHF::max_iter)
        .def_prop_ro("x2c", &ComplexGHF::x2c)
        .def_prop_ro("energy", &ComplexGHF::energy, "Last total energy in Hartree.")
        .def_prop_ro("iterations", &ComplexGHF::iterations)
        .def("calc_energy", &method_energy<ComplexGHF>, nb::arg("frame"),
             "Return an EnergyResult in Hartree and write total energy in Frame units.");

    using ATV::cpu::scf::Coulomb;
    using ATV::cpu::scf::GHF;
    nb::class_<MethodHandle<GHF>, ATV::cpu::DriverNode> ghf(m, "GHF", "Real two-component generalized Hartree-Fock.");
    ghf.def(
           "__init__",
           [](MethodHandle<GHF>* self, const std::string& basis, int n_electrons, double tol, int max_iter,
              double spin_rotation) {
               new (self) MethodHandle<GHF>(basis_from_name(basis), n_electrons);
               self->method.set_convergence(tol);
               self->method.set_max_iter(max_iter);
               self->method.set_guess_spin_rotation(spin_rotation);
           },
           nb::arg("basis"), nb::arg("n_electrons"), nb::arg("tol") = 1e-10, nb::arg("max_iter") = 200,
           nb::arg("spin_rotation") = 0.2)
        .def_prop_ro("n_electrons", [](const MethodHandle<GHF>& self) { return self.method.n_electrons(); })
        .def_prop_ro(
            "guess_spin_rotation", [](const MethodHandle<GHF>& self) { return self.method.guess_spin_rotation(); },
            "Angle [rad] that mixes the two spin channels of the initial guess.")
        .def(
            "set_guess_spin_rotation",
            [](MethodHandle<GHF>& self, double angle) { self.method.set_guess_spin_rotation(angle); }, nb::arg("angle"),
            "Mix the two spin channels of the initial guess by this angle [rad].")
        .def(
            "set_coulomb",
            [](MethodHandle<GHF>& self, const std::string& kind, int order, double threshold) {
                if (kind != "direct" && kind != "cfmm")
                    throw std::invalid_argument("GHF Coulomb method must be direct or cfmm");
                self.method.set_coulomb(kind == "cfmm" ? Coulomb::CFMM : Coulomb::Direct, order, threshold);
            },
            nb::arg("kind"), nb::arg("cfmm_order") = 10, nb::arg("cfmm_threshold") = 1e-9,
            "Choose direct (default) or cfmm for spin-summed J. Exchange stays exact. "
            "The expansion order is nonnegative and the extent threshold lies in (0, 1).")
        .def_prop_ro(
            "coulomb",
            [](const MethodHandle<GHF>& self) { return self.method.coulomb() == Coulomb::CFMM ? "cfmm" : "direct"; })
        .def_prop_ro("cfmm_order", [](const MethodHandle<GHF>& self) { return self.method.cfmm_order(); })
        .def_prop_ro("cfmm_threshold", [](const MethodHandle<GHF>& self) { return self.method.cfmm_threshold(); })
        .def(
            "coulomb_matrix",
            [](const MethodHandle<GHF>& self) {
                if (!self.completed)
                    throw std::logic_error("GHF.coulomb_matrix requires a converged solve");
                const xt::xtensor<double, 2, xt::layout_type::row_major> block = self.method.coulomb_matrix();
                return to_matrix_array({block.data(), block.size()}, block.shape()[0], block.shape()[1]);
            },
            "Owned spatial J [Ha] from the physical Fock build before the last orbital update.")
        .def(
            "spin_density_block",
            [](const MethodHandle<GHF>& self, const std::string& bra, const std::string& ket) {
                if (!self.method.converged())
                    throw std::logic_error("GHF.spin_density_block requires a converged solve");
                // C++ SCF matrices are column-major; the shared numpy helper
                // expects row-major storage. Let the tensor library perform that layout copy.
                xt::xtensor<double, 2, xt::layout_type::row_major> block;
                {
                    nb::gil_scoped_release release;
                    block = self.method.determinant().spin_block(parse_spin(bra), parse_spin(ket));
                }
                return to_matrix_array(std::span<const double>(block.data(), block.size()), block.shape()[0],
                                       block.shape()[1]);
            },
            nb::arg("bra") = "alpha", nb::arg("ket") = "beta",
            "Owned AO spin-density block from the converged real spinor "
            "determinant.");
    bind_single_point(ghf);
    bind_restricted_mp<ATV::cpu::scf::MP2<GHF>, MethodHandle<GHF>>(
        m, "GMP2", "Canonical all-electron MP2 energy on real GHF spinors. No fitting or spin scaling.", "ghf",
        "GMP2 accepts only (1, 1). SCS and SOS are unsupported.");

    m.def(
        "hf_backend_info",
        [] {
            nb::dict info;
            info["backend"] = "cpu";
            info["compiler_id"] = ATV_HF_CXX_COMPILER_ID;
            info["compiler_version"] = ATV_HF_CXX_COMPILER_VERSION;
            info["compiler_executable"] = ATV_HF_CXX_COMPILER_PATH;
#ifdef __VERSION__
            info["compiler"] = __VERSION__;
#else
            info["compiler"] = ATV_HF_CXX_COMPILER_ID " " ATV_HF_CXX_COMPILER_VERSION;
#endif
            int observed = 1;
            {
                nb::gil_scoped_release release;
#pragma omp parallel
                {
#pragma omp single
                    observed = omp_get_num_threads();
                }
            }
            info["openmp"] = true;
            info["openmp_version"] = _OPENMP;
            info["openmp_threads"] = observed;
            info["openmp_max_threads"] = omp_get_max_threads();
            return info;
        },
        "Actual CPU HF compiler and OpenMP runtime configuration.");
    bind_kohn_sham(m);
#else
    (void)m;
#endif
}

#ifdef ATV_HAS_HF
namespace
{
/// The Kohn-Sham methods, their response and their embedding.
void bind_kohn_sham(nb::module_& m)
{
    using ATV::cpu::scf::DeltaScfResult;
    using ATV::cpu::scf::ExcitationChannel;
    using ATV::cpu::scf::ExcitedStatesResult;
    using ATV::cpu::scf::RHF;
    using ATV::cpu::scf::RKS;
    using ATV::cpu::scf::UHF;
    using ATV::cpu::scf::UKS;

    nb::class_<PythonXc>(
        m, "XcFunctional", nb::type_slots(ATV::python::path_gc_slots<PythonXc>()),
        "Batched semilocal XC for RKS and UKS. With ingredients='rho', callback(a, b) returns "
        "(f, va, vb). With 'rho_sigma', callback(a, b, aa, ab, bb) returns (f, va, vb, vaa, vab, vbb). "
        "Inputs are owned spin densities and gradient dot products (ab unscaled). Return the energy "
        "per volume and its first partial derivatives in atomic units as contiguous float64 NumPy vectors. "
        "At equal spin densities and gradients RKS requires va == vb and, for 'rho_sigma', vaa == vbb. "
        "UKS uses independent spin derivatives. A bound callback keeps its owner alive while the provider "
        "is reachable. Python can collect cycles through the provider, RKS or UKS.")
        .def(nb::init<nb::callable, const std::string&>(), nb::arg("callback"), nb::arg("ingredients") = "rho")
        .def_prop_ro("callback", &PythonXc::callback, "The retained Python callable.")
        .def_prop_ro("ingredients", [](const PythonXc& xc) {
            return xc.ingredients() == ATV::electronic::XcIngredients::Rho ? "rho" : "rho_sigma";
        });

    nb::class_<MethodHandle<RKS>, ATV::cpu::DriverNode> rks(
        m, "RKS", nb::type_slots(ATV::python::path_gc_slots<MethodHandle<RKS>>()),
        "Restricted Kohn-Sham (RKS) density-functional theory (DFT): the "
        "electrons are described by the orbitals of a fictitious "
        "non-interacting system chosen to reproduce the real electron "
        "density, and everything the fiction leaves out — exchange and "
        "correlation — is supplied by an exchange-correlation functional, a "
        "recipe mapping the density to an energy (named by `xc`). "
        "'Restricted' means closed shell: alpha and beta electrons share one "
        "set of spatial orbitals. With B2PLYP, energy() is the hybrid KS "
        "reference energy. Use b2plyp(frame) for the correlated total. "
        "PW92 selects LDA_C_PW correlation alone without exchange. "
        "M06-2X includes 54% exact exchange and supports analytic forces. "
        "WB97X selects the original range-separated hybrid for energies and analytic forces. "
        "WB97M omits VV10 unless set_vv10(True) selects the complete wB97M-V.");
    bind_exact_exchange(rks);
    bind_dispersion(rks);
    bind_vv10(rks);
    bind_mbd<MethodHandle<RHF>>(m);
    bind_tkatchenko_scheffler<MethodHandle<RHF>, MethodHandle<RKS>>(m);
    bind_xdm<MethodHandle<RKS>>(m);
    rks.def(
        "__init__",
        [](MethodHandle<RKS>* self, const std::string& basis, std::shared_ptr<PythonXc> xc, int charge, double tol,
           int max_iter) {
            new (self) MethodHandle<RKS>(tol, max_iter, basis_from_name(basis), std::move(xc), charge);
        },
        nb::arg("basis"), nb::arg("xc"), nb::arg("charge") = 0, nb::arg("tol") = 1.0e-9, nb::arg("max_iter") = 100,
        "Construct RKS with a shared XcFunctional. Each spin receives half the total density.");
    rks.def(
           "__init__",
           [](MethodHandle<RKS>* self, const std::string& basis, const std::string& xc, int charge, double tol,
              int max_iter) {
               new (self) MethodHandle<RKS>(basis_from_name(basis), xc_from_name(xc, XCScope::CpuMolecular), charge);
               self->method.set_convergence(tol);
               self->method.set_max_iter(max_iter);
           },
           nb::arg("basis"), nb::arg("xc"), nb::arg("charge") = 0, nb::arg("tol") = 1.0e-9, nb::arg("max_iter") = 100,
           "Construct with basis-set name, exchange-correlation functional "
           "name, molecular charge [e], SCF tolerance on the energy change "
           "per iteration [Hartree] and the iteration cap. An unknown "
           "functional or basis name raises ValueError listing the supported "
           "ones.")
        .def_prop_ro(
            "xc", [](const MethodHandle<RKS>& self) { return molecular_xc(self, XCScope::CpuMolecular); },
            "Exchange-correlation functional fixed at construction "
            "(read-only).");
    rks.def(
           "grid_electrons", [](const MethodHandle<RKS>& self) { return self.method.grid_electrons(); },
           "Electron count on the last physical XC grid [electrons].")
        .def(
            "grid_xc_energy", [](const MethodHandle<RKS>& self) { return self.method.grid_xc_energy(); },
            "Integrated semilocal XC energy without VV10 [Hartree].");
    rks.def(
        "b2plyp",
        [](MethodHandle<RKS>& self, const nb::object& frame) {
            if (self.method.xc() != ATV::cpu::xc::XCType::B2PLYP)
                throw std::invalid_argument("b2plyp requires RKS with xc='B2PLYP'");
            ReferenceRun<ATV::cpu::scf::MP2<RKS>, MethodHandle<RKS>> mp2(self);
            const double fraction = ATV::cpu::xc::hybrid_pt2_fraction(self.method.xc());
            mp2.solver.set_spin_scaling(fraction, fraction);
            return mp2.run(frame);
        },
        nb::arg("frame"),
        "Solve closed-shell B2PLYP once and return an MP2Result in Hartree. "
        "energy() retains the hybrid KS reference. e_corr is 0.27 times "
        "the sum of unscaled e_corr_os and e_corr_ss. The Frame receives "
        "e_tot in its own units. Requires xc='B2PLYP' and SCF convergence.");
    bind_single_point(rks);
    bind_molecular_grid(rks);

#if defined(ATV_HAS_HF) && defined(ATV_HAS_SEMIEMPIRICAL) && defined(ATV_HAS_POTENTIALS)
    using ATV::cpu::QmmmMechanical;
    auto mechanical = nb::borrow<nb::class_<QmmmMechanical, ATV::cpu::Component>>(m.attr("QmmmMechanical"));
    mechanical.def(
        "set_evaluator", [](QmmmMechanical& self, MethodHandle<RKS>& engine) { self.set_evaluator_ref(engine.method); },
        nb::arg("engine"), nb::keep_alive<1, 2>(), "Borrow an RKS method and retain it for the coupling lifetime.");
#endif

    using ATV::cpu::NuclearSiteEvaluator;
    using ATV::cpu::QmmmElectrostatic;
    nb::class_<NuclearSiteEvaluator>(
        m, "NuclearSiteEvaluator",
        "Bare nuclear Z times MM charge over distance, including reciprocal "
        "forces. Publishes private charges Z in e. No electrons, QM internal energy or MM self energy.")
        .def(nb::init<>());
    const auto bind_embedding = []<class Coupling>(nb::class_<Coupling, ATV::cpu::Component>& cls) {
        cls.def(nb::init<std::vector<ATV::LJTypeCoeff>, double, double>(), nb::arg("cross_lj"), nb::arg("lj_cutoff"),
                nb::arg("embed_cutoff"))
            .def(
                "set_evaluator",
                [](Coupling& self, MethodHandle<RHF>& engine) { self.set_evaluator_ref(engine.method); },
                nb::arg("engine"), nb::keep_alive<1, 2>(), "Retain an RHF engine for relaxed embedding.")
            .def(
                "set_evaluator",
                [](Coupling& self, MethodHandle<RKS>& engine) { self.set_evaluator_ref(engine.method); },
                nb::arg("engine"), nb::keep_alive<1, 2>(), "Retain an RKS engine for relaxed embedding.")
            .def(
                "set_evaluator", [](Coupling& self, NuclearSiteEvaluator& engine) { self.set_evaluator_ref(engine); },
                nb::arg("engine"), nb::keep_alive<1, 2>(), "Retain a nuclear-only cross interaction engine.")
            .def_prop_ro("link_scale", &Coupling::link_scale)
            .def("set_link_scale", &Coupling::set_link_scale, nb::arg("g"),
                 "Place each link hydrogen the fraction g (0 < g < 1) from its QM atom to its MM partner.");
    };

    nb::class_<QmmmElectrostatic, ATV::cpu::Component> electrostatic(
        m, "QmmmElectrostatic",
        "Embedded QM energy and optional shifted cross LJ for Evaluate or fixed-cell Minimize "
        "with a NeighborList that covers both cutoffs. "
        "Supply atoms.qm and zero classical charges on QM rows. Cutoffs "
        "use run lengths. A site within embed_cutoff of any real QM atom "
        "interacts once with the whole region, beside its closest real QM atom. "
        "Keep the region compact around its first atom. Cut bonds add link hydrogens "
        "along minimum-image bonds and exclude the MM partners from the field. "
        "No periodic lattice sum. Use a dedicated engine and register MM terms separately. "
        "Minimize honors atoms.fixed independently of atoms.qm and requires a local run without stress. "
        "For UHF and UKS set both spin counts on the engine for the capped QM region. "
        "The electronic site forces use the sum of both spin densities.");
    bind_embedding(electrostatic);
    electrostatic.def("last_qm_energy", &QmmmElectrostatic::last_qm_energy, "Engine energy in run units.")
        .def("last_vdw_energy", &QmmmElectrostatic::last_vdw_energy, "Cross LJ energy in run units.")
        .def("last_n_links", &QmmmElectrostatic::last_n_links, "Number of link hydrogens.")
        .def("last_force_residual", &QmmmElectrostatic::last_force_residual,
             "Frame force sum after embedding scatter, before cross LJ, in run "
             "units.");

#if defined(ATV_HAS_HF) && defined(ATV_HAS_SEMIEMPIRICAL) && defined(ATV_HAS_POTENTIALS)
    using ATV::cpu::QmmmPolarizable;
    nb::class_<QmmmPolarizable, ATV::cpu::Component> polarizable(
        m, "QmmmPolarizable",
        "Embedded QM energy, shifted cross LJ and mutually induced MM dipoles. "
        "Supply atoms.qm, zero classical QM charges and a NeighborList covering "
        "both cutoffs and every MM partner. With induction enabled, each MM site "
        "needs a positive, finite nearest-image distance to every other atom, "
        "even uncharged sites. MM pairs also need positive, finite distances in "
        "the supplied images. Polarization forces hold the engine "
        "charges fixed. Evaluate writes atoms.induced_dipole_x/y/z in run units.");
    bind_embedding(polarizable);
    polarizable
        .def("set_polarization", &QmmmPolarizable::set_polarization, nb::arg("alpha"), nb::arg("thole_a") = 0.39,
             "Set MM polarizability in cubed run lengths and dimensionless damping. Zero disables each.")
        .def("set_convergence", &QmmmPolarizable::set_convergence, nb::arg("tol"),
             "Set the component tolerance in charge times length.")
        .def("set_max_iter", &QmmmPolarizable::set_max_iter, nb::arg("max_iter"), "Bound the number of dipole updates.")
        .def("set_reset_history_each_launch", &QmmmPolarizable::set_reset_history_each_launch, nb::arg("reset"),
             "Discard electronic history before each ordinary evaluation.")
        .def_prop_ro("alpha", &QmmmPolarizable::alpha)
        .def_prop_ro("thole_a", &QmmmPolarizable::thole_a)
        .def_prop_ro("tol", &QmmmPolarizable::tol)
        .def_prop_ro("max_iter", &QmmmPolarizable::max_iter)
        .def_prop_ro("reset_history_each_launch", &QmmmPolarizable::reset_history_each_launch)
        .def("last_qm_energy", &QmmmPolarizable::last_qm_energy, "Engine energy in run units.")
        .def("last_mm_energy", &QmmmPolarizable::last_mm_energy, "Cross LJ energy in run units.")
        .def("last_pol_energy", &QmmmPolarizable::last_pol_energy, "Polarization energy in run units.")
        .def("last_pol_iters", &QmmmPolarizable::last_pol_iters, "Dipole updates, zero if disabled or unsuccessful.");
#endif

    using RestrictedTDA = ATV::cpu::scf::TDA<RKS>;
    nb::class_<RestrictedTDA>(m, "RKSTDA",
                              "Tamm-Dancoff response on a retained, converged RKS reference. "
                              "Supports local, GGA, global hybrid and CAM-B3LYP kernels.")
        .def(
            "__init__", [](RestrictedTDA* self, MethodHandle<RKS>& mf) { new (self) RestrictedTDA(mf.method); },
            nb::arg("mf"), nb::keep_alive<1, 2>())
        .def("solve", &RestrictedTDA::solve, nb::arg("n_states"), nb::arg("channel") = ExcitationChannel::singlet,
             nb::call_guard<nb::gil_scoped_release>(),
             "Return the lowest 1 to n_occ * n_virtual roots in eV after "
             "mf.calc_energy(frame). Triplet transition dipoles and oscillator "
             "strengths "
             "are zero.");

    nb::class_<MethodHandle<UKS>, ATV::cpu::DriverNode> uks(
        m, "UKS", nb::type_slots(ATV::python::path_gc_slots<MethodHandle<UKS>>()),
        "Unrestricted Kohn-Sham (UKS) density-functional theory: RKS with "
        "independent spatial orbitals for the spin-up (alpha) and spin-down "
        "(beta) channels, for open-shell systems with unpaired electrons "
        "(radicals, triplet ground states such as O2). With B2PLYP, this "
        "method computes the hybrid KS reference, without the separate "
        "scaled MP2 correlation correction. "
        "PW92 selects LDA_C_PW correlation alone without exchange. "
        "M06-2X includes 54% exact exchange and supports analytic forces. "
        "WB97X selects the original range-separated hybrid for energies and analytic forces. "
        "WB97M omits VV10 unless set_vv10(True) selects the complete wB97M-V.");
    bind_exact_exchange(uks);
    bind_dispersion(uks);
    bind_vv10(uks);
    uks.def(
        "__init__",
        [](MethodHandle<UKS>* self, const std::string& basis, int n_alpha, int n_beta, std::shared_ptr<PythonXc> xc,
           int charge, double tol, int max_iter) {
            new (self) MethodHandle<UKS>(tol, max_iter, basis_from_name(basis), n_alpha, n_beta, std::move(xc), charge);
        },
        nb::arg("basis"), nb::arg("n_alpha"), nb::arg("n_beta"), nb::arg("xc"), nb::arg("charge") = 0,
        nb::arg("tol") = 1.0e-8, nb::arg("max_iter") = 100,
        "Construct UKS with a shared XcFunctional and independent spin densities.");
    bind_open_shell_ks<XCScope::CpuMolecular>(uks);
    uks.def(
        "delta_scf",
        [](MethodHandle<UKS>& self, const nb::object& frame, int from, int to, const std::string& spin) {
            self.completed = false;
            const auto channel = parse_spin(spin);
            auto fref = borrow_molpy_frame(frame);
            auto work = ATV::cpu::from_molpy(*fref);
            DeltaScfResult result;
            {
                nb::gil_scoped_release release;
                result = self.method.delta_scf(work, from, to, channel);
            }
            ATV::cpu::to_molpy(work, *fref);
            self.mark_completed();
            return result;
        },
        nb::arg("frame"), nb::arg("from_mo"), nb::arg("to_mo"), nb::kw_only(), nb::arg("spin") = "alpha",
        "Promote an occupied MO to a virtual MO in the alpha (default) or beta spin channel (zero-based) with "
        "frozen IMOM. Both choices require at least one occupied alpha orbital. "
        "Return energies in Ha and a vertical gap in eV.");
    using SpinChannel = ATV::cpu::scf::SlaterDeterminant::Spin;
    for (auto [name, spin] :
         {std::pair{"occupations_alpha", SpinChannel::alpha}, std::pair{"occupations_beta", SpinChannel::beta}})
    {
        uks.def_prop_ro(
            name,
            [spin](const MethodHandle<UKS>& self) {
                if (!self.completed || !self.method.has_result() || !self.method.converged())
                    throw std::runtime_error("UKS occupations require a converged result");
                const auto& f = self.method.determinant().occupations(spin);
                return to_vector_array({f.data(), f.size()});
            },
            nb::rv_policy::move, "Snapshot of the converged spin occupations in MO order.");
    }

    electrostatic
        .def(
            "set_evaluator",
            [](QmmmElectrostatic& self, MethodHandle<UHF>& engine) { self.set_evaluator_ref(engine.method); },
            nb::arg("engine"), nb::keep_alive<1, 2>(), "Retain a UHF engine for relaxed embedding.")
        .def(
            "set_evaluator",
            [](QmmmElectrostatic& self, MethodHandle<UKS>& engine) { self.set_evaluator_ref(engine.method); },
            nb::arg("engine"), nb::keep_alive<1, 2>(), "Retain a UKS engine for relaxed embedding.");

    using ATV::cpu::scf::ROKS;
    nb::class_<MethodHandle<ROKS>, ATV::cpu::DriverNode> roks(
        m, "ROKS",
        "Restricted open-shell Kohn-Sham DFT with shared spatial orbitals. "
        "Requires n_alpha >= n_beta. The default grid is Fine.");
    bind_open_shell_ks<XCScope::Shared>(roks);
    roks.def(
        "spin_contamination",
        [](const MethodHandle<ROKS>& self) {
            if (!self.completed || !self.method.converged() || !std::isfinite(self.method.energy()))
                throw std::runtime_error("ROKS.spin_contamination requires a converged result");
            return self.method.determinant().spin_contamination();
        },
        "Return the determinant overlap deviation <S^2> - S(S+1) after "
        "the latest solve completes and converges. Otherwise raises "
        "RuntimeError.");

    using KsHessian = ScfHessian<RKS, UKS>;
    nb::class_<KsHessian>(m, "ScfHessian",
                          "Cartesian energy Hessian of an RKS or UKS "
                          "reference. Keeps the method alive.")
        .def(nb::init<MethodHandle<RKS>&>(), nb::arg("ks"), nb::keep_alive<1, 2>())
        .def(nb::init<MethodHandle<UKS>&, bool>(), nb::arg("ks"), nb::kw_only(), nb::arg("grid_response") = true,
             nb::keep_alive<1, 2>())
        .def_ro("grid_response", &KsHessian::grid_response,
                "Grid response requested at construction (True by default, False for fixed UKS LSDA quadrature).")
        .def(
            "run", [](const KsHessian& self, const nb::object& frame) { return self.run(frame, false); },
            nb::arg("frame"),
            "Return the symmetric Cartesian energy Hessian as an independent "
            "float64 (3N, 3N) array [eV/Å²], in atom-major xyz order. Pure UKS LSDA "
            "with direct Coulomb, Cartesian all-electron functions and no external "
            "terms uses one SCF and analytic moving-grid response. For this case "
            "only, grid_response=False holds quadrature points and weights fixed. Other supported "
            "references use central force differences at ±1e-4 Bohr. Only the "
            "reference energy is written to frame.meta['energy']. Raises "
            "RuntimeError if an SCF fails to converge.");

    using UKSTDA = ATV::cpu::scf::TDA<UKS>;
    nb::class_<UKSTDA>(m, "UKSTDA", "Spin-conserving Tamm-Dancoff response of a UKS/LSDA reference.")
        .def(
            "__init__", [](UKSTDA* self, const MethodHandle<UKS>& mf) { new (self) UKSTDA(mf.method); }, nb::arg("mf"),
            nb::keep_alive<1, 2>())
        .def(
            "solve", [](const UKSTDA& self, int n_states) { return self.solve(n_states); }, nb::arg("n_states"),
            nb::call_guard<nb::gil_scoped_release>(),
            "Return the lowest n_states roots after UKS convergence. Dense "
            "limit of 512 singles.");

    struct Response
    {
        std::variant<MethodHandle<RKS>*, MethodHandle<UKS>*> reference;

        void require_completed() const
        {
            if (const auto* rks = std::get_if<MethodHandle<RKS>*>(&reference))
            {
                if (!(*rks)->completed)
                    throw std::runtime_error("Selected TDDFT requires a completed RKS solve");
            }
            else
            {
                const auto& mf = *std::get<MethodHandle<UKS>*>(reference);
                if (!mf.completed || !mf.method.converged())
                    throw std::runtime_error("Selected TDDFT requires a converged UKS solve");
            }
        }
    };
    nb::class_<Response>(m, "TDDFT",
                         "Full linear response on a converged RKS (local, GGA or global "
                         "hybrid) or UKS (LSDA only) reference. Retains the method and "
                         "uses its latest solve.")
        .def(
            "__init__", [](Response* self, MethodHandle<RKS>& mf) { new (self) Response{&mf}; }, nb::arg("mf"),
            nb::keep_alive<1, 2>())
        .def(
            "__init__", [](Response* self, MethodHandle<UKS>& mf) { new (self) Response{&mf}; }, nb::arg("mf"),
            nb::keep_alive<1, 2>())
        .def(
            "calc_forces",
            [](const Response& self, const nb::object& frame, int state) {
                const auto* mf = std::get_if<MethodHandle<UKS>*>(&self.reference);
                if (!mf)
                    throw std::invalid_argument("TDDFT::calc_forces requires UKS");
                auto ref = borrow_molpy_frame(frame);
                auto work = ATV::cpu::from_molpy(*ref);
                std::vector<double> values;
                {
                    nb::gil_scoped_release release;
                    values = ATV::cpu::scf::TDDFT<UKS>((*mf)->method).calc_forces(work, state);
                }
                return to_force_array(values);
            },
            nb::arg("frame"), nb::arg("state") = 0,
            "Return analytic forces on E_UKS + omega for an isolated zero-based LSDA root "
            "as an owned (N,3) float64 array in Frame units. A fresh all-electron vacuum "
            "UKS solve leaves the retained reference and Frame unchanged.")
        .def(
            "cvs",
            [](const Response& self, int n_states, int n_core, ExcitationChannel channel) {
                self.require_completed();
                return std::visit(
                    [&](const auto* mf) { return ATV::cpu::scf::TDDFT(mf->method).cvs(n_states, n_core, channel); },
                    self.reference);
            },
            nb::arg("n_states"), nb::arg("n_core"), nb::arg("channel") = ExcitationChannel::singlet,
            nb::call_guard<nb::gil_scoped_release>(),
            "Dense response from the lowest n_core occupied "
            "orbitals per spin to all virtuals. LSDA UKS ignores channel and allows 512 retained pairs total.")
        .def(
            "rew",
            [](const Response& self, int n_states, double min_ev, double max_ev, ExcitationChannel channel) {
                self.require_completed();
                return std::visit(
                    [&](const auto* mf) {
                        return ATV::cpu::scf::TDDFT(mf->method).rew(n_states, min_ev, max_ev, channel);
                    },
                    self.reference);
            },
            nb::arg("n_states"), nb::arg("min_ev"), nb::arg("max_ev"), nb::arg("channel") = ExcitationChannel::singlet,
            nb::call_guard<nb::gil_scoped_release>(),
            "Dense response retaining orbital gaps in the inclusive "
            "interval [min_ev, max_ev] in eV. LSDA UKS ignores channel and allows one empty spin block and up to 512 "
            "retained pairs total.")
        .def(
            "solve",
            [](const Response& self, int n_states, ExcitationChannel channel) {
                if (const auto* restricted = std::get_if<MethodHandle<RKS>*>(&self.reference))
                    return ATV::cpu::scf::TDDFT<RKS>((*restricted)->method).solve(n_states, channel);
                const auto& mf = *std::get<MethodHandle<UKS>*>(self.reference);
                if (!mf.completed || !mf.method.converged())
                    throw std::runtime_error("TDDFT::solve requires a converged UKS solve");
                return ATV::cpu::scf::TDDFT<UKS>(mf.method).solve(n_states, channel);
            },
            nb::arg("n_states"), nb::arg("channel") = ExcitationChannel::singlet,
            nb::call_guard<nb::gil_scoped_release>(),
            "Return the lowest n_states roots after mf.calc_energy(frame). RKS "
            "triplet "
            "dipoles and strengths vanish. UKS combines both spin blocks "
            "(at most 512 singles), ignores channel and reports singlet as "
            "a placeholder.");

    struct UKSResponse : Response
    {
        explicit UKSResponse(MethodHandle<UKS>& mf) : Response{&mf} {}
    };
    nb::class_<UKSResponse, Response>(m, "UKSTDDFT",
                                      "Full spin-conserving TDDFT on a UKS reference. Retains mf and "
                                      "uses its latest converged LSDA solve. See TDDFT.solve for limits.")
        .def(nb::init<MethodHandle<UKS>&>(), nb::arg("mf"), nb::keep_alive<1, 2>());
}
} // namespace
#endif
