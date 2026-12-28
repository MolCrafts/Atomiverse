/// @file python/src/bindings/bind_scf.cpp
/// @brief Gaussian SCF single-point bindings: the concrete mean-field methods
///        `RHF` / `UHF` / `ROHF` / `GHF` / `RKS` / `UKS` / `ROKS`.
///
/// **SCF** = *self-consistent field*. A **mean-field** electronic-structure
/// model replaces the mutual repulsion of the electrons by an averaged field
/// that each electron moves in. That averaged field is itself built from the
/// orbitals it determines, so the equations are solved by iterating —
/// build the field, diagonalize, rebuild — until the total energy and the
/// residual stop changing. That loop is the SCF.
///
/// The four bound methods differ along two axes. **R**estricted means the
/// spin-up (α) and spin-down (β) electrons share one set of spatial orbitals
/// (closed shell, every occupied orbital doubly filled); **U**nrestricted
/// gives α and β their own orbitals, which is what an open-shell system with
/// unpaired electrons needs. **HF** = Hartree–Fock treats electron exchange
/// exactly and omits correlation; **KS** = Kohn–Sham density-functional
/// theory replaces both by an approximate exchange–correlation *functional*
/// (a recipe mapping the electron density to an energy), named by the
/// `xc` argument.
///
/// One Python class per concrete method — there is no `SCF` facade, no
/// `SCFConfig` bag and no factory. Parameters are constructor arguments
/// whose keywords match the C++ parameter names; the identity (basis,
/// charge, α / β counts, functional) is read-only afterwards. The basis set
/// (the fixed set of Gaussian functions the orbitals are expanded in) and the
/// exchange–correlation functional are strings resolved against the C++
/// enums (unknown names throw `ValueError` listing the supported ones — no
/// silent fallback).
///
/// `run(frame)` writes the total energy [eV] to the borrowed molpy.Frame's
/// typed meta and leaves fx/fy/fz untouched; `forces(frame)` additionally
/// returns an (N, 3) array [eV/Å] and writes fx/fy/fz back. Both are
/// local by default. With an MPI build and `mpi=True`, every initialized
/// MPI_COMM_WORLD rank must call with the same full frame; J/K is collective.
/// This does not dispatch tasks to launcher workers.
///
/// Error surface seen from Python: `ValueError` for an unknown basis /
/// functional name (at construction) and for an α/β occupation the electron
/// count cannot support (at `run` / `forces`); `RuntimeError` from the
/// molpy.Frame boundary when a required column is missing or has the wrong
/// dtype.

#include "force_array.h"
#include "molpy_frame_bridge.h"
#include "result_array.h"

#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#ifdef ATV_HAS_HF
// The functional-name table is shared with the plane-wave binding (`PW.xc`),
// so it lives in its own header rather than twice in this file.
#include "basis_names.h"
#include "bind_restricted_mp.h"
#include "bind_rhf_polarizability.h"
#include "bind_rt_td.h"
#include "bind_uccsd.h"
#include "npa.h"
#include "reference_run.h"
#include "scf_headers.h"
#include "xc_names.h"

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
#include "atomiverse/cpu/frame/molpy_exchange.h"
#if defined(ATV_HAS_HF) && defined(ATV_HAS_SEMIEMPIRICAL)                      \
    && defined(ATV_HAS_POTENTIALS)
#include "atomiverse/cpu/multiscale/qmmm_mechanical.h"
#include "atomiverse/cpu/multiscale/qmmm_oniom.h"
#endif
#include "atomiverse/cpu/observe/multipole.h"
#include "atomiverse/cpu/observe/resp_charges.h"
#include "atomiverse/cpu/xc/xc_functional.h"
#include <omp.h>

namespace {

template <typename Method>
struct MethodOptions {};

template <>
struct MethodOptions<ATV::cpu::scf::UHF> {
    bool delta_scf_lowdin = false;
};

/// @brief Python-side owner of one concrete mean-field method.
///
/// Holds the C++ method by value; its identity (basis, charge, occupation,
/// functional) is fixed by the constructor and its knobs are its own members.
/// @tparam Method Concrete C++ method owned by value (`RHF` / `UHF` / `RKS`
///         / `UKS`).
template <typename Method>
class MethodHandle : public ATV::cpu::DriverNode {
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

    void mark_completed() {
        lowdin.reset();
        mulliken.reset();
        // Retain the static table for this determinant even if the caller
        // changes the ECP family before requesting populations.
        using namespace ATV::cpu::scf;
        std::string_view family = method.ecp;
        if (family.empty())
            family = internal::default_orbital_ecp(method.basis);
        solved_ecp =
            family.empty() ? nullptr : &EcpPotential::family_table(family);
        completed = true;
    }

    bool provides_energy() const override { return method.provides_energy(); }
    bool provides_force() const override { return method.provides_force(); }
    int default_budget() const override { return method.default_budget(); }
    bool requires_tag_index() const override {
        return method.requires_tag_index();
    }
    ATV::cpu::TimestepConsumer* timestep_consumer() override { return &method; }
    void build_on(ATV::cpu::Runtime& runtime) override {
        completed = false;
        method.build_on(runtime);
    }
    int run_nested_erased(ATV::cpu::Context& context, ATV::cpu::Frame& frame,
                          int budget) override {
        completed = false;
        const int steps = method.run_nested_erased(context, frame, budget);
        mark_completed();
        return steps;
    }
    void destroy_on(ATV::cpu::Runtime& runtime) override {
        method.destroy_on(runtime);
    }

    /// @brief Construct the owned method in place from its C++ ctor args.
    ///        Constrained so it never hijacks copy / move construction.
    /// @param args Arguments forwarded verbatim to the `Method` constructor.
    template <typename... Args>
        requires std::is_constructible_v<Method, Args...>
    explicit MethodHandle(Args&&... args)
        : method(std::forward<Args>(args)...) {}

    /// @brief Run one SCF on a borrowed molpy.Frame.
    /// @param frame_obj A `molpy.Frame`; total energy [eV] lands on its meta.
    ///        Forces are not computed here — fx/fy/fz round-trip unchanged.
    /// @throws std::runtime_error (Python `RuntimeError`) from the Frame
    ///         boundary on a missing / wrong-dtype column.
    /// @throws std::invalid_argument (Python `ValueError`) when the α / β
    ///         occupation does not sum to the electron count ΣZ − charge.
    void run(nb::object frame_obj) {
        completed = false;
        auto fref = borrow_molpy_frame(frame_obj);
        ATV::cpu::Frame work = ATV::cpu::from_molpy(*fref);
        {
            nb::gil_scoped_release release;
            method.run(work);
        }
        ATV::cpu::to_molpy(work, *fref);
        mark_completed();
    }

    /// @brief Run one SCF and return the analytic nuclear forces
    ///        F = −∂E/∂R (analytic = differentiated integrals, not a finite
    ///        difference of energies).
    ///
    /// Same error surface as `run`.
    /// @param frame_obj A `molpy.Frame`; energy [eV] and fx/fy/fz [eV/Å] land
    ///                  on it.
    /// @return Forces [eV/Å], shape (n_atoms, 3).
    ForceArray forces(nb::object frame_obj) {
        completed = false;
        auto fref = borrow_molpy_frame(frame_obj);
        ATV::cpu::Frame work = ATV::cpu::from_molpy(*fref);
        ATV::cpu::scf::GradientResult result;
        {
            nb::gil_scoped_release release;
            result = method.forces(work);
        }
        ATV::cpu::to_molpy(work, *fref);

        // `result.forces` is a row-major [n_atoms, 3] container, so its flat
        // storage is already the (fx0, fy0, fz0, …) layout to_force_array
        // copies from.
        auto forces = to_force_array(std::span<const double>(
            result.forces.data(), result.forces.size()));
        mark_completed();
        return forces;
    }
};

/// @brief Bind the concrete methods' shared single-point surface.
/// @tparam Method Concrete C++ method the handle owns.
/// @param cls Class binding of a `MethodHandle` specialization.
template <typename Method>
void bind_single_point(
    nb::class_<MethodHandle<Method>, ATV::cpu::DriverNode>& cls) {
    using Handle = MethodHandle<Method>;
    cls.def("run", &Handle::run, nb::arg("frame"),
            "Iterate the SCF (self-consistent field) loop to convergence at "
            "the frame's geometry. Writes the total energy [eV] to "
            "frame.meta['energy']; the same number in Hartree, the atomic "
            "unit the solver works in (1 Ha = 27.211386 eV), is on energy(). "
            "Forces are NOT computed here: fx/fy/fz come back unchanged "
            "(zeros on a frame that had none) — call forces() for those. "
            "The GIL is released during the solve. Local to this process — "
            "a mean-field method has no MPI launcher task, so nothing is "
            "dispatched to worker ranks. Raises RuntimeError when the frame "
            "lacks a required column (atoms.x/y/z/atomic_number) and, for "
            "open shells, ValueError when n_alpha + n_beta does not equal the "
            "electron count N_e = sum(Z - N_core) - charge.")
        .def("forces", &Handle::forces, nb::arg("frame"),
             "Run one SCF and return the analytic nuclear forces "
             "F = -dE/dR — the negative gradient of the total energy with "
             "respect to the nuclear positions, obtained from differentiated "
             "integrals rather than a finite difference — as an "
             "(n_atoms, 3) array [eV/Å]; the same values are written back to "
             "the frame's fx/fy/fz columns and the energy [eV] to "
             "frame.meta['energy']. Same error surface as run().")
        .def(
            "energy", [](const Handle& self) { return self.method.energy(); },
            std::is_same_v<Method, ATV::cpu::scf::RKS>
                ? "Total KS energy (electronic + nuclear repulsion) [Hartree]. "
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
            "converged",
            [](const Handle& self) { return self.method.converged(); },
            "True when the most recent SCF loop met BOTH thresholds: the "
            "energy change between iterations |dE| below tol [Hartree], and "
            "the Frobenius norm of the DIIS error matrix (DIIS = direct "
            "inversion of the iterative subspace, the standard SCF "
            "accelerator; its error matrix measures the distance from "
            "self-consistency) below sqrt(tol). False before the first run "
            "and when max_iter was reached first.")
        .def(
            "iterations",
            [](const Handle& self) { return self.method.iterations(); },
            "SCF iterations performed by the most recent run "
            "(dimensionless count); 0 before the first run.")
        .def_prop_ro(
            "basis",
            [](const Handle& self) {
                return std::string(
                    ATV::cpu::scf::basis_set_name(self.method.basis));
            },
            "Basis-set name fixed at construction (read-only).")
        .def_prop_ro(
            "charge", [](const Handle& self) { return self.method.charge; },
            "Molecular charge [e] fixed at construction (read-only).")
        .def_prop_ro("tol", [](const Handle& self) { return self.method.tol; })
        .def_prop_ro("max_iter",
                     [](const Handle& self) { return self.method.max_iter; })
        .def_prop_rw(
            "level_shift",
            [](const Handle& self) { return self.method.level_shift; },
            [](Handle& self, double value) { self.method.level_shift = value; },
            "Virtual level shift [Hartree] after Fock mixing. RHF skips "
            "magnitudes at or below 1e-4 and reports the physical energy.")
        .def_prop_rw(
            "max_memory_mb",
            [](const Handle& self) { return self.method.max_memory_mb; },
            [](Handle& self, double value) {
                if (!std::isfinite(value) || value < 0)
                    throw std::invalid_argument(
                        "max_memory_mb must be finite and nonnegative");
                self.method.max_memory_mb = value;
            },
            "Process memory budget in MB; exact-ERI execution is selected "
            "automatically.")
        .def(
            "set_threads",
            [](Handle& self, int n) { self.method.set_threads(n); },
            nb::arg("threads"), "Override the default OpenMP thread count.")
        .def_prop_rw(
            "mpi", [](const Handle& self) { return self.method.mpi; },
            [](Handle& self, bool enabled) { self.method.mpi = enabled; },
            "Collective HF J/K on initialized MPI_COMM_WORLD; all ranks must "
            "participate.")
        .def_prop_rw(
            "ecp", [](const Handle& self) { return self.method.ecp; },
            [](Handle& self, const std::string& family) {
                if (!family.empty())
                    ATV::cpu::scf::EcpPotential::family_table(family);
                self.method.ecp = family;
            },
            "Effective core potential family for the next solve. Set "
            "'def2-ECP' or use the empty string for the orbital basis "
            "default. Atoms without a family entry retain all electrons.")
        .def_prop_ro(
            "electron_count",
            [](const Handle& self) {
                return self.method.determinant().n_electrons_total();
            },
            "Electron count of the last determinant after core removal "
            "and molecular charge, zero before the first solve.")
        .def_prop_rw(
            "init_guess",
            [](const Handle& self) {
                return self.method.init_guess == ATV::cpu::scf::InitGuess::Hcore
                           ? "hcore"
                           : "minao";
            },
            [](Handle& self, const std::string& guess) {
                if (guess != "hcore" && guess != "minao")
                    throw std::invalid_argument(
                        "init_guess must be hcore or minao");
                self.method.init_guess = guess == "hcore"
                                             ? ATV::cpu::scf::InitGuess::Hcore
                                             : ATV::cpu::scf::InitGuess::MINAO;
            },
            "Initial density policy ('hcore' or 'minao'). MINAO projects "
            "neutral atomic occupations without rescaling the trace. "
            "Unsupported target packs use Hcore. Applies when no compatible "
            "converged density is available.")
        .def_prop_rw(
            "damping",
            [](const Handle& self) { return self.method.damping_factor; },
            [](Handle& self, double value) {
                if constexpr (std::is_same_v<Method, ATV::cpu::scf::RHF>) {
                    if (!(value >= 0.0 && value < 1.0))
                        throw std::invalid_argument(
                            "RHF damping must be finite and in [0, 1)");
                }
                self.method.damping_factor = value;
            },
            "Fraction of the previous density retained until DIIS has two "
            "vectors. RHF accepts finite values in [0, 1), default 0.")
        .def_prop_rw(
            "conv_tol_grad",
            [](const Handle& self) { return self.method.conv_tol_grad; },
            [](Handle& self, double value) {
                self.method.conv_tol_grad = value;
            })
        .def_prop_rw(
            "diis_space",
            [](const Handle& self) { return self.method.diis_max_vectors; },
            [](Handle& self, int value) {
                self.method.diis_max_vectors = value;
            },
            "Maximum history size. Each run starts with an empty history.")
        .def_prop_rw(
            "diis_start_cycle",
            [](const Handle& self) { return self.method.diis_start_iter; },
            [](Handle& self, int value) {
                self.method.diis_start_iter = value;
            },
            "Zero-based first stored cycle. Extrapolation needs two vectors.");
    if constexpr (std::is_same_v<Method, ATV::cpu::scf::RHF>
                  || std::is_same_v<Method, ATV::cpu::scf::UHF>) {
        cls.def(
            "mulliken",
            [](Handle& self) {
                if (!self.completed)
                    throw std::runtime_error(
                        "Mulliken analysis requires a converged solve");
                if (!self.mulliken)
                    self.mulliken.emplace(self.method);
                const auto& result = *self.mulliken;
                return nb::make_tuple(to_vector_array(result.charges),
                                      to_vector_array(result.spins));
            },
            "Return (charges in e, alpha minus beta populations in electrons) "
            "from the current determinant as independent float64 arrays "
            "in Frame atom order. RHF spin is "
            "zero. A method that reruns HF refreshes this reference. Raises "
            "RuntimeError if that run failed or HF did not converge.");
        using Analysis = ATV::cpu::internal::LowdinAnalysis;
        const auto bind_lowdin = [&](const char* name, auto observe,
                                     const char* doc) {
            cls.def(
                name,
                [observe](Handle& self, nb::object frame) {
                    const auto& method = self.method;
                    if (!self.completed || !method.has_result()
                        || !method.converged()
                        || !std::isfinite(method.energy()))
                        throw std::runtime_error(
                            "Löwdin analysis requires a converged solve");
                    if (observe == &Analysis::charge
                        && !method.ghost_atoms.empty())
                        throw std::invalid_argument(
                            "Löwdin charges do not support ghost atoms");
                    auto ref = borrow_molpy_frame(frame);
                    auto work = ATV::cpu::from_molpy(*ref);
                    if (!self.lowdin)
                        self.lowdin = std::make_shared<Analysis>(
                            method.result_handle(), self.solved_ecp);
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
        bind_lowdin(
            "lowdin_charge", &Analysis::charge,
            "Return ordinary Löwdin charges in Frame charge units as a "
            "fresh float64 array in atom order. ECP centers use the retained "
            "effective nuclear charge. Pass the same geometry "
            "and species as the latest converged solve. Ghost atoms raise "
            "ValueError.");
        bind_lowdin(
            "lowdin_spin", &Analysis::spin,
            "Return ordinary Löwdin alpha minus beta populations in "
            "electrons as a fresh float64 array in atom order. Pass the "
            "same geometry and species as the latest converged solve.");
    }
    if constexpr (std::is_same_v<Method, ATV::cpu::scf::UHF>
                  || std::is_same_v<Method, ATV::cpu::scf::UKS>) {
        const auto spin_square = [](const Handle& self) {
            const auto& method = self.method;
            if (!self.completed || !method.converged()
                || !std::isfinite(method.energy()))
                throw std::runtime_error(
                    "spin diagnostic requires a converged solve");
            // The cached term is N_beta - ||C_alpha^T S C_beta||^2,
            // so m must stay signed unless the empty-channel shortcut ran.
            const double m = 0.5 * (method.n_alpha - method.n_beta);
            if (method.n_alpha == 0 || method.n_beta == 0)
                return std::abs(m) * (std::abs(m) + 1);
            const double s2 =
                m * (m + 1) + method.determinant().spin_contamination();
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
                const double spin =
                    0.5 * std::abs(self.method.n_alpha - self.method.n_beta);
                return s2 - spin * (spin + 1);
            },
            "Return <S^2> - S(S+1) for S = abs(n_alpha - n_beta)/2. "
            "Raises RuntimeError unless the latest solve completed and "
            "converged.");
    }
}

/// The Python Hessian keeps its reference alive via nb::keep_alive.
template <typename... Methods>
struct ScfHessian {
    std::variant<MethodHandle<Methods>*...> reference;

    template <typename Method>
    explicit ScfHessian(MethodHandle<Method>& ref) : reference(&ref) {}

    auto run(nb::object frame) const {
        return std::visit(
            [&]<typename Method>(MethodHandle<Method>* ref) {
                ref->completed = false;
                auto fref = borrow_molpy_frame(frame);
                auto work = ATV::cpu::from_molpy(*fref);
                ATV::cpu::vib::HessianResult result;
                {
                    nb::gil_scoped_release release;
                    result =
                        ATV::cpu::scf::Hessian<Method>{ref->method}.run(work);
                    if (!ref->method.converged())
                        throw std::runtime_error(
                            "Hessian::run: restored SCF did not converge");
                }
                // Displaced forces belong only to the private work frame.
                frame.attr("meta")["energy"] = work.meta.get(ATV::kEnergy);
                const auto& h = result.hessian;
                auto matrix = to_matrix_array({h.data(), h.size()},
                                              h.shape()[0], h.shape()[1]);
                ref->mark_completed();
                return matrix;
            },
            reference);
    }
};

/// Named quadrature policy shared by the Python Kohn–Sham methods.
/// Keep the native defaults; callers can explicitly match an oracle grid.
template <typename Method>
void bind_ks_grid(nb::class_<MethodHandle<Method>, ATV::cpu::DriverNode>& cls) {
    using Handle = MethodHandle<Method>;
    using ATV::cpu::scf::GridLevel;
    cls.def_prop_rw(
        "grid",
        [](const Handle& self) {
            switch (self.method.grid_level) {
            case GridLevel::SG0:
                return "SG0";
            case GridLevel::SG1:
                return "SG1";
            case GridLevel::MatchPySCF:
                return "MatchPySCF";
            }
            throw std::logic_error("unknown Kohn-Sham grid policy");
        },
        [](Handle& self, const std::string& value) {
            if (value == "SG0")
                self.method.grid_level = GridLevel::SG0;
            else if (value == "SG1")
                self.method.grid_level = GridLevel::SG1;
            else if (value == "MatchPySCF")
                self.method.grid_level = GridLevel::MatchPySCF;
            else
                throw std::invalid_argument(
                    "grid must be SG0, SG1 or MatchPySCF");
        },
        "Atom-centered XC quadrature for subsequent run()/forces() calls: "
        "SG0, SG1 or MatchPySCF (PySCF level 3, NWChem pruning and "
        "Treutler radial/partition policy). Native defaults are preserved.");
}

template <XCScope Scope, typename Method>
void bind_open_shell_ks(
    nb::class_<MethodHandle<Method>, ATV::cpu::DriverNode>& cls) {
    using Handle = MethodHandle<Method>;
    cls.def(
           "__init__",
           [](Handle* self, const std::string& basis, int n_alpha, int n_beta,
              const std::string& xc, int charge, double tol, int max_iter) {
               new (self) Handle(basis_from_name(basis), n_alpha, n_beta,
                                 xc_from_name(xc, Scope), charge);
               self->method.tol = tol;
               self->method.max_iter = max_iter;
           },
           nb::arg("basis"), nb::arg("n_alpha"), nb::arg("n_beta"),
           nb::arg("xc") = "LSDA", nb::arg("charge") = 0,
           nb::arg("tol") = 1.0e-8, nb::arg("max_iter") = 100,
           "Construct with basis-set name, spin-up (alpha) and spin-down "
           "(beta) electron counts, exchange-correlation functional name, "
           "molecular charge [e], SCF tolerance on the energy change per "
           "iteration [Hartree] and the iteration cap. As for UHF, "
           "n_alpha + n_beta must equal N_e = sum(Z - N_core) - charge at "
           "run() / forces().")
        .def_prop_ro(
            "n_alpha", [](const Handle& self) { return self.method.n_alpha; },
            "Spin-up electron count fixed at construction (read-only).")
        .def_prop_ro(
            "n_beta", [](const Handle& self) { return self.method.n_beta; },
            "Spin-down electron count fixed at construction (read-only).")
        .def_prop_ro(
            "xc",
            [](const Handle& self) { return xc_name(self.method.xc, Scope); },
            "Exchange-correlation functional name fixed at construction "
            "(read-only).");
    bind_single_point(cls);
    bind_ks_grid(cls);
}

} // namespace

void mount_rhf_multipoles(ATV::cpu::Evaluate& driver,
                          ATV::cpu::DriverNode& node) {
    auto& rhf = dynamic_cast<MethodHandle<ATV::cpu::scf::RHF>&>(node).method;
    if (!rhf.ghost_atoms.empty() || !rhf.ecp.empty()
        || !ATV::cpu::scf::internal::default_orbital_ecp(rhf.basis).empty())
        throw std::invalid_argument("Multipoles require all-electron RHF "
                                    "without ghosts or ECP defaults");
    driver.set_evaluator_ref(node);
    driver.on(ATV::evaluate::Phase::finalize)
        .add(ATV::cpu::MultipoleObserver{rhf.result_handle()});
}
#endif // ATV_HAS_HF

/// @brief Register the Gaussian SCF classes on the `_atomiverse` module.
///        This translation unit is added to the extension only when
///        `ATV_BUILD_HF=ON`, so on any other build the module carries no
///        `RHF` attribute — which is exactly what `atomiverse.scf` probes
///        for before populating its `__all__`.
/// @param m The nanobind module under construction.
void bind_scf(nb::module_& m) {

#ifdef ATV_HAS_HF
    using ATV::cpu::scf::aux_basis_name;
    using ATV::cpu::scf::AuxBasis;
    using ATV::cpu::scf::MP2Result;
    using ATV::cpu::scf::MP3Result;
    using ATV::cpu::scf::RHF;
    using ATV::cpu::scf::RI;
    using ATV::cpu::scf::RKS;
    using ATV::cpu::scf::UHF;
    using ATV::cpu::scf::UKS;

    using ATV::cpu::scf::D4;
    constexpr D4 defaults{};
    nb::class_<D4>(
        m, "D4",
        "Isolated D4 with BJ damping. Charge is in e, a2 in Bohr. "
        "Requires distinct atomic positions. PBE defaults with ATM off "
        "(s9=1 enables ATM).")
        .def(nb::init<double, double, double, double, double, double, double,
                      double, double>(),
             nb::kw_only(), nb::arg("s6") = defaults.s6,
             nb::arg("s8") = defaults.s8, nb::arg("a1") = defaults.a1,
             nb::arg("a2") = defaults.a2, nb::arg("ga") = defaults.ga,
             nb::arg("gc") = defaults.gc, nb::arg("wf") = defaults.wf,
             nb::arg("charge") = defaults.charge, nb::arg("s9") = defaults.s9)
        .def_ro("s6", &D4::s6)
        .def_ro("s8", &D4::s8)
        .def_ro("a1", &D4::a1)
        .def_ro("a2", &D4::a2)
        .def_ro("ga", &D4::ga)
        .def_ro("gc", &D4::gc)
        .def_ro("wf", &D4::wf)
        .def_ro("charge", &D4::charge)
        .def_ro("s9", &D4::s9)
        .def(
            "energy",
            [](const D4& d4, nb::object frame) {
                auto ref = borrow_molpy_frame(frame);
                auto work = ATV::cpu::from_molpy_for_run(*ref, "electronic");
                nb::gil_scoped_release release;
                return d4.energy(work);
            },
            nb::arg("frame"),
            "Dispersion energy [Ha] for atomic numbers and Å coordinates. "
            "Ignores the box.")
        .def(
            "forces",
            [](const D4& d4, nb::object frame) {
                auto ref = borrow_molpy_frame(frame);
                auto work = ATV::cpu::from_molpy_for_run(*ref, "electronic");
                std::vector<double> values;
                {
                    nb::gil_scoped_release release;
                    const auto forces = d4.forces(work);
                    values.reserve(3 * forces.size());
                    for (const auto& row : forces)
                        values.insert(values.end(), row.begin(), row.end());
                }
                return to_matrix_array(values, work.nlocal(), 3);
            },
            nb::arg("frame"),
            "Analytic forces [Ha/Bohr] in Frame order as a new (N, 3) array. "
            "Leaves the Frame unchanged.");

    nb::class_<ATV::cpu::scf::D3Zero, ATV::cpu::Component>(
        m, "D3Zero",
        "Isolated two-body PBE-D3(0) energy and analytic forces in physical "
        "run units. Requires atomic_number (Z=1..103). Hard cutoffs of 40 "
        "Bohr for coordination and 60 Bohr for dispersion. No ATM, periodic "
        "images or stress.")
        .def(nb::init<>())
        .def_prop_ro("device",
                     [](const ATV::cpu::scf::D3Zero&) { return "cpu"; });

    nb::class_<ATV::cpu::RESPCharges>(
        m, "RESPCharges",
        "Single-stage RESP on one molecule. qwt is the Amber restraint "
        "weight in atomic units. ihfree exempts hydrogen.")
        .def(nb::init<double, bool>(), nb::arg("qwt") = 0.0005,
             nb::arg("ihfree") = true)
        .def(
            "fit_potential",
            [](const ATV::cpu::RESPCharges& fit,
               const std::vector<double>& values,
               const std::vector<std::array<double, 3>>& grid, nb::object frame,
               double q_tot) {
                auto ref = borrow_molpy_frame(frame);
                auto work = ATV::cpu::from_molpy(*ref);
                nb::gil_scoped_release release;
                return fit.fit_potential(values, grid, work, q_tot);
            },
            nb::arg("values"), nb::arg("grid"), nb::arg("frame"),
            nb::arg("q_tot"),
            "Fit one charge per atom with total q_tot in Frame units. "
            "Supply one potential per probe in Frame units (Hartree/e and "
            "angstrom for unannotated frames). Returns charges in Frame "
            "order.");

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
        [](MethodHandle<RHF>* self, const std::string& basis, int charge,
           double tol, int max_iter, bool x2c) {
            new (self) MethodHandle<RHF>(basis_from_name(basis), charge, tol,
                                         max_iter);
            self->method.x2c = x2c;
        },
        nb::arg("basis"), nb::arg("charge") = 0, nb::arg("tol") = 1.0e-9,
        nb::arg("max_iter") = 100, nb::arg("x2c") = false,
        "Construct with basis-set name (the fixed set of Gaussian functions "
        "the orbitals are expanded in — a bigger set is more accurate and "
        "more expensive), molecular charge [e], SCF tolerance on the "
        "energy change per iteration [Hartree], and the iteration cap. "
        "Set x2c=True for contracted spin-free X2C-1e energies and analytic "
        "forces on all-electron systems. "
        "An unknown basis name raises ValueError listing the supported ones.");
    rhf.def_prop_ro(
        "x2c", [](const MethodHandle<RHF>& self) { return self.method.x2c; },
        "Whether the core Hamiltonian uses spin-free X2C-1e.");
    rhf.def_prop_rw(
        "ghost_atoms",
        [](const MethodHandle<RHF>& self) { return self.method.ghost_atoms; },
        [](MethodHandle<RHF>& self, std::vector<int> indices) {
            self.completed = false;
            self.method.ghost_atoms = std::move(indices);
        },
        "Zero-based basis-only atom indices. Read returns a copy.");

    using ATV::cpu::scf::Counterpoise;
    using ATV::cpu::scf::CounterpoiseResult;
    nb::class_<CounterpoiseResult>(
        m, "CounterpoiseResult",
        "Fixed-geometry Boys–Bernardi energies in Hartree.")
        .def_ro("e_dimer", &CounterpoiseResult::e_dimer,
                "Dimer energy [Hartree].")
        .def_ro("e_a", &CounterpoiseResult::e_a, "Free A energy [Hartree].")
        .def_ro("e_b", &CounterpoiseResult::e_b, "Free B energy [Hartree].")
        .def_ro("e_a_ghost", &CounterpoiseResult::e_a_ghost,
                "A in dimer basis [Hartree].")
        .def_ro("e_b_ghost", &CounterpoiseResult::e_b_ghost,
                "B in dimer basis [Hartree].")
        .def_ro("e_int_raw", &CounterpoiseResult::e_int_raw,
                "Raw interaction [Hartree].")
        .def_ro("e_int_cp", &CounterpoiseResult::e_int_cp,
                "Corrected interaction [Hartree].")
        .def_ro("bsse", &CounterpoiseResult::bsse,
                "Signed basis-set superposition error [Hartree].")
        .def_ro("iterations", &CounterpoiseResult::iterations,
                "Cycles for AB, A, B, A with ghost B, B with ghost A.");
    nb::class_<Counterpoise>(m, "Counterpoise",
                             "Neutral closed-shell counterpoise correction.")
        .def(nb::init<>())
        .def(
            "run",
            [](const Counterpoise& cp, nb::object frame,
               MethodHandle<RHF>& rhf) {
                rhf.completed = false;
                auto ref = borrow_molpy_frame(frame);
                const auto work = ATV::cpu::from_molpy(*ref);
                nb::gil_scoped_release release;
                return cp.run(work, rhf.method);
            },
            nb::arg("frame"), nb::arg("rhf"),
            "Set atoms.group_mask to 1 for A or 2 for B. Return Hartree "
            "energies without changing frame. Restore ghost_atoms on exit. RHF "
            "diagnostics describe the last attempted leg.");

    bind_single_point(rhf);
    bind_npa<ATV::cpu::scf::NPA>(rhf);
    rhf.def_prop_rw(
        "conv_tol_dm",
        [](const MethodHandle<RHF>& self) { return self.method.conv_tol_dm; },
        [](MethodHandle<RHF>& self, double value) {
            self.method.conv_tol_dm = value;
        },
        "Maximum Frobenius norm of the total AO density change in electrons. "
        "Zero (default) disables the additional convergence check.");
#if defined(ATV_HAS_SEMIEMPIRICAL) && defined(ATV_HAS_POTENTIALS)
    using ATV::cpu::QmmmOniom;
    nb::borrow<nb::class_<QmmmOniom, ATV::cpu::Component>>(m.attr("QmmmOniom"))
        .def(
            "set_middle_engines",
            [](QmmmOniom& self, MethodHandle<RHF>& intermediate,
               MethodHandle<RHF>& model) -> QmmmOniom& {
                return self.set_middle_engines_ref(intermediate.method,
                                                   model.method);
            },
            nb::arg("intermediate"), nb::arg("model"),
            nb::rv_policy::reference_internal, nb::keep_alive<1, 2>(),
            nb::keep_alive<1, 3>(),
            "Borrow two distinct RHF engines for atoms.qm_intermediate and its "
            "subset atoms.qm. Use the same basis. Charges may differ.")
        .def(
            "set_engine",
            [](QmmmOniom& self, MethodHandle<RHF>& engine) -> QmmmOniom& {
                return self.set_engine_ref(engine.method);
            },
            nb::arg("engine"), nb::rv_policy::reference_internal,
            nb::keep_alive<1, 2>(),
            "Borrow a restricted Hartree-Fock engine for the vacuum model.");
#endif
    bind_rhf_polarizability(rhf, [](RHF& method, ATV::cpu::Frame& work) {
        method.run(work);
        return ATV::cpu::scf::Polarizability<RHF>{method}.run();
    });
#if defined(ATV_HAS_HF) && defined(ATV_HAS_SEMIEMPIRICAL)                      \
    && defined(ATV_HAS_POTENTIALS)
    using ATV::cpu::QmmmMechanical;
    nb::class_<QmmmMechanical, ATV::cpu::Component>(
        m, "QmmmMechanical",
        "Vacuum RHF plus shifted LJ and bare Coulomb across atoms.qm. "
        "Use with Evaluate. Energies and cutoff follow run units. "
        "Coordinates and classical charges must be finite on every row. "
        "Periodic QM regions must fit in the nearest images around the first "
        "QM atom. Each link uses the nearest MM image to its QM host. "
        "Link bonds must have nonzero length after imaging.")
        .def(nb::init<std::vector<ATV::LJTypeCoeff>, double>(),
             nb::arg("cross_lj"), nb::arg("lj_cutoff"))
        .def(
            "set_engine",
            [](QmmmMechanical& self, MethodHandle<RHF>& engine) {
                self.set_engine_ref(engine.method);
            },
            nb::arg("engine"), nb::keep_alive<1, 2>(),
            "Borrow an RHF method and retain it for the coupling lifetime.")
        .def_prop_rw(
            "link_scale",
            [](QmmmMechanical& self) { return self.link_scale(); },
            [](QmmmMechanical& self, double g) { self.link_scale() = g; },
            "Fraction along each cut from QM to MM, between zero and one.")
        .def("last_qm_energy", &QmmmMechanical::last_qm_energy,
             "Vacuum energy of the capped QM region.")
        .def("last_mm_energy", &QmmmMechanical::last_mm_energy,
             "Sum of classical cross energies.")
        .def("last_coul_energy", &QmmmMechanical::last_coul_energy,
             "Classical cross Coulomb energy.")
        .def("last_n_links", &QmmmMechanical::last_n_links,
             "Number of link hydrogens.");
#endif
    rhf.def_prop_rw(
        "ri",
        [](const MethodHandle<RHF>& self) {
            const auto mode = self.method.ri;
            return mode == RI::None ? "none" : mode == RI::J ? "J" : "JK";
        },
        [](MethodHandle<RHF>& self, const std::string& mode) {
            if (mode == "none")
                self.method.ri = RI::None;
            else if (mode == "J")
                self.method.ri = RI::J;
            else if (mode == "JK")
                self.method.ri = RI::JK;
            else
                throw std::invalid_argument("ri must be 'none', 'J' or 'JK'");
        },
        "Use exact RHF ('none', default), fit Coulomb ('J') or fit Coulomb and "
        "exchange ('JK'). Both fits enable RI-MP2 energies.");
    rhf.def_prop_rw(
        "aux_basis",
        [](const MethodHandle<RHF>& self) {
            return aux_basis_name(self.method.aux_basis);
        },
        [](MethodHandle<RHF>& self, const std::string& name) {
            if (name != aux_basis_name(AuxBasis::Def2JKFIT))
                throw std::invalid_argument(
                    std::string("aux_basis must be ")
                    + aux_basis_name(AuxBasis::Def2JKFIT));
            self.method.aux_basis = AuxBasis::Def2JKFIT;
        },
        "Auxiliary basis for fitted RHF and RI-MP2 (def2-universal-jkfit).");

    auto bind_esp = [&]<class Model>(const char* name, const char* doc) {
        nb::class_<Model>(m, name, doc)
            .def(nb::init<>())
            .def(
                "grid",
                [](const Model& model, nb::object frame) {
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
                [](const Model& model, const MethodHandle<RHF>& rhf,
                   nb::object frame) {
                    if (!rhf.completed || !rhf.method.converged()
                        || !rhf.method.has_result())
                        throw std::runtime_error(
                            "ESP fit requires a completed, converged RHF run");
                    if (!rhf.method.ghost_atoms.empty())
                        throw std::invalid_argument(
                            "ESP fits do not support ghost atoms");
                    auto ref = borrow_molpy_frame(frame);
                    auto work = ATV::cpu::from_molpy(*ref);
                    auto outputs = rhf.method.result_handle();
                    nb::gil_scoped_release release;
                    return model.fit(outputs, work);
                },
                nb::arg("rhf"), nb::arg("frame"),
                "Fit charges in Frame order and charge units from the latest "
                "converged RHF density. Supply the same geometry, species and "
                "atom order as the solve. This is not checked. Ghost atoms "
                "raise ValueError.");
    };
    bind_esp.operator()<ATV::cpu::MKCharges>(
        "MKCharges", "Merz-Kollman ESP fit on nested Bondi shells.");
    bind_esp.operator()<ATV::cpu::ChelpgCharges>(
        "ChelpgCharges", "CHELPG ESP fit on a 0.3 angstrom cubic grid.");

    struct CPCM {
        ATV::cpu::scf::WithSolvent<RHF> solvent;
        // Frame conversion can fail before the native solve starts.
        bool completed = false;

        bool converged() const { return completed && solvent.mf.has_result(); }

        const ATV::cpu::scf::WithSolvent<RHF>& result() const {
            if (!converged())
                throw std::runtime_error("CPCM requires a converged run");
            return solvent;
        }
    };
    nb::class_<CPCM>(
        m, "CPCM",
        "Closed-shell molecular RHF in a C-PCM dielectric (x=0). "
        "The cavity supports only H, He, C, N, O, F, Ne, P, S, Cl and Br. "
        "For other elements run(frame) raises ValueError even if the basis "
        "covers them. The basis must also cover every atom. "
        "Each scaled modified Bondi sphere starts with 302 Lebedev points.")
        .def(
            "__init__",
            [](CPCM* self, const std::string& basis, double eps,
               double radii_scale, int charge, double tol, int max_iter) {
                if (!std::isfinite(eps) || eps <= 0)
                    throw std::invalid_argument(
                        "eps must be finite and positive");
                if (!std::isfinite(radii_scale) || radii_scale <= 0)
                    throw std::invalid_argument(
                        "radii_scale must be finite and positive");
                new (self)
                    CPCM{{RHF{basis_from_name(basis), charge, tol, max_iter},
                          ATV::cpu::scf::SolventModel::CPCM, eps}};
                self->solvent.radii_scale = radii_scale;
            },
            nb::arg("basis"), nb::arg("eps") = 78.4,
            nb::arg("radii_scale") = 1.2, nb::arg("charge") = 0,
            nb::arg("tol") = 1e-9, nb::arg("max_iter") = 100)
        .def(
            "run",
            [](CPCM& self, nb::object frame) {
                self.completed = false;
                auto fref = borrow_molpy_frame(frame);
                auto work = ATV::cpu::from_molpy(*fref);
                {
                    nb::gil_scoped_release release;
                    self.solvent.run(work);
                }
                ATV::cpu::to_molpy(work, *fref);
                self.completed = true;
            },
            nb::arg("frame"),
            "Solve self-consistently and write total energy in Frame units.")
        .def(
            "e_solvent",
            [](const CPCM& self) { return self.result().e_solvent(); },
            "Electrostatic solvation free energy (Hartree). Raises "
            "RuntimeError without a converged run.")
        .def(
            "energy",
            [](const CPCM& self) { return self.result().mf.energy(); },
            "Total energy including solvent (Hartree). Raises RuntimeError "
            "without a converged run.")
        .def("converged", &CPCM::converged,
             "Whether the latest run completed and converged.")
        .def(
            "iterations",
            [](const CPCM& self) {
                return self.completed ? self.solvent.mf.iterations() : 0;
            },
            "Latest iteration count, or zero before a run or after an "
            "exception.");

    using ATV::cpu::scf::ExcitationChannel;
    using ATV::cpu::scf::ExcitedStatesResult;
    using CIS = ATV::cpu::scf::TDA<RHF>;
    nb::enum_<ExcitationChannel>(m, "ExcitationChannel",
                                 "Closed-shell spin channel.")
        .value("singlet", ExcitationChannel::singlet)
        .value("triplet", ExcitationChannel::triplet);
    nb::class_<ExcitedStatesResult>(
        m, "ExcitedStatesResult",
        "Excitations in ascending energy order. Array properties return "
        "independent float64 copies.")
        .def_ro("channel", &ExcitedStatesResult::channel,
                "Closed-shell spin channel. For unrestricted response, singlet "
                "is a placeholder and does not imply spin purity.")
        .def_ro("tda", &ExcitedStatesResult::tda,
                "Whether the Tamm-Dancoff approximation was used.")
        .def_ro("alda", &ExcitedStatesResult::alda,
                "Whether the ALDA kernel was applied.")
        .def_prop_ro(
            "energy_ev",
            [](const ExcitedStatesResult& r) {
                return to_vector_array(r.energy_ev);
            },
            nb::rv_policy::move,
            "Excitation energies in eV, shape (n_states,).")
        .def_prop_ro(
            "oscillator_strength",
            [](const ExcitedStatesResult& r) {
                return to_vector_array(r.oscillator_strength);
            },
            nb::rv_policy::move,
            "Dimensionless length-gauge strengths, shape (n_states,).")
        .def_prop_ro(
            "transition_dipole_au",
            [](const ExcitedStatesResult& r) {
                const auto& mu = r.transition_dipole_au;
                return to_matrix_array({mu.data(), mu.size()},
                                       r.energy_ev.size(), 3);
            },
            nb::rv_policy::move,
            "Cartesian transition moments in e Bohr, shape (n_states, 3).");
    nb::class_<CIS>(
        m, "TDA",
        "CIS on a retained RHF reference. Call rhf.run(frame) before TDA.run.")
        .def(
            "__init__",
            [](CIS* self, MethodHandle<RHF>& ref) {
                new (self) CIS(ref.method);
            },
            nb::arg("rhf"), nb::keep_alive<1, 2>())
        .def("run", &CIS::run, nb::arg("n_states"),
             nb::arg("channel") = ExcitationChannel::singlet,
             nb::call_guard<nb::gil_scoped_release>(),
             "Return the lowest n_states roots (1 to n_occ * n_virt) of the "
             "selected channel.")
        .def(
            "nac_vectors",
            [](const CIS& self, nb::object frame, int i, int j) {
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
            [](const CIS& self, nb::object frame, int i, int j) {
                auto fref = borrow_molpy_frame(frame);
                auto work = ATV::cpu::from_molpy(*fref);
                nb::gil_scoped_release release;
                return self.nac_strength(work, i, j);
            },
            nb::arg("frame"), nb::arg("state_i") = 0, nb::arg("state_j") = 1,
            "Euclidean norm of nac_vectors in inverse Frame length.")
        .def(
            "forces",
            [](const CIS& self, nb::object frame, int state, double h,
               bool analytic) {
                auto ref = borrow_molpy_frame(frame);
                auto work = ATV::cpu::from_molpy(*ref);
                std::vector<double> values;
                {
                    nb::gil_scoped_release release;
                    values = self.forces(work, state, h, analytic);
                }
                return to_force_array(values);
            },
            nb::arg("frame"), nb::arg("state") = 0, nb::arg("h") = 1e-3,
            nb::arg("analytic") = true,
            "Compute total RHF plus singlet excitation forces for an isolated "
            "zero-based root. "
            "Returns an owned (N,3) float64 array in Frame force units without "
            "writing Frame fields. "
            "A fresh RHF is solved. Set analytic=False for central differences "
            "with h in Frame length units.");
    using TDHF = ATV::cpu::scf::TDHF<RHF>;
    nb::class_<TDHF>(
        m, "TDHF",
        "Full TDHF on a retained RHF reference. Call rhf.run(frame) first.")
        .def(
            "__init__",
            [](TDHF* self, MethodHandle<RHF>& ref) {
                new (self) TDHF(ref.method);
            },
            nb::arg("rhf"), nb::keep_alive<1, 2>())
        .def("run", &TDHF::run, nb::arg("n_states"),
             nb::arg("channel") = ExcitationChannel::singlet,
             nb::call_guard<nb::gil_scoped_release>(),
             "Return the lowest n_states roots (1 to n_occ * n_virt) in eV, "
             "transition dipoles in atomic units and dimensionless strengths. "
             "An unstable channel raises RuntimeError.");
    using RHFHessian = ScfHessian<RHF>;
    nb::class_<RHFHessian>(
        m, "RHFHessian",
        "Analytic Cartesian Hessian. Keeps the RHF reference alive.")
        .def(nb::init<MethodHandle<RHF>&>(), nb::arg("rhf"),
             nb::keep_alive<1, 2>())
        .def("run", &RHFHessian::run, nb::arg("frame"),
             "Run fresh RHF and nuclear CPHF. Return an independent float64 "
             "(3N, 3N) array in eV/Å², atom-major xyz order. Write the RHF "
             "energy to frame.meta['energy'] in the Frame units.");

    using Stability = ATV::cpu::scf::Stability<RHF>;
    using ATV::cpu::scf::StabilityResult;
    nb::class_<StabilityResult>(
        m, "StabilityResult",
        "Lowest real singlet and triplet A+B roots in Hartree. "
        "A root below -1e-8 Ha indicates instability.")
        .def_ro("internal_eigenvalue", &StabilityResult::internal_eigenvalue)
        .def_ro("external_eigenvalue", &StabilityResult::external_eigenvalue)
        .def_ro("internal_stable", &StabilityResult::internal_stable)
        .def_ro("external_stable", &StabilityResult::external_stable)
        .def_prop_ro(
            "rotated_C",
            [](const StabilityResult& result) {
                const xt::xtensor<double, 2, xt::layout_type::row_major> c =
                    result.rotated_C;
                return to_matrix_array({c.data(), c.size()}, c.shape()[0],
                                       c.shape()[1]);
            },
            nb::rv_policy::move,
            "Owned AO-by-MO alpha seed, unchanged for a stable triplet "
            "channel.");
    nb::class_<Stability>(m, "Stability",
                          "Real closed-shell RHF orbital stability.")
        .def(
            "__init__",
            [](Stability* self, MethodHandle<RHF>& ref) {
                new (self) Stability(ref.method);
            },
            nb::arg("rhf"), nb::keep_alive<1, 2>())
        .def("run", &Stability::run, nb::call_guard<nb::gil_scoped_release>(),
             "Analyze the most recent converged determinant without rerunning "
             "RHF.");

    nb::class_<MP2Result>(m, "MP2Result",
                          "Canonical or fitted MP2 energies in Hartree.")
        .def_ro("e_tot", &MP2Result::e_tot)
        .def_ro("e_corr", &MP2Result::e_corr)
        .def_ro("e_corr_os", &MP2Result::e_corr_os)
        .def_ro("e_corr_ss", &MP2Result::e_corr_ss)
        .def_ro("frozen", &MP2Result::frozen)
        .def_ro("ri", &MP2Result::ri);
    using ATV::scf::RTSample;
    using ATV::scf::RTTrajectory;
    nb::class_<RTSample>(m, "RTSample",
                         "A dipole and density diagnostics in atomic units.")
        .def_ro("time", &RTSample::time)
        .def_ro("dipole", &RTSample::dipole)
        .def_ro("electrons", &RTSample::electrons)
        .def_ro("hermiticity", &RTSample::hermiticity)
        .def_ro("idempotency", &RTSample::idempotency)
        .def_ro("density", &RTSample::density,
                "Column-major complex AO density, empty between snapshots.");
    nb::class_<RTTrajectory>(m, "RTTrajectory",
                             "Pre-kick, post-kick and completed-step samples.")
        .def_ro("nao", &RTTrajectory::nao)
        .def_ro("samples", &RTTrajectory::samples);
    bind_rt_td<ATV::cpu::scf::RTTDHF, MethodHandle<RHF>>(m, "RTTDHF");
    bind_restricted_mp<ATV::cpu::scf::MP2<RHF>, MethodHandle<RHF>, nullptr,
                       true>(
        m, "MP2",
        "Closed-shell MP2. e_corr = os_scale * e_corr_os + ss_scale * "
        "e_corr_ss. Set rhf.ri to 'J' or 'JK' to reuse the RHF fit for "
        "RI-MP2.");

    using Adc = ATV::cpu::scf::ADC<RHF>;
    using ATV::cpu::scf::ADC2Result;
    nb::class_<ADC2Result>(m, "ADC2Result",
                           "Neutral singlet excitations and MP2 correlation.")
        .def_ro("energy_ev", &ADC2Result::energy_ev,
                "Ascending singlet excitation energies in eV.")
        .def_ro("e_corr_mp2_ha", &ADC2Result::e_corr_mp2_ha,
                "MP2 correlation energy in Hartree.");
    using ATV::cpu::scf::EAADC2Result;
    nb::class_<EAADC2Result>(
        m, "EAADC2Result",
        "Strict electron attachment on a closed-shell reference.")
        .def_ro("energy_ev", &EAADC2Result::energy_ev,
                "Signed E(N+1) - E(N) in eV, in ascending order.")
        .def_ro("spec_factor", &EAADC2Result::spec_factor,
                "Dimensionless spin-summed pole strengths in energy order.")
        .def_ro("e_corr_mp2_ha", &EAADC2Result::e_corr_mp2_ha,
                "MP2 correlation energy in Hartree.");
    using ATV::cpu::scf::IPADC2Result;
    nb::class_<IPADC2Result>(
        m, "IPADC2Result",
        "Ionization energies and all-electron MP2 correlation.")
        .def_ro("energy_ev", &IPADC2Result::energy_ev,
                "Ascending ionization energies in eV.")
        .def_ro("e_corr_mp2_ha", &IPADC2Result::e_corr_mp2_ha,
                "MP2 correlation energy in Hartree.");
    nb::class_<Adc>(m, "ADC",
                    "ADC using the latest run of a retained closed-shell "
                    "RHF reference.")
        .def(
            "__init__",
            [](Adc* self, MethodHandle<RHF>& rhf) {
                new (self) Adc(rhf.method);
            },
            nb::arg("rhf"), nb::keep_alive<1, 2>())
        .def("adc2", &Adc::adc2, nb::arg("n_states") = 1,
             nb::call_guard<nb::gil_scoped_release>(),
             "Return the lowest n_states ADC(2) singlet excitations.")
        .def("adc2x", &Adc::adc2x, nb::arg("n_states") = 1,
             nb::call_guard<nb::gil_scoped_release>(),
             "Return the lowest n_states ADC(2)-x singlet excitations.")
        .def(
            "ea_adc2", &Adc::ea_adc2, nb::arg("n_states") = 1,
            nb::call_guard<nb::gil_scoped_release>(),
            "Return the lowest n_states signed attachments and pole strengths. "
            "For o occupied and v virtual orbitals request 1 to v + o*v*v "
            "roots.")
        .def("ip_adc2", &Adc::ip_adc2, nb::arg("n_states") = 1,
             nb::call_guard<nb::gil_scoped_release>(),
             "Return the lowest n_states ionizations, up to the occupied "
             "orbital count.")
        .def("cvs_ip_adc2", &Adc::cvs_ip_adc2, nb::arg("n_core"),
             nb::arg("n_states") = 1, nb::call_guard<nb::gil_scoped_release>(),
             "Return the lowest n_states roots with a hole in the lowest "
             "n_core occupied orbitals.");

    nb::class_<MP3Result>(m, "MP3Result", "Canonical RMP3 energies in Hartree.")
        .def_ro("e_tot", &MP3Result::e_tot)
        .def_ro("e_corr", &MP3Result::e_corr)
        .def_ro("e_corr_mp2", &MP3Result::e_corr_mp2)
        .def_ro("e_corr_mp3", &MP3Result::e_corr_mp3)
        .def_ro("frozen", &MP3Result::frozen);
    using RMP2 = ATV::cpu::scf::MP2<RHF>;
    using MP2Handle = ReferenceRun<RMP2, MethodHandle<RHF>>;
    struct MP2Hessian {
        MP2Handle& mp2;
    };
    nb::class_<MP2Hessian>(m, "MP2Hessian",
                           "Cartesian all-electron RHF-MP2 energy Hessian.")
        .def(nb::init<MP2Handle&>(), nb::arg("mp2"), nb::keep_alive<1, 2>())
        .def(
            "run",
            [](MP2Hessian& self, nb::object frame_obj) {
                self.mp2.reference.completed = false;
                auto fref = borrow_molpy_frame(frame_obj);
                auto work = ATV::cpu::from_molpy(*fref);
                const auto result = [&] {
                    nb::gil_scoped_release release;
                    return ATV::cpu::scf::Hessian<RMP2>{self.mp2.solver}.run(
                        work);
                }();
                ATV::cpu::to_molpy(work, *fref);
                self.mp2.reference.mark_completed();
                const auto& h = result.hessian;
                return to_matrix_array(
                    std::span<const double>(h.data(), h.size()), h.shape()[0],
                    h.shape()[1]);
            },
            nb::arg("frame"),
            "Return the symmetric atom-major energy Hessian in eV/Å² and write "
            "the undisplaced total energy in Frame units.");
    bind_restricted_mp<ATV::cpu::scf::MP3<RHF>, MethodHandle<RHF>>(
        m, "MP3", "Canonical MP3 on a CPU RHF reference.");

    using CC2 = ReferenceRun<ATV::cpu::scf::CC2<RHF>, MethodHandle<RHF>>;
    using ATV::cpu::scf::CC2Result;
    nb::class_<CC2Result>(
        m, "CC2Result",
        "Closed-shell CC2 energies in Hartree and amplitude convergence.")
        .def_ro("e_corr", &CC2Result::e_corr)
        .def_ro("e_tot", &CC2Result::e_tot)
        .def_ro("iterations", &CC2Result::iterations)
        .def_ro("converged", &CC2Result::converged);
    nb::class_<CC2>(m, "CC2",
                    "Closed-shell RHF CC2 energy without gradients. Set "
                    "diis=False for Jacobi updates. "
                    "tol bounds the largest absolute amplitude change.")
        .def(
            "__init__",
            [](CC2* self, MethodHandle<RHF>& rhf, bool diis, double tol,
               int max_iter) { new (self) CC2(rhf, diis, tol, max_iter); },
            nb::arg("rhf"), nb::arg("diis") = true, nb::arg("tol") = 1e-10,
            nb::arg("max_iter") = 100, nb::keep_alive<1, 2>())
        .def_prop_ro("diis", [](const CC2& self) { return self.solver.diis; })
        .def_prop_ro("tol", [](const CC2& self) { return self.solver.tol; })
        .def_prop_ro("max_iter",
                     [](const CC2& self) { return self.solver.max_iter; })
        .def("converged",
             [](const CC2& self) { return self.solver.converged(); })
        .def("run", &CC2::run<>, nb::arg("frame"),
             "Run fresh RHF and CC2. Return CC2Result in Hartree and write "
             "the total to frame.meta['energy'] in Frame units. Raises "
             "ValueError if amplitudes fail to converge.");

    using Nevpt = ReferenceRun<ATV::cpu::scf::NEVPT2<RHF>, MethodHandle<RHF>>;
    using ATV::cpu::scf::NEVPT2Result;
    nb::class_<NEVPT2Result>(
        m, "NEVPT2Result",
        "SC-NEVPT2 energies in Hartree and active-space dimensions.")
        .def_ro("e_casscf", &NEVPT2Result::e_casscf)
        .def_ro("e_corr", &NEVPT2Result::e_corr)
        .def_ro("e_nevpt2", &NEVPT2Result::e_nevpt2)
        .def_ro("ncore", &NEVPT2Result::ncore)
        .def_ro("ncas", &NEVPT2Result::ncas)
        .def_ro("nelecas", &NEVPT2Result::nelecas)
        .def_ro("nvirt", &NEVPT2Result::nvirt)
        .def_ro("converged", &NEVPT2Result::converged);
    nb::class_<Nevpt>(
        m, "NEVPT2",
        "State-specific strongly contracted NEVPT2 on closed-shell RHF.")
        .def(nb::init<MethodHandle<RHF>&>(), nb::arg("rhf"),
             nb::keep_alive<1, 2>())
        .def("run", &Nevpt::run<int, int>, nb::arg("frame"), nb::arg("ncas"),
             nb::arg("nelecas"),
             "Run fresh RHF and CASSCF with ncas orbitals and nelecas "
             "electrons (even). Return energies in Hartree, e_corr relative to "
             "CASSCF. Frame retains RHF energy in its units.");

    using ATV::cpu::scf::CASCIResult;
    using RestrictedCASCI =
        ReferenceRun<ATV::cpu::scf::CASCI<RHF>, MethodHandle<RHF>>;
    nb::class_<CASCIResult>(
        m, "CASCIResult",
        "Closed-shell CASCI energies in Hartree and orbital counts.")
        .def_ro("e_cas", &CASCIResult::e_cas,
                "Total minus nuclear repulsion and frozen-core energy [Ha].")
        .def_ro("e_casci", &CASCIResult::e_casci,
                "Total energy including nuclei and core [Ha].")
        .def_ro("e_corr", &CASCIResult::e_corr, "Total minus RHF energy [Ha].")
        .def_ro("ncas", &CASCIResult::ncas)
        .def_ro("nelecas", &CASCIResult::nelecas)
        .def_ro("ncore", &CASCIResult::ncore);
    nb::class_<RestrictedCASCI>(m, "CASCI",
                                "Dense active-space CI on fixed RHF orbitals.")
        .def(nb::init<MethodHandle<RHF>&>(), nb::arg("rhf"),
             nb::keep_alive<1, 2>())
        .def(
            "run", &RestrictedCASCI::run<int, int>, nb::arg("frame"),
            nb::arg("ncas"), nb::arg("nelecas"),
            "Converge RHF and solve for an even active electron count in up to "
            "14 spatial orbitals and 2000 determinants. Return energies in "
            "Hartree and leave the RHF energy in Frame units.");

    using FullCI = ReferenceRun<ATV::cpu::scf::FCI<RHF>, MethodHandle<RHF>>;
    using ATV::cpu::scf::FCIResult;
    nb::class_<FCIResult>(m, "FCIResult",
                          "Full CI total and correlation energies in Hartree.")
        .def_ro("e_fci", &FCIResult::e_fci)
        .def_ro("e_corr", &FCIResult::e_corr);
    nb::class_<FullCI>(
        m, "FCI",
        "Full configuration interaction on a closed-shell RHF reference.")
        .def(nb::init<MethodHandle<RHF>&>(), nb::arg("rhf"),
             nb::keep_alive<1, 2>())
        .def("run", &FullCI::run<>, nb::arg("frame"),
             "Run fresh RHF and full CI. Return FCIResult in Hartree and leave "
             "the RHF energy in frame.meta['energy'] in Frame units. "
             "rhf.mulliken() reads the resulting RHF determinant.");

    using CasscfHandle =
        ReferenceRun<ATV::cpu::scf::CASSCF<RHF>, MethodHandle<RHF>>;
    using ATV::cpu::scf::CASSCFResult;
    nb::class_<CASSCFResult>(m, "CASSCFResult",
                             "Optimized total and correlation energies in "
                             "Hartree, active space and macroiteration count.")
        .def_prop_ro(
            "density",
            [](const CASSCFResult& r) {
                const auto& d = r.density;
                return to_matrix_array({d.data(), d.size()}, d.shape(0),
                                       d.shape(1));
            },
            nb::rv_policy::move,
            "Spin-summed AO one-particle density (copy). Tr(P S) counts "
            "electrons.")
        .def_ro("root_energies", &CASSCFResult::root_energies)
        .def_ro("orbital_gradient_norm", &CASSCFResult::orbital_gradient_norm)
        .def_ro("e_casscf", &CASSCFResult::e_casscf)
        .def_ro("e_corr", &CASSCFResult::e_corr)
        .def_ro("ncas", &CASSCFResult::ncas)
        .def_ro("nelecas", &CASSCFResult::nelecas)
        .def_ro("ncore", &CASSCFResult::ncore)
        .def_ro("iterations", &CASSCFResult::iterations)
        .def_ro("converged", &CASSCFResult::converged);

    nb::class_<CasscfHandle>(
        m, "CASSCF",
        "Closed-shell orbital-optimized active-space energy. Keeps rhf alive. "
        "Without weights, orb_tol defaults to max(rhf.tol, 1e-8) Hartree and "
        "max_macro to 50. With weights, orb_tol defaults to 1e-8 Hartree "
        "and max_macro to 500.")
        .def(nb::init<MethodHandle<RHF>&, int, int>(), nb::arg("rhf"),
             nb::arg("ncas"), nb::arg("nelecas"), nb::keep_alive<1, 2>())
        .def(nb::init<MethodHandle<RHF>&, int, int, double, int>(),
             nb::arg("rhf"), nb::arg("ncas"), nb::arg("nelecas"),
             nb::arg("orb_tol"), nb::arg("max_macro"), nb::keep_alive<1, 2>())
        .def(
            "forces",
            [](CasscfHandle& self, nb::object frame) {
                auto result = self.invoke(frame, [&](auto& work) {
                    return self.solver.forces(work);
                });
                return to_force_array(std::span<const double>(
                    result.forces.data(), result.forces.size()));
            },
            nb::arg("frame"),
            "Stationary single-root nuclear forces (eV/Å), Cartesian RHF only. "
            "Writes energy and forces in Frame units.")
        .def(nb::init<MethodHandle<RHF>&, int, int, std::vector<double>, double,
                      int>(),
             nb::arg("rhf"), nb::arg("ncas"), nb::arg("nelecas"),
             nb::arg("weights"), nb::arg("orb_tol") = 1e-8,
             nb::arg("max_macro") = 500, nb::keep_alive<1, 2>(),
             "Optimize a weighted average of the lowest Ms=0 roots (possibly "
             "different spins). "
             "Finite nonnegative weights must sum to one. Energies and packed "
             "orbital gradient norm use Hartree.")
        .def("run", &CasscfHandle::run<>, nb::arg("frame"),
             "Solve RHF afresh and optimize the orbitals. Write the correlated "
             "total in Frame units and return CASSCFResult. RHF populations "
             "refer to the new reference determinant after success. Invalid "
             "active spaces or unconverged orbital iterations raise "
             "ValueError.");

    using SelectedCI =
        ReferenceRun<ATV::cpu::scf::SelectedCI, MethodHandle<RHF>>;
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
            [](const SelectedCIResult& r) {
                return to_owned_array<Masks>(r.alpha(), {r.alpha().size()});
            },
            nb::rv_policy::move,
            "Sorted alpha masks. Bit zero is the lowest MO.")
        .def_prop_ro(
            "beta",
            [](const SelectedCIResult& r) {
                return to_owned_array<Masks>(r.beta(), {r.beta().size()});
            },
            nb::rv_policy::move,
            "Sorted beta masks. Bit zero is the lowest MO.")
        .def_prop_ro(
            "coefficients",
            [](const SelectedCIResult& r) {
                return to_matrix_array(r.coefficients(), r.alpha().size(),
                                       r.beta().size());
            },
            nb::rv_policy::move,
            "Normalized amplitudes with alpha rows and beta columns.");

    nb::class_<SelectedCI>(
        m, "SelectedCI",
        "One variational ground state on molecular RHF. Selection, tolerances "
        "and shift in Hartree. Pruning uses spin marginal norms.")
        .def(
            "__init__",
            [](SelectedCI* self, MethodHandle<RHF>& rhf, double select_cutoff,
               double ci_coeff_cutoff, double tol, double start_tol,
               double tol_decay_rate, double level_shift, int max_space,
               int max_cycle, int max_strings) {
                SelectedCI handle(rhf);
                auto& ci = handle.solver;
                ci.select_cutoff = select_cutoff;
                ci.ci_coeff_cutoff = ci_coeff_cutoff;
                ci.tol = tol;
                ci.start_tol = start_tol;
                ci.tol_decay_rate = tol_decay_rate;
                ci.level_shift = level_shift;
                ci.max_space = max_space;
                ci.max_cycle = max_cycle;
                ci.max_strings = max_strings;
                ATV::cpu::scf::internal::validate_selected_ci(
                    ci, ATV::cpu::scf::internal::selected_ci_cpu_width);
                new (self) SelectedCI(handle);
            },
            nb::arg("rhf"), nb::kw_only(), nb::arg("select_cutoff") = 1e-3,
            nb::arg("ci_coeff_cutoff") = 1e-4, nb::arg("tol") = 1e-12,
            nb::arg("start_tol") = 3e-4, nb::arg("tol_decay_rate") = 0.3,
            nb::arg("level_shift") = 1e-3, nb::arg("max_space") = 12,
            nb::arg("max_cycle") = 100, nb::arg("max_strings") = 512,
            nb::keep_alive<1, 2>())
        .def_prop_ro(
            "select_cutoff",
            [](const SelectedCI& self) { return self.solver.select_cutoff; })
        .def_prop_ro(
            "ci_coeff_cutoff",
            [](const SelectedCI& self) { return self.solver.ci_coeff_cutoff; })
        .def_prop_ro("tol",
                     [](const SelectedCI& self) { return self.solver.tol; })
        .def_prop_ro(
            "start_tol",
            [](const SelectedCI& self) { return self.solver.start_tol; })
        .def_prop_ro(
            "tol_decay_rate",
            [](const SelectedCI& self) { return self.solver.tol_decay_rate; })
        .def_prop_ro(
            "level_shift",
            [](const SelectedCI& self) { return self.solver.level_shift; })
        .def_prop_ro(
            "max_space",
            [](const SelectedCI& self) { return self.solver.max_space; })
        .def_prop_ro(
            "max_cycle",
            [](const SelectedCI& self) { return self.solver.max_cycle; })
        .def_prop_ro(
            "max_strings",
            [](const SelectedCI& self) { return self.solver.max_strings; })
        .def("run", &SelectedCI::run<>, nb::arg("frame"),
             "Run fresh RHF and adaptive CI. Return a SelectedCIResult and "
             "publish the total in Frame units.");

    using ATV::cpu::scf::DirectRPAResult;
    nb::class_<DirectRPAResult>(
        m, "DirectRPAResult",
        "Read-only correlation energy, total energy, singlet A trace and "
        "complete ascending singlet spectrum, all in Hartree.")
        .def_ro("e_corr", &DirectRPAResult::e_corr)
        .def_ro("e_tot", &DirectRPAResult::e_tot)
        .def_ro("tr_A", &DirectRPAResult::tr_A)
        .def_ro("omega_ha", &DirectRPAResult::omega_ha);

    struct DirectResponse {
        MethodHandle<RHF>& rhf;
    };
    nb::class_<DirectResponse>(
        m, "DirectRPA",
        "Retain a closed-shell RHF reference for exact Coulomb direct RPA.")
        .def(nb::init<MethodHandle<RHF>&>(), nb::arg("rhf"),
             nb::keep_alive<1, 2>())
        .def(
            "run",
            [](const DirectResponse& self) {
                if (!self.rhf.completed)
                    throw std::runtime_error(
                        "DirectRPA::run requires a completed RHF solve");
                return ATV::cpu::scf::DirectRPA<RHF>{self.rhf.method}.run();
            },
            nb::call_guard<nb::gil_scoped_release>(),
            "Return DirectRPAResult without changing the Frame. The latest "
            "rhf.run(frame) must have completed and converged.");

    using SpectralGW = ATV::cpu::scf::G0W0<RHF>;
    using ATV::cpu::scf::G0W0Result;
    nb::class_<G0W0Result>(
        m, "G0W0Result",
        "RHF and quasiparticle spectra in MO order (Hartree). Gap, IP "
        "(-HOMO) and EA (+LUMO) are in eV. Check converged before use.")
        .def_ro("qp_energy_ha", &G0W0Result::qp_energy_ha)
        .def_ro("mf_energy_ha", &G0W0Result::mf_energy_ha)
        .def_ro("n_occ", &G0W0Result::n_occ)
        .def_ro("converged", &G0W0Result::converged)
        .def_ro("gap_ev", &G0W0Result::gap_ev)
        .def_ro("ip_ev", &G0W0Result::ip_ev)
        .def_ro("ea_ev", &G0W0Result::ea_ev);
    nb::class_<SpectralGW>(m, "G0W0",
                           "Spectral G0W0 with direct-RPA screening on RHF.")
        .def(
            "__init__",
            [](SpectralGW* self, MethodHandle<RHF>& rhf) {
                new (self) SpectralGW(rhf.method);
            },
            nb::arg("rhf"), nb::keep_alive<1, 2>())
        .def("run", &SpectralGW::run, nb::call_guard<nb::gil_scoped_release>(),
             "Reuse the converged RHF determinant without changing the Frame. "
             "Return G0W0Result with converged true only if every nonlinear "
             "root has residual below 1e-8 Hartree.");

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
           [](MethodHandle<UHF>* self, const std::string& basis, int n_alpha,
              int n_beta, int charge, double tol, int max_iter) {
               new (self) MethodHandle<UHF>(basis_from_name(basis), n_alpha,
                                            n_beta, charge, tol, max_iter);
           },
           nb::arg("basis"), nb::arg("n_alpha"), nb::arg("n_beta"),
           nb::arg("charge") = 0, nb::arg("tol") = 1.0e-8,
           nb::arg("max_iter") = 100,
           "Construct with basis-set name, the spin-up (alpha) and spin-down "
           "(beta) electron counts, molecular charge [e], SCF tolerance on "
           "the energy change per iteration [Hartree] and the iteration cap. "
           "n_alpha - n_beta = M - 1 for spin multiplicity M = 2S + 1 "
           "(1 singlet, 2 doublet, 3 triplet), and n_alpha + n_beta must "
           "equal N_e = sum(Z - N_core) - charge. An occupation "
           "mismatch raises ValueError at run() / forces(), when the frame "
           "fixes N_e. An unknown basis name raises ValueError here.")
        .def_prop_ro(
            "n_alpha",
            [](const MethodHandle<UHF>& self) { return self.method.n_alpha; },
            "Spin-up electron count fixed at construction (read-only).")
        .def_prop_ro(
            "n_beta",
            [](const MethodHandle<UHF>& self) { return self.method.n_beta; },
            "Spin-down electron count fixed at construction (read-only).");
    uhf.def(
        "initial_density",
        [](const MethodHandle<UHF>& self, nb::object frame,
           bool with_overlap) -> nb::tuple {
            auto fref = borrow_molpy_frame(frame);
            auto work = ATV::cpu::from_molpy(*fref);
            ATV::cpu::scf::RealMatrix overlap;
            auto seed = [&] {
                nb::gil_scoped_release release;
                return self.method.initial_density(
                    work, with_overlap ? &overlap : nullptr);
            }();
            const auto n = seed.P_alpha.shape()[0];
            auto array = [n](const auto& matrix) {
                return to_matrix_array({matrix.data(), matrix.size()}, n, n);
            };
            if (with_overlap)
                return nb::make_tuple(array(seed.P_alpha), array(seed.P_beta),
                                      array(overlap));
            return nb::make_tuple(array(seed.P_alpha), array(seed.P_beta));
        },
        nb::arg("frame"), nb::kw_only(), nb::arg("with_overlap") = false,
        "Return owned (alpha, beta) cold-start densities in native AO order. "
        "MINAO also projects onto full-rank spherical all-electron targets. "
        "With with_overlap=True append the AO overlap S. No SCF iterations, "
        "history reuse or changes to the frame or last result.");
    uhf.def(
        "with_lowdin",
        [](MethodHandle<UHF>& self, bool enabled) -> MethodHandle<UHF>& {
            self.options.delta_scf_lowdin = enabled;
            return self;
        },
        nb::arg("enabled") = true, nb::rv_policy::reference_internal,
        "Return this UHF instance and enable excited-state Löwdin charge and "
        "spin for subsequent delta_scf calls. Pass False to disable.");
    bind_single_point(uhf);
    bind_npa<ATV::cpu::scf::NPA>(uhf);

    using UHFTDA = ATV::cpu::scf::TDA<UHF>;
    nb::class_<UHFTDA>(
        m, "UHFTDA",
        "Spin-conserving CIS on a retained UHF reference. Run mf.run(frame) "
        "before requesting roots.")
        .def(
            "__init__",
            [](UHFTDA* self, const MethodHandle<UHF>& mf) {
                new (self) UHFTDA(mf.method);
            },
            nb::arg("mf"), nb::keep_alive<1, 2>())
        .def("run", &UHFTDA::run, nb::arg("n_states"),
             nb::call_guard<nb::gil_scoped_release>(),
             "Return the lowest n_states roots above 0.001 Ha as an "
             "ExcitedStatesResult. Dense limit of 512 singles across both "
             "spins.");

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
    using ATV::cpu::scf::CCSDTResult;
    nb::class_<CCSDTResult>(m, "CCSDTResult",
                            "Restricted CCSD(T) energies in Hartree.")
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
    using RestrictedCCSD =
        ReferenceRun<ATV::cpu::scf::CCSD<RHF>, MethodHandle<RHF>>;
    nb::class_<RestrictedCCSD>(
        m, "CCSD",
        "Closed-shell CCSD. Freeze the lowest occupied orbitals in correlation "
        "only. Disable DIIS for Jacobi updates.")
        .def(
            "__init__",
            [](RestrictedCCSD* self, MethodHandle<RHF>& rhf, bool diis,
               double tol, int max_iter, int frozen) {
                new (self) RestrictedCCSD(rhf, diis, frozen, tol, max_iter);
            },
            nb::arg("rhf"), nb::arg("diis") = true, nb::arg("tol") = 1e-10,
            nb::arg("max_iter") = 100, nb::arg("frozen") = 0,
            nb::keep_alive<1, 2>())
        .def_prop_ro(
            "frozen",
            [](const RestrictedCCSD& self) { return self.solver.frozen; })
        .def(
            "ccsd_t",
            [](RestrictedCCSD& self, nb::object frame) {
                return self.invoke(frame, [&](auto& work) {
                    return self.solver.ccsd_t(work);
                });
            },
            nb::arg("frame"),
            "Run fresh RHF and CCSD(T), publish the corrected Frame energy and "
            "return energies in Hartree.")
        .def_prop_ro(
            "diis", [](const RestrictedCCSD& self) { return self.solver.diis; })
        .def_prop_ro("tol",
                     [](const RestrictedCCSD& self) { return self.solver.tol; })
        .def_prop_ro(
            "max_iter",
            [](const RestrictedCCSD& self) { return self.solver.max_iter; })
        .def("converged",
             [](const RestrictedCCSD& self) { return self.solver.converged(); })
        .def(
            "eom_ea_ccsd",
            [](RestrictedCCSD& self, nb::object frame, int states) {
                return self.invoke(frame, [&](auto& work) {
                    return self.solver.eom_ea_ccsd(work, states);
                });
            },
            nb::arg("frame"), nb::arg("n_states") = 1,
            "Return the lowest spatial E(N+1) - E(N) roots in eV and right "
            "residuals in Hartree. Publish the neutral total in Frame units.")
        .def(
            "eom_ip_ccsd",
            [](RestrictedCCSD& self, nb::object frame, int states) {
                return self.invoke(frame, [&](auto& work) {
                    return self.solver.eom_ip_ccsd(work, states);
                });
            },
            nb::arg("frame"), nb::arg("n_states") = 1,
            "Return the lowest spatial E(N-1) - E(N) roots in eV and right "
            "residuals in Hartree. Publish the neutral total in Frame units.")
        .def(
            "cvs_eom_ip_ccsd",
            [](RestrictedCCSD& self, nb::object frame, int core, int states) {
                return self.invoke(frame, [&](auto& work) {
                    return self.solver.cvs_eom_ip_ccsd(work, core, states);
                });
            },
            nb::arg("frame"), nb::arg("n_core"), nb::arg("n_states") = 1,
            "Ionize from the lowest n_core occupied orbitals. Return spatial "
            "roots in eV and projected right residuals in Hartree.")
        .def("run", &RestrictedCCSD::run<>, nb::arg("frame"),
             "Run fresh RHF and CCSD. Return CCSDResult in Hartree and publish "
             "the total in Frame units.");
    bind_uccsd<Uccsd, MethodHandle<UHF>>(m, "UCCSD");

    using ATV::cpu::scf::DeltaScfResult;
    using ATV::cpu::scf::MomStyle;
    nb::enum_<MomStyle>(m, "MomStyle")
        .value("IMOM", MomStyle::IMOM)
        .value("MOM", MomStyle::MOM);
    nb::class_<DeltaScfResult>(
        m, "DeltaScfResult", nb::dynamic_attr(),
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
        [](MethodHandle<UHF>& self, nb::object frame, int from, int to,
           nb::object style, std::optional<bool> request_lowdin) {
            self.completed = false;
            const bool lowdin =
                request_lowdin.value_or(self.options.delta_scf_lowdin);
            MomStyle selection;
            if (nb::isinstance<nb::str>(style)) {
                const auto name = nb::cast<std::string>(style);
                if (name == "imom")
                    selection = MomStyle::IMOM;
                else if (name == "mom")
                    selection = MomStyle::MOM;
                else
                    throw std::invalid_argument(
                        "style must be 'imom' or 'mom'");
            } else {
                selection = nb::cast<MomStyle>(style);
            }
            auto fref = borrow_molpy_frame(frame);
            auto work = ATV::cpu::from_molpy(*fref);
            DeltaScfResult result;
            std::vector<double> charge, spin;
            {
                nb::gil_scoped_release release;
                result = self.method.delta_scf(work, from, to, selection);
                if (!(result.e_excited > result.e_ground))
                    throw std::runtime_error(
                        "UHF.delta_scf: excited root collapsed");
            }
            self.mark_completed();
            if (lowdin) {
                const auto analysis =
                    std::make_shared<ATV::cpu::internal::LowdinAnalysis>(
                        self.method.result_handle(), self.solved_ecp);
                self.lowdin = analysis;
                nb::gil_scoped_release release;
                charge = analysis->charge(work);
                spin = analysis->spin(work);
            }
            auto out = nb::cast(std::move(result));
            out.attr("lowdin_charge") =
                lowdin ? nb::cast(to_vector_array(charge)) : nb::none();
            out.attr("lowdin_spin") =
                lowdin ? nb::cast(to_vector_array(spin)) : nb::none();
            ATV::cpu::to_molpy(work, *fref);
            return out;
        },
        nb::arg("frame"), nb::arg("from_mo"), nb::arg("to_mo"),
        nb::arg("style") = "imom", nb::kw_only(),
        nb::arg("lowdin") = nb::none(),
        "Promote one alpha electron (zero-based occupied to virtual MO). "
        "Use 'imom' for a frozen reference or 'mom' to update it each cycle. "
        "Each call starts a fresh ground-state solve. ECP charges use the "
        "valence nuclear charge. "
        "Return DeltaScfResult and publish the excited energy on success. "
        "lowdin=None uses the with_lowdin setting (off by default). "
        "An explicit bool overrides it for this call only. "
        "lowdin=True adds normalized excited-state charges in frame units and "
        "alpha minus beta electron counts per atom. Invalid promotions raise "
        "ValueError. Failed convergence or root collapse raises RuntimeError.");

    using ATV::cpu::scf::ROHF;
    nb::class_<MethodHandle<ROHF>, ATV::cpu::DriverNode> rohf(
        m, "ROHF",
        "Restricted open-shell Hartree-Fock, Guest-Saunders convention.");
    rohf.def(
            "__init__",
            [](MethodHandle<ROHF>* self, const std::string& basis, int n_alpha,
               int n_beta, int charge, double tol, int max_iter) {
                new (self) MethodHandle<ROHF>(basis_from_name(basis), n_alpha,
                                              n_beta, charge);
                self->method.tol = tol;
                self->method.max_iter = max_iter;
            },
            nb::arg("basis"), nb::arg("n_alpha"), nb::arg("n_beta"),
            nb::arg("charge") = 0, nb::arg("tol") = 1e-10,
            nb::arg("max_iter") = 200)
        .def_prop_ro(
            "n_alpha",
            [](const MethodHandle<ROHF>& self) { return self.method.n_alpha; })
        .def_prop_ro("n_beta", [](const MethodHandle<ROHF>& self) {
            return self.method.n_beta;
        });
    bind_single_point(rohf);

    bind_restricted_mp<ATV::cpu::scf::MP2<UHF>, MethodHandle<UHF>>(
        m, "UMP2", "All-electron MP2 on a UHF reference.", "uhf");
    bind_restricted_mp<ATV::cpu::scf::MP2<ROHF>, MethodHandle<ROHF>>(
        m, "ROMP2", "ROHF MP2 with diagonal spin-Fock denominators.", "rohf");

    using ATV::cpu::scf::GHF;
    nb::class_<MethodHandle<GHF>, ATV::cpu::DriverNode> ghf(
        m, "GHF", "Real two-component generalized Hartree-Fock.");
    ghf.def(
           "__init__",
           [](MethodHandle<GHF>* self, const std::string& basis,
              int n_electrons, double tol, int max_iter, double spin_rotation) {
               new (self)
                   MethodHandle<GHF>(basis_from_name(basis), n_electrons);
               self->method.tol = tol;
               self->method.max_iter = max_iter;
               self->method.guess_spin_rotation = spin_rotation;
           },
           nb::arg("basis"), nb::arg("n_electrons"), nb::arg("tol") = 1e-10,
           nb::arg("max_iter") = 200, nb::arg("spin_rotation") = 0.2)
        .def_prop_ro("n_electrons",
                     [](const MethodHandle<GHF>& self) {
                         return self.method.n_electrons;
                     })
        .def_prop_rw(
            "spin_rotation",
            [](const MethodHandle<GHF>& self) {
                return self.method.guess_spin_rotation;
            },
            [](MethodHandle<GHF>& self, double value) {
                self.method.guess_spin_rotation = value;
            })
        .def(
            "spin_density_block",
            [](const MethodHandle<GHF>& self, const std::string& bra,
               const std::string& ket) {
                if (!self.method.converged())
                    throw std::logic_error(
                        "GHF.spin_density_block requires a converged solve");
                auto spin = [](const std::string& name) {
                    if (name == "alpha")
                        return ATV::cpu::scf::SlaterDeterminant::Spin::alpha;
                    if (name == "beta")
                        return ATV::cpu::scf::SlaterDeterminant::Spin::beta;
                    throw std::invalid_argument("spin must be alpha or beta");
                };
                // C++ SCF matrices are column-major; the shared numpy helper
                // expects row-major storage. Let xtensor perform that layout copy.
                xt::xtensor<double, 2, xt::layout_type::row_major> block;
                {
                    nb::gil_scoped_release release;
                    block = self.method.determinant().spin_block(spin(bra),
                                                                 spin(ket));
                }
                return to_matrix_array(
                    std::span<const double>(block.data(), block.size()),
                    block.shape()[0], block.shape()[1]);
            },
            nb::arg("bra") = "alpha", nb::arg("ket") = "beta",
            "Owned AO spin-density block from the converged real spinor "
            "determinant.");
    bind_single_point(ghf);

    m.def(
        "hf_backend_info",
        []() {
            nb::dict info;
            info["backend"] = "cpu";
            info["compiler_id"] = ATV_HF_CXX_COMPILER_ID;
            info["compiler_version"] = ATV_HF_CXX_COMPILER_VERSION;
            info["compiler_executable"] = ATV_HF_CXX_COMPILER_PATH;
#ifdef __VERSION__
            info["compiler"] = __VERSION__;
#else
            info["compiler"] =
                ATV_HF_CXX_COMPILER_ID " " ATV_HF_CXX_COMPILER_VERSION;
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

    nb::class_<MethodHandle<RKS>, ATV::cpu::DriverNode> rks(
        m, "RKS",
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
        "WB97M omits VV10 by default. Set vv10=True for WB97M-V energies.");
    rks.def_prop_rw(
           "vv10",
           [](const MethodHandle<RKS>& self) { return self.method.vv10; },
           [](MethodHandle<RKS>& self, bool enabled) {
               self.method.vv10 = enabled;
           },
           "Include VV10 for standalone WB97M energies with native exchange. "
           "hybrid_alpha_override must be negative (zero is rejected).")
        .def(
            "nonlocal_energy",
            [](const MethodHandle<RKS>& self) {
                return self.method.nonlocal_energy();
            },
            "Last converged VV10 energy in Hartree.");
    rks.def(
           "__init__",
           [](MethodHandle<RKS>* self, const std::string& basis,
              const std::string& xc, int charge, double tol, int max_iter) {
               new (self) MethodHandle<RKS>(
                   basis_from_name(basis),
                   xc_from_name(xc, XCScope::CpuMolecular), charge);
               self->method.tol = tol;
               self->method.max_iter = max_iter;
           },
           nb::arg("basis"), nb::arg("xc"), nb::arg("charge") = 0,
           nb::arg("tol") = 1.0e-9, nb::arg("max_iter") = 100,
           "Construct with basis-set name, exchange-correlation functional "
           "name, molecular charge [e], SCF tolerance on the energy change "
           "per iteration [Hartree] and the iteration cap. An unknown "
           "functional or basis name raises ValueError listing the supported "
           "ones.")
        .def_prop_ro(
            "xc",
            [](const MethodHandle<RKS>& self) {
                return xc_name(self.method.xc, XCScope::CpuMolecular);
            },
            "Exchange-correlation functional name fixed at construction "
            "(read-only).");
    rks.def(
           "grid_electrons",
           [](const MethodHandle<RKS>& self) {
               return self.method.grid_electrons();
           },
           "Electron count on the last physical XC grid [electrons].")
        .def(
            "grid_xc_energy",
            [](const MethodHandle<RKS>& self) {
                return self.method.grid_xc_energy();
            },
            "Integrated semilocal XC energy [Hartree].");
    rks.def(
        "b2plyp",
        [](MethodHandle<RKS>& self, nb::object frame) {
            if (self.method.xc != ATV::cpu::xc::XCType::B2PLYP)
                throw std::invalid_argument(
                    "b2plyp requires RKS with xc='B2PLYP'");
            ReferenceRun<ATV::cpu::scf::MP2<RKS>, MethodHandle<RKS>> mp2(self);
            mp2.solver.os_scale = mp2.solver.ss_scale =
                ATV::cpu::xc::hybrid_pt2_fraction(self.method.xc);
            return mp2.run(frame);
        },
        nb::arg("frame"),
        "Solve closed-shell B2PLYP once and return an MP2Result in Hartree. "
        "energy() retains the hybrid KS reference. e_corr is 0.27 times "
        "the sum of unscaled e_corr_os and e_corr_ss. The Frame receives "
        "e_tot in its own units. Requires xc='B2PLYP' and SCF convergence.");
    bind_single_point(rks);
    bind_ks_grid(rks);

    using ATV::cpu::NuclearSiteEngine;
    using ATV::cpu::QmmmElectrostatic;
    nb::class_<NuclearSiteEngine>(
        m, "NuclearSiteEngine",
        "Bare nuclear Z times MM charge over distance, including reciprocal "
        "forces. No electrons, QM internal energy or MM self energy.")
        .def(nb::init<>());
    nb::class_<QmmmElectrostatic, ATV::cpu::Component>(
        m, "QmmmElectrostatic",
        "Embedded QM energy and optional shifted cross LJ for Evaluate. "
        "Supply atoms.qm and zero classical charges on QM rows. Cutoffs "
        "use run lengths. A site within embed_cutoff of any real QM atom "
        "interacts with the whole region. Use a dedicated engine.")
        .def(nb::init<std::vector<ATV::LJTypeCoeff>, double, double>(),
             nb::arg("cross_lj"), nb::arg("lj_cutoff"), nb::arg("embed_cutoff"))
        .def(
            "set_engine",
            [](QmmmElectrostatic& self, MethodHandle<RHF>& engine) {
                self.set_engine_ref(engine.method);
            },
            nb::arg("engine"), nb::keep_alive<1, 2>(),
            "Retain an RHF engine for relaxed embedding.")
        .def(
            "set_engine",
            [](QmmmElectrostatic& self, MethodHandle<RKS>& engine) {
                self.set_engine_ref(engine.method);
            },
            nb::arg("engine"), nb::keep_alive<1, 2>(),
            "Retain an RKS engine for relaxed embedding.")
        .def(
            "set_engine",
            [](QmmmElectrostatic& self, NuclearSiteEngine& engine) {
                self.set_engine_ref(engine);
            },
            nb::arg("engine"), nb::keep_alive<1, 2>(),
            "Retain a nuclear-only cross interaction engine.")
        .def_prop_rw(
            "link_scale",
            [](QmmmElectrostatic& self) { return self.link_scale(); },
            [](QmmmElectrostatic& self, double g) { self.link_scale() = g; },
            "Fraction of the cut bond from QM to MM, strictly between zero and "
            "one.")
        .def("last_qm_energy", &QmmmElectrostatic::last_qm_energy,
             "Engine energy in run units.")
        .def("last_vdw_energy", &QmmmElectrostatic::last_vdw_energy,
             "Cross LJ energy in run units.")
        .def("last_n_links", &QmmmElectrostatic::last_n_links,
             "Number of link hydrogens.")
        .def("last_force_residual", &QmmmElectrostatic::last_force_residual,
             "Frame force sum after embedding scatter, before cross LJ, in run "
             "units.");

    using RestrictedTDA = ATV::cpu::scf::TDA<RKS>;
    nb::class_<RestrictedTDA>(
        m, "RKSTDA",
        "Tamm-Dancoff response on a retained, converged RKS reference. "
        "Supports local, GGA, global hybrid and CAM-B3LYP kernels.")
        .def(
            "__init__",
            [](RestrictedTDA* self, MethodHandle<RKS>& mf) {
                new (self) RestrictedTDA(mf.method);
            },
            nb::arg("mf"), nb::keep_alive<1, 2>())
        .def("run", &RestrictedTDA::run, nb::arg("n_states"),
             nb::arg("channel") = ExcitationChannel::singlet,
             nb::call_guard<nb::gil_scoped_release>(),
             "Return the lowest 1 to n_occ * n_virtual roots in eV after "
             "mf.run(frame). Triplet transition dipoles and oscillator "
             "strengths "
             "are zero.");

    nb::class_<MethodHandle<UKS>, ATV::cpu::DriverNode> uks(
        m, "UKS",
        "Unrestricted Kohn-Sham (UKS) density-functional theory: RKS with "
        "independent spatial orbitals for the spin-up (alpha) and spin-down "
        "(beta) channels, for open-shell systems with unpaired electrons "
        "(radicals, triplet ground states such as O2). With B2PLYP, this "
        "method computes the hybrid KS reference, without the separate "
        "scaled MP2 correlation correction. "
        "PW92 selects LDA_C_PW correlation alone without exchange. "
        "WB97M omits VV10 by default. Set vv10=True for WB97M-V energies.");
    uks.def_prop_rw(
           "vv10",
           [](const MethodHandle<UKS>& self) { return self.method.vv10; },
           [](MethodHandle<UKS>& self, bool enabled) {
               self.method.vv10 = enabled;
           },
           "Include VV10 for standalone WB97M energies with native exchange. "
           "hybrid_alpha_override must be negative (zero is rejected).")
        .def(
            "nonlocal_energy",
            [](const MethodHandle<UKS>& self) {
                return self.method.nonlocal_energy();
            },
            "Last converged VV10 energy in Hartree.");
    bind_open_shell_ks<XCScope::CpuMolecular>(uks);
    uks.def(
        "delta_scf",
        [](MethodHandle<UKS>& self, nb::object frame, int from, int to) {
            self.completed = false;
            auto fref = borrow_molpy_frame(frame);
            auto work = ATV::cpu::from_molpy(*fref);
            DeltaScfResult result;
            {
                nb::gil_scoped_release release;
                result = self.method.delta_scf(work, from, to);
            }
            self.mark_completed();
            ATV::cpu::to_molpy(work, *fref);
            return result;
        },
        nb::arg("frame"), nb::arg("from_mo"), nb::arg("to_mo"),
        "Promote an occupied alpha MO to a virtual MO (zero-based) with "
        "frozen IMOM. Return energies in Ha and a vertical gap in eV.");
    using SpinChannel = ATV::cpu::scf::SlaterDeterminant::Spin;
    for (auto [name, spin] :
         {std::pair{"occupations_alpha", SpinChannel::alpha},
          std::pair{"occupations_beta", SpinChannel::beta}}) {
        uks.def_prop_ro(
            name,
            [spin](const MethodHandle<UKS>& self) {
                if (!self.completed || !self.method.has_result()
                    || !self.method.converged())
                    throw std::runtime_error(
                        "UKS occupations require a converged result");
                const auto& f = self.method.determinant().occupations(spin);
                return to_vector_array({f.data(), f.size()});
            },
            nb::rv_policy::move,
            "Snapshot of the converged spin occupations in MO order.");
    }

    using ROKS = ATV::cpu::scf::ROKS;
    nb::class_<MethodHandle<ROKS>, ATV::cpu::DriverNode> roks(
        m, "ROKS",
        "Restricted open-shell Kohn-Sham DFT with shared spatial orbitals. "
        "Requires n_alpha >= n_beta. The default grid is MatchPySCF.");
    bind_open_shell_ks<XCScope::Shared>(roks);
    roks.def(
        "spin_contamination",
        [](const MethodHandle<ROKS>& self) {
            if (!self.completed || !self.method.converged()
                || !std::isfinite(self.method.energy()))
                throw std::runtime_error(
                    "ROKS.spin_contamination requires a converged result");
            return self.method.determinant().spin_contamination();
        },
        "Return the determinant overlap deviation <S^2> - S(S+1) after "
        "the latest solve completes and converges. Otherwise raises "
        "RuntimeError.");

    using KsHessian = ScfHessian<RKS, UKS>;
    nb::class_<KsHessian>(m, "ScfHessian",
                          "Cartesian energy Hessian of an RKS or UKS "
                          "reference. Keeps the method alive.")
        .def(nb::init<MethodHandle<RKS>&>(), nb::arg("ks"),
             nb::keep_alive<1, 2>())
        .def(nb::init<MethodHandle<UKS>&>(), nb::arg("ks"),
             nb::keep_alive<1, 2>())
        .def("run", &KsHessian::run, nb::arg("frame"),
             "Return the symmetric Cartesian energy Hessian as an independent "
             "float64 (3N, 3N) array [eV/Å²], in atom-major xyz order. Central "
             "differences of analytic forces use a step of 1e-4 Bohr. Only the "
             "reference energy is written to frame.meta['energy']. Raises "
             "RuntimeError if an SCF fails to converge.");

    using UKSTDA = ATV::cpu::scf::TDA<UKS>;
    nb::class_<UKSTDA>(
        m, "UKSTDA",
        "Spin-conserving Tamm-Dancoff response of a UKS/LSDA reference.")
        .def(
            "__init__",
            [](UKSTDA* self, const MethodHandle<UKS>& mf) {
                new (self) UKSTDA(mf.method);
            },
            nb::arg("mf"), nb::keep_alive<1, 2>())
        .def(
            "run",
            [](const UKSTDA& self, int n_states) { return self.run(n_states); },
            nb::arg("n_states"), nb::call_guard<nb::gil_scoped_release>(),
            "Return the lowest n_states roots after UKS convergence. Dense "
            "limit of 512 singles.");

    struct Response {
        std::variant<MethodHandle<RKS>*, MethodHandle<UKS>*> reference;

        const RKS& restricted() const {
            auto rks = std::get_if<MethodHandle<RKS>*>(&reference);
            if (!rks)
                throw std::invalid_argument("Selected TDDFT requires RKS");
            if (!(*rks)->completed)
                throw std::runtime_error(
                    "Selected TDDFT requires a completed RKS solve");
            return (*rks)->method;
        }
    };
    nb::class_<Response>(
        m, "TDDFT",
        "Full linear response on a converged RKS (local, GGA or global "
        "hybrid) or UKS (LSDA only) reference. Retains the method and "
        "uses its latest solve.")
        .def(
            "__init__",
            [](Response* self, MethodHandle<RKS>& mf) {
                new (self) Response{&mf};
            },
            nb::arg("mf"), nb::keep_alive<1, 2>())
        .def(
            "__init__",
            [](Response* self, MethodHandle<UKS>& mf) {
                new (self) Response{&mf};
            },
            nb::arg("mf"), nb::keep_alive<1, 2>())
        .def(
            "cvs",
            [](const Response& self, int n_states, int n_core,
               ExcitationChannel channel) {
                return ATV::cpu::scf::TDDFT<RKS>(self.restricted())
                    .cvs(n_states, n_core, channel);
            },
            nb::arg("n_states"), nb::arg("n_core"),
            nb::arg("channel") = ExcitationChannel::singlet,
            nb::call_guard<nb::gil_scoped_release>(),
            "Dense RKS response from the lowest n_core occupied spatial "
            "orbitals to all virtuals.")
        .def(
            "rew",
            [](const Response& self, int n_states, double min_ev, double max_ev,
               ExcitationChannel channel) {
                return ATV::cpu::scf::TDDFT<RKS>(self.restricted())
                    .rew(n_states, min_ev, max_ev, channel);
            },
            nb::arg("n_states"), nb::arg("min_ev"), nb::arg("max_ev"),
            nb::arg("channel") = ExcitationChannel::singlet,
            nb::call_guard<nb::gil_scoped_release>(),
            "Dense RKS response retaining orbital gaps in the inclusive "
            "interval [min_ev, max_ev] in eV.")
        .def(
            "run",
            [](const Response& self, int n_states, ExcitationChannel channel) {
                if (auto rks = std::get_if<MethodHandle<RKS>*>(&self.reference))
                    return ATV::cpu::scf::TDDFT<RKS>((*rks)->method)
                        .run(n_states, channel);
                const auto& mf = *std::get<MethodHandle<UKS>*>(self.reference);
                if (!mf.completed || !mf.method.converged())
                    throw std::runtime_error(
                        "TDDFT::run requires a converged UKS solve");
                return ATV::cpu::scf::TDDFT<UKS>(mf.method).run(n_states,
                                                                channel);
            },
            nb::arg("n_states"),
            nb::arg("channel") = ExcitationChannel::singlet,
            nb::call_guard<nb::gil_scoped_release>(),
            "Return the lowest n_states roots after mf.run(frame). RKS triplet "
            "dipoles and strengths vanish. UKS combines both spin blocks "
            "(at most 512 singles), ignores channel and reports singlet as "
            "a placeholder.");

    struct UKSResponse : Response {
        explicit UKSResponse(MethodHandle<UKS>& mf) : Response{&mf} {}
    };
    nb::class_<UKSResponse, Response>(
        m, "UKSTDDFT",
        "Full spin-conserving TDDFT on a UKS reference. Retains mf and "
        "uses its latest converged LSDA solve. See TDDFT.run for limits.")
        .def(nb::init<MethodHandle<UKS>&>(), nb::arg("mf"),
             nb::keep_alive<1, 2>());
#else
    (void)m;
#endif
}
