/// @file python/src/bindings/bind_minimizer.cpp
/// @brief CPU Minimize bindings aligned with the C++ categorical API.
///
/// Public surface mirrors ``cpu::minimizer::Minimize``:
///
/// @code
///   opt.set_optimizer(LBFGS{…});           // or CG / FIRE / a cell relaxer
///   opt.add_criterion(ForceConverged{…});  // optional; default in build
///   opt.set_evaluator(PairLJCut{…});       // any bound force source
///   opt.set_neighbor(NeighborList{…});
///   opt.build(); opt.run(frame, max_iter);
/// @endcode
///
/// The evaluator setters have the names of `bind_md.cpp`: both facades read one dispatch table
/// (`atomiverse/_dispatch.py`).

#ifdef ATV_HAS_PATH
#include "bind_eigenvector_following.h"
#include "bind_modules.h"
#endif
#ifdef ATV_HAS_HF
#include "atomiverse/cpu/multiscale/qmmm_electrostatic.h"
#endif
#if defined(ATV_HAS_HF) && defined(ATV_HAS_SEMIEMPIRICAL) && defined(ATV_HAS_POTENTIALS)
#include "atomiverse/cpu/multiscale/qmmm_mechanical.h"
#endif
#if defined(ATV_HAS_SEMIEMPIRICAL) && defined(ATV_HAS_POTENTIALS)
#include "atomiverse/cpu/multiscale/qmmm_oniom.h"
#endif
#include "evaluator_setters.h"
#include "frame_guards.h"
#include "molpy_frame_bridge.h"
#include "python_cg.h"
#include "units_binding.h"

#include <nanobind/stl/array.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "atomiverse/core/minimize/internal/step_parameters.h"
#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/minimize/basin_hopping.h"
#ifdef ATV_HAS_MD
#include "atomiverse/cpu/minimize/minima_hopping.h"
#endif
#include "atomiverse/cpu/minimize/cg.h"
#include "atomiverse/cpu/minimize/internal_coordinates.h"
#include "atomiverse/cpu/minimize/lbfgs.h"
#include "atomiverse/cpu/minimize/minimize.h"
#include "atomiverse/cpu/minimize/projected_gradient.h"
#include "atomiverse/cpu/minimize/sd.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "atomiverse/cpu/task/internal/minimize_builders.h"
#include "atomiverse/cpu/task/launcher_gate.h"
#include "atomiverse/cpu/task/task_spec.h"

#ifdef ATV_HAS_MPI
#include <mpi.h>

#include "atomiverse/cpu/task/task_protocol.h"
#endif

using namespace ATV;

namespace
{

using cpu::task::ForceConvergedParams;
using cpu::task::MinimizeBinding;
using cpu::task::MinimizeComponentEntry;
using cpu::task::MinimizeComponentParams;
using cpu::task::MinimizeCriterionParams;
using cpu::task::TaskResult;

/// A pressure default resolved per run (`units::kStyleDefault`): a bare
/// number would be a different pressure in every unit style.
double style_default(std::optional<double> v) { return v.value_or(units::kStyleDefault); }

/// @brief Is `P` one of the alternatives of the variant `V`?
///
/// Used against `MinimizeComponentParams`, which IS the Minimize launcher
/// wire's allow-list: a params type outside it cannot be mirrored into a
/// `MinimizeTask`, and the handle has to say so rather than dispatch a payload
/// missing a force source.
template <typename P, typename V>
struct is_variant_alternative : std::false_type
{
};

template <typename P, typename... Ts>
struct is_variant_alternative<P, std::variant<Ts...>> : std::bool_constant<(std::is_same_v<P, Ts> || ...)>
{
};

template <typename P>
inline constexpr bool wire_carries_v = is_variant_alternative<P, MinimizeComponentParams>::value;

using ATV::python::PythonCG;
using ATV::python::PythonLBFGS;
using cpu::minimizer::LineSearchMode;
using minimizer::CGFormula;

template <typename T>
void set_search(T& optimizer, const char* owner, LineSearchMode mode, std::optional<double> c1,
                std::optional<double> c2, std::optional<double> max_step, std::optional<double> min_alpha)
{
    minimizer::internal::require_atom_step(owner, optimizer.params.alpha0);
    if (mode == LineSearchMode::Fixed && (c1 || c2 || max_step || min_alpha))
        throw std::invalid_argument("fixed steps do not accept c1, c2, max_step or min_alpha");
    if (mode == LineSearchMode::Armijo && c2)
        throw std::invalid_argument("c2 requires strong_wolfe");
    auto& ls = optimizer.search;
    ls.mode = mode;
    ls.c1 = c1.value_or(ls.c1);
    ls.c2 = c2.value_or(ls.c2);
    ls.max_step = max_step.value_or(ls.max_step);
    ls.min_alpha = min_alpha.value_or(ls.min_alpha);
    minimizer::internal::require_line_search(owner, ls.c1,
                                             mode == LineSearchMode::StrongWolfe ? std::optional(ls.c2) : std::nullopt,
                                             ls.max_step, ls.min_alpha);
}

template <typename T>
void bind_search_properties(nb::class_<T>& cls)
{
    cls.def_prop_ro("alpha0", [](const T& p) { return p.params.alpha0; })
        .def_prop_ro("line_search", [](const T& p) { return p.search.mode; })
        .def_prop_ro("c1", [](const T& p) { return p.search.c1; })
        .def_prop_ro("c2", [](const T& p) { return p.search.c2; })
        .def_prop_ro("max_step", [](const T& p) { return p.search.max_step; })
        .def_prop_ro("min_alpha", [](const T& p) { return p.search.min_alpha; });
}

/// Bound Minimize driver + TaskSpec mirror of its registrations.
struct MinimizeHandle
{
    MinimizeHandle() = default;
    MinimizeHandle(const MinimizeHandle&) = delete;
    MinimizeHandle& operator=(const MinimizeHandle&) = delete;
    ~MinimizeHandle() = default;

    cpu::minimizer::Minimize driver;
    std::vector<MinimizeComponentEntry> mirror;
    MinimizeCriterionParams convergence{};
    int user_criteria = 0;
#ifdef ATV_HAS_PATH
    bool following = false;
    bool saddle = false;
    TaskResult saddle_result;

    void require_saddle_slot() const
    {
        require_configurable_("saddle");
        if (!local_optimizer.empty() || !mirror.empty() || !unmirrored.empty() || user_criteria != 0)
        {
            throw std::invalid_argument("EigenvectorFollowing uses its own set_evaluator and "
                                        "SaddleConverged only");
        }
    }
#endif

    void build()
    {
#ifdef ATV_HAS_PATH
        if (following || saddle)
        {
            if (!following || !saddle)
                throw std::invalid_argument("Pair EigenvectorFollowing with SaddleConverged");
            return;
        }
#endif
        driver.build();
    }

    /// @brief Refuse a configuration change once the driver has run.
    ///
    /// `Driver::build()` compiles the plan once from the pending registrations, so a setter called
    /// after the first `run()` cannot reach it. Same guard as `MdHandle::require_configurable_`.
    /// Calling `run()` again is allowed: each call is a complete optimization.
    ///
    /// @param setter Name of the setter being refused, for the message.
    /// @throws std::runtime_error once `run()` has completed.
    void require_configurable_(const char* setter) const
    {
        if (ran)
        {
            throw std::runtime_error(std::string(setter) + ": Minimize has already run; construct a new Minimize to "
                                                           "change the configuration.");
        }
#ifdef ATV_HAS_PATH
        if ((following || saddle) && std::string_view(setter) != "saddle" && std::string_view(setter) != "set_units")
        {
            throw std::invalid_argument("EigenvectorFollowing uses its own set_evaluator and "
                                        "SaddleConverged only");
        }
#endif
    }

    // Borrow a live component/node; keep_alive keeps its Python owner alive.
    template <typename Evaluator>
    void set_local_evaluator(Evaluator& evaluator, const char* name)
    {
        require_configurable_("set_evaluator");
#ifdef ATV_HAS_HF
        if constexpr (std::is_same_v<Evaluator, cpu::Component>)
        {
            bool coupling = dynamic_cast<cpu::QmmmElectrostatic*>(&evaluator) != nullptr;
#if defined(ATV_HAS_SEMIEMPIRICAL) && defined(ATV_HAS_POTENTIALS)
            coupling = coupling || dynamic_cast<cpu::QmmmMechanical*>(&evaluator) != nullptr;
#endif
            if (coupling)
            {
                qm_mask = true;
                unmirrored_coulomb = true;
            }
        }
#endif
#if defined(ATV_HAS_SEMIEMPIRICAL) && defined(ATV_HAS_POTENTIALS)
        if constexpr (std::is_same_v<Evaluator, cpu::Component>)
        {
            if (auto* term = dynamic_cast<cpu::QmmmOniom*>(&evaluator))
            {
                if (oniom != nullptr)
                    throw std::invalid_argument("Register QmmmOniom only once");
                qm_mask = true;
                oniom = term;
                unmirrored_coulomb |= term->with_coulomb();
            }
        }
#endif
        driver.set_evaluator_ref(evaluator);
        unmirrored.emplace_back(name);
    }

    /// @brief Register a force source the Minimize wire cannot carry.
    ///
    /// Same contract as `MdHandle::set_unmirrored_evaluator`. `KSpacePPPM`
    /// is not a `MinimizeComponentParams` alternative.
    template <typename Component>
    void set_unmirrored_evaluator(Component comp, const char* name, bool coulomb)
    {
        require_configurable_("set_evaluator");
        if (coulomb)
            unmirrored_coulomb = true;
        unmirrored.emplace_back(name);
        driver.set_evaluator(std::move(comp));
    }
    void install_internal(cpu::minimizer::InternalCoordinates& optimizer)
    {
        require_configurable_("set_optimizer");
        driver.set_optimizer_ref(optimizer);
        local_optimizer = "InternalCoordinates";
    }

    void set_optimizer(cpu::minimizer::SteepestDescent sd)
    {
        require_configurable_("set_optimizer");
        driver.set_optimizer(std::move(sd));
        local_optimizer = "SteepestDescent";
    }

    template <typename Params, typename Component>
    void set_categorical(const char* setter, const Params& p, Component component, const char* local_name = nullptr)
    {
        require_configurable_(setter);
        using P = std::decay_t<Params>;
        // Named BEFORE the move, and only for the types the wire cannot
        // carry — `if constexpr` keeps the common path free of the string.
        if constexpr (!wire_carries_v<P>)
        {
            unmirrored.push_back(component.name());
            // The mirror is the charge guard's evidence, and an unmirrored
            // registration leaves none behind — so an electrostatic one is
            // remembered here as a typed fact, not re-derived from that
            // display name. See `require_charge_column`.
            if constexpr (is_coulomb_params_v<P>)
                unmirrored_coulomb = true;
        }

        if constexpr (std::is_same_v<P, cpu::task::PairLJCutParams> ||
                      std::is_same_v<P, cpu::task::PairCoulCutParams> || std::is_same_v<P, cpu::task::CoulLongParams> ||
                      std::is_same_v<P, cpu::task::PairLJCutCoulLongParams> ||
                      std::is_same_v<P, cpu::task::BondHarmonicParams> ||
                      std::is_same_v<P, cpu::task::AngleHarmonicParams> ||
                      std::is_same_v<P, cpu::task::DihedralMultiHarmonicParams>
                      // The widened real-space catalogue. `Minimize` takes
                      // every force source `MD` takes — but the Minimize WIRE
                      // carries none of these nine (`MinimizeComponentParams`
                      // has no such alternative), so each lands in
                      // `unmirrored` above and a launcher-dispatched run
                      // naming one is refused by name instead of silently
                      // optimizing a Hamiltonian short a term.
                      || std::is_same_v<P, cpu::task::PairMorseParams> ||
                      std::is_same_v<P, cpu::task::PairBuckParams> || std::is_same_v<P, cpu::task::PairBornParams> ||
                      std::is_same_v<P, cpu::task::PairYukawaParams> || std::is_same_v<P, cpu::task::PairWcaParams> ||
                      std::is_same_v<P, cpu::task::PairDpdParams> || std::is_same_v<P, cpu::task::BondFeneParams> ||
                      std::is_same_v<P, cpu::task::DihedralCharmmParams> ||
                      std::is_same_v<P, cpu::task::ImproperHarmonicParams> ||
                      std::is_same_v<P, cpu::task::AngleCosineParams>
                      // MD-only on the wire; locally a force source as well.
                      || std::is_same_v<P, cpu::task::FixEfieldParams>)
        {
            driver.set_evaluator(std::move(component));
#ifdef ATV_HAS_KSPACE
        }
        else if constexpr (std::is_same_v<P, cpu::task::KSpacePmeParams> ||
                           std::is_same_v<P, cpu::task::KSpacePppmParams>)
        {
            // Move-only (it owns FFT plans), so the component arrives here
            // already moved from the setter's prvalue.
            driver.set_evaluator(std::move(component));
#endif
#ifdef ATV_HAS_SEMIEMPIRICAL
        }
        else if constexpr (std::is_same_v<P, cpu::task::AM1Params>)
        {
            driver.set_evaluator(std::move(component));
#endif
#ifdef ATV_HAS_PW
        }
        else if constexpr (std::is_same_v<P, cpu::task::PWParams>)
        {
            // Move-only for the same reason as KSpacePME.
            driver.set_evaluator(std::move(component));
#endif
        }
        else if constexpr (std::is_same_v<P, cpu::task::NeighborListParams>)
        {
            driver.set_neighbor(std::move(component));
        }
        else if constexpr (std::is_same_v<P, cpu::task::LBFGSParams> || std::is_same_v<P, cpu::task::CGParams> ||
                           std::is_same_v<P, cpu::task::FIREParams> ||
                           std::is_same_v<P, cpu::task::IsotropicCellRelaxParams> ||
                           std::is_same_v<P, cpu::task::AnisotropicCellRelaxParams> ||
                           std::is_same_v<P, cpu::task::TriclinicCellRelaxParams> ||
                           std::is_same_v<P, cpu::task::JointIsotropicRelaxParams>)
        {
            // The optimizer slot is singular: LBFGS, CG, FIRE and the four
            // variable-cell relaxers are alternatives, never a stack.
            driver.set_optimizer(std::move(component));
            // Only a same-name replacement can succeed. Preserve explicit
            // phase registrations and leave the mirror intact on rejection.
            std::erase_if(mirror, [](const MinimizeComponentEntry& entry) {
                return !entry.binding && std::holds_alternative<P>(entry.params);
            });
            if (local_name)
            {
                local_optimizer = local_name;
                return;
            }
            local_optimizer.clear();
        }
        else
        {
            static_assert(cpu::task::detail::unsupported_component_v<P>);
        }

        if constexpr (wire_carries_v<P>)
            mirror.push_back(MinimizeComponentEntry{p, std::nullopt});
    }

    /// Escape hatch: explicit phase + order (maps to Driver::on(phase).add).
    template <typename Params, typename Component>
    void add_on_phase(const Params& p, Component component, MinimizeBinding binding)
    {
        require_configurable_("on(phase).add");
        driver.on(binding.phase).add(std::move(component), binding.order);
        mirror.push_back(MinimizeComponentEntry{p, binding});
    }

    /// @brief Install the single stop policy (`Driver::add_criterion`).
    ///
    /// The same installer the launcher replay uses, so a criterion cannot
    /// reach the driver differently from Python than from a `MinimizeTask`.
    /// It CONSTRUCTS the C++ criterion, which is what makes its own invariants
    /// (`ptol > 0`, `stol > 0`, at least one unmasked axis) fire at this call
    /// site rather than at build.
    ///
    /// @param c Typed criterion mirror — force, pressure or stress.
    void add_criterion(const MinimizeCriterionParams& c)
    {
        require_configurable_("add_criterion");
        cpu::task::internal::add_minimize_criterion(driver, c);
        convergence = c;
        ++user_criteria;
    }

    /// @brief Refuse an MPI-launcher dispatch this handle cannot mirror.
    ///
    /// The launcher re-sends the configuration as a `TaskSpec` per run, and
    /// the Minimize payload's component allow-list (`MinimizeComponentParams`)
    /// is narrower than the set of force sources bound here — every Coulomb,
    /// bonded and electronic-structure evaluator is MD-side wire vocabulary.
    /// Dispatching anyway would run a Minimize with a silently missing force
    /// term, so it fails loud with the components it cannot carry named.
    ///
    /// @throws std::runtime_error when a registered component has no mirror.
    void require_wire_representable_() const
    {
        if (local_optimizer.empty() && unmirrored.empty())
            return;
        std::string names = local_optimizer;
        for (const std::string& name : unmirrored)
        {
            if (!names.empty())
                names += ", ";
            names += name;
        }
        throw std::runtime_error("Minimize.run: the MPI launcher task payload cannot carry " + names +
                                 " — run this configuration without the launcher.");
    }

    /// @brief Reject a chargeless frame before an electrostatic run starts.
    ///
    /// See `MdHandle::require_charge_column` (`bind_md.cpp`): `cpu::from_molpy` zero-fills an absent
    /// `charge` column, so its absence is only visible on the molpy Frame. An explicit zero `charge`
    /// column passes.
    ///
    /// `MinimizeComponentParams` has no Coulomb alternative, so an electrostatic evaluator bound
    /// here is
    /// recorded by `unmirrored_coulomb`.
    ///
    /// @param frame Borrowed molpy Frame about to be optimized.
    /// @throws std::runtime_error when a Coulomb evaluator is registered and
    ///         the frame's `atoms` block has no `charge` column.
    void require_charge_column(const molrs::FrameRef& frame) const
    {
        const bool coulomb =
            unmirrored_coulomb || std::ranges::any_of(mirror, is_coulomb_entry<MinimizeComponentEntry>);
        if (!coulomb || has_molpy_column(frame, "atoms", "charge"))
            return;
        throw std::runtime_error("this Minimize run registers a Coulomb evaluator but the "
                                 "molpy.Frame has no per-atom 'charge' column, so every charge "
                                 "would be taken as 0 e. Add the charges [e] before run(), e.g. "
                                 "frame[\"atoms\"].insert(\"charge\", q).");
    }

    TaskResult run(const nb::object& frame_obj, std::int64_t max_iter)
    {
        const cpu::task::LauncherGate gate;
#ifdef ATV_HAS_PATH
        if (following || saddle)
        {
            build();
            if (gate.active())
                throw std::runtime_error("EigenvectorFollowing requires a single rank");
            auto self = nb::cast(this, nb::rv_policy::reference);
            nb::object owner = self.attr("_following");
            nb::object policy = self.attr("_saddle");
            if (!policy.attr("_search").is(owner))
                throw std::invalid_argument("SaddleConverged must observe this optimizer");
            auto& search = nb::cast<ATV::python::PythonFollowing&>(owner);
            auto& criterion = nb::cast<cpu::path::SaddleConverged&>(policy);
            auto moves = search.search(frame_obj, max_iter, &criterion, driver.units().name());
            const bool converged = search.idle().converged();
            saddle_result = {moves, converged, converged ? criterion.name() : ""};
            ran = true;
            return saddle_result;
        }
#endif
        if (!gate.active())
        {
            auto frame = borrow_molpy_frame(frame_obj);
            require_charge_column(*frame);
            std::int64_t iterations = 0;
            {
                nb::gil_scoped_release release;
                if (qm_mask)
                {
                    for (const char* field : {"type_id", "atomic_number"})
                    {
                        if (!has_molpy_column(*frame, "atoms", field))
                            throw std::runtime_error(std::string("QM/MM requires atoms.") + field);
                    }
                    cpu::internal::AtomViews views;
#if defined(ATV_HAS_SEMIEMPIRICAL) && defined(ATV_HAS_POTENTIALS)
                    views.qm_intermediate = oniom != nullptr && oniom->has_middle_evaluators();
#endif
                    auto work =
                        cpu::minimizer::internal::import_search_frame(*frame, {}, driver.units().name(), true, views);
                    iterations = driver.run(work, max_iter);
                    cpu::to_molpy(work, *frame);
                }
                else
                {
                    iterations = driver.run(*frame, max_iter);
                }
            }
            // Armed only on a COMPLETED run: a run that threw left no
            // compiled plan behind, so the caller must still be able to
            // finish configuring.
            ran = true;
            return TaskResult{iterations, driver.converged(), driver.stop_reason()};
        }

#ifdef ATV_HAS_MPI
        require_wire_representable_();
        // TaskSpec always carries a convergence policy (defaults if unset).
        if (user_criteria > 1)
            throw std::invalid_argument("Minimize launcher carries only one explicit criterion");
        MinimizeCriterionParams conv = convergence;
        if (user_criteria == 0)
        {
            for (const auto& entry : mirror)
            {
                const auto* ortho = std::get_if<cpu::task::AnisotropicCellRelaxParams>(&entry.params);
                if (std::holds_alternative<cpu::task::TriclinicCellRelaxParams>(entry.params) ||
                    (ortho && std::holds_alternative<cpu::StressTarget::Diagonal>(ortho->target)))
                    conv = cpu::task::StressConvergedParams{};
            }
        }
        const cpu::task::TaskSpec spec{
            cpu::task::MinimizeTask{mirror, static_cast<std::int64_t>(max_iter), conv, driver.units().style}};
        auto frame = borrow_molpy_frame(frame_obj);
        require_charge_column(*frame);
        if (molrs::frame_has_block(*frame, "fixed_axes"))
            throw std::invalid_argument("Use a local Minimize run for fixed_axes");
        cpu::Frame work = cpu::from_molpy_for_run(*frame, driver.units().name());
        cpu::task::DispatchResult dispatched{cpu::Frame(0), {}};
        {
            nb::gil_scoped_release release;
            cpu::task::TaskDispatcher dispatcher(MPI_COMM_WORLD);
            dispatched = dispatcher.dispatch(spec, std::move(work));
        }
        cpu::to_molpy(dispatched.frame, *frame);
        ran = true;
        return std::move(dispatched.control);
#else
        throw std::runtime_error("launcher mode requires an MPI-enabled Atomiverse build");
#endif
    }

    std::string local_optimizer;
    /// Names of registrations the Minimize wire cannot
    /// mirror; see `require_wire_representable_`.
    std::vector<std::string> unmirrored;
    bool qm_mask = false;
#if defined(ATV_HAS_SEMIEMPIRICAL) && defined(ATV_HAS_POTENTIALS)
    const cpu::QmmmOniom* oniom = nullptr;
#endif
    /// True once an unmirrored registration was electrostatic; see
    /// `require_charge_column`.
    bool unmirrored_coulomb = false;
    /// True once a `run()` has completed; see `require_configurable_`.
    bool ran = false;
};

struct BasinHandle
{
    BasinHandle(const BasinHandle&) = delete;
    BasinHandle& operator=(const BasinHandle&) = delete;
    ~BasinHandle() = default;

    MinimizeHandle& local;
    cpu::minimizer::BasinHopping search;

    BasinHandle(MinimizeHandle& minimizer, double temperature, double displacement, std::uint64_t seed, BigInt max_iter)
        : local(minimizer), search(minimizer.driver, temperature, displacement, seed, max_iter)
    {
    }

    BigInt run(const nb::object& frame_obj, BigInt hops)
    {
#ifdef ATV_HAS_PATH
        if (local.following || local.saddle)
            throw std::invalid_argument("BasinHopping requires a minimum search");
#endif
        if (cpu::task::LauncherGate{}.active())
            throw std::runtime_error("BasinHopping requires a single rank");
        auto frame = borrow_molpy_frame(frame_obj);
        local.require_charge_column(*frame);
        auto work = cpu::from_molpy_for_run(*frame, local.driver.units().name());
        BigInt accepted = 0;
        {
            nb::gil_scoped_release release;
            accepted = search.run(work, hops);
        }
        local.ran = true;
        cpu::to_molpy(work, *frame);
        return accepted;
    }
};

#ifdef ATV_HAS_MD
struct MinimaHandle
{
    MinimaHandle(const MinimaHandle&) = delete;
    MinimaHandle& operator=(const MinimaHandle&) = delete;
    ~MinimaHandle() = default;

    MinimizeHandle& local;
    cpu::minimizer::MinimaHopping search;
    MinimaHandle(MinimizeHandle& l, double dt, double k, double d, BigInt count, BigInt steps, BigInt iterations,
                 std::uint64_t seed, double b1, double b2, double b3, double a1, double a2, double et, double xt)
        : local(l), search(l.driver, dt, k, d, count, steps, iterations, seed, b1, b2, b3, a1, a2, et, xt)
    {
    }
    BigInt run(const nb::object& obj, BigInt attempts, const nb::object& directions)
    {
        if (cpu::task::LauncherGate{}.active())
            throw std::runtime_error("MinimaHopping requires a single rank");
        auto frame = borrow_molpy_frame(obj);
        local.require_charge_column(*frame);
        auto work = cpu::from_molpy_for_run(*frame, local.driver.units().name());
        std::vector<cpu::Frame> schedule;
        if (!directions.is_none())
        {
            for (auto item : nb::borrow<nb::iterable>(directions))
            {
                auto velocity = borrow_molpy_frame(nb::borrow<nb::object>(item));
                for (const auto* key : {"vx", "vy", "vz", "mass"})
                {
                    if (!has_molpy_column(*velocity, "atoms", key))
                        throw std::invalid_argument("Velocity Frames require vx, vy, vz and mass");
                }
                schedule.push_back(cpu::from_molpy_for_run(*velocity, local.driver.units().name()));
            }
            if (static_cast<BigInt>(schedule.size()) != attempts)
                throw std::invalid_argument("Expected one velocity Frame per attempt");
        }
        BigInt accepted = 0;
        {
            nb::gil_scoped_release release;
            accepted = search.run(work, attempts, schedule);
        }
        local.ran = true;
        cpu::to_molpy(work, *frame);
        return accepted;
    }
};
#endif

struct MinimizePhaseBuilder
{
    MinimizeHandle* handle;
    ATV::minimizer::Phase phase;
};

} // namespace

void bind_minimizer(nb::module_& m)
{
    nb::enum_<minimizer::Phase>(m, "MinimizePhase", "Geometry-minimization phase sequence.")
        .value("search_direction", minimizer::Phase::search_direction)
        .value("line_search", minimizer::Phase::line_search)
        .value("force", minimizer::Phase::force)
        .value("convergence_check", minimizer::Phase::convergence_check)
        .value("end_of_step", minimizer::Phase::end_of_step);

    using Targets = std::map<int, double>;
    using cpu::minimizer::DistanceConverged;
    using cpu::minimizer::ProjectedGradient;
    nb::class_<ProjectedGradient>(m, "ProjectedGradient",
                                  "Constrain Frame bonds by type in run length units and angles by type in radians. "
                                  "Use DistanceConverged with a fixed cell on one CPU rank.")
        .def(nb::init<Targets, double, double, double, int, int, Targets>(), nb::arg("targets") = Targets{},
             nb::arg("scale") = 0.1, nb::arg("max_step") = 0.2, nb::arg("tolerance") = 1e-12,
             nb::arg("projections") = 32, nb::arg("trials") = 32, nb::kw_only(), nb::arg("angle_targets") = Targets{})
        .def_prop_ro("targets", &ProjectedGradient::targets, "Copy of the bond lengths by type in run units.")
        .def_prop_ro("angle_targets", &ProjectedGradient::angle_targets, "Copy of the angles by type in radians.")
        .def_prop_ro("scale", &ProjectedGradient::scale, "Initial displacement per unit force.")
        .def_prop_ro("max_step", &ProjectedGradient::max_step, "Maximum displacement per atom before projection.")
        .def_prop_ro("tolerance", &ProjectedGradient::tolerance,
                     "Projection limit on fractional length and radian errors.")
        .def_prop_ro("projections", &ProjectedGradient::projections, "Maximum Newton corrections per component.")
        .def_prop_ro("trials", &ProjectedGradient::trials, "Maximum backtracking trials per step.");
    nb::class_<DistanceConverged>(m, "DistanceConverged",
                                  "Require maximum projected atomic force and maximum constraint error "
                                  "(fractional length or absolute radians) within their bounds.")
        .def(nb::init<double, double>(), nb::arg("force") = 1e-10, nb::arg("tolerance") = 1e-12)
        .def_prop_ro("force", &DistanceConverged::force, "Maximum projected force norm per mobile atom.")
        .def_prop_ro("tolerance", &DistanceConverged::tolerance,
                     "Stopping limit on fractional length and radian errors.");

    // ── Optimizers (the singular set_optimizer slot) ──

    nb::class_<cpu::minimizer::SteepestDescent>(m, "_CpuSteepestDescent",
                                                "Mass-weighted fixed step in squared time units with an optional "
                                                "per-atom displacement limit in length units.")
        .def(nb::init<double, std::optional<double>>(), nb::arg("alpha"), nb::arg("max_step") = nb::none());

    using cpu::minimizer::InternalCoordinates;
    nb::class_<InternalCoordinates>(m, "InternalCoordinates",
                                    "Local fixed-cell Wilson descent with optional atoms.fixed anchors. "
                                    "Use one instance per driver. Inverse curvature has units of length "
                                    "squared per energy and max_step is a length.")
        .def(nb::init<double, double>(), nb::arg("inverse_curvature") = 0.01, nb::arg("max_step") = 0.2)
        .def_prop_ro("inner_iterations", &InternalCoordinates::inner_iterations,
                     "Total LSQR iterations since the last build.");

    nb::enum_<CGFormula>(m, "CGFormula", "Conjugate-gradient direction recurrence.")
        .value("polak_ribiere_plus", CGFormula::PolakRibierePlus)
        .value("fletcher_reeves", CGFormula::FletcherReeves);
    nb::enum_<LineSearchMode>(m, "LineSearchMode", "Step selection for CG and LBFGS.")
        .value("fixed", LineSearchMode::Fixed)
        .value("armijo", LineSearchMode::Armijo)
        .value("strong_wolfe", LineSearchMode::StrongWolfe);

    nb::class_<PythonLBFGS> lbfgs(
        m, "LBFGS",
        "Limited-memory BFGS stores memory curvature pairs. Strong Wolfe uses c1=1e-4, c2=0.9, "
        "max_step=0.2 in run lengths and min_alpha=1e-8. Armijo omits c2. Each search has max_ls trials. "
        "Fixed steps use alpha0 (length squared per energy) with a 0.1 displacement cap. "
        "A failed search clears history and retries steepest descent if needed. Exhaustion stops "
        "with lbfgs_line_search_failed. ForceConverged judges the result.");
    lbfgs
        .def(
            "__init__",
            [](PythonLBFGS* p, int memory, double alpha0, int max_ls, LineSearchMode mode, std::optional<double> c1,
               std::optional<double> c2, std::optional<double> max_step, std::optional<double> min_alpha) {
                if (memory < 1 || max_ls < 1)
                    throw std::invalid_argument("LBFGS: memory and max_ls must be positive");
                PythonLBFGS value{{memory, alpha0, max_ls}};
                set_search(value, "LBFGS", mode, c1, c2, max_step, min_alpha);
                new (p) PythonLBFGS(value);
            },
            nb::arg("memory") = 5, nb::arg("alpha0") = 0.01, nb::arg("max_ls") = 10, nb::kw_only(),
            nb::arg("line_search").noconvert() = LineSearchMode::StrongWolfe, nb::arg("c1") = nb::none(),
            nb::arg("c2") = nb::none(), nb::arg("max_step") = nb::none(), nb::arg("min_alpha") = nb::none(),
            "alpha0 must be finite and positive in every mode. If supplied, max_step and min_alpha "
            "must also be finite and positive. "
            "memory and max_ls must be positive integers even for fixed steps. "
            "Out-of-range values raise ValueError at construction.")
        .def_prop_ro("memory", [](const PythonLBFGS& p) { return p.params.memory; })
        .def_prop_ro("max_ls", [](const PythonLBFGS& p) { return p.params.max_ls; });
    bind_search_properties(lbfgs);

    nb::class_<PythonCG> cg(
        m, "CG",
        "Nonlinear conjugate gradients with Polak-Ribiere+ or Fletcher-Reeves directions. "
        "Strong Wolfe uses c1=1e-4, c2=0.1, max_step=0.2 in run lengths and min_alpha=1e-8. "
        "Armijo omits c2. Each search has 20 trials. Fixed steps use alpha0 (length squared per energy) "
        "without a cap. Each run starts along the force. ForceConverged controls stopping.");
    cg.def(
          "__init__",
          [](PythonCG* p, double alpha0, CGFormula formula, LineSearchMode mode, std::optional<double> c1,
             std::optional<double> c2, std::optional<double> max_step, std::optional<double> min_alpha) {
              PythonCG value{{alpha0}, formula};
              set_search(value, "CG", mode, c1, c2, max_step, min_alpha);
              new (p) PythonCG(value);
          },
          nb::arg("alpha0") = 0.01, nb::kw_only(), nb::arg("formula").noconvert() = CGFormula::PolakRibierePlus,
          nb::arg("line_search").noconvert() = LineSearchMode::StrongWolfe, nb::arg("c1") = nb::none(),
          nb::arg("c2") = nb::none(), nb::arg("max_step") = nb::none(), nb::arg("min_alpha") = nb::none(),
          "alpha0 must be finite and positive in every mode. If supplied, max_step and min_alpha "
          "must also be finite and positive. "
          "Out-of-range values raise ValueError at construction.")
        .def_ro("formula", &PythonCG::formula);
    bind_search_properties(cg);

    nb::class_<cpu::task::FIREParams>(m, "FIRE",
                                      "Fast Inertial Relaxation Engine, FIRE 1.0 (Bitzek et al., Phys. Rev. "
                                      "Lett. 97, 170201 (2006)).\n\n"
                                      "Damped dynamics rather than a line-search method: it integrates a "
                                      "fictitious unit-mass trajectory, mixes the velocity towards the force "
                                      "direction by alpha, grows the pseudo-timestep while the power F.v "
                                      "stays positive, and zeroes the velocity outright when it turns "
                                      "negative. Cheap per step and robust far from the minimum.\n\n"
                                      "The defaults assume O(1) eV/A forces. A soft system — an Ar "
                                      "Lennard-Jones cluster has a residual of ~1e-2 eV/A — wants a larger "
                                      "pseudo-time scale, e.g. dt0 = 1.0, dt_max = 20.0.")
        .def(
            "__init__",
            [](cpu::task::FIREParams* p, double dt0, double dt_max, int n_min, double f_inc, double f_dec,
               double alpha0, double f_alpha, std::optional<double> max_step) {
                new (p) cpu::task::FIREParams{dt0, dt_max, n_min, f_inc, f_dec, alpha0, f_alpha, max_step};
            },
            nb::arg("dt0") = 0.1, nb::arg("dt_max") = 1.0, nb::arg("n_min") = 5, nb::arg("f_inc") = 1.1,
            nb::arg("f_dec") = 0.5, nb::arg("alpha0") = 0.1, nb::arg("f_alpha") = 0.99,
            nb::arg("max_step").none() = 0.2,
            "Construct with the FIRE 1.0 knobs, all defaulted to the C++ "
            "values. Note alpha0 here is a mixing FRACTION, not the step size "
            "LBFGS and CG call alpha0:\n"
            "  dt0       initial pseudo-timestep (dt²: length/force).\n"
            "  dt_max    ceiling on the pseudo-timestep (dt²: length/force).\n"
            "  n_min     accelerating steps before dt grows [count].\n"
            "  f_inc     dt growth factor while accelerating (dimensionless, > "
            "1).\n"
            "  f_dec     dt shrink factor when F.v turns non-positive "
            "(dimensionless, < 1).\n"
            "  alpha0    initial velocity-mixing parameter alpha_start "
            "(dimensionless, in [0, 1]): the fraction of the velocity "
            "redirected onto the force direction each step.\n"
            "  f_alpha   decay factor applied to alpha while accelerating "
            "(dimensionless, < 1).\n"
            "  max_step  cap on the per-atom displacement of one step "
            "[length], or None for no cap.");

    nb::class_<cpu::task::IsotropicCellRelaxParams>(
        m, "IsotropicCellRelax",
        "Isotropic variable-cell relaxation optimizer.\n\n"
        "Reads the extensive Voigt virial W [energy] the evaluators wrote to "
        "the "
        "frame, forms the isotropic pressure P = tr(W) / (3V) [pressure] from "
        "the cell volume V, and scales the whole cell — the atom coordinates "
        "riding along affinely — towards P_target. It never moves an atom "
        "RELATIVE to the cell, so pair it with a separate geometry relaxation "
        "or use JointIsotropicRelax.\n\n"
        "MECHANICS (shared by all four relaxers). One iteration computes the "
        "scale factor s = 1 + alpha0 (P - P_target) / bulk_mod, clamped to "
        "|s - 1| <= max_scale, then applies it to the box and to every "
        "coordinate. Minimize computes the initial virial before the first "
        "step and evaluates the new geometry after each update.\n\n"
        "STRESS SOURCE (the honest gate). A relaxer can only follow a virial "
        "something actually wrote. The classical evaluators — PairLJCut, "
        "PairCoulCut, CoulLong/KSpacePME and the bonded styles — write it by "
        "default. A mounted PW writes its analytic virial because the cell "
        "relaxer reads stress. AM1 writes none at all (it is a molecular "
        "method with no cell), so it cannot drive a cell step: the virial "
        "stays zero, the scale stays 1, and a PressureConverged at "
        "P_target = 0 reports success on an untouched cell.\n\n"
        "Use PressureConverged or StressConverged to judge the cell. "
        "ForceConverged measures atomic forces and displacements "
        "independently.")
        .def(
            "__init__",
            [](cpu::task::IsotropicCellRelaxParams* p, double P_target, double alpha0, double max_scale,
               std::optional<double> bulk_mod) {
                new (p) cpu::task::IsotropicCellRelaxParams{P_target, alpha0, max_scale, bulk_mod};
            },
            nb::arg("P_target") = 0.0, nb::arg("alpha0") = 0.05, nb::arg("max_scale") = 0.05,
            nb::arg("bulk_mod") = nb::none(),
            "Construct with the target pressure P_target [pressure] (0 is a "
            "relaxed cell; metal bar, real atm).\n\n"
            "  alpha0     relative scale-step gain, i.e. how strongly the "
            "pressure residual translates into a requested |s-1|.\n"
            "  max_scale  cap on |s-1| per step — how far one iteration may "
            "breathe the cell.\n"
            "  bulk_mod   soft bulk modulus [pressure] dividing the step; "
            "larger means a gentler cell change per iteration. None "
            "(default) is 1 eV/A^3 in the run's style (1.6e6 bar in metal, "
            "1.58e6 atm in real; 1 in lj).");

    nb::class_<cpu::task::AnisotropicCellRelaxParams>(
        m, "AnisotropicCellRelax",
        "Orthorhombic variable-cell relaxation optimizer.\n\n"
        "The three box edges scale independently from their own diagonal "
        "stress components W_dd / V, so the cell changes shape as well as "
        "volume. The tilt factors stay put — shear is TriclinicCellRelax. The "
        "initial virial and stress source follow IsotropicCellRelax.\n\n"
        "Use target=(xx, yy, zz) in run pressure units for independent "
        "normal pressures. None freezes an edge. StressConverged follows "
        "these components automatically. With scalar P_target, relax_x, "
        "relax_y and relax_z are independent of the criterion mask.")
        .def(
            "__init__",
            [](cpu::task::AnisotropicCellRelaxParams* p, cpu::StressTarget::Diagonal target, double alpha0,
               double max_scale, std::optional<double> bulk_mod) {
                new (p) cpu::task::AnisotropicCellRelaxParams{target, alpha0, max_scale, bulk_mod};
            },
            nb::kw_only(), nb::arg("target"), nb::arg("alpha0") = 0.05, nb::arg("max_scale") = 0.05,
            nb::arg("bulk_mod") = nb::none())
        .def(
            "__init__",
            [](cpu::task::AnisotropicCellRelaxParams* p, double P_target, double alpha0, double max_scale,
               std::optional<double> bulk_mod, bool relax_x, bool relax_y, bool relax_z) {
                new (p) cpu::task::AnisotropicCellRelaxParams{
                    cpu::task::UniformStress{P_target, {relax_x, relax_y, relax_z}}, alpha0, max_scale, bulk_mod};
            },
            nb::arg("P_target") = 0.0, nb::arg("alpha0") = 0.05, nb::arg("max_scale") = 0.05,
            nb::arg("bulk_mod") = nb::none(), nb::arg("relax_x") = true, nb::arg("relax_y") = true,
            nb::arg("relax_z") = true,
            "Construct with the target pressure P_target [pressure], the same "
            "on every relaxed axis, plus the per-axis scale gain alpha0, the "
            "per-step cap max_scale on |s-1|, the soft bulk modulus bulk_mod "
            "[pressure] and the relax_x / relax_y / relax_z mask (False "
            "freezes "
            "that box edge).");

    nb::class_<cpu::task::TriclinicCellRelaxParams>(m, "TriclinicCellRelax",
                                                    "Full-cell (shearable) stress-driven relaxation optimizer.\n\n"
                                                    "Set target=(xx, yy, zz, xy, xz, yz) in run pressure units. "
                                                    "All six default to zero. None freezes that strain component. "
                                                    "Apply (I + eps) to the cell and sites, with eps = alpha0 times "
                                                    "the selected pressure errors divided by bulk_mod. Halve shear "
                                                    "before clipping at max_strain. StressConverged checks the full "
                                                    "selected errors after the force refresh.")
        .def(
            "__init__",
            [](cpu::task::TriclinicCellRelaxParams* p, double alpha0, double max_strain, std::optional<double> bulk_mod,
               cpu::StressTarget::Components target) {
                new (p) cpu::task::TriclinicCellRelaxParams{alpha0, max_strain, bulk_mod, target};
            },
            nb::arg("alpha0") = 0.02, nb::arg("max_strain") = 0.05, nb::arg("bulk_mod") = nb::none(), nb::kw_only(),
            nb::arg("target") = cpu::StressTarget{}.values());

    nb::class_<cpu::task::JointIsotropicRelaxParams>(
        m, "JointIsotropicRelax",
        "Joint atom + isotropic cell steepest-descent optimizer.\n\n"
        "Each iteration does both halves of a variable-cell optimization: a "
        "steepest-descent atom step normalized by the largest force norm, "
        "then an isotropic cell scale from the virial pressure. The scale "
        "applies to the displaced coordinates.\n\n"
        "Add ForceConverged and PressureConverged to require both atomic "
        "and cell convergence.")
        .def(
            "__init__",
            [](cpu::task::JointIsotropicRelaxParams* p, double P_target, double atom_step, double alpha0,
               double max_scale, std::optional<double> bulk_mod) {
                new (p) cpu::task::JointIsotropicRelaxParams{P_target, atom_step, alpha0, max_scale, bulk_mod};
            },
            nb::arg("P_target") = 0.0, nb::arg("atom_step") = 0.01, nb::arg("alpha0") = 0.05,
            nb::arg("max_scale") = 0.05, nb::arg("bulk_mod") = nb::none(),
            "Construct with the target pressure P_target [pressure], the atom "
            "step bound atom_step [length] before scaling on each "
            "iteration, the relative cell-scale gain alpha0, the per-step cap "
            "max_scale on |s-1| and the soft bulk modulus bulk_mod "
            "[pressure].");

    // ── Criteria (the plural add_criterion slot) ──

    nb::class_<ForceConvergedParams>(m, "ForceConverged",
                                     "Five-tolerance stop policy for a FIXED-cell minimization (the "
                                     "build-time default).\n\n"
                                     "Each available metric must be below its tolerance. SteepestDescent "
                                     "reports maximum and RMS mobile forces and energy change. LBFGS, CG "
                                     "and FIRE also test displacement when available. For a variable-cell "
                                     "relaxer, use PressureConverged or StressConverged to test the cell.")
        .def(
            "__init__",
            [](ForceConvergedParams* p, double ftol, double rms_ftol, double max_dtol, double rms_dtol, double etol) {
                new (p) ForceConvergedParams{ftol, rms_ftol, max_dtol, rms_dtol, etol};
            },
            nb::arg("ftol") = 0.05, nb::arg("rms_ftol") = 0.03, nb::arg("max_dtol") = 0.002,
            nb::arg("rms_dtol") = 0.001, nb::arg("etol") = 1e-5,
            "Construct with the five tolerances, defaulted to the C++ values:\n"
            "  ftol      largest per-atom force magnitude [force].\n"
            "  rms_ftol  root-mean-square force over all atoms [force].\n"
            "  max_dtol  largest per-atom displacement of the last step "
            "[length].\n"
            "  rms_dtol  root-mean-square displacement of that step [length].\n"
            "  etol      energy change between the last two iterations "
            "[energy].");

    nb::class_<cpu::task::PressureConvergedParams>(
        m, "PressureConverged",
        "Isotropic-pressure stop policy for a variable-cell run.\n\n"
        "The virial is the configurational stress an evaluator accumulates "
        "alongside the forces; the frame carries it as the 'stress' metadata "
        "entry in Voigt order — the six independent components of a symmetric "
        "3x3 tensor, listed (xx, yy, zz, xy, xz, yz). It is EXTENSIVE: a "
        "whole-cell energy W [energy], not a stress, for every evaluator that "
        "writes it. This criterion therefore forms P = (W_xx + W_yy + W_zz) / "
        "(3V) [pressure] from the box volume V and declares convergence once "
        "|P - P_target| falls below ptol.\n\n"
        "StressConverged reads the identical entry and divides by the "
        "identical volume and checks each selected component separately.")
        .def(
            "__init__",
            [](cpu::task::PressureConvergedParams* p, double P_target, std::optional<double> ptol) {
                new (p) cpu::task::PressureConvergedParams{P_target, style_default(ptol)};
            },
            nb::arg("P_target") = 0.0, nb::arg("ptol") = nb::none(),
            "Construct with the target pressure P_target [pressure] (0 is a "
            "relaxed cell; negative is a tensile setpoint) and the absolute "
            "tolerance ptol [pressure], which must be > 0 — a non-positive "
            "tolerance can never be met, and add_criterion raises ValueError "
            "on it. None (default) is 1e-5 eV/A^3 in the run's style "
            "(16.0 bar in metal, 15.8 atm in real; 1e-5 in lj).");

    nb::class_<cpu::task::StressConvergedParams>(m, "StressConverged",
                                                 "Require max(abs(pressure - target)) < stol on selected components. "
                                                 "StressConverged(stol=...) inherits the cell's component targets "
                                                 "or checks zero normal pressures when there are none. "
                                                 "An explicit target (xx, yy, zz, xy, xz, yz, with None for inactive "
                                                 "entries) must match the optimizer's component selection and values. "
                                                 "Setting sigma_target or any of check_x, check_y, check_z selects "
                                                 "only normal pressures, so even sigma_target=0 or check_x=True "
                                                 "conflicts with active shears. With scalar AnisotropicCellRelax "
                                                 "the check mask is independent. All pressures use run units. "
                                                 "Default stol is 1e-4 eV/A^3 in the run style.")
        .def(
            "__init__",
            [](cpu::task::StressConvergedParams* p, cpu::StressTarget::Components target, std::optional<double> stol) {
                new (p) cpu::task::StressConvergedParams{target, style_default(stol)};
            },
            nb::kw_only(), nb::arg("target"), nb::arg("stol") = nb::none())
        .def(
            "__init__",
            [](cpu::task::StressConvergedParams* p, std::optional<double> sigma_target, std::optional<double> stol,
               std::optional<bool> check_x, std::optional<bool> check_y, std::optional<bool> check_z) {
                new (p) cpu::task::StressConvergedParams{std::monostate{}, style_default(stol)};
                if (sigma_target || check_x || check_y || check_z)
                {
                    p->target = cpu::task::UniformStress{
                        sigma_target.value_or(0),
                        {check_x.value_or(true), check_y.value_or(true), check_z.value_or(true)}};
                }
            },
            nb::arg("sigma_target") = nb::none(), nb::arg("stol") = nb::none(), nb::arg("check_x") = nb::none(),
            nb::arg("check_y") = nb::none(), nb::arg("check_z") = nb::none());

    nb::class_<TaskResult>(m, "MinimizeResult", "Loop-control result; state is written to Frame.")
        .def_ro("iterations", &TaskResult::iterations, "Iterations actually executed [count], at most max_iter.")
        .def_ro("converged", &TaskResult::converged,
                "True when a criterion ended the run, False when the budget "
                "did.")
        .def_ro("stop_reason", &TaskResult::stop_reason,
                "Name of the criterion that ended the run; empty when the "
                "iteration budget ended it.");

    // ── Minimize driver (categorical setters) ──

    nb::class_<MinimizeHandle> minimize(m, "Minimize", nb::dynamic_attr(),
                                        "CPU geometry-minimization driver.\n\n"
                                        "Configure it fully before the first run(): the execution plan is "
                                        "compiled exactly once, so every setter — and on(phase) — raises "
                                        "RuntimeError afterwards. A different configuration means a new "
                                        "Minimize object. Running again with the same configuration stays "
                                        "legal and re-optimizes from the frame's current state.");
    ATV::python::bind_units(
        minimize, [](MinimizeHandle& h) -> cpu::minimizer::Minimize& { return h.driver; },
        [](const MinimizeHandle& h, const char* s) { h.require_configurable_(s); });
    minimize
        .def(nb::init<>(), "Component pressure targets require StressConverged. "
                           "Other optimizers default to ForceConverged.")
#ifdef ATV_HAS_PATH
        .def(
            "set_optimizer",
            [](MinimizeHandle& self, ATV::python::PythonFollowing& search) {
                self.require_saddle_slot();
                nb::cast(&self, nb::rv_policy::reference).attr("_following") =
                    nb::cast(&search, nb::rv_policy::reference);
                self.following = true;
            },
            nb::arg("comp"))
        .def(
            "add_criterion",
            [](MinimizeHandle& self, cpu::path::SaddleConverged& criterion) {
                self.require_saddle_slot();
                if (self.saddle)
                    throw std::invalid_argument("SaddleConverged already set");
                nb::cast(&self, nb::rv_policy::reference).attr("_saddle") =
                    nb::cast(&criterion, nb::rv_policy::reference);
                self.saddle = true;
            },
            nb::arg("criterion"))
#endif
        .def(
            "set_optimizer",
            [](MinimizeHandle& self, cpu::minimizer::ProjectedGradient& optimizer) {
                self.require_configurable_("set_optimizer");
                self.driver.set_optimizer_ref(optimizer);
                self.local_optimizer = "ProjectedGradient";
            },
            nb::arg("comp"), nb::keep_alive<1, 2>())
        .def(
            "add_criterion",
            [](MinimizeHandle& self, cpu::minimizer::DistanceConverged& criterion) {
                self.require_configurable_("add_criterion");
                self.driver.add_criterion_ref(criterion);
                ++self.user_criteria;
                self.unmirrored.emplace_back("DistanceConverged");
            },
            nb::arg("criterion"), nb::keep_alive<1, 2>())
        .def("set_optimizer", &MinimizeHandle::install_internal, nb::arg("comp"), nb::keep_alive<1, 2>())
        .def("set_optimizer", &MinimizeHandle::set_optimizer, nb::arg("comp"))
        .def(
            "set_optimizer",
            [](MinimizeHandle& self, const PythonLBFGS& p) {
                cpu::minimizer::LBFGS optimizer{p.params.memory, p.params.alpha0, p.params.max_ls};
                const auto& ls = p.search;
                optimizer.set_line_search(ls.mode, ls.c1, ls.c2, ls.max_step, ls.min_alpha);
                self.set_categorical("set_optimizer", p.params, std::move(optimizer),
                                     p.uses_default_search() ? nullptr : "LBFGS");
            },
            nb::arg("comp"), "Set the optimizer (LBFGS).")
        .def(
            "set_optimizer",
            [](MinimizeHandle& self, const PythonCG& p) {
                cpu::minimizer::CG optimizer{p.params.alpha0, p.formula};
                const auto& ls = p.search;
                optimizer.set_line_search(ls.mode, ls.c1, ls.c2, ls.max_step, ls.min_alpha);
                self.set_categorical("set_optimizer", p.params, std::move(optimizer),
                                     p.uses_default_search() ? nullptr : "CG");
            },
            nb::arg("comp"), "Set the optimizer (CG).")
        .def(
            "set_optimizer",
            [](MinimizeHandle& self, const cpu::task::FIREParams& p) {
                // Built by the same params-mirror builder the launcher replay
                // uses, so a knob cannot reach one path and not the other.
                self.set_categorical("set_optimizer", p, cpu::task::internal::tuned_fire(p));
            },
            nb::arg("comp"), "Set the optimizer (FIRE).")
        .def(
            "set_optimizer",
            [](MinimizeHandle& self, const cpu::task::IsotropicCellRelaxParams& p) {
                self.set_categorical("set_optimizer", p, cpu::task::internal::tuned_isotropic_cell_relax(p));
            },
            nb::arg("comp"),
            "Set the optimizer (IsotropicCellRelax). Add PressureConverged "
            "rather than ForceConverged: a variable-cell run terminates on "
            "pressure.")
        .def(
            "set_optimizer",
            [](MinimizeHandle& self, const cpu::task::AnisotropicCellRelaxParams& p) {
                self.set_categorical("set_optimizer", p, cpu::task::internal::tuned_anisotropic_cell_relax(p));
            },
            nb::arg("comp"), "Set the optimizer (AnisotropicCellRelax).")
        .def(
            "set_optimizer",
            [](MinimizeHandle& self, const cpu::task::TriclinicCellRelaxParams& p) {
                self.set_categorical("set_optimizer", p, cpu::task::internal::tuned_triclinic_cell_relax(p));
            },
            nb::arg("comp"), "Set the optimizer (TriclinicCellRelax).")
        .def(
            "set_optimizer",
            [](MinimizeHandle& self, const cpu::task::JointIsotropicRelaxParams& p) {
                self.set_categorical("set_optimizer", p, cpu::task::internal::tuned_joint_isotropic_relax(p));
            },
            nb::arg("comp"), "Set the optimizer (JointIsotropicRelax).");

    // The set_evaluator slot is plural: every call appends another
    // energy/force source and they are summed. The typed spellings are what
    // Python's single `Minimize.set_evaluator` dispatches to by component
    // type — the SAME method names `MD` exposes, registered from the one
    // header that knows the nine force sources (`evaluator_setters.h`),
    // because both facades read one dispatch table.
    bind_evaluator_setters(minimize,
                           // set_evaluator_pw — the geometry-optimization reading of the same
                           // component.
                           "Append the plane-wave DFT evaluator as the force source of a "
                           "geometry optimization: the electrons are re-converged at every "
                           "geometry, with analytic ionic forces taken at the converged "
                           "density. A force-producing evaluation uses one electronic solve. "
                           "The driver borrows this same method and keeps its Python owner alive. "
                           "This local provider is not serialized to a launcher task.");

    minimize
        .def(
            "set_neighbor",
            [](MinimizeHandle& self, const cpu::task::NeighborListParams& p) {
                self.set_categorical("set_neighbor", p, cpu::NeighborList<>{p.cutoff, p.skin});
            },
            nb::arg("comp"), "Set the neighbor list.")
        .def(
            "add_criterion",
            [](MinimizeHandle& self, const ForceConvergedParams& c) { self.add_criterion(MinimizeCriterionParams{c}); },
            nb::arg("criterion"),
            "Attach the five-tolerance force stop policy (replaces the build "
            "default).")
        .def(
            "add_criterion",
            [](MinimizeHandle& self, const cpu::task::PressureConvergedParams& c) {
                self.add_criterion(MinimizeCriterionParams{c});
            },
            nb::arg("criterion"),
            "Attach the isotropic-pressure stop policy of a variable-cell "
            "run (replaces the build default).")
        .def(
            "add_criterion",
            [](MinimizeHandle& self, const cpu::task::StressConvergedParams& c) {
                self.add_criterion(MinimizeCriterionParams{c});
            },
            nb::arg("criterion"), "Check the selected normal and shear pressures against their targets.")
        .def(
            "on",
            [](MinimizeHandle& self, minimizer::Phase phase) {
                // Refused HERE rather than at the builder's add(): on() is the
                // registration entry point, so a caller who has already run
                // gets the contract before constructing a component.
                self.require_configurable_("on");
                return MinimizePhaseBuilder{&self, phase};
            },
            nb::arg("phase"),
            "Escape hatch: explicit phase binding (prefer categorical "
            "setters).")
        .def("build", &MinimizeHandle::build,
             "Compile the execution plan from the registrations made so far. "
             "The `atomiverse.minimizer.Minimize` facade calls this for you "
             "before the first run(); at this level it is explicit.")
        .def("run", &MinimizeHandle::run, nb::arg("frame"), nb::arg("max_iter"),
             "Optimize a molpy.Frame for at most max_iter iterations. GIL "
             "released during compute.\n\n"
             "Geometry, energy, forces, the stress entry and — for a "
             "variable-cell run — the box are written back into the frame you "
             "passed. The return value carries loop control only "
             "(MinimizeResult).\n\n"
             "A completed run() freezes the configuration: the plan is "
             "compiled once, so every setter and on(phase) raises "
             "RuntimeError from here on. Running again is still allowed and "
             "re-optimizes from the frame's current state.\n\n"
             "UNDER THE MPI LAUNCHER (a multi-rank world hosting this "
             "interpreter) the configuration is re-sent to the worker ranks "
             "as a task payload every run, and that payload's component "
             "vocabulary is narrower than what this handle accepts: it "
             "carries PairLJCut, NeighborList, cell relaxers, LBFGS, FIRE and "
             "CG. "
             "CG requires its default formula and line search. "
             "Unsupported registrations raise RuntimeError.")
        .def(
            "converged",
            [](const MinimizeHandle& self) {
#ifdef ATV_HAS_PATH
                if (self.following)
                    return self.saddle_result.converged;
#endif
                return self.driver.converged();
            },
            "True when a criterion ended the last run, False when the "
            "iteration budget did.")
        .def(
            "stop_reason",
            [](const MinimizeHandle& self) {
#ifdef ATV_HAS_PATH
                if (self.following)
                    return self.saddle_result.stop_reason;
#endif
                return self.driver.stop_reason();
            },
            "Name of the criterion that ended the last run (e.g. "
            "'force_converged', 'pressure_converged'); empty when the "
            "iteration budget ended it.");

#ifdef ATV_HAS_MD
    nb::class_<MinimaHandle>(m, "MinimaHopping")
        .def(nb::init<MinimizeHandle&, double, double, double, BigInt, BigInt, BigInt, std::uint64_t, double, double,
                      double, double, double, double, double>(),
             nb::keep_alive<1, 2>())
        .def("run", &MinimaHandle::run, nb::arg("frame"), nb::arg("attempts"), nb::arg("directions") = nb::none(),
             "Write the best accepted minimum and return the accepted escape "
             "count.")
        .def_prop_ro("current_energy", [](const MinimaHandle& h) { return h.search.current_energy(); })
        .def_prop_ro("best_energy", [](const MinimaHandle& h) { return h.search.best_energy(); })
        .def_prop_ro("last_md_steps", [](const MinimaHandle& h) { return h.search.last_md_steps(); })
        .def_prop_ro("last_trial_energy", [](const MinimaHandle& h) { return h.search.last_trial_energy(); })
        .def_prop_ro("escape_energy", [](const MinimaHandle& h) { return h.search.escape_energy(); })
        .def_prop_ro("threshold", [](const MinimaHandle& h) { return h.search.threshold(); })
        .def_prop_ro("attempts", [](const MinimaHandle& h) { return h.search.attempts(); })
        .def_prop_ro("accepted", [](const MinimaHandle& h) { return h.search.accepted(); })
        .def_prop_ro("outcome", [](const MinimaHandle& h) { return h.search.outcome(); });
#endif
    nb::class_<BasinHandle>(m, "BasinHopping")
        .def(nb::init<MinimizeHandle&, double, double, std::uint64_t, BigInt>(), nb::arg("local"),
             nb::arg("temperature"), nb::arg("displacement"), nb::arg("seed"), nb::arg("max_iter"),
             nb::keep_alive<1, 2>())
        .def("run", &BasinHandle::run, nb::arg("frame"), nb::arg("hops"),
             "Quench, attempt hops, write the best minimum to frame and return "
             "the accepted count.")
        .def_prop_ro("current_energy", [](const BasinHandle& h) { return h.search.current_energy(); })
        .def_prop_ro("best_energy", [](const BasinHandle& h) { return h.search.best_energy(); })
        .def_prop_ro("attempts", [](const BasinHandle& h) { return h.search.attempts(); })
        .def_prop_ro("accepted", [](const BasinHandle& h) { return h.search.accepted(); })
        .def_prop_ro("last_probability", [](const BasinHandle& h) { return h.search.last_probability(); })
        .def_prop_ro("last_accepted", [](const BasinHandle& h) { return h.search.last_accepted(); });

    nb::class_<MinimizePhaseBuilder>(m, "MinimizePhaseBuilder", "Fluent builder for typed minimizer phase bindings.")
        .def(
            "add_pair_lj_cut",
            [](MinimizePhaseBuilder& self, const cpu::task::PairLJCutParams& p, int order) -> MinimizePhaseBuilder& {
                self.handle->add_on_phase(p, cpu::task::internal::make_pair_lj_cut(p),
                                          MinimizeBinding{self.phase, order});
                return self;
            },
            nb::arg("component"), nb::arg("order") = 0, nb::rv_policy::reference,
            "Bind a Lennard-Jones pair evaluator to this phase at `order` "
            "(lower runs first). Returns self for chaining.")
        .def(
            "add_neighbor_list",
            [](MinimizePhaseBuilder& self, const cpu::task::NeighborListParams& p, int order) -> MinimizePhaseBuilder& {
                self.handle->add_on_phase(p, cpu::NeighborList<>{p.cutoff, p.skin}, MinimizeBinding{self.phase, order});
                return self;
            },
            nb::arg("component"), nb::arg("order") = 0, nb::rv_policy::reference,
            "Bind a neighbor list to this phase at `order` (lower runs "
            "first). Returns self for chaining.");
}
