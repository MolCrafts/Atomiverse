/// @file core/driver_template.h
/// @brief Driver -- user-facing simulation facade with fluent API.
///
/// Backend-agnostic template: DeviceTag selects CPU or CUDA at compile time.
/// All method bodies are defined inline (template class). Explicit
/// instantiations live in src/cpu/driver/driver.cpp and src/cuda/driver/driver.cu.
///
/// Plan slots hold a Component*. A nested loop that is not already a
/// Component is mounted by `on(phase).add` / `add_ref` as a registration-
/// private slot. That slot is not a named public type. `Driver` does not
/// inherit `Component`.
#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "atomiverse/core/backend_traits.h"
#include "atomiverse/core/binding.h"
#include "atomiverse/core/capture_buffer.h"
#include "atomiverse/core/device.h"
#include "atomiverse/core/plan.h"
#include "atomiverse/core/profile.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/core/unit_system.h"

namespace ATV
{

/// @brief Instance identity of a mounted plugin (pointer, not type or name).
struct PluginIdentity
{
    const void* instance = nullptr;
    bool operator==(PluginIdentity o) const noexcept { return instance == o.instance; }
};

namespace detail
{

/// @brief Unresolved binding collected before `Driver::build()`.
template <typename Component>
struct PendingBinding
{
    int phase = 0;                  ///< Target phase index.
    int order = 0;                  ///< Ordering within the phase (lower runs earlier).
    Component* component = nullptr; ///< Plugin occupying this slot.

    /// @brief Identity of the plugin instance on this row.
    [[nodiscard]] PluginIdentity identity() const noexcept { return {component}; }
};
} // namespace detail

/// @brief Fluent phase-binding helper returned by Driver::on().
template <typename PhaseEnum, typename DeviceTag>
class PhaseBuilder
{
    using Component = backend_traits<DeviceTag>::component_type;

  public:
    /// @brief Register a component explicitly on the current phase (owned rvalue).
    template <typename Comp>
    PhaseBuilder& add(Comp&& comp, int order = 0)
        requires(std::is_base_of_v<Component, std::remove_reference_t<Comp>> && !std::is_lvalue_reference_v<Comp>)
    {
        require_mutable_();
        using C = std::remove_reference_t<Comp>;
        auto ptr = std::make_unique<C>(std::forward<Comp>(comp));
        auto* raw = ptr.get();
        owned_->push_back(std::move(ptr));
        bindings_->push_back({ATV::slot_of(phase_), order, raw});
        return *this;
    }

    /// @brief Transfer ownership from an explicit unique pointer.
    template <typename Comp>
    PhaseBuilder& add(std::unique_ptr<Comp> comp, int order = 0)
        requires(std::is_base_of_v<Component, Comp>)
    {
        require_mutable_();
        if (!comp)
            throw std::invalid_argument("PhaseBuilder::add: null component");
        Component* raw = comp.get();
        owned_->push_back(std::move(comp));
        bindings_->push_back({ATV::slot_of(phase_), order, raw});
        return *this;
    }

    /// @brief Borrow a component whose lifetime is owned by the caller.
    ///
    /// A continuable run stays live between `run()` calls, and the driver's
    /// destructor ends it by calling `destroy()` on every built component,
    /// borrowed ones included. A borrowed component may still be destroyed
    /// first: the CPU Runtime then releases it without calling into it (its
    /// own destructor has released its resources).
    ///
    /// Prefer Component binding when the type is dual-identity
    /// (Component + cpu::DriverNode), e.g. transitional MeanFieldMethod.
    template <typename Comp>
    PhaseBuilder& add_ref(Comp& comp, int order = 0)
        requires(std::is_base_of_v<Component, Comp>)
    {
        require_mutable_();
        bindings_->push_back({ATV::slot_of(phase_), order, &comp});
        return *this;
    }

    /// @brief Register an owned nested loop using the backend's node protocol.
    template <typename Nested>
    PhaseBuilder& add(Nested&& child, int order = 0, int budget = -1)
        requires(
            std::is_base_of_v<typename backend_traits<DeviceTag>::driver_node_type, std::remove_reference_t<Nested>> &&
            !std::is_base_of_v<Component, std::remove_reference_t<Nested>> && !std::is_lvalue_reference_v<Nested>)
    {
        require_mutable_();
        using N = std::remove_reference_t<Nested>;
        auto owned = std::make_unique<N>(std::forward<Nested>(child));
        N* node = owned.get();
        return mount_nested(std::move(owned), node, order, budget);
    }

    /// @brief Borrow a nested loop; the caller owns its lifetime.
    template <typename Nested>
    PhaseBuilder& add_ref(Nested& child, int order = 0, int budget = -1)
        requires(std::is_base_of_v<typename backend_traits<DeviceTag>::driver_node_type, Nested> &&
                 !std::is_base_of_v<Component, Nested>)
    {
        return mount_nested(std::unique_ptr<Nested>{}, &child, order, budget);
    }

    /// Implicit lvalue borrowing is forbidden. Use `add_ref(comp)`.
    template <typename Comp>
    PhaseBuilder& add(Comp&, int = 0) = delete;

  private:
    template <typename PE, typename DT>
    friend class Driver;
    PhaseBuilder(std::vector<detail::PendingBinding<Component>>* b, std::vector<std::unique_ptr<Component>>* o,
                 PhaseEnum p, const bool* const* lock)
        : bindings_(b), owned_(o), phase_(p), mutation_lock_(lock)
    {
    }
    std::vector<detail::PendingBinding<Component>>* bindings_;
    std::vector<std::unique_ptr<Component>>* owned_;
    PhaseEnum phase_;
    const bool* const* mutation_lock_;
    void require_mutable_() const
    {
        if (mutation_lock_ && *mutation_lock_ && **mutation_lock_)
            throw std::logic_error("cannot change driver bindings during dispatch");
    }

    template <typename Node>
    PhaseBuilder& mount_nested(std::unique_ptr<Node> owned, Node* node, int order, int budget)
    {
        require_mutable_();
        const int cap = budget < 0 ? node->default_budget() : budget;
        const auto [energy, force] = backend_traits<DeviceTag>::node_outputs(*node);
        auto slot = backend_traits<DeviceTag>::template nested_slot<Node>(std::move(owned), node, cap, energy, force);
        Component* raw = slot.get();
        owned_->push_back(std::move(slot));
        bindings_->push_back({ATV::slot_of(phase_), order, raw});
        return *this;
    }
};

/// @brief Simulation driver -- user-facing facade.
///
/// @tparam PhaseEnum Phase enum type (must end with COUNT sentinel).
/// @tparam DeviceTag Device tag (cpu::device_tag or cuda::device_tag).
template <typename PhaseEnum, typename DeviceTag>
class Driver
{
  protected:
    using traits = backend_traits<DeviceTag>;
    using Component = traits::component_type;
    using BackendT = traits::backend_type;
    using frame_type = traits::frame_type;

  public:
    Driver() = default;
    // NOLINTNEXTLINE(bugprone-exception-escape): destroying a driver while it dispatches has to end the program
    virtual ~Driver() { Driver::shutdown(); }
    Driver(const Driver&) = delete;
    Driver& operator=(const Driver&) = delete;

    /// @throws std::logic_error when either driver is bound to a Runtime.
    // NOLINTNEXTLINE(bugprone-exception-escape,*-noexcept-move-operations,performance-noexcept-move-constructor): see above
    Driver(Driver&& o) { *this = std::move(o); }

    /// @throws std::logic_error when either driver is bound to a Runtime.
    // NOLINTNEXTLINE(bugprone-exception-escape,*-noexcept-move-operations,performance-noexcept-move-constructor): see above
    Driver& operator=(Driver&& o)
    {
        if (this != &o)
        {
            if (mutation_lock_ != nullptr || o.mutation_lock_ != nullptr)
                throw std::logic_error("cannot move a driver bound to a Runtime");
            Driver::shutdown();
            pending_ = std::move(o.pending_);
            owned_components_ = std::move(o.owned_components_);
            plan_ = std::move(o.plan_);
            backend_ = std::move(o.backend_);
            capture_buffer_bytes_ = o.capture_buffer_bytes_;
            units_ = o.units_;
            units_bound_ = o.units_bound_;
            units_explicit_ = o.units_explicit_;
        }
        return *this;
    }

    /// @brief Byte budget of this driver's shared asynchronous capture
    ///        buffer (core/capture_buffer.h) — the one buffer every
    ///        asynchronous recorder and online-analysis observer of the
    ///        driver reads its steps from.
    ///
    /// Bounds the bytes of every captured frame in flight across all of the
    /// driver's consumers; allocated once when a run starts (only if an
    /// asynchronous consumer is mounted). When it is full the run waits for
    /// the consumers, never drops a step. Default `ATV_CAPTURE_BUFFER_BYTES`
    /// (CMake, 256 MiB). A budget smaller than one captured frame is refused
    /// with `std::invalid_argument` when the run starts. Set before the
    /// first `run()`.
    /// @param bytes Budget [bytes; >= 1].
    /// @throws std::invalid_argument on 0.
    void set_capture_buffer_bytes(std::uint64_t bytes)
    {
        require_mutable_();
        if (bytes == 0)
            throw std::invalid_argument("capture_buffer_bytes must be >= 1 byte, got 0");
        capture_buffer_bytes_ = bytes;
    }
    /// @brief `units` style of this run (default lj).
    ///
    /// Selects the factor row every classical component multiplies (`boltz`,
    /// `mvv2e`, `ftm2v`, `qqrd2e`, `nktv2p`, ...), and with it the unit of every
    /// number the run takes and reports: parameters, `dt`, temperatures,
    /// pressures and the frame's positions, masses, charges and velocities of
    /// the internal frame use that style. Annotated external Frames are adapted
    /// at the materialization boundary. The style is fixed once this driver has
    /// bound a system: set it before the first `run()`. A nested driver runs in
    /// its parent's style.
    /// @param style Style name: lj, real, metal, si, cgs, electron, micro,
    ///        nano.
    /// @throws std::invalid_argument on an unknown style.
    /// @throws std::logic_error after a run bound the system in another
    ///         style.
    void set_units(std::string_view style)
    {
        require_mutable_();
        const units::UnitSystem next = units::from_style(style);
        if (units_bound_ && next.style != units_.style)
        {
            throw std::logic_error(std::string("units: the run already bound its system in '") + units_.name() +
                                   "'; the style cannot change to '" + next.name() + "' . Use a new driver.");
        }
        units_ = next;
        units_explicit_ = true;
    }
    /// @brief The run's `units` style (default lj).
    [[nodiscard]] const units::UnitSystem& units() const noexcept { return units_; }

    /// @brief The capture buffer budget [bytes].
    [[nodiscard]] std::uint64_t capture_buffer_bytes() const noexcept { return capture_buffer_bytes_; }
    /// @brief Accounting of the capture buffer (budget, frame size, frames
    ///        captured, peak occupancy, blocked episodes and seconds) since
    ///        the driver's current backend started; zeros before a run.
    [[nodiscard]] CaptureStats capture_stats() const { return backend_ ? backend_->capture().stats() : CaptureStats{}; }

    /// @brief Begin explicit phase binding — the only public Plan-registration
    ///        primitive (with `PhaseBuilder::add` / `add_ref`).
    ///
    /// Categorical setters (`set_evaluator`, `set_integrator`, …) call this
    /// (or protected `bind_defaults`) internally. There is no public
    /// `Driver::add` that guesses the phase from `default_bindings()`.
    /// @param phase Phase value returned by the driver's `Phase` enum.
    /// @return A `PhaseBuilder` bound to that phase.
    PhaseBuilder<PhaseEnum, DeviceTag> on(PhaseEnum phase)
    {
        return PhaseBuilder<PhaseEnum, DeviceTag>(&pending_, &owned_components_, phase, &mutation_lock_);
    }

    /// @brief Read-only access to the compiled Plan (after `build()`).
    [[nodiscard]] const Plan<Component>& plan() const { return plan_; }

    /// @brief Compile the execution Plan from the live mount table.
    ///
    /// `pending_` stays populated so a second `build()` / `compile()` can
    /// rewrite `plan_` without reconstructing the driver.
    void build()
    {
        require_mutable_();
        PlanBuilder<Component> builder;
        for (auto& pb : pending_)
            builder.add({pb.phase, pb.order, pb.component});
        plan_ = builder.build(ATV::slot_count<PhaseEnum>());
        plan_.kind = kind_of(PhaseEnum{});
        plan_.phase_names = phase_names(PhaseEnum{});
    }

    /// @brief Whether `build()` has compiled every mounted component.
    [[nodiscard]] bool is_built() const
    {
        return !plan_.slots.empty() && std::all_of(pending_.begin(), pending_.end(), [this](const auto& pb) {
            const auto phase = static_cast<std::size_t>(pb.phase);
            const auto& ops = plan_.slots[phase].ops;
            return std::any_of(ops.begin(), ops.end(), [&](const auto& op) { return op.component == pb.component; });
        });
    }

    /// @brief Live mount table (survives `build()`).
    [[nodiscard]] const std::vector<detail::PendingBinding<Component>>& mounted() const { return pending_; }

    /// @brief True if `id` is currently mounted (instance pointer, not name).
    [[nodiscard]] bool is_mounted(PluginIdentity id) const
    {
        return std::ranges::any_of(pending_, [&](const auto& pb) { return pb.identity() == id; });
    }

    /// @brief Select what this loop's runs record into its `Profile`.
    ///
    /// Call before `run()`. Clears the samples recorded so far (the sites
    /// stay), so a call between runs starts a fresh measurement (e.g. after
    /// a warm-up). The level sticks across runs. Defaults: CPU
    /// `ProfileLevel::components` (it feeds the end-of-run summary), CUDA
    /// `ProfileLevel::off`. @see core/profile.h
    /// @param level What to record.
    void enable_profiling(ProfileLevel level);

    /// @brief The profile of the runs since the last `enable_profiling`.
    ///
    /// A measurement of the run, not system state. On CUDA it is complete
    /// once `run()` has returned (filled at the end-of-run retrieve).
    /// @return The rank-local profile (empty before the first run).
    [[nodiscard]] const Profile& profile() const;

    /// @brief Shut down Backend and release all resources.
    virtual void shutdown();

  protected:
    /// @brief Backend execution primitive; public workflow entry points belong
    /// to the concrete backend driver so lifecycle and termination cannot be bypassed.
    /// @param frame Host-side frame used as input and final output.
    /// @param n_steps Number of steps to dispatch.
    void run_plan_(frame_type& frame, BigInt n_steps);

    // Internals are protected (not private) so the backend loop node
    // (cpu::Driver / cuda::Driver) can drive the per-iteration loop itself.

    /// @brief Bind a component using its `default_bindings()` (owned rvalue).
    ///
    /// **Not public.** Categorical helpers (`set_observer`,
    /// `set_singular_default_owned_`, criteria with stage bindings) call this.
    /// Users must use `on(phase).add` or `set_evaluator` / other categorical
    /// setters.
    template <typename Comp>
    void bind_defaults(Comp&& comp)
        requires(std::is_base_of_v<Component, std::remove_reference_t<Comp>> && !std::is_lvalue_reference_v<Comp> &&
                 !std::is_base_of_v<typename traits::driver_node_type, std::remove_reference_t<Comp>>)
    {
        require_mutable_();
        using C = std::remove_reference_t<Comp>;
        bind_defaults(std::make_unique<C>(std::forward<Comp>(comp)));
    }

    /// @brief Transfer ownership and bind via `default_bindings()`.
    template <typename Comp>
    void bind_defaults(std::unique_ptr<Comp> comp)
        requires(std::is_base_of_v<Component, Comp>)
    {
        require_mutable_();
        if (!comp)
            throw std::invalid_argument("Driver::bind_defaults: null component");
        auto bindings = comp->default_bindings();
        if (bindings.empty())
            throw std::runtime_error("Component '" + comp->name() + "' has no default bindings. Use .on(phase).add().");
        validate_binding_kinds_(comp->name(), bindings);
        Component* raw = comp.get();
        owned_components_.push_back(std::move(comp));
        for (const auto& db : bindings)
            pending_.push_back({db.phase, db.order, raw});
    }

    /// @brief Borrow a component via its `default_bindings()`.
    template <typename Comp>
    void bind_defaults_ref(Comp& comp)
        requires(std::is_base_of_v<Component, Comp> && !std::is_base_of_v<typename traits::driver_node_type, Comp>)
    {
        require_mutable_();
        auto bindings = comp.default_bindings();
        if (bindings.empty())
        {
            throw std::runtime_error("Component '" + comp.name() +
                                     "' has no default bindings. Use .on(phase).add_ref().");
        }
        validate_binding_kinds_(comp.name(), bindings);
        for (const auto& db : bindings)
            pending_.push_back({db.phase, db.order, &comp});
    }

    /// The one mounted instance named `name`, among the bindings and `extra`
    /// (criteria). Repeated bindings of one instance are not namesakes.
    /// @throws std::runtime_error if none / several instances match.
    template <typename Extra = std::vector<Component*>>
    [[nodiscard]] Component* mounted_named_(std::string_view name, const Extra& extra = {}) const
    {
        Component* found = nullptr;
        std::string mounted;
        auto inspect = [&](Component* component) {
            if (!component)
                return;
            if (!mounted.empty())
                mounted += ", ";
            mounted += component->name();
            if (component->name() != name)
                return;
            if (found && found != component)
            {
                throw std::runtime_error("unfix: name '" + std::string(name) +
                                         "' is not unique. Give plugins distinct name() values.");
            }
            found = component;
        };
        for (const auto& binding : pending_)
            inspect(binding.component);
        for (auto* component : extra)
            inspect(component);
        if (!found)
        {
            throw std::runtime_error("unfix: no plugin named '" + std::string(name) + "'. mounted: [" + mounted +
                                     "]. Remount with on(phase).add / set_evaluator.");
        }
        return found;
    }

    /// Drop every binding and the ownership of `found`, with backend
    /// resource release (`release(found)`) before ownership is erased.
    template <typename Release>
    void erase_mounted_(Component* found, Release&& release)
    {
        release(found);
        std::erase_if(pending_, [found](const auto& binding) { return binding.component == found; });
        std::erase_if(owned_components_, [found](const auto& component) { return component.get() == found; });
    }

    /// Unmount the instance named `name` and all of its bindings.
    template <typename Release, typename Extra = std::vector<Component*>>
    void unmount_(std::string_view name, bool launching, Release&& release, const Extra& extra = {})
    {
        if (launching)
        {
            throw std::runtime_error("unfix: cannot unfix from inside launch(). Unfix between "
                                     "steps or run() chunks.");
        }
        erase_mounted_(mounted_named_(name, extra), std::forward<Release>(release));
    }

    // NOLINTNEXTLINE(misc-non-private-member-variables-in-classes): loop nodes in other files change it
    const bool* mutation_lock_ = nullptr;
    void require_mutable_() const
    {
        if (mutation_lock_ && *mutation_lock_)
            throw std::logic_error("cannot change driver bindings during dispatch");
    }

    // NOLINTNEXTLINE(misc-non-private-member-variables-in-classes): loop nodes in other files change it
    std::vector<detail::PendingBinding<Component>> pending_;
    // NOLINTNEXTLINE(misc-non-private-member-variables-in-classes): loop nodes in other files change it
    std::vector<std::unique_ptr<Component>> owned_components_;
    // NOLINTNEXTLINE(misc-non-private-member-variables-in-classes): loop nodes in other files change it
    Plan<Component> plan_;
    // NOLINTNEXTLINE(misc-non-private-member-variables-in-classes): loop nodes in other files change it
    std::unique_ptr<BackendT> backend_;
    /// The run's unit style, published on the Context by `setup_pass`.
    // NOLINTNEXTLINE(misc-non-private-member-variables-in-classes): loop nodes in other files change it
    units::UnitSystem units_ = units::UnitSystem::lj();

    /// @brief Keep the unit style from here on: a run published it with a bound system.
    void mark_units_bound_() { units_bound_ = true; }

    /// @brief A nested driver runs in its parent's style (one Context).
    /// @throws std::invalid_argument when this driver chose another style.
    void adopt_parent_units_(const units::UnitSystem& parent)
    {
        if (units_explicit_ && units_.style != parent.style)
        {
            throw std::invalid_argument(std::string("units: a nested driver set to '") + units_.name() +
                                        "' cannot run inside a run in '" + parent.name() +
                                        "'; one run has one units style");
        }
        units_ = parent;
        mark_units_bound_();
    }

  private:
    std::uint64_t capture_buffer_bytes_ = kCaptureBufferBytes;
    /// True once a run published `units_` with a bound system.
    bool units_bound_ = false;
    /// True once `set_units` chose the style (a nested driver must agree
    /// with its parent's run).
    bool units_explicit_ = false;

    /// @brief Registration-time gate: reject default bindings built from
    ///        another workflow's Phase enum.
    void validate_binding_kinds_(const std::string& name, const std::vector<DefaultBinding>& bindings) const
    {
        const PhaseKind expected = kind_of(PhaseEnum{});
        for (const auto& db : bindings)
        {
            if (db.kind != expected)
            {
                throw std::runtime_error(
                    "Component '" + name + "' declares default bindings for the " +
                    std::string(phase_kind_name(db.kind)) + " workflow, but this driver executes " +
                    std::string(phase_kind_name(expected)) + " phases. Bind explicitly with .on(phase).add().");
            }
        }
    }
};

} // namespace ATV
