/// @file cuda/driver/backend_traits.cuh
/// @brief CUDA backend_traits specialization.
#pragma once
#include "atomiverse/cpu/units/frame.h"
#include "atomiverse/cuda/units/electronic_frame.cuh"

#include "atomiverse/core/plan.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cuda/driver/driver_node.h"
#include <memory>
#include <string>
#include <utility>

#include "atomiverse/core/backend_traits.h"
#include "atomiverse/core/device.h"
#include "atomiverse/cuda/component/component.cuh"
#include "atomiverse/cuda/component/hf.cuh"
#include "atomiverse/cuda/driver/backend.cuh"

namespace ATV {

/// @brief CUDA backend trait specialization.
template <>
struct backend_traits<cuda::device_tag> {
    using component_type = cuda::Component;
    using backend_type = cuda::Backend;
    using frame_type = cpu::Frame;
    using driver_node_type = cuda::DriverNode;
    /// Serialized `backend` and `clock` of this backend's profiles.
    static constexpr const char* profile_backend = "cuda";
    static constexpr const char* profile_clock = "cuda_event";

    static void run(backend_type& backend, frame_type& frame,
                    const Plan<component_type>& plan,
                    const units::UnitSystem& units, int steps) {
        if (!ATV::units::has_frame_units(frame))
            ATV::units::annotate(frame, units.name());
        if (ATV::units::has_frame_units(frame))
            ATV::units::require_frame_units(frame, units.style);
        backend.init();
        backend.context().units = ATV::units::for_frame(units, frame);
        backend.load(plan);
        backend.materialize(frame);
        backend.build_components();
        backend.run(steps);
        backend.retrieve(frame);
        backend.destroy_components();
        backend.shutdown();
    }

    template <typename Node>
    static std::pair<bool, bool> node_outputs(const Node& node) {
        bool energy = false, force = false;
        if constexpr (requires { node.provides_energy(); })
            energy = node.provides_energy();
        if constexpr (requires { node.provides_force(); })
            force = node.provides_force();
        return {energy, force};
    }

    template <typename Node>
    static std::unique_ptr<component_type>
    nested_slot(std::unique_ptr<Node> owned, Node* node, int cap, bool, bool) {
        struct Slot : component_type {
            cuda::unit_boundary::ElectronicFrame unit_adapter;
            std::unique_ptr<cuda::DriverNode> owned_node;
            Node* node = nullptr;
            int budget = 0;

            std::string name() const override { return "nested_driver"; }
            ProfileCategory profile_category() const override {
                // An electronic loop (SCF) nested as a force provider is the
                // Electronic section; any other nested loop is Other.
                if constexpr (std::is_base_of_v<cuda::HF, Node>)
                    return ProfileCategory::electronic;
                return ProfileCategory::other;
            }
            bool provides_energy() const override {
                return backend_traits::node_outputs(*node).first;
            }
            bool provides_force() const override {
                return backend_traits::node_outputs(*node).second;
            }
            bool updates_owned_charges() const override {
                if constexpr (requires { node->updates_owned_charges(); })
                    return node->updates_owned_charges();
                return false;
            }
            bool provides_system_stress() const override {
                if constexpr (requires { node->provides_system_stress(); })
                    return node->provides_system_stress();
                return false;
            }
            bool requires_system_stress() const override {
                if constexpr (requires { node->requires_system_stress(); })
                    return node->requires_system_stress();
                return false;
            }
            bool supports_input_changes(InputChange changes) const override {
                return node->supports_input_changes(changes);
            }
            void invalidate_inputs(InputChange changes,
                                   const cuda::BuildContext& ctx) override {
                cuda::unit_boundary::ElectronicFrame::Scope units(
                    unit_adapter, ctx.runtime, ctx.frame);
                node->invalidate_inputs(changes, ctx.runtime, units.frame());
            }
            void build(const cuda::BuildContext& ctx) override {
                unit_adapter.configure(
                    ctx.runtime, ctx.frame,
                    static_cast<const cuda::DriverNode&>(*node)
                        .uses_electronic_frame());
                cuda::unit_boundary::ElectronicFrame::Scope units(
                    unit_adapter, ctx.runtime, ctx.frame);
                node->build_on(ctx.runtime, units.frame());
            }
            void launch(const cuda::LaunchContext& ctx) override {
                struct Restore {
                    cuda::Context& runtime;
                    cuda::ExecServices exec;
                    cuda::LoopServices loop;
                    ~Restore() {
                        runtime.exec = exec;
                        runtime.loop = loop;
                    }
                } restore{ctx.runtime, ctx.runtime.exec, ctx.runtime.loop};
                auto& exec = ctx.runtime.exec;
                exec.forces_requested &= ctx.forces_requested;
                exec.stress_requested &=
                    ctx.stress_requested && provides_system_stress();
                exec.initializing_forces |= ctx.initializing_forces;
                exec.trial_evaluation |= ctx.trial_evaluation;
                cuda::unit_boundary::ElectronicFrame::Scope units(
                    unit_adapter, ctx.runtime, ctx.frame);
                const int iterations =
                    node->run_nested_erased(ctx.runtime, units.frame(), budget);
                units.publish();
                // The nested loop's iterations (SCF cycles of an electronic
                // node) on this slot's site, the one running now.
                if (cuda::EventRing* ring = ctx.runtime.profile)
                    ring->count(Metric::iterations,
                                static_cast<std::uint64_t>(iterations));
            }
            void on_retrieve(const cuda::BuildContext& ctx) override {
                static_cast<cuda::DriverNode&>(*node).retrieve_nested(
                    ctx.runtime);
            }
            void destroy(const cuda::DestroyContext& ctx) override {
                cuda::unit_boundary::ElectronicFrame::Scope units(
                    unit_adapter, ctx.runtime, ctx.frame, false);
                node->destroy_on(ctx.runtime, units.frame());
            }
        };

        auto slot = std::make_unique<Slot>();
        slot->owned_node = std::move(owned);
        slot->node = node;
        slot->budget = cap;
        return slot;
    }
};

} // namespace ATV
