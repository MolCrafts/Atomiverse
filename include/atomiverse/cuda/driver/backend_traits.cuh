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

namespace ATV
{

/// @brief CUDA backend trait specialization.
template <>
struct backend_traits<cuda::device_tag>
{
    using component_type = cuda::Component;
    using backend_type = cuda::Backend;
    using frame_type = cpu::Frame;
    using driver_node_type = cuda::DriverNode;
    /// Serialized `backend` and `clock` of this backend's profiles.
    static constexpr const char* profile_backend = "cuda";
    static constexpr const char* profile_clock = "cuda_event";

    static void run(backend_type& backend, frame_type& frame, const Plan<component_type>& plan,
                    const units::UnitSystem& units, int steps)
    {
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
    static std::pair<bool, bool> node_outputs(const Node& node)
    {
        bool energy = false;
        bool force = false;
        if constexpr (requires { node.provides_energy(); })
            energy = node.provides_energy();
        if constexpr (requires { node.provides_force(); })
            force = node.provides_force();
        return {energy, force};
    }

    template <typename Node>
    static std::unique_ptr<component_type> nested_slot(std::unique_ptr<Node> owned, Node* node, int cap,
                                                       bool /*unused*/, bool /*unused*/)
    {
        struct Slot : component_type
        {
            Slot(std::unique_ptr<Node> owned, Node* borrowed, int cap)
                : owned_node_(std::move(owned)), node_(borrowed), budget_(cap)
            {
            }

            [[nodiscard]] std::string name() const override { return "nested_driver"; }
            [[nodiscard]] ProfileCategory profile_category() const override
            {
                // An electronic loop (SCF) nested as a force provider is the
                // Electronic section; any other nested loop is Other.
                if constexpr (std::is_base_of_v<cuda::HF, Node>)
                    return ProfileCategory::electronic;
                return ProfileCategory::other;
            }
            [[nodiscard]] bool provides_energy() const override { return backend_traits::node_outputs(*node_).first; }
            [[nodiscard]] bool provides_force() const override { return backend_traits::node_outputs(*node_).second; }
            [[nodiscard]] bool updates_owned_charges() const override
            {
                if constexpr (requires { node_->updates_owned_charges(); })
                    return node_->updates_owned_charges();
                return false;
            }
            [[nodiscard]] bool provides_system_stress() const override
            {
                if constexpr (requires { node_->provides_system_stress(); })
                    return node_->provides_system_stress();
                return false;
            }
            [[nodiscard]] bool requires_system_stress() const override
            {
                if constexpr (requires { node_->requires_system_stress(); })
                    return node_->requires_system_stress();
                return false;
            }
            [[nodiscard]] bool supports_input_changes(InputChange changes) const override
            {
                return node_->supports_input_changes(changes);
            }
            void invalidate_inputs(InputChange changes, const cuda::BuildContext& ctx) override
            {
                cuda::unit_boundary::ElectronicFrame::Scope units(unit_adapter_, ctx.runtime, ctx.frame);
                node_->invalidate_inputs(changes, ctx.runtime, units.frame());
            }
            void build(const cuda::BuildContext& ctx) override
            {
                unit_adapter_.configure(ctx.runtime, ctx.frame,
                                        static_cast<const cuda::DriverNode&>(*node_).uses_electronic_frame());
                cuda::unit_boundary::ElectronicFrame::Scope units(unit_adapter_, ctx.runtime, ctx.frame);
                node_->build_on(ctx.runtime, units.frame());
            }
            void launch(const cuda::LaunchContext& ctx) override
            {
                struct Restore
                {
                    cuda::Context& runtime;
                    cuda::ExecServices exec;
                    cuda::LoopServices loop;
                    ~Restore()
                    {
                        runtime.exec = exec;
                        runtime.loop = loop;
                    }
                } restore{ctx.runtime, ctx.runtime.exec, ctx.runtime.loop};
                auto& exec = ctx.runtime.exec;
                exec.forces_requested &= ctx.forces_requested;
                exec.stress_requested &= ctx.stress_requested && provides_system_stress();
                exec.initializing_forces |= ctx.initializing_forces;
                exec.trial_evaluation |= ctx.trial_evaluation;
                cuda::unit_boundary::ElectronicFrame::Scope units(unit_adapter_, ctx.runtime, ctx.frame);
                const int iterations = node_->run_nested_erased(ctx.runtime, units.frame(), budget_);
                units.publish();
                // The nested loop's iterations (SCF cycles of an electronic
                // node) on this slot's site, the one running now.
                if (cuda::EventRing* ring = ctx.runtime.profile)
                    ring->count(Metric::iterations, static_cast<std::uint64_t>(iterations));
            }
            void on_retrieve(const cuda::BuildContext& ctx) override
            {
                static_cast<cuda::DriverNode&>(*node_).retrieve_nested(ctx.runtime);
            }
            void destroy(const cuda::DestroyContext& ctx) override
            {
                cuda::unit_boundary::ElectronicFrame::Scope units(unit_adapter_, ctx.runtime, ctx.frame, false);
                node_->destroy_on(ctx.runtime, units.frame());
            }

          private:
            cuda::unit_boundary::ElectronicFrame unit_adapter_;
            std::unique_ptr<cuda::DriverNode> owned_node_;
            Node* node_;
            int budget_;
        };

        return std::make_unique<Slot>(std::move(owned), node, cap);
    }
};

} // namespace ATV
