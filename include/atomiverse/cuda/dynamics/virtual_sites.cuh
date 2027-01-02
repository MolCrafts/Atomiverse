/// @file cuda/dynamics/virtual_sites.cuh
/// @brief Independent three-parent sites for single-GPU Velocity Verlet.
#pragma once

#include "atomiverse/core/stage.h"
#include "atomiverse/cuda/component/component.cuh"
#include "atomiverse/cuda/component/constraint_protocol.cuh"

#include <memory>
#include <vector>

namespace ATV::cuda::md
{
/// @brief Tag-based massless sites. Register sites before building MD.
/// The table must outlive the components borrowing it.
class VirtualSites
{
    struct State;

  public:
    /// @brief Add a weighted site on the parent bisector.
    /// @param site Massless atom tag.
    /// @param p0,p1,p2 Physical parent tags.
    /// @param alpha Combined weight of p1 and p2 (dimensionless).
    void add_weighted3(TagInt site, TagInt p0, TagInt p1, TagInt p2, double alpha);

    /// @brief Add a site displaced from p0 by a*u+b*v+c*(u cross v),
    /// where u and v point from p0 to the nearest images of p1 and p2.
    /// @param site Massless atom tag.
    /// @param p0,p1,p2 Physical parent tags.
    /// @param a,b Dimensionless weights.
    /// @param c Normal coefficient in inverse run length units.
    void add_out_of_plane3(TagInt site, TagInt p0, TagInt p1, TagInt p2, double a, double b, double c);

    /// @brief Count independent sites.
    /// @return Registered site count.
    [[nodiscard]] int size() const { return static_cast<int>(sites_.size()); }

    /// @brief Reconstruct positions before neighbor and force evaluation.
    class Place final : public Component, public ConstraintProvider
    {
      public:
        /// @brief Bind the site definitions.
        /// @param table Borrowed table.
        explicit Place(VirtualSites& table) : table_(&table) {}
        // Only placement removes degrees of freedom, once per site.
        [[nodiscard]] const ConstraintProvider* as_constraint() const override { return this; }
        [[nodiscard]] BigInt n_constraints(const cpu::Frame& /*frame*/) const override
        {
            return BigInt{3} * table_->size();
        }
        [[nodiscard]] int n_massless_sites() const override { return table_->size(); }
        void count_constraints_by_type(const cpu::Frame& frame, std::vector<BigInt>& by_type) const override;

        [[nodiscard]] std::string name() const override { return "virtual_sites_place"; }
        [[nodiscard]] KineticAccess kinetic_access() const override { return KineticAccess::none; }
        [[nodiscard]] bool graph_capturable() const override { return true; }
        [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
        {
            return {ATV::make_binding(ATV::md::Phase::post_integrate, 100),
                    ATV::make_binding(ATV::md::Phase::pre_force, 50)};
        }
        [[nodiscard]] bool supports_input_changes(InputChange /*changes*/) const override { return true; }
        void build(const BuildContext& ctx) override;
        void invalidate_inputs(InputChange /*unused*/, const BuildContext& ctx) override { build(ctx); }
        void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }
        void launch(const LaunchContext& ctx) override;
        void destroy(const DestroyContext& /*ctx*/) override { state_.reset(); }

      private:
        VirtualSites* table_;
        std::shared_ptr<State> state_;
    };

    /// @brief Transfer site forces and the nonlinear virial to the parents.
    class Redistribute final : public Component
    {
      public:
        /// @brief Bind the site definitions.
        /// @param table Borrowed table.
        explicit Redistribute(VirtualSites& table) : table_(&table) {}
        [[nodiscard]] std::string name() const override { return "virtual_sites_redistribute"; }
        [[nodiscard]] bool graph_capturable() const override { return true; }
        [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
        {
            return {ATV::make_binding(ATV::md::Phase::post_force, 110)};
        }
        [[nodiscard]] bool supports_input_changes(InputChange /*changes*/) const override { return true; }
        void build(const BuildContext& ctx) override { state_ = table_->resolve(ctx); }
        void invalidate_inputs(InputChange changes, const BuildContext& ctx) override
        {
            if (has_input_change(changes, InputChange::Identity))
                build(ctx);
        }
        void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }
        void launch(const LaunchContext& ctx) override;
        void destroy(const DestroyContext& /*ctx*/) override { state_.reset(); }

      private:
        VirtualSites* table_;
        std::shared_ptr<State> state_;
    };

  private:
    struct Definition
    {
        TagInt site, p0, p1, p2;
        double a, b, c;
    };
    std::vector<Definition> sites_;
    std::weak_ptr<State> resolved_;
    std::shared_ptr<State> resolve(const BuildContext& ctx);
};
} // namespace ATV::cuda::md
