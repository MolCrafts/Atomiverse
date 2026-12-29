/// @file cuda/dynamics/fix_freeze.cuh
/// @brief Fixed walls selected by force-field type.
#pragma once

#include "atomiverse/core/stage.h"
#include "atomiverse/cuda/component/constraint.cuh"
#include "atomiverse/cuda/component/constraint_protocol.cuh"

#include <memory>

namespace ATV::cuda::md
{

/// @brief Hold one atom type at its original positions through both Verlet kicks.
/// Attach with MD::set_observer. Positions follow stable tags across row moves.
class FixFreeze : public cuda::Constraint, public cuda::ConstraintProvider
{
  public:
    /// @brief Select the wall atoms.
    /// @param type_id Force-field type index in kAtom_type (dimensionless).
    explicit FixFreeze(int type_id);
    ~FixFreeze() override;
    FixFreeze(const FixFreeze&) = delete;
    FixFreeze& operator=(const FixFreeze&) = delete;
    FixFreeze(FixFreeze&&) noexcept;
    FixFreeze& operator=(FixFreeze&&) noexcept;

    /// @return Frozen force-field type index.
    [[nodiscard]] int type_id() const noexcept { return type_id_; }
    [[nodiscard]] std::string name() const override { return "fix_freeze"; }
    [[nodiscard]] bool graph_capturable() const override { return true; }
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::post_force, +1000),
                ATV::make_binding(ATV::md::Phase::post_integrate, 0),
                ATV::make_binding(ATV::md::Phase::final_integrate, +200)};
    }
    [[nodiscard]] const cuda::ConstraintProvider* as_constraint() const override { return this; }
    [[nodiscard]] BigInt n_constraints(const cpu::Frame& frame) const override;
    void count_constraints_by_type(const cpu::Frame& frame, std::vector<BigInt>& by_type) const override;
    void build(const BuildContext& ctx) override;
    void invalidate_inputs(InputChange changes, const BuildContext& ctx) override;
    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }
    void launch(const LaunchContext& ctx) override;
    void destroy(const DestroyContext& /*ctx*/) override;
    [[nodiscard]] std::size_t memory_bytes() const override;

  private:
    int type_id_;
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace ATV::cuda::md
