/// @file cpu/multiscale/nuclear_site_evaluator.h
/// @brief Bare nuclear interaction with external point charges.
#pragma once

#include "atomiverse/cpu/component/qm_evaluator.h"

namespace ATV::cpu
{
/// @brief Cross Coulomb term for embedded QM/MM, with no electrons,
/// nuclear repulsion within the QM region or site self-energy.
/// Use set_evaluator(NuclearSiteEvaluator{}) on the coupling.
class NuclearSiteEvaluator final : public QmEvaluator, public EmbeddingEvaluator
{
  public:
    /// @brief Identify this engine in coupling diagnostics.
    /// @return Engine label.
    [[nodiscard]] std::string qm_evaluator_name() const override { return "NuclearSiteEvaluator"; }
    /// @brief Access the embedding capability.
    /// @return This engine.
    EmbeddingEvaluator* as_embedding() override { return this; }
    /// @brief Reserve thread-private force storage.
    /// @param ctx Private capped QM frame and runtime.
    void prepare(const BuildContext& ctx) override;
    /// @brief Compute cross energy [eV] and requested forces [eV/Å].
    /// Publishes nuclear charges Z [e] on the private QM frame even for energy-only calls.
    /// @param ctx Prepared QM geometry in Å and evaluation flags.
    void evaluate(const LaunchContext& ctx) override;
    /// @brief Reserve site and reaction force storage.
    /// @param capacity Minimum number of sites, zero for reuse.
    /// @return Ordered external sites [Å, e].
    std::vector<EmbeddingSite>& embedding_sites(std::size_t capacity) override;
    /// @brief Read the last site reactions.
    /// @return Forces in site order [eV/Å].
    [[nodiscard]] const std::vector<EmbeddingForce>& embedding_site_forces() const override { return forces_; }
    /// @brief Require exclusion of site self-energy.
    /// @param enabled Must be false for this cross-only engine.
    void set_site_self_energy(bool enabled) override;

  private:
    std::vector<EmbeddingSite> sites_;
    std::vector<EmbeddingForce> forces_;
    std::vector<EmbeddingForce> partial_;
    int threads_ = 1;
};
} // namespace ATV::cpu
