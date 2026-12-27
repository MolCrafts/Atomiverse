/// @file cpu/multiscale/nuclear_site_engine.h
/// @brief Bare nuclear interaction with external point charges.
#pragma once

#include "atomiverse/cpu/component/qm_engine.h"

namespace ATV::cpu {
/// @brief Cross Coulomb term for QmmmElectrostatic, with no electrons,
/// nuclear repulsion within the QM region or site self-energy.
/// Use set_engine(NuclearSiteEngine{}) on the coupling.
class NuclearSiteEngine final : public QmEngine, public EmbeddingEngine {
  public:
    /// @brief Identify this engine in coupling diagnostics.
    /// @return Engine label.
    std::string qm_engine_name() const override { return "NuclearSiteEngine"; }
    /// @brief Access the embedding capability.
    /// @return This engine.
    EmbeddingEngine* as_embedding() override { return this; }
    /// @brief Reserve thread-private force storage.
    /// @param ctx Private capped QM frame and runtime.
    void prepare(const BuildContext& ctx) override;
    /// @brief Compute cross energy [eV] and requested forces [eV/Å].
    /// @param ctx Prepared QM geometry in Å and evaluation flags.
    void evaluate(const LaunchContext& ctx) override;
    /// @brief Reserve site and reaction force storage.
    /// @param capacity Minimum number of sites, zero for reuse.
    /// @return Ordered external sites [Å, e].
    std::vector<EmbeddingSite>& embedding_sites(std::size_t capacity) override;
    /// @brief Read the last site reactions.
    /// @return Forces in site order [eV/Å].
    const std::vector<EmbeddingForce>& embedding_site_forces() const override {
        return forces_;
    }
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
