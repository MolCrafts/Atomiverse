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
    std::string qm_engine_name() const override { return "NuclearSiteEngine"; }
    EmbeddingEngine* as_embedding() override { return this; }
    void prepare(const BuildContext& ctx) override;
    void evaluate(const LaunchContext& ctx) override;
    std::vector<EmbeddingSite>& embedding_sites(std::size_t capacity) override;
    const std::vector<EmbeddingForce>& embedding_site_forces() const override {
        return forces_;
    }
    void set_site_self_energy(bool enabled) override;

  private:
    std::vector<EmbeddingSite> sites_;
    std::vector<EmbeddingForce> forces_;
    std::vector<EmbeddingForce> partial_;
    int threads_ = 1;
};
} // namespace ATV::cpu
