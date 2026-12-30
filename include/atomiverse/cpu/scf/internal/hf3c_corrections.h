/// @file cpu/scf/internal/hf3c_corrections.h
/// @brief Geometry-only terms of molecular HF-3c.
#pragma once

#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/gpw/internal/dftd3.h"

namespace ATV::cpu::scf::internal
{
/// Normalized Slater s overlap for principal shells 1–3, exponents in inverse Bohr.
double slater_overlap(int n, int m, double a, double b, double distance_bohr);

class HF3cCorrections final : public Potential, public NeighborConsumer
{
  public:
    [[nodiscard]] std::string name() const override { return "hf3c_corrections"; }
    [[nodiscard]] bool provides_force() const override { return false; }
    [[nodiscard]] const NeighborConsumer* as_neighbor_consumer() const override { return this; }
    [[nodiscard]] AccReal neighbor_cutoff() const override;
    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;
    [[nodiscard]] double d3() const { return d3_; }
    [[nodiscard]] double gcp() const { return gcp_; }
    [[nodiscard]] double srb() const { return srb_; }

  private:
    gpw::D3MolecularWorkspace workspace_;
    double d3_ = 0;
    double gcp_ = 0;
    double srb_ = 0;
};
} // namespace ATV::cpu::scf::internal
