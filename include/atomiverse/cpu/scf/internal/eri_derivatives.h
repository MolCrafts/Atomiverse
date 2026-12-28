// Private complete five-leg shell response, before atom ownership/scatter.
// The density contraction and the screening act on whole shell blocks.
#pragma once
#include "atomiverse/cpu/scf/native_integrals.h"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>
namespace ATV::cpu::scf::internal {
class ERIDerivatives {
  public:
    struct Statistics {
        std::uint64_t significant_pairs = 0, batches = 0, ordered_quartets = 0,
                      primitive_quartets = 0;
    };
    // Takes a deep geometry/coefficient snapshot; shell identity is its row.
    ERIDerivatives(const std::vector<native::ShellBlock>& shells,
                   bool spherical);
    ~ERIDerivatives();
    ERIDerivatives(const ERIDerivatives&) = delete;
    ERIDerivatives& operator=(const ERIDerivatives&) = delete;
    // Explicit geometry boundary, also invalidating all previous density work.
    void reset_geometry(const std::vector<native::ShellBlock>& shells,
                        bool spherical);
    // Real symmetric spin densities in native working AO order. Overwrites
    // [5,nshell,3] J,Ka,Kb,erfKa,erfKb, unscaled, Hartree/Bohr. omega=0
    // selects bare Coulomb. Every call refreshes density transforms/bounds.
    const std::vector<double>& contract(const double* pa, const double* pb,
                                        double omega = .3,
                                        double threshold = 1e-14);
    int n_ao() const;
    std::size_t workspace_bytes() const;
    Statistics statistics() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace ATV::cpu::scf::internal
