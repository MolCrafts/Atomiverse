/// @brief Ordered umbrella improper (LAMMPS 22 Jul 2025, ImproperUmbrella).
#pragma once

#include <string>
#include <vector>

#include "atomiverse/cpu/potentials/bonded_cache.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include "atomiverse/cpu/potentials/improper.h"

namespace ATV {
namespace cpu {

/// @brief Out-of-plane potential for ordered I,J,K,L tuples stored on J.
/// Measures IL relative to plane IJK without permutation averaging.
/// Length, plane-normal magnitude and absolute signed cosine have 0.001 floors.
class ImproperUmbrella : public Improper {
  public:
    /// @brief Construct from coefficients indexed by improper type.
    /// @param K     Force constants per improper type [run energy units].
    /// @param w0  Equilibrium improper angles per type [radians].
    ImproperUmbrella(std::vector<double> K, std::vector<double> w0);

    std::string name() const override { return "umbrella_improper"; }

    void build(const BuildContext& ctx) override;
    void destroy(const DestroyContext& ctx) override;

  protected:
    void compute(const LaunchContext& ctx) override;

  private:
    struct Coeff {
        double scale, cosine;
        bool planar;
    };
    std::vector<Coeff> coeff_;

    md::DropTally drops_;
    md::BondedTupleCache cache_;
};

} // namespace cpu
} // namespace ATV
