/// @file src/cpu/semiempirical/dftb2_term_point_charges.h
/// @brief Unscreened molecular Coulomb coupling to fixed external sites.
#pragma once

#include "dftb2_term_external.h"
#include "dftb_molecular_rows.h"

#include <cmath>
#include <limits>
#include <stdexcept>

#include "atomiverse/core/unit_constants.h"

namespace ATV::cpu::semiempirical::internal::dftb2
{
class PointChargeTerm final : public ExternalTerm<std::vector<double>>
{
  public:
    PointChargeTerm(const ScfBasis& basis, std::span<const std::array<StorageReal, 3>> sites,
                    std::span<const StorageReal> charges, std::vector<std::array<double, 3>>& forces,
                    const StorageReal* x, const StorageReal* y, const StorageReal* z)
        : ExternalTerm(basis, std::vector<double>(basis.atoms())), atoms_(basis.atoms()), sites_(sites),
          charges_(charges), forces_(forces), xyz_{x, y, z}, rows_(basis.atoms(), xyz_, sites)
    {
        // A positive site lowers the energy of one electron.
        for (int a = 0; a < basis.atoms(); ++a)
        {
            double v = 0.;
            visit(a, [&](int, const auto&, double energy, double) { v += energy; });
            potential()[a] = v;
        }
    }

    void add_gradient(const ScfPopulations& in, const ScfGradient& out) const override
    {
        if (out.force)
            forces_.assign(sites_.size(), {});
        // Differentiating V with respect to a site reverses the spatial
        // gradient at the atom. Frame strain holds the sites fixed.
        const auto gradient = [&](int a, double excess) {
            std::array<double, 3> sum{};
            visit(a, [&](int i, const auto& delta, double energy, double r2) {
                const double factor = -energy / r2;
                for (int k = 0; k < 3; ++k)
                {
                    const double g = factor * delta[k];
                    sum[k] += g;
                    if (out.force)
                        forces_[i][k] += excess * g;
                }
            });
            return sum;
        };
        add_field_gradient(in, out, gradient, xyz_[0], xyz_[1], xyz_[2]);
    }

  private:
    template <class Visitor>
    void visit(int a, Visitor visitor) const
    {
        constexpr double coulomb = units::kHartreeInEv * units::kBohrInAngstrom;
        // A round trip through Frame units rounds both length factors and
        // both products. Bound each component separately so translating
        // along one axis cannot hide a separation along another.
        constexpr double roundoff = 4 * std::numeric_limits<StorageReal>::epsilon();
        const double dx = roundoff * std::abs(xyz_[0][a]);
        const double dy = roundoff * std::abs(xyz_[1][a]);
        const double dz = roundoff * std::abs(xyz_[2][a]);
        const auto& list = *rows_.list();
        for (int j = 0; j < list.numneigh[a]; ++j)
        {
            const int i = list.neighbors[list.firstneigh[a] + j] - atoms_;
            if (i < 0)
                continue;
            const auto& site = sites_[i];
            const double d[3]{xyz_[0][a] - site[0], xyz_[1][a] - site[1], xyz_[2][a] - site[2]};
            const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            if (!(r2 > 0.) || (std::abs(d[0]) <= dx && std::abs(d[1]) <= dy && std::abs(d[2]) <= dz))
                throw std::invalid_argument("DFTB2: point charge coincides with a molecular atom");
            visitor(i, d, -coulomb * charges_[i] / std::sqrt(r2), r2);
        }
    }

    int atoms_;
    std::span<const std::array<StorageReal, 3>> sites_;
    std::span<const StorageReal> charges_;
    std::vector<std::array<double, 3>>& forces_;
    std::array<const StorageReal*, 3> xyz_;
    MolecularRows rows_;
};
} // namespace ATV::cpu::semiempirical::internal::dftb2
