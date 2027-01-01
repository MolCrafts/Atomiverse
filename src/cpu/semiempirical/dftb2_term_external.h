/// @file src/cpu/semiempirical/dftb2_term_external.h
/// @brief Potentials that do not depend on the populations.
#pragma once

#include "dftb2_forces_common.h"
#include "dftb2_scf.h"

#include <array>
#include <vector>

namespace ATV::cpu::semiempirical::internal::dftb2
{

/// One fixed potential for each atom.
class ExternalTerm : public ScfTerm
{
  public:
    ExternalTerm(const ScfBasis& basis, std::vector<double> potential) : basis_(basis), potential_(std::move(potential))
    {
    }

    void add_potential(const ScfPopulations& /*in*/, const ScfPotential& v) override
    {
        for (int a = 0; a < basis_.atoms(); ++a)
        {
            for (auto spin : {v.alpha, v.beta})
            {
                if (spin.empty())
                    continue;
                for (int i = basis_.first[a]; i < basis_.first[a + 1]; ++i)
                    spin[i] += potential_[a];
            }
        }
    }

    [[nodiscard]] double energy(const ScfPopulations& in) override
    {
        double sum = 0.;
        for (std::size_t s = 0; s < in.charge.size(); ++s)
            sum += in.charge[s] * potential_[basis_.site_atom[s]];
        return sum;
    }

  protected:
    [[nodiscard]] const ScfBasis& basis() const { return basis_; }

  private:
    const ScfBasis& basis_;
    std::vector<double> potential_;
};

/// Uniform electric field [V/Å]. The net charge of a site is -dq.
class FieldTerm final : public ExternalTerm
{
  public:
    FieldTerm(const ScfBasis& basis, const std::array<double, 3>& field, const StorageReal* x, const StorageReal* y,
              const StorageReal* z)
        : ExternalTerm(basis, shifts(basis.atoms(), field, x, y, z)), field_(field), x_(x), y_(y), z_(z)
    {
    }

    void add_gradient(const ScfPopulations& in, const ScfGradient& out) const override
    {
        for (std::size_t s = 0; s < in.charge.size(); ++s)
        {
            const int a = basis().site_atom[s];
            const double q = in.charge[s];
            if (out.force)
            {
                for (int k = 0; k < 3; ++k)
                    (*out.force)[k][a] -= q * field_[k];
            }
            if (out.strain)
                add_bond_strain({q * field_[0], q * field_[1], q * field_[2]}, {x_[a], y_[a], z_[a]}, out.strain);
        }
    }

  private:
    static std::vector<double> shifts(int atoms, const std::array<double, 3>& field, const StorageReal* x,
                                      const StorageReal* y, const StorageReal* z)
    {
        std::vector<double> v(atoms);
        for (int a = 0; a < atoms; ++a)
            v[a] = field[0] * x[a] + field[1] * y[a] + field[2] * z[a];
        return v;
    }

    std::array<double, 3> field_;
    const StorageReal* x_;
    const StorageReal* y_;
    const StorageReal* z_;
};

} // namespace ATV::cpu::semiempirical::internal::dftb2
