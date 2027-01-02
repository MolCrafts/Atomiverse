/// @file src/cpu/semiempirical/dftb2_term_external.h
/// @brief Potentials that do not depend on the populations.
#pragma once

#include "dftb2_forces_common.h"
#include "dftb2_scf.h"

#include <array>
#include <span>
#include <utility>
#include <vector>

namespace ATV::cpu::semiempirical::internal::dftb2
{

/// One fixed potential for each atom.
template <class Potential>
class ExternalTerm : public ScfTerm
{
  public:
    ExternalTerm(const ScfBasis& basis, Potential potential) : basis_(basis), potential_(std::move(potential)) {}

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
    Potential& potential() { return potential_; }

    // dE/dR = (population - valence) grad V. The orbital space already
    // includes the external shift in the overlap derivative.
    template <class Gradient>
    void add_field_gradient(const ScfPopulations& in, const ScfGradient& out, const Gradient& gradient,
                            const StorageReal* x, const StorageReal* y, const StorageReal* z) const
    {
        for (std::size_t s = 0; s < in.charge.size(); ++s)
        {
            const int a = basis_.site_atom[s];
            const double q = in.charge[s];
            const auto& g = gradient(a, q);
            const double derivative[3] = {q * g[0], q * g[1], q * g[2]};
            if (out.force)
            {
                for (int k = 0; k < 3; ++k)
                    (*out.force)[k][a] -= derivative[k];
            }
            if (out.strain)
                add_bond_strain(derivative, {x[a], y[a], z[a]}, out.strain);
        }
    }

  private:
    const ScfBasis& basis_;
    Potential potential_;
};

/// Uniform electric field [V/Å].
class FieldTerm final : public ExternalTerm<std::vector<double>>
{
  public:
    FieldTerm(const ScfBasis& basis, const std::array<double, 3>& field, const StorageReal* x, const StorageReal* y,
              const StorageReal* z)
        : ExternalTerm(basis, shifts(basis.atoms(), field, x, y, z)), field_(field), x_(x), y_(y), z_(z)
    {
    }

    void add_gradient(const ScfPopulations& in, const ScfGradient& out) const override
    {
        add_field_gradient(in, out, [this](int, double) -> const auto& { return field_; }, x_, y_, z_);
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

/// The method owns both arrays for the duration of the SCC loop.
class SampledTerm final : public ExternalTerm<std::span<const StorageReal>>
{
  public:
    SampledTerm(const ScfBasis& basis, std::span<const StorageReal> potential,
                std::span<const std::array<StorageReal, 3>> gradient, const StorageReal* x, const StorageReal* y,
                const StorageReal* z)
        : ExternalTerm(basis, potential), gradient_(gradient), x_(x), y_(y), z_(z)
    {
    }

    void add_gradient(const ScfPopulations& in, const ScfGradient& out) const override
    {
        add_field_gradient(in, out, [this](int a, double) -> const auto& { return gradient_[a]; }, x_, y_, z_);
    }

  private:
    std::span<const std::array<StorageReal, 3>> gradient_;
    const StorageReal* x_;
    const StorageReal* y_;
    const StorageReal* z_;
};

} // namespace ATV::cpu::semiempirical::internal::dftb2
