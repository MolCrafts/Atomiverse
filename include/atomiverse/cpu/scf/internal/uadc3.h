#pragma once
#include <array>
#include <vector>
#include <xtensor/containers/xtensor.hpp>

namespace ATV::cpu::scf::internal
{
class SpinOrbitalIntegrals;

/// @brief Real neutral ISR in the exterior basis of particles and holes.
/// A pair is oriented. Interchanging either pair changes the amplitude sign.
class NeutralADC3
{
  public:
    using Vector = std::vector<double>;
    NeutralADC3(const SpinOrbitalIntegrals& eri, const Vector& energies, int occupied);
    [[nodiscard]] Vector apply(const Vector& x) const;
    [[nodiscard]] const Vector& diagonal() const { return gaps_; }
    [[nodiscard]] const auto& singles_matrix() const { return a_; }
    [[nodiscard]] int singles() const { return static_cast<int>(single_.size()); }

  private:
    using Matrix = xt::xtensor<double, 2>;
    using Pair = std::array<int, 2>;
    using Double = std::array<int, 4>;
    struct Block
    {
        int start, size, opposite, columns;
        std::size_t offset;
    };
    int n_;
    std::vector<Pair> single_, pairs_;
    std::vector<Double> double_;
    std::vector<Block> blocks_;
    xt::xtensor<int, 2> index_;
    Matrix w_, u_, vertex_, a_;
    std::vector<std::array<std::size_t, 4>> coupling_rows_;
    std::vector<std::array<std::size_t, 6>> pair_rows_;
    std::size_t workspace_ = 0;
    Vector gaps_;

    void index_pairs(const std::vector<int>& charges, const Vector& energies);
    void interactions(const SpinOrbitalIntegrals& eri, const std::vector<int>& charge, int occupied);
    void amplitudes(const SpinOrbitalIntegrals& eri, const std::vector<int>& charges);
    [[nodiscard]] double element(const Matrix& m, int p, int q, int r, int s) const;
    [[nodiscard]] double triple(const Matrix& m, int p, int q, int r, int s) const;
    [[nodiscard]] Matrix expand(const double* x) const;
    void ladders(const double* x, double* y, Matrix* intermediate) const;
    void contract_pair_density(const Matrix& density, Matrix& lift, const std::vector<int>& charges, int start);
    void singles_block(const Matrix& g, const Matrix& first_order, const Matrix& amplitudes, const Matrix& u1,
                       const Matrix& wt, const std::vector<int>& charges);
};
} // namespace ATV::cpu::scf::internal
