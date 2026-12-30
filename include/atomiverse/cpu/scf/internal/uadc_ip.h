#pragma once

#include <vector>
#include <xtensor/containers/xtensor.hpp>

namespace ATV::cpu::scf::internal
{
/// One spin-removal sector in the orthonormal 1h + packed 2h1p basis.
class UadcIp
{
  public:
    using Matrix = xt::xtensor<double, 2>;
    using Tensor = xt::xtensor<double, 4>;
    using Vector = xt::xtensor<double, 1>;

    /// Number of retained pairs times the particle count, one spin channel.
    static int doubles(int occupied, int core, int partners, int partner_core, int particles, bool same);

    /// Positive-IP 1h block and number of packed 2h1p rows.
    UadcIp(Matrix holes, int rows);

    /// Append rows from (j_t a_t | k_s i_s), with i_s restricted to core.
    void append(const Tensor& ovoo, const Vector& removal, const Vector& partner, int partner_core, bool same);

    /// Symmetric operator with diagonals above cutoff eliminated at shift.
    [[nodiscard]] Matrix reduced(double cutoff, double shift, Matrix& scaled) const;
    /// Lowest roots [Ha] with multiplicities.
    [[nodiscard]] std::vector<double> solve(int count) const;

  private:
    Matrix holes_, coupling_;
    std::vector<double> diagonal_;
};
} // namespace ATV::cpu::scf::internal
