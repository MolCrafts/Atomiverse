/// @brief Dirac–Coulomb and optional Gaunt contractions.
#pragma once
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/scf/internal/complex_ghf.h"
#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include <array>
#include <memory>
#include <utility>

namespace ATV::cpu::scf::internal
{
// Row-major spinor products, including strided subblocks of the four-component
// matrices. BLAS sees the transpose, so reverse the operands and their flags.
inline void spinor_product(auto& out, const auto& a, const auto& b, char left = 'N', char right = 'N',
                           double accumulate = 0.)
{
    const int m = static_cast<int>(out.shape()[0]);
    const int n = static_cast<int>(out.shape()[1]);
    const int k = static_cast<int>(a.shape()[left == 'N' ? 1 : 0]);
    const int lda = static_cast<int>(a.strides()[0]);
    const int ldb = static_cast<int>(b.strides()[0]);
    const int ldc = static_cast<int>(out.strides()[0]);
    constexpr double one[2] = {1., 0.};
    const double beta[2] = {accumulate, 0.};
    zgemm_(&right, &left, &n, &m, &k, one, reinterpret_cast<const double*>(b.data() + b.data_offset()), &ldb,
           reinterpret_cast<const double*>(a.data() + a.data_offset()), &lda, beta,
           reinterpret_cast<double*>(out.data() + out.data_offset()), &ldc);
}

class DhfJK
{
  public:
    DhfJK(const IntegralView& ints, ComplexMatrix u, bool with_ssss, bool gaunt = false,
          std::size_t cache_bytes = 512ULL * 1024 * 1024);
    ~DhfJK();
    /// Separate Hermitian Coulomb and exchange matrices for a four-component density.
    /// The next call overwrites both matrices.
    const std::pair<ComplexMatrix, ComplexMatrix>& compute(const ComplexMatrix& density);

  private:
    struct Mixed
    {
        int a, b, c, d;
        double s, x, y, z;
    };
    struct Small
    {
        int a, b, c, d;
        double t[4][4];
    };
    struct Derivative
    {
        native::ShellBlock raised, lowered;
        std::vector<double> coefficients;
    };
    struct Bra;
    struct Gaunt;
    std::unique_ptr<Gaunt> gaunt_;
    void mixed_row(const Bra& bra, std::vector<Mixed>& row) const;
    void small_row(std::size_t index, std::vector<Small>& row) const;
    void small_pair();
    void large_pair();
    ComplexMatrix u_, cart_;
    ComplexMatrix work_, pll_, ss_, sl_, jl_, kl_, js_, jc_, ks_, kss_;
    std::pair<ComplexMatrix, ComplexMatrix> result_;
    std::array<RealMatrix, 6> density_, exchange_;
    std::array<RealMatrix, 2> coulomb_;
    std::vector<Mixed> scratch_;
    ExactJK ll_;
    ShellBlockPairList pairs_;
    std::vector<Derivative> derivatives_;
    std::unique_ptr<const RysProducts> ket_;
    std::vector<Bra> bra_;
    std::vector<std::vector<Mixed>> cache_;
    std::vector<std::vector<Small>> small_cache_;
    std::vector<Small> small_scratch_;
};
} // namespace ATV::cpu::scf::internal
