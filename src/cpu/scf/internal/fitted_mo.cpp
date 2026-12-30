#include "atomiverse/cpu/scf/internal/fitted_mo.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include <stdexcept>

namespace ATV::cpu::scf::internal
{
// L[P,pq] = (C^T B_P C)[p,q]. Transform both sides in BLAS and
// retain only independent pairs for the two-electron contractions.
RealMatrix fitted_mo(const RealMatrix& c, const RealMatrix& pairs)
{
    const int n = static_cast<int>(c.shape(1));
    const int nao = static_cast<int>(c.shape(0));
    if (nao == 0 || n == 0 || pairs.shape(0) != c.shape(0) * c.shape(0) || pairs.shape(1) == 0)
        throw std::invalid_argument("Fitted MO transform requires (nao², naux) Cartesian factors");
    const int aux = static_cast<int>(pairs.shape(1));
    RealMatrix l = RealMatrix::from_shape(std::array{aux, n * (n + 1) / 2});
    RealMatrix half = RealMatrix::from_shape(std::array{nao, n});
    RealMatrix mo = RealMatrix::from_shape(std::array{n, n});
    for (int k = 0; k < aux; ++k)
    {
        const auto* b = pairs.data() + static_cast<std::size_t>(k) * nao * nao;
        linalg::internal::gemm('N', 'N', nao, n, nao, 1., b, nao, c.data(), nao, 0., half.data(), nao);
        linalg::internal::gemm('T', 'N', n, n, nao, 1., c.data(), nao, half.data(), nao, 0., mo.data(), n);
        for (int p = 0; p < n; ++p)
        {
            for (int q = 0; q <= p; ++q)
            {
                l(k, symmetric_pair(p, q)) = mo(q, p);
            }
        }
    }
    return l;
}

} // namespace ATV::cpu::scf::internal
