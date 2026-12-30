/// @file
/// @brief Periodic kinetic and overlap contributions to the stationary HF gradient.
#include "atomiverse/cpu/scf/internal/kpoint_hf_gradient.h"
#include "atomiverse/cpu/scf/internal/core_derivatives.h"
#include "atomiverse/cpu/scf/internal/shell_pair.h"
#include <numeric>
#include <stdexcept>

namespace ATV::cpu::scf::internal
{
std::vector<BlochDerivative> bloch_derivatives(const std::vector<native::Shell>& shells,
                                               std::span<const std::array<double, 3>> images,
                                               const std::array<double, 3>& kpt, bool strain)
{
    const auto blocks = blocks_from_shells(shells);
    const auto n = shells.size();
    std::vector<BlochDerivative> result(n * n);
    for (const auto& t : images)
    {
        const auto phase = std::polar(1., std::inner_product(t.begin(), t.end(), kpt.begin(), 0.));
        for (auto ket : blocks)
        {
            for (int d = 0; d < 3; ++d)
                ket.center[d] += t[d];
            for (const auto& bra : blocks)
            {
                if (bra.l > 1 || ket.l > 1)
                    throw std::invalid_argument("Bloch derivatives require s or p shells");
                double core[14 * 9];
                double overlap[3 * 9];
                core_derivative_pair(bra, ket, {}, core, overlap);
                const int pairs = bra.n_cart * ket.n_cart;
                for (int p = 0; p < pairs; ++p)
                {
                    auto& entry = result[(bra.ao_start + p / ket.n_cart) * n + ket.ao_start + p % ket.n_cart];
                    // Center translation invariance makes the ket derivative
                    // minus the bra derivative, before summing over images.
                    auto accumulate = [&](auto& dst, const double* src) {
                        if (!strain)
                        {
                            for (int d = 0; d < 3; ++d)
                                dst[d] += phase * src[d * pairs + p];
                            return;
                        }
                        constexpr int row[] = {0, 1, 2, 0, 0, 1};
                        constexpr int col[] = {0, 1, 2, 1, 2, 2};
                        for (int d = 0; d < 6; ++d)
                        {
                            const int i = row[d];
                            const int j = col[d];
                            dst[d] += 0.5 * phase *
                                      (src[i * pairs + p] * (bra.center[j] - ket.center[j]) +
                                       src[j * pairs + p] * (bra.center[i] - ket.center[i]));
                        }
                    };
                    accumulate(entry.kinetic, core + size_t{2} * pairs);
                    accumulate(entry.overlap, overlap);
                }
            }
        }
    }
    return result;
}

void contract_bloch(std::span<const BlochDerivative> derivatives, std::span<const int> owner,
                    std::span<const std::complex<double>> density, std::span<const std::complex<double>> fock,
                    double filling, int nk, std::span<double> gradient, bool strain)
{
    // In a stationary occupied subspace D F D / f = C_occ f ε C_occ†.
    // Use the physical Fock of this density, including negative eigenvalues.
    const auto n = owner.size();
    std::vector<std::complex<double>> fd(n * n);
    for (size_t i = 0; i < n; ++i)
    {
        for (size_t j = 0; j < n; ++j)
        {
            for (size_t a = 0; a < n; ++a)
                fd[i * n + j] += fock[i * n + a] * density[a * n + j];
        }
    }
    for (size_t i = 0; i < n; ++i)
    {
        for (size_t j = 0; j < n; ++j)
        {
            std::complex<double> w{};
            for (size_t a = 0; a < n; ++a)
                w += density[j * n + a] * fd[a * n + i];
            const auto& entry = derivatives[i * n + j];
            const auto start = strain ? 0 : 3 * owner[i];
            // The ordered strain trace already includes both centers.
            for (int d = 0; d < (strain ? 6 : 3); ++d)
            {
                gradient[start + d] +=
                    (strain ? 1. : 2.) / nk *
                    std::real(density[j * n + i] * entry.kinetic[d] - w / filling * entry.overlap[d]);
            }
        }
    }
}
} // namespace ATV::cpu::scf::internal
