#include "atomiverse/cpu/vibration/internal/acoustic_sum_rule.h"

#include <algorithm>
#include <array>

namespace ATV::cpu::vib::internal
{
void AcousticSumRule::launch(const cpu::LaunchContext& ctx)
{
    if (ctx.step == BigInt{6} * ws_->n_atoms)
    {
        project(ws_->hessian, ws_->hessian_mw.data()); // MassWeighting overwrites this scratch next.
    }
}

// P = I - TTᵀ, T = stacked identity blocks / sqrt(N). In a basis starting
// with T, PHP zeros only the first three rows and columns, hence minimizes
// the Frobenius correction. Expand it in 3x3 blocks as H_ij - R_i - R_jᵀ + G
// (row means R, grand mean G) for O(N²) work and O(N) scratch.
void AcousticSumRule::project(xt::xtensor<double, 2>& h, double* means)
{
    const auto dim = h.shape(0);
    const double scale = 3.0 / static_cast<double>(dim);
    // Kahan summation at both levels. A bias in either mean is repeated
    // across every site when taking the residual of a projected row.
    auto accumulate = [](double& sum, double& error, double term) {
        const double adjusted = term - error;
        const double next = sum + adjusted;
        error = (next - sum) - adjusted;
        sum = next;
    };
    std::array<double, 9> grand{};
    std::array<double, 9> grand_error{};
    for (std::size_t i = 0; i < dim; ++i)
    {
        const double* row = h.data() + i * dim;
        std::array<double, 3> sum{};
        std::array<double, 3> error{};
        for (std::size_t j = 0; j < dim; j += 3)
        {
            for (std::size_t b = 0; b < 3; ++b)
                accumulate(sum[b], error[b], row[j + b]);
        }
        for (std::size_t b = 0; b < 3; ++b)
        {
            means[3 * i + b] = sum[b] * scale;
            const auto index = 3 * (i % 3) + b;
            accumulate(grand[index], grand_error[index], means[3 * i + b]);
        }
    }
    for (std::size_t a = 0; a < 3; ++a)
    {
        for (std::size_t b = a; b < 3; ++b)
        {
            const double avg = (grand[3 * a + b] + grand[3 * b + a]) * (0.5 * scale);
            grand[3 * a + b] = grand[3 * b + a] = avg;
        }
    }

    // Keep the matching transposed tile hot and mirror each result exactly.
    constexpr std::size_t tile = 48;
    for (std::size_t r = 0; r < dim; r += tile)
    {
        for (std::size_t c = r; c < dim; c += tile)
        {
            for (std::size_t i = r; i < std::min(dim, r + tile); ++i)
            {
                const auto a = i % 3;
                for (std::size_t j = std::max(i, c); j < std::min(dim, c + tile); ++j)
                {
                    const auto b = j % 3;
                    const double value = h(i, j) - means[3 * i + b] - means[3 * j + a] + grand[3 * a + b];
                    h(i, j) = h(j, i) = value;
                }
            }
        }
    }
}
} // namespace ATV::cpu::vib::internal
