#include "atomiverse/cpu/finite_element/internal/enhanced_strain.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/linalg/internal/lapack.h"

namespace ATV::cpu::fem::internal
{

bool enhanced_stiffness(const LinearHexahedron& element, const Elasticity& elasticity, std::span<const Vec3> position,
                        std::span<double> matrix, int row)
{
    constexpr int kNodal = 3 * 8;
    constexpr int kModes = 3 * 3;
    constexpr int kSize = kNodal + kModes;
    constexpr std::size_t kStride = kSize;
    std::array<double, kStride * kStride> block{};
    if (!integrate_enhanced(element, position, [&](std::span<const Vec3> gradient, double volume) {
            elasticity.add(gradient, volume, block);
        }))
        return false;
    if (!std::ranges::all_of(block, [](double x) { return std::isfinite(x); }))
        throw std::runtime_error("finite elements: nonfinite stiffness in element " + std::to_string(row));

    // Read the symmetric block [K C^T; C H] as column-major. Minimizing over
    // the nine local amplitudes gives H a = -C u. With H = L L^T, overwrite
    // C with Y = L^-1 C and keep only K - Y^T Y (Taylor et al., 1976).
    double* coupling = block.data() + kNodal;
    double* modes = coupling + kNodal * kStride;
    int info = 0;
    dpotrf_("L", &kModes, modes, &kSize, &info);
    if (info != 0)
    {
        throw std::runtime_error("finite elements: enhanced strain factorization failed in element " +
                                 std::to_string(row));
    }
    constexpr double kOne = 1;
    dtrsm_("L", "L", "N", "N", &kModes, &kNodal, &kOne, modes, &kSize, coupling, &kSize);
    linalg::internal::syrk_lower('T', kNodal, kModes, -1, coupling, kSize, 1, block.data(), kSize);
    for (int i = 0; i < kNodal; ++i)
    {
        for (int j = 0; j <= i; ++j)
        {
            const double entry = block[j * kSize + i];
            if (!std::isfinite(entry))
            {
                throw std::runtime_error("finite elements: nonfinite condensed stiffness in element " +
                                         std::to_string(row));
            }
            matrix[i * kNodal + j] = matrix[j * kNodal + i] = entry;
        }
    }
    return true;
}

} // namespace ATV::cpu::fem::internal
