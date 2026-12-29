#include "atomiverse/cpu/planewave/internal/lowdin_projection.h"
#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/linalg/internal/blas.h"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace ATV::cpu::pw::internal
{
namespace
{
constexpr double one[] = {1, 0}, zero[] = {0, 0};
}

LowdinProjection::LowdinProjection(std::span<const std::complex<double>> basis, int modes, int orbitals)
    : basis_(basis), modes_(modes), orbitals_(orbitals)
{
    if (orbitals <= 0 || modes < orbitals || basis.size() != static_cast<std::size_t>(modes) * orbitals)
        throw std::invalid_argument("ProjectedBands: need one independent G-space column per atomic orbital");
    // BLAS writes O = Φ†Φ in column-major order. The row-major eigensolver
    // thus sees Oᵀ = conj(O), returning conj(U). BLAS reads that buffer as U†.
    linalg::CplxMatrix gram = xt::zeros<std::complex<double>>({orbitals, orbitals});
    const auto* phi = reinterpret_cast<const double*>(basis.data());
    // Only the upper triangle is needed (lower in the logical matrix).
    zherk_("U", "C", &orbitals, &modes, one, phi, &modes, zero, reinterpret_cast<double*>(gram.data()), &orbitals);
    for (const auto x : gram)
    {
        if (!std::isfinite(x.real()) || !std::isfinite(x.imag()))
            throw std::invalid_argument("ProjectedBands: nonfinite atomic overlap");
    }
    linalg::eigh_hermitian(gram, inverse_roots_, vectors_);
    const double threshold = std::numeric_limits<double>::epsilon() * modes * inverse_roots_.back();
    for (double& x : inverse_roots_)
    {
        if (!std::isfinite(x) || !(x > threshold))
            throw std::invalid_argument("ProjectedBands: rank-deficient atomic overlap, check the basis and cutoff");
        x = 1 / std::sqrt(x);
    }
}

void LowdinProjection::weights(std::span<const std::complex<double>> bands, std::span<double> output)
{
    const auto count = bands.size() / modes_;
    if (bands.size() % modes_ || count > std::numeric_limits<int>::max() || output.size() != count * orbitals_)
        throw std::invalid_argument("ProjectedBands: inconsistent band or weight dimensions");
    if (count == 0)
        return;
    const auto n = static_cast<int>(count);
    amplitudes_.resize(output.size());
    rotated_.resize(output.size());
    auto* p = reinterpret_cast<double*>(amplitudes_.data());
    auto* temp = reinterpret_cast<double*>(rotated_.data());
    const auto* adjoint = reinterpret_cast<const double*>(vectors_.data());
    // Apply U Λ^(-1/2) U† to Φ†Ψ. No second G-by-orbital panel.
    zgemm_("C", "N", &orbitals_, &n, &modes_, one, reinterpret_cast<const double*>(basis_.data()), &modes_,
           reinterpret_cast<const double*>(bands.data()), &modes_, zero, p, &orbitals_);
    zgemm_("N", "N", &orbitals_, &n, &orbitals_, one, adjoint, &orbitals_, p, &orbitals_, zero, temp, &orbitals_);
    for (std::size_t b = 0; b < count; ++b)
    {
        for (int a = 0; a < orbitals_; ++a)
            rotated_[b * orbitals_ + a] *= inverse_roots_[a];
    }
    zgemm_("C", "N", &orbitals_, &n, &orbitals_, one, adjoint, &orbitals_, temp, &orbitals_, zero, p, &orbitals_);
    for (std::size_t i = 0; i < output.size(); ++i)
    {
        output[i] = std::norm(amplitudes_[i]);
        if (!std::isfinite(output[i]))
            throw std::invalid_argument("ProjectedBands: nonfinite projection");
    }
}
} // namespace ATV::cpu::pw::internal
