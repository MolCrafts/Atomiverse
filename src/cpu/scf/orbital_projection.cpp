#include "atomiverse/cpu/scf/orbital_projection.h"

#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/scf/internal/basis_lookup.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/one_electron.h"
#include "atomiverse/cpu/scf/internal/overlap_rank.h"
#include "atomiverse/cpu/units/frame.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>

namespace ATV::cpu::scf
{
namespace
{
ShellList projection_shells(const Frame& frame, BasisSet basis)
{
    if (frame.nlocal() == 0)
        throw std::invalid_argument("OrbitalProjection needs at least one atom per Frame");
    Frame whole = units::needs_conversion(frame, "electronic") ? units::convert(frame, "electronic") : Frame(frame);
    const cpu::internal::OpenPositions open(whole);
    AtomList atoms{whole};
    for (const auto& atom : atoms.atoms)
    {
        for (const double r : atom.pos)
        {
            if (!std::isfinite(r))
                throw std::invalid_argument("OrbitalProjection needs finite coordinates");
        }
    }
    atoms.apply_ecp(internal::default_orbital_ecp(basis));
    return {atoms, basis};
}

// Z is the projection in orthonormal retained coordinates. Use the smaller
// Gram matrix, with a relative roundoff cutoff independent of the AO cutoff.
int projected_rank(const RealMatrix& z)
{
    const int r = static_cast<int>(z.shape(0));
    const int k = static_cast<int>(z.shape(1));
    const int n = std::min(r, k);
    if (n == 0)
        return 0;
    RealMatrix gram = xt::empty<double>({n, n});
    linalg::internal::syrk_lower(k <= r ? 'T' : 'N', n, std::max(r, k), 1., z.data(), r, 0., gram.data(), n);
    const auto eig = xt::linalg::eigvalsh(gram, 'L');
    const double cutoff = std::numeric_limits<double>::epsilon() * std::max(r, k) * eig(n - 1);
    return static_cast<int>(std::count_if(eig.begin(), eig.end(), [cutoff](double v) { return v > cutoff; }));
}
} // namespace

OrbitalProjection::OrbitalProjection(BasisSet source_basis, BasisSet target_basis, double threshold)
    : source_(source_basis), target_(target_basis), threshold_(threshold)
{
    if (!(threshold >= 0.) || !std::isfinite(threshold))
        throw std::invalid_argument("OrbitalProjection threshold must be finite and nonnegative");
}

xt::xtensor<double, 2> OrbitalProjection::cross_overlap(const Frame& source, const Frame& target) const
{
    return internal::cross_overlap(projection_shells(target, target_), projection_shells(source, source_));
}

OrbitalProjection::Result OrbitalProjection::project(const Frame& source, const Frame& target,
                                                     const RealMatrix& coefficients) const
{
    auto results = project(source, target, std::span{&coefficients, 1});
    return std::move(results.front());
}

std::vector<OrbitalProjection::Result> OrbitalProjection::project(const Frame& source, const Frame& target,
                                                                  std::span<const RealMatrix> blocks) const
{
    if (blocks.empty())
        throw std::invalid_argument("OrbitalProjection needs at least one coefficient block");
    const auto shells = projection_shells(target, target_);
    const auto cross = internal::cross_overlap(shells, projection_shells(source, source_));
    const int n = static_cast<int>(cross.shape(0));
    const int m = static_cast<int>(cross.shape(1));
    for (const auto& c : blocks)
    {
        if (c.shape(0) != cross.shape(1) || c.shape(1) > std::numeric_limits<int>::max())
            throw std::invalid_argument("OrbitalProjection expects a source AO by orbital coefficient matrix");
        if (!std::all_of(c.data(), c.data() + c.size(), [](double v) { return std::isfinite(v); }))
            throw std::invalid_argument("OrbitalProjection needs finite coefficients");
    }

    const bool spherical = angular_convention(target_) == basis_data::AngularConvention::Spherical;
    xt::xtensor<double, 2> transform;
    RealMatrix metric = internal::IntegralWorkspace::overlap(shells, spherical ? &transform : nullptr);
    std::optional<linalg::CanonicalOrth> orth;
    if (internal::full_overlap_rank(metric, threshold_))
    {
        // Factor the original S = L L^T, never the shifted certificate.
        int info = 0;
        dpotrf_("L", &n, metric.data(), &n, &info);
        if (info != 0)
            throw std::runtime_error("OrbitalProjection target Cholesky factorization failed");
    }
    else
    {
        orth.emplace(metric, std::nextafter(threshold_, std::numeric_limits<double>::infinity()));
    }

    const int rank = orth ? n - orth->n_dropped : n;
    std::vector<Result> results;
    results.reserve(blocks.size());
    for (const auto& c : blocks)
    {
        const int k = static_cast<int>(c.shape(1));
        // Minimize ||A C - B Y||^2: S Y = <B|A> C. The row-major cross
        // overlap is already the column-major transpose for BLAS.
        RealMatrix y = xt::empty<double>({n, k});
        linalg::internal::gemm('T', 'N', n, k, m, 1., cross.data(), m, c.data(), m, 0., y.data(), n);
        int columns = 0;
        if (k && orth)
        {
            RealMatrix z = xt::empty<double>({rank, k});
            const auto* x = orth->X.data();
            linalg::internal::gemm('T', 'N', rank, k, n, 1., x, n, y.data(), n, 0., z.data(), rank);
            columns = projected_rank(z);
            linalg::internal::gemm('N', 'N', n, k, rank, 1., x, n, z.data(), rank, 0., y.data(), n);
        }
        else if (k)
        {
            constexpr double one = 1.;
            dtrsm_("L", "L", "N", "N", &n, &k, &one, metric.data(), &n, y.data(), &n);
            columns = projected_rank(y);
            dtrsm_("L", "L", "T", "N", &n, &k, &one, metric.data(), &n, y.data(), &n);
        }
        results.push_back({std::move(y), rank, columns});
    }
    return results;
}
} // namespace ATV::cpu::scf
