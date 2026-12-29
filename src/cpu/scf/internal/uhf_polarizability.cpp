#include "atomiverse/cpu/scf/internal/uhf_polarizability.h"

#include "ao_transform.h"
#include "atomiverse/cpu/linalg/linear_solve.h"
#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include "atomiverse/cpu/scf/internal/orbital_canonicalization.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>
#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/views/xview.hpp>

namespace ATV::cpu::scf::internal
{
namespace
{
using Spin = SlaterDeterminant::Spin;
using xt::linalg::dot;

// One Coulomb contraction on the sum and one exchange per spin. The same
// linear map gives the physical Focks and their field derivatives.
struct SpinPair
{
    std::array<RealMatrix, 2> density, exchange;
    RealMatrix total, coulomb;

    void request(std::vector<JKRequest>& requests)
    {
        total = density[0] + density[1];
        requests.push_back({&total, &coulomb});
        for (int s = 0; s < 2; ++s)
            requests.push_back({&density[s], nullptr, &exchange[s]});
    }
};
} // namespace

UhfPolarizability::UhfPolarizability(const SlaterDeterminant& det, IntegralView pack, const ExactJK& jk)
    : pack_(pack), jk_(jk)
{
    if (det.restricted() || det.generalized())
        throw std::invalid_argument("Polarizability requires a collinear UHF determinant");
    std::size_t size = 0;
    for (const auto spin : {Spin::alpha, Spin::beta})
    {
        const auto& f = det.occupations(spin);
        const auto no = static_cast<std::size_t>(det.n_electrons(spin));
        for (std::size_t i = 0; i < f.size(); ++i)
        {
            if (f(i) != (i < no ? 1.0 : 0.0))
                throw std::invalid_argument("Polarizability requires integer Aufbau occupations");
        }
        size += no * (f.size() - no);
    }
    if (!size)
        throw std::invalid_argument("Polarizability requires at least one occupied-virtual rotation");

    // The final DIIS orbitals need not diagonalize the physical Fock. Rotate
    // copies within each subspace so that the stationary density is unchanged.
    SpinPair reference;
    reference.density = {det.density(Spin::alpha), det.density(Spin::beta)};
    std::vector<JKRequest> requests;
    reference.request(requests);
    jk_.compute(requests);
    gaps_.resize({size});
    std::size_t index = 0;
    for (int s = 0; s < 2; ++s)
    {
        const auto spin = s == 0 ? Spin::alpha : Spin::beta;
        RealMatrix c = det.coefficients(spin);
        const int no = det.n_electrons(spin);
        const int m = static_cast<int>(c.shape()[1]);
        if (no == 0 || no == m)
            continue;
        RealVector eps;
        semicanonicalize(pack.Hcore + reference.coulomb - reference.exchange[s], c, eps, no);
        occ_[s] = xt::view(c, xt::all(), xt::range(0, no));
        virt_[s] = xt::view(c, xt::all(), xt::range(no, m));
        for (int a = no; a < m; ++a)
        {
            for (int i = 0; i < no; ++i)
            {
                const double gap = eps(a) - eps(i);
                if (!(gap > 0) || !std::isfinite(gap))
                    throw std::runtime_error("Polarizability requires positive finite UHF orbital gaps");
                gaps_(index++) = gap;
            }
        }
    }
}

// Pople et al., Int. J. Quantum Chem. Symp. 13, 225 (1979). A field leaves
// the basis fixed. Each action costs one exact J/K pass and O(nAO^2 nocc)
// projections per direction, without storing the MO orbital Hessian.
RealVector UhfPolarizability::apply(const RealVector& rotations) const
{
    const auto n = gaps_.size();
    if (!rotations.size() || rotations.size() % n != 0 || !xt::all(xt::isfinite(rotations)))
        throw std::invalid_argument("Polarizability requires complete finite rotation vectors");
    std::vector<SpinPair> pairs(rotations.size() / n);
    std::vector<JKRequest> requests;
    std::vector<double> scales(pairs.size(), 1.0);
    std::size_t index = 0;
    for (std::size_t q = 0; q < pairs.size(); ++q)
    {
        auto& pair = pairs[q];
        if (!jk_.cached())
        {
            // Keep density-dependent screening independent of PCG step size.
            double peak = 0;
            for (std::size_t k = 0; k < n; ++k)
                peak = std::max(peak, std::abs(rotations(index + k)));
            if (peak > 0)
                scales[q] = peak;
        }
        for (int s = 0; s < 2; ++s)
        {
            if (!occ_[s].size())
            {
                pair.density[s] = xt::zeros<double>(pack_.Hcore.shape());
                continue;
            }
            RealMatrix x = RealMatrix::from_shape({virt_[s].shape()[1], occ_[s].shape()[1]});
            for (double& value : x)
                value = rotations(index++) / scales[q];
            const RealMatrix w = dot(dot(virt_[s], x), xt::transpose(occ_[s]));
            pair.density[s] = w + xt::transpose(w);
        }
        pair.request(requests);
    }
    jk_.compute(requests);
    RealVector result = RealVector::from_shape({rotations.size()});
    index = 0;
    for (std::size_t q = 0; q < pairs.size(); ++q)
    {
        const auto& pair = pairs[q];
        for (int s = 0; s < 2; ++s)
        {
            if (!occ_[s].size())
                continue;
            const RealMatrix g = pair.coulomb - pair.exchange[s];
            const RealMatrix vo = dot(xt::transpose(virt_[s]), dot(g, occ_[s]));
            for (const double value : vo)
            {
                result(index) = gaps_(index % n) * rotations(index) + scales[q] * value;
                ++index;
            }
        }
    }
    return result;
}

xt::xtensor<double, 2> UhfPolarizability::solve(const MultipoleIntegrals& moments) const
{
    const auto n = gaps_.size();
    xt::xtensor<double, 2> rhs = xt::xtensor<double, 2>::from_shape({3, n});
    for (int q = 0; q < 3; ++q)
    {
        RealMatrix r = moments.dipole(q);
        if (pack_.spherical())
            r = transform_ao_matrix(r, xt::transpose(pack_.c2s));
        std::size_t k = 0;
        for (int s = 0; s < 2; ++s)
        {
            if (!occ_[s].size())
                continue;
            const RealMatrix vo = dot(xt::transpose(virt_[s]), dot(r, occ_[s]));
            for (const double value : vo)
                rhs(q, k++) = -value;
        }
    }

    // Cached contractions specialize one J at a time. Direct contractions
    // share the shell quartets by solving the direct sum of three systems.
    const std::size_t batch = jk_.cached() ? 1 : 3;
    RealVector diag = RealVector::from_shape({batch * n});
    RealVector b = RealVector::from_shape({batch * n});
    for (std::size_t k = 0; k < diag.size(); ++k)
        diag(k) = gaps_(k % n);
    const double min_gap = *std::ranges::min_element(gaps_);
    xt::xtensor<double, 2> u = xt::zeros<double>(rhs.shape());
    constexpr double tolerance = 1e-10;
    for (std::size_t q = 0; q < 3; q += batch)
    {
        std::copy_n(rhs.data() + q * n, b.size(), b.data());
        const double norm = std::sqrt(std::inner_product(b.begin(), b.end(), b.begin(), 0.0));
        if (norm == 0)
            continue;
        const double tol = std::min(tolerance, 0.1 * tolerance * min_gap / norm);
        const auto x = linalg::solve_pcg([this](const RealVector& v) { return apply(v); }, diag, b, tol, 200);
        const RealVector residual = (apply(x) - b) / diag;
        for (std::size_t axis = 0; axis < batch; ++axis)
        {
            const auto* start = residual.data() + axis * n;
            const double r2 = std::inner_product(start, start + n, start, 0.0);
            if (!(r2 <= tolerance * tolerance))
                throw std::runtime_error("Polarizability: excessive UHF response residual");
        }
        std::copy_n(x.data(), x.size(), u.data() + q * n);
    }

    // rhs = -B. The two terms in W + W^T give the factor two for each spin.
    const xt::xtensor<double, 2> alpha = 2.0 * dot(rhs, xt::transpose(u));
    if (!xt::all(xt::isfinite(alpha)) || xt::amax(xt::abs(alpha - xt::transpose(alpha)))() > 1e-8)
        throw std::runtime_error("Polarizability: nonfinite or asymmetric UHF response");
    return alpha;
}
} // namespace ATV::cpu::scf::internal
