#include "atomiverse/cpu/units/frame.h"
/// @file cpu/observe/lowdin.cpp
/// @brief Löwdin population analysis implementation. @see lowdin.h

#include "atomiverse/cpu/observe/internal/lowdin.h"
#include "atomiverse/cpu/scf/ecp_potential.h"
#include "atomiverse/cpu/scf/internal/basis_lookup.h"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include <xtensor-blas/xlinalg.hpp>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/scf/internal/shell_pair.h"

namespace ATV::cpu
{

namespace
{

using linalg::internal::gemm;
using scf::MeanFieldOutputs;
using scf::RealMatrix;
using scf::native::ShellBlock;

/// Tolerance for matching a shell center to an atom position [Bohr]. Both
/// come from the same Frame → Bohr conversion, so agreement is bit-near.
constexpr double kCenterTol = 1e-8;

} // namespace

internal::LowdinAnalysis::LowdinAnalysis(MeanFieldOutputs handle) : outputs(std::move(handle))
{
    if (!outputs.result || !outputs.shells || !outputs.ready)
    {
        throw std::invalid_argument("lowdin: null MeanFieldOutputs (did you forget "
                                    "method.result_handle()?)");
    }
    if (!*outputs.ready)
        throw std::invalid_argument("lowdin: MeanFieldOutputs not ready — run the method first");
    const auto& shells = *outputs.shells;
    const auto blocks = scf::blocks_from_shells(shells);
    const int n_blocks = static_cast<int>(blocks.size());
    const int n_cart = static_cast<int>(shells.size());

    // ── Overlap in the engine's Cartesian convention ──────────────────
    RealMatrix S_cart = xt::zeros<double>({n_cart, n_cart});
    std::vector<double> buf;
    for (int i = 0; i < n_blocks; ++i)
    {
        for (int j = 0; j <= i; ++j)
        {
            const ShellBlock& A = blocks[static_cast<std::size_t>(i)];
            const ShellBlock& B = blocks[static_cast<std::size_t>(j)];
            buf.assign(static_cast<std::size_t>(A.n_cart) * B.n_cart, 0.0);
            scf::native::overlap_block(A, B, buf.data());
            for (int ia = 0; ia < A.n_cart; ++ia)
            {
                for (int ib = 0; ib < B.n_cart; ++ib)
                {
                    const double v = buf[ia * B.n_cart + ib];
                    S_cart(A.ao_start + ia, B.ao_start + ib) = v;
                    S_cart(B.ao_start + ib, A.ao_start + ia) = v;
                }
            }
        }
    }

    // ── Sandwich to the determinant's AO dimension (spherical packs) ──
    const bool sph = outputs.c2s && outputs.c2s->size() > 0;
    RealMatrix S;
    if (sph)
    {
        const auto& C = *outputs.c2s;
        S = xt::linalg::dot(xt::transpose(C), RealMatrix(xt::linalg::dot(S_cart, C)));
    }
    else
    {
        S = std::move(S_cart);
    }
    const int n_ao = static_cast<int>(S.shape()[0]);
    // ── Unit-normalize each AO (S_ii = 1) before orthogonalization ────
    // Löwdin populations are NOT invariant under per-AO rescaling (unlike
    // Mulliken/ESP), and Cartesian d/f engine conventions differ across
    // codes in exactly such diagonal factors. Analyzing in the normalized
    // AO basis (S̄ = D S D, P̄ = D⁻¹ P D⁻¹, D = diag(1/√S_ii)) makes the
    // result convention-independent; Tr(P̄S̄) = Tr(PS) is untouched.
    std::vector<double> norm(n_ao);
    for (int i = 0; i < n_ao; ++i)
    {
        if (S(i, i) <= 0.0)
        {
            throw std::runtime_error("lowdin: AO self-overlap S(" + std::to_string(i) + "," + std::to_string(i) +
                                     ") = " + std::to_string(S(i, i)) + " <= 0");
        }
        norm[i] = std::sqrt(S(i, i));
    }
    for (int j = 0; j < n_ao; ++j)
    {
        for (int i = 0; i < n_ao; ++i)
            S(i, j) /= norm[i] * norm[j];
        S(j, j) = 1.0;
    }

    // ── S^{1/2} via symmetric eigendecomposition ──────────────────────
    auto [s_eig, U] = xt::linalg::eigh(S);
    RealMatrix Us = xt::zeros<double>({n_ao, n_ao});
    for (int j = 0; j < n_ao; ++j)
    {
        if (s_eig(j) <= 0.0)
        {
            throw std::runtime_error("lowdin: overlap eigenvalue " + std::to_string(s_eig(j)) +
                                     " <= 0 — basis is numerically linearly dependent");
        }
        const double sq = std::sqrt(s_eig(j));
        for (int i = 0; i < n_ao; ++i)
            Us(i, j) = U(i, j) * sq;
    }
    // eigh returns column-major eigenvectors. Reuse S for H = U sqrt(s) Uᵀ.
    static_assert(decltype(U)::static_layout == xt::layout_type::column_major);
    gemm('N', 'T', n_ao, n_ao, n_ao, 1.0, Us.data(), n_ao, U.data(), n_ao, 0.0, S.data(), n_ao);

    // Fold density counter-scaling into T = D⁻¹ H, H = (D S D)^{1/2}.
    // Both charge and spin then use diag(Tᵀ P T) with the original density.
    for (int j = 0; j < n_ao; ++j)
    {
        for (int i = 0; i < n_ao; ++i)
            S(i, j) *= norm[i];
    }
    transform_ = std::move(S);
}

std::vector<double> internal::LowdinAnalysis::populations(const Frame& frame, const RealMatrix& P) const
{
    if (units::needs_conversion(frame, "electronic"))
    {
        const auto native = units::convert(frame, "electronic");
        return populations(native, P);
    }
    const int n_ao = static_cast<int>(transform_.shape()[0]);
    if (P.shape() != transform_.shape())
    {
        throw std::runtime_error("lowdin: density dimension " + std::to_string(P.shape()[0]) + " != AO dimension " +
                                 std::to_string(n_ao));
    }

    const auto blocks = scf::blocks_from_shells(*outputs.shells);
    const int n_blocks = static_cast<int>(blocks.size());
    const bool sph = outputs.c2s && outputs.c2s->size() > 0;
    // ── Block-wise AO → atom map, built in the target dimension ───────
    const int natm = frame.nlocal();
    const auto x = frame.span(kAtom_x);
    const auto y = frame.span(kAtom_y);
    const auto z = frame.span(kAtom_z);
    std::vector<int> ao_to_atom(static_cast<std::size_t>(n_ao), -1);
    int ao = 0;
    for (int b = 0; b < n_blocks; ++b)
    {
        const ShellBlock& blk = blocks[static_cast<std::size_t>(b)];
        int atom = -1;
        const auto same = [](double center, double stored) {
            // The Frame may hold the coordinate in single precision.
            constexpr double kRounding = std::numeric_limits<StorageReal>::epsilon();
            return std::abs(center - stored) < kCenterTol + kRounding * std::abs(stored);
        };
        for (int A = 0; A < natm; ++A)
        {
            const double pos[3] = {x[A] * units::kAngstromInBohr, y[A] * units::kAngstromInBohr,
                                   z[A] * units::kAngstromInBohr};
            if (same(blk.center[0], pos[0]) && same(blk.center[1], pos[1]) && same(blk.center[2], pos[2]))
            {
                atom = A;
                break;
            }
        }
        if (atom < 0)
        {
            throw std::runtime_error("lowdin: shell block " + std::to_string(b) +
                                     " center matches no atom position in the Frame");
        }
        const int n_fn = sph ? (2 * blk.l + 1) : blk.n_cart;
        for (int k = 0; k < n_fn; ++k)
            ao_to_atom[ao + k] = atom;
        ao += n_fn;
    }
    if (ao != n_ao)
    {
        throw std::runtime_error("lowdin: AO map covers " + std::to_string(ao) + " of " + std::to_string(n_ao) +
                                 " functions");
    }

    // Contract matching columns instead of materializing the full sandwich.
    RealMatrix product = RealMatrix::from_shape(P.shape());
    gemm('N', 'N', n_ao, n_ao, n_ao, 1.0, P.data(), n_ao, transform_.data(), n_ao, 0.0, product.data(), n_ao);
    std::vector<double> pop(static_cast<std::size_t>(natm), 0.0);
    for (int mu = 0; mu < n_ao; ++mu)
    {
        double diagonal = 0.0;
        for (int j = 0; j < n_ao; ++j)
            diagonal += transform_(j, mu) * product(j, mu);
        pop[static_cast<std::size_t>(ao_to_atom[static_cast<std::size_t>(mu)])] += diagonal;
    }
    return pop;
}

std::vector<double> internal::LowdinAnalysis::charge(const Frame& frame) const
{
    const auto pop = populations(frame, outputs.result->density_total());
    const auto type = frame.span(kAtom_atomic_number);
    const auto* table = outputs.ecp && !outputs.ecp->empty() ? &scf::EcpPotential::family_table(*outputs.ecp) : nullptr;
    std::vector<double> q(pop.size());
    for (std::size_t A = 0; A < pop.size(); ++A)
    {
        const int z = type[static_cast<int>(A)];
        const auto* row = table ? scf::internal::ecp_row(*table, z) : nullptr;
        q[A] = z - (row ? row->n_core : 0) - pop[A];
    }
    if (units::has_frame_units(frame))
    {
        const auto source =
            units::PhysicalUnits::from_style(units::frame_profile(frame), units::reduced_reference(frame));
        const auto native = units::PhysicalUnits::from_style("electronic");
        const units::Conversion charge(native.charge(), source.charge());
        for (auto& value : q)
            value = charge(value);
    }
    return q;
}

std::vector<double> internal::LowdinAnalysis::spin(const Frame& frame) const
{
    using Spin = scf::SlaterDeterminant::Spin;
    const auto& det = *outputs.result;
    const RealMatrix P_diff = det.density(Spin::alpha) - det.density(Spin::beta);
    return populations(frame, P_diff);
}

std::vector<double> lowdin_charge(const scf::MeanFieldOutputs& outputs, const Frame& frame)
{
    return internal::LowdinAnalysis(outputs).charge(frame);
}

std::vector<double> lowdin_spin(const scf::MeanFieldOutputs& outputs, const Frame& frame)
{
    return internal::LowdinAnalysis(outputs).spin(frame);
}

} // namespace ATV::cpu
