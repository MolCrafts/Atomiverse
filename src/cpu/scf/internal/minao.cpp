/// @file cpu/scf/internal/minao.cpp
/// @brief MINAO projector implementation.
///
/// Algorithm:
///   1. For each atom, emit the MINAO basis shells at that atom's center.
///      Each contraction is renormalized so <phi|phi>=1 in the target
///      conventions (physical-normalization primitives).
///   2. Compute cross-overlap S_cross[i, j] = <target_i | minao_j>.
///   3. Solve the square projection:
///        mo = solve(S_target, S_cross)
///      (S_target is square [n_t, n_t], S_cross is [n_t, n_m]). Equivalent to
///      the metric projection when no directions are dropped.
///   4. Assemble density:
///        P = mo * diag(occ) * mo^T
///      where occ is the per-atom fractional-occupation vector appended
///      in AO order.
#include "atomiverse/cpu/scf/internal/minao.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/linalg/internal/lapack.h"

#include "atomiverse/cpu/scf/cart.h"
#include "atomiverse/cpu/scf/internal/shell_pair.h"
#include "atomiverse/cpu/scf/minao_data.h"
#include "atomiverse/cpu/scf/native_integrals.h"

namespace ATV::cpu::scf
{

namespace
{

// Component zero owns the normalized radial data shared by a contraction.
struct MinaoAO
{
    std::vector<double> data; // [n_prim alpha] + [n_prim coeff (normalized)]
    native::Shell shell{};
    double occupation{};
};

void build_minao_ao_list(const internal::IntegralView& integrals, std::vector<MinaoAO>& out)
{
    out.clear();
    for (const auto& atom : integrals.atoms)
    {
        if (atom.Z == 0) // Ghost basis functions remain in the target.
            continue;
        const auto* basis = minao::element_basis(atom.Z);
        if (basis == nullptr)
            throw std::runtime_error("MINAO: unsupported element Z=" + std::to_string(atom.Z));

        int ao_in_elem = 0;
        for (int sh = 0; sh < basis->n_shells; ++sh)
        {
            const auto& mshell = basis->shells[sh];
            const int np = mshell.n_prim;
            for (int c = 0; c < mshell.n_contract; ++c)
            {
                // One contraction -> (2l+1) Cartesian AOs sharing the same radial part.
                // Compute the normalized-primitive coefficients once per contraction.
                std::vector<double> base(std::size_t{2} * np);
                for (int p = 0; p < np; ++p)
                {
                    base[p] = mshell.alpha[p];
                    // primitive physical normalization
                    double N =
                        (mshell.l == 0) ? native::phys_norm(mshell.alpha[p]) : native::phys_norm_p(mshell.alpha[p]);
                    // coeff layout in minao_data: row-major [n_prim][n_contract]
                    double raw_c = mshell.coeff[p * mshell.n_contract + c];
                    base[np + p] = raw_c * N;
                }

                // Renormalize the contracted function: <phi|phi>=1.
                // We build a temporary Shell, compute overlap, divide coeffs by sqrt.
                native::Shell probe{};
                probe.n_prim = np;
                probe.alpha = base.data();
                probe.coeff = base.data() + np;
                probe.center[0] = atom.pos[0];
                probe.center[1] = atom.pos[1];
                probe.center[2] = atom.pos[2];
                probe.l = mshell.l;
                probe.cart = 0; // l=0 -> 0; for l=1 the three Cartesians share
                // the same radial self-overlap, so cart=0 suffices.
                double self = native::overlap(probe, probe);
                double inv_norm = 1.0 / std::sqrt(self);
                for (int p = 0; p < np; ++p)
                    base[np + p] *= inv_norm;

                const int degen = 2 * mshell.l + 1; // l=0 -> 1, l=1 -> 3
                for (int cart = 0; cart < degen; ++cart)
                {
                    MinaoAO ao;
                    if (cart == 0)
                        ao.data = std::move(base); // NOLINT(bugprone-use-after-move): once; keeps the probe pointers
                    ao.shell = probe;
                    ao.shell.cart = cart;
                    ao.occupation = basis->occupations[ao_in_elem];
                    out.push_back(std::move(ao));
                    ++ao_in_elem;
                }
            }
        }
    }
}

} // namespace

std::string minao_obstacle(const internal::IntegralView& integrals, bool allow_spherical)
{
    // Preserve the HF starting density, which can select the SCF root.
    if (integrals.spherical() && !allow_spherical)
        return "a spherical basis needs RHF, UHF or Kohn-Sham and full overlap rank";
    // ECP packs: the MINAO reference densities are all-electron; projecting
    // them onto a valence-only pack would over-count the (removed) core.
    if (integrals.has_ecp)
        return "its densities are all-electron and the basis has an effective core potential";
    const auto missing = std::ranges::find_if(
        integrals.atoms, [](const native::Atom& atom) { return atom.Z != 0 && !minao::has_minao(atom.Z); });
    return missing == std::end(integrals.atoms) ? "" : "it has no density for Z=" + std::to_string(missing->Z);
}

RealMatrix build_minao_density(const internal::IntegralView& integrals)
{
    // ── 1. Build MINAO AO list (and owning storage) ─────────────────────
    std::vector<MinaoAO> minao_aos;
    build_minao_ao_list(integrals, minao_aos);

    const int n_target = integrals.n_basis;
    const int n_minao = static_cast<int>(minao_aos.size());
    if (n_minao == 0) // All centers are ghosts.
        return xt::zeros<double>({n_target, n_target});

    // The engine stores Cartesian target shells even for spherical AOs.
    const int n_cart = integrals.n_ao_cart();
    const auto& target_shells = integrals.shells;
    if (static_cast<int>(target_shells.size()) != n_cart)
    {
        throw std::runtime_error("MINAO: target shell count != n_ao_cart "
                                 "(expected one Shell per AO)");
    }

    // ── 2. Cross-overlap S_cross[i, j] = <target_i | minao_j> ──────────
    // Share primitive recurrences across all Cartesian components of a
    // contraction. Each auxiliary block owns complete columns of S_cross.
    const auto target = blocks_from_shells(target_shells);
    std::vector<native::Shell> auxiliary;
    auxiliary.reserve(minao_aos.size());
    for (const auto& ao : minao_aos)
        auxiliary.push_back(ao.shell);
    const auto blocks = blocks_from_shells(auxiliary);
    RealMatrix mo = xt::empty<double>({n_target, n_minao});
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
    for (const auto& b : blocks)
    {
        double buf[kMaxNCart * kMaxNCart];
        int row = 0;
        for (const auto& a : target)
        {
            std::fill_n(buf, a.n_cart * b.n_cart, 0.0);
            native::overlap_block(a, b, buf);
            // Only the target index transforms. Apply the nonzero shell
            // block directly, O(n_target * n_minao) for bounded shell size.
            const int count = integrals.spherical() ? 2 * a.l + 1 : a.n_cart;
            for (int ib = 0; ib < b.n_cart; ++ib)
            {
                for (int i = 0; i < count; ++i)
                {
                    double value = buf[i * b.n_cart + ib];
                    if (integrals.spherical())
                    {
                        value = 0;
                        for (int j = 0; j < a.n_cart; ++j)
                            value += integrals.c2s(a.ao_start + j, row + i) * buf[j * b.n_cart + ib];
                    }
                    mo(row + i, b.ao_start + ib) = value;
                }
            }
            row += count;
        }
    }

    // Solve S C = B in place for all occupied atomic columns. A full-rank
    // overlap is positive definite, so one Cholesky factor suffices.
    RealMatrix factor = integrals.S;
    int info = 0;
    dpotrf_("L", &n_target, factor.data(), &n_target, &info);
    if (info != 0)
        throw std::runtime_error("MINAO requires a positive definite overlap");
    dpotrs_("L", &n_target, &n_minao, factor.data(), &n_target, mo.data(), &n_target, &info);
    if (info != 0)
        throw std::runtime_error("MINAO overlap solve failed");

    // Q = C diag(sqrt(f)), P = Q Qᵀ. Scale contiguous columns and
    // compute just one triangle, O(n_target² * n_minao).
    for (int j = 0; j < n_minao; ++j)
    {
        const double weight = std::sqrt(minao_aos[j].occupation);
        for (int i = 0; i < n_target; ++i)
            mo(i, j) *= weight;
    }
    RealMatrix P = xt::empty<double>({n_target, n_target});
    linalg::internal::syrk_lower('N', n_target, n_minao, 1.0, mo.data(), n_target, 0.0, P.data(), n_target);
    for (int j = 0; j < n_target; ++j)
    {
        for (int i = j + 1; i < n_target; ++i)
            P(j, i) = P(i, j);
    }
    return P;
}

} // namespace ATV::cpu::scf
