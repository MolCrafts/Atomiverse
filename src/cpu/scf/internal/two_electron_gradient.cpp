/// @file cpu/scf/internal/two_electron_gradient.cpp
/// @brief Direct contraction of two-electron integrals for SCF gradients.

#include "atomiverse/core/log.h"
#include "atomiverse/cpu/scf/internal/integral_derivatives.h"
#include "atomiverse/cpu/scf/internal/rys_eri_derivatives.h"
#include "atomiverse/cpu/scf/internal/shell_pair.h"
#include "atomiverse/cpu/scf/internal/tda_gradient.h"
#include "atomiverse/cpu/scf/native_integrals.h"
#include "atomiverse/cpu/scf/rys_eri.h"
#include "atomiverse/cpu/xc/xc_functional.h"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>
#include <xtensor-blas/xlinalg.hpp>

namespace ATV::cpu::scf
{

// NOLINTNEXTLINE(readability-function-cognitive-complexity): nested loops over a shell quartet and its centers
void accumulate_two_electron_gradient(xt::xtensor<double, 2>& grad, const internal::IntegralView& integrals,
                                      const xt::xtensor<double, 2>& P_total_sph, const SlaterDeterminant& det,
                                      MeanFieldType method, SpinType spin, xc::XCType xc_type)
{
    const int natm = static_cast<int>(integrals.atoms.size());
    if (spin == SpinType::Generalized)
    {
        if (method != MeanFieldType::HF)
        {
            throw std::runtime_error("accumulate_two_electron_gradient: GHF is HF-only — no KS "
                                     "spinor gradient in this link.");
        }
        if (!det.generalized())
        {
            throw std::invalid_argument("accumulate_two_electron_gradient: SpinType::Generalized "
                                        "requires a generalized (spinor) SlaterDeterminant.");
        }
        using Spin = SlaterDeterminant::Spin;
        xt::xtensor<double, 2> Paa = det.spin_block(Spin::alpha, Spin::alpha);
        xt::xtensor<double, 2> Pab = det.spin_block(Spin::alpha, Spin::beta);
        xt::xtensor<double, 2> Pba = det.spin_block(Spin::beta, Spin::alpha);
        xt::xtensor<double, 2> Pbb = det.spin_block(Spin::beta, Spin::beta);
        xt::xtensor<double, 2> Pc = P_total_sph;
        if (integrals.spherical())
        {
            const auto& c2s = integrals.c2s;
            const auto ct = xt::transpose(c2s);
            auto to_cart = [&](const xt::xtensor<double, 2>& M) {
                return xt::linalg::dot(c2s, xt::linalg::dot(M, ct));
            };
            Paa = to_cart(Paa);
            Pab = to_cart(Pab);
            Pba = to_cart(Pba);
            Pbb = to_cart(Pbb);
            Pc = to_cart(Pc);
        }

        // Include all four exchange blocks when scaling the pair cutoff.
        double peak = 1.0;
        for (const auto* density : {&Pc, &Paa, &Pab, &Pba, &Pbb})
        {
            for (double value : *density)
                peak = std::max(peak, std::abs(value));
        }
        const ShellBlockPairList bpl{integrals, 1e-15 / (peak * peak)};
        const native::internal::RysDerivativePairs derivatives{bpl};
        const int n_pairs = static_cast<int>(bpl.pairs.size());
        const int nT = omp_get_max_threads();
        std::vector<xt::xtensor<double, 2>> grad_local(
            nT, xt::zeros<double>({static_cast<std::size_t>(natm), static_cast<std::size_t>(3)}));

        // P(y,x) = P(x,y)^T in spin space. Averaging the ordered
        // exchange trace over the eight ERI permutations therefore gives
        // two Frobenius products with equal weights, even for Pab != Pba.
        const auto product = [&](int i, int j, int k, int l) {
            return Paa(i, j) * Paa(k, l) + Pbb(i, j) * Pbb(k, l) + Pab(i, j) * Pab(k, l) + Pba(i, j) * Pba(k, l);
        };
#pragma omp parallel
        {
            std::vector<double> deriv_A;
            std::vector<double> deriv_B;
            std::vector<double> deriv_C;
            auto& Gl = grad_local[omp_get_thread_num()];
#pragma omp for schedule(static, 1)
            for (int left = 0; left < n_pairs; ++left)
            {
                const auto& bra = bpl.pairs[left];
                const int ia = bra.si;
                const int ib = bra.sj;
                for (int right = 0; right <= left; ++right)
                {
                    const auto& ket = bpl.pairs[right];
                    const int ic = ket.si;
                    const int id = ket.sj;
                    // All AO tuples remain inside each block, so only count
                    // distinct permutations of the four block labels.
                    const int mult = (ia == ib ? 1 : 2) * (ic == id ? 1 : 2) * (left == right ? 1 : 2);
                    const auto& Bsi = bpl.blocks[ia];
                    const auto& Bsj = bpl.blocks[ib];
                    const auto& Bsk = bpl.blocks[ic];
                    const auto& Bsl = bpl.blocks[id];
                    const int na = Bsi.n_cart;
                    const int nb = Bsj.n_cart;
                    const int nc = Bsk.n_cart;
                    const int nd = Bsl.n_cart;
                    const int i0 = Bsi.ao_start;
                    const int j0 = Bsj.ao_start;
                    const int k0 = Bsk.ao_start;
                    const int l0 = Bsl.ao_start;
                    const int atom_i = integrals.shell_atom.at(i0);
                    const int atom_j = integrals.shell_atom.at(j0);
                    const int atom_k = integrals.shell_atom.at(k0);
                    const int atom_l = integrals.shell_atom.at(l0);
                    const int block_n = na * nb * nc * nd;

                    deriv_A.assign(std::size_t{3} * block_n, 0.0);
                    deriv_B.assign(std::size_t{3} * block_n, 0.0);
                    deriv_C.assign(std::size_t{3} * block_n, 0.0);
                    derivatives.accumulate_abc(left, right, deriv_A.data(), deriv_B.data(), deriv_C.data());

                    for (int ia_ao = 0; ia_ao < na; ++ia_ao)
                    {
                        const int i = i0 + ia_ao;
                        for (int ib_ao = 0; ib_ao < nb; ++ib_ao)
                        {
                            const int j = j0 + ib_ao;
                            for (int ic_ao = 0; ic_ao < nc; ++ic_ao)
                            {
                                const int k = k0 + ic_ao;
                                for (int id_ao = 0; id_ao < nd; ++id_ao)
                                {
                                    const int l = l0 + id_ao;
                                    const double factor =
                                        0.5 * mult *
                                        (Pc(i, j) * Pc(k, l) - 0.5 * (product(j, k, i, l) + product(i, k, j, l)));
                                    if (std::abs(factor) < 1e-18)
                                        continue;
                                    const int ao_idx = ((ia_ao * nb + ib_ao) * nc + ic_ao) * nd + id_ao;
                                    for (int axis = 0; axis < 3; ++axis)
                                    {
                                        const double dA = deriv_A[axis * block_n + ao_idx];
                                        const double dB = deriv_B[axis * block_n + ao_idx];
                                        const double dC = deriv_C[axis * block_n + ao_idx];
                                        const double dD = -(dA + dB + dC);
                                        Gl(atom_i, axis) += factor * dA;
                                        Gl(atom_j, axis) += factor * dB;
                                        Gl(atom_k, axis) += factor * dC;
                                        Gl(atom_l, axis) += factor * dD;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        for (const auto& Gl : grad_local)
            grad += Gl;
        return;
    }

    // Collinear treatments: the contraction needs only the two spin densities.
    // Per-spin factor-1 densities for the unrestricted exchange contraction
    // and Schwarz bound. Hoisted ONCE (density() returns by value); the
    // restricted branches read only P_total, so skip the build there.
    xt::xtensor<double, 2> Pa_det;
    xt::xtensor<double, 2> Pb_det;
    if (spin != SpinType::Restricted)
    {
        Pa_det = det.density(SlaterDeterminant::Spin::alpha);
        Pb_det = det.density(SlaterDeterminant::Spin::beta);
    }
    accumulate_two_electron_gradient(grad, integrals, P_total_sph, Pa_det, Pb_det, method, spin, xc_type);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): nested loops over a shell quartet and its centers
void accumulate_two_electron_gradient(xt::xtensor<double, 2>& grad, const internal::IntegralView& integrals,
                                      const xt::xtensor<double, 2>& P_total_sph,
                                      const xt::xtensor<double, 2>& P_alpha_in, const xt::xtensor<double, 2>& P_beta_in,
                                      MeanFieldType method, SpinType spin, xc::XCType xc_type,
                                      const internal::ResponseDerivative* response,
                                      std::optional<double> exact_exchange)
{
    const auto t_total = LogClock::now();
    const int natm = static_cast<int>(integrals.atoms.size());
    // The on-the-fly ERI-derivative engines index Cartesian AOs; n is the
    // Cartesian count (== ipack.n_basis for a Cartesian pack).
    const int n = integrals.n_ao_cart();
    const bool is_ks = (method == MeanFieldType::KS);
    if (spin == SpinType::Generalized)
    {
        throw std::invalid_argument("accumulate_two_electron_gradient: SpinType::Generalized needs "
                                    "the spinor determinant (four spin blocks) — use the "
                                    "SlaterDeterminant overload.");
    }
    // ROHF feeds the unrestricted (per-spin density) branch unchanged: its
    // α/β densities from shared spatial orbitals give the correct open-shell
    // J−K exchange contraction.
    const bool restricted = (spin == SpinType::Restricted);

    // The restricted branches read only P_total, so the per-spin copies are
    // taken (and back-transformed below) for the open-shell path only.
    xt::xtensor<double, 2> Pa;
    xt::xtensor<double, 2> Pb;
    if (!restricted)
    {
        Pa = P_alpha_in;
        Pb = P_beta_in;
    }

    // Spherical convention: the densities arrive in the spherical AO basis but
    // the Cartesian on-the-fly ERI-derivative engine below indexes Cartesian
    // AOs. Because c2s is geometry-independent, contracting the Cartesian
    // derivative ERIs with the back-transformed density reproduces the
    // spherical gradient exactly (the density dual of the operator sandwich):
    //   P^cart = c2s · P^sph · c2sᵀ
    // This preserves the no-dERI-materialization charter (only the n×n density
    // is transformed). `P_total` below aliases the Cartesian density for a
    // spherical pack, or the original for a Cartesian pack (no transform).
    internal::ResponseDerivative cart;
    xt::xtensor<double, 2> P_total_cart;
    if (integrals.spherical())
    {
        const auto& c2s = integrals.c2s;
        const auto ct = xt::transpose(c2s);
        if (response)
        {
            cart.kind = response->kind;
            cart.relaxed = xt::linalg::dot(c2s, xt::linalg::dot(response->relaxed, ct));
            cart.transition = xt::linalg::dot(c2s, xt::linalg::dot(response->transition, ct));
            response = &cart;
        }
        P_total_cart = xt::linalg::dot(c2s, xt::linalg::dot(P_total_sph, ct));
        if (!restricted)
        {
            Pa = xt::linalg::dot(c2s, xt::linalg::dot(Pa, ct));
            Pb = xt::linalg::dot(c2s, xt::linalg::dot(Pb, ct));
        }
    }
    const xt::xtensor<double, 2>& P_total = integrals.spherical() ? P_total_cart : P_total_sph;

    // Exact-exchange (K-channel) fraction.
    //
    //   dE_2e/dR = dJ/dR - alpha_hf * dK/dR (vk *= hyb).
    //
    // The override scales only the full-range exchange derivative. The
    // long-range correction keeps its own weight and screening parameter.
    // The full-range coefficient is a scalar multiplier on top of
    // the existing closed-shell exchange prefactors and the
    // 0.5*[P(i,k)P(j,l)+P(j,k)P(i,l)] symmetrization, which are unchanged.
    const xc::RshExchangeParams rsh = xc::rsh_exchange_params(xc_type);
    const double alpha_hf = is_ks ? exact_exchange.value_or(rsh.alpha) : 1.0;
    const double beta_lr = is_ks ? rsh.beta : 0.0;
    const bool do_exchange = alpha_hf != 0.0 || beta_lr != 0.0;

    // ── Native 2e gradient: block-level + Schwarz + OpenMP + Rys ───────
    //
    // Mirrors the SCF Fock build's direct-SCF pattern:
    //   1. Iterate canonical shell-BLOCK pairs (bra × ket, canonical).
    //   2. Cauchy-Schwarz gate each block quartet against Q_ij·Q_kl·|P|max.
    //   3. For each surviving quartet, compute ∂/∂R_A, ∂/∂R_B, ∂/∂R_C via
    //      one shared Rys grid for the bare Coulomb derivatives and use
    //      translational invariance ∂/∂R_D = -(∂A + ∂B + ∂C).
    //   4. Contract with the density (J + K combined in one pass) and
    //      accumulate into per-thread [natm, 3] force arrays.
    //   5. Reduce thread-local arrays into `grad` at the end.
    //
    // Keep weak pairs until the quartet check. Even (AA|AB) can have
    // a measurable derivative when the AB Schwarz factor is below 1e-10.
    const ShellBlockPairList bpl{integrals, /*thr=*/1e-15};
    const native::internal::RysDerivativePairs derivatives{bpl};
    const int n_bpairs = static_cast<int>(bpl.pairs.size());

    // Shell-block → atom mapping (each block is single-centered).
    std::vector<int> block_to_atom(bpl.blocks.size(), -1);
    for (std::size_t b = 0; b < bpl.blocks.size(); ++b)
    {
        const auto& Bl = bpl.blocks[b];
        for (int a = 0; a < natm; ++a)
        {
            const double dx = Bl.center[0] - integrals.atoms[a].pos[0];
            const double dy = Bl.center[1] - integrals.atoms[a].pos[1];
            const double dz = Bl.center[2] - integrals.atoms[a].pos[2];
            if (dx * dx + dy * dy + dz * dz < 1e-20)
            {
                block_to_atom[b] = a;
                break;
            }
        }
    }

    // |P|_max for Schwarz contraction-bound.
    double D_max = 0.0;
    {
        auto max_abs = [](const xt::xtensor<double, 2>& M) {
            double m = 0.0;
            for (std::size_t i = 0; i < M.size(); ++i)
                m = std::max(m, std::abs(M.data()[i]));
            return m;
        };
        if (restricted)
        {
            D_max = max_abs(P_total);
        }
        else
        {
            D_max = std::max(max_abs(Pa), max_abs(Pb));
        }
        D_max = std::max(D_max, 1.0); // keep Schwarz conservative at startup
    }
    if (response)
    {
        const double t = xt::amax(xt::abs(response->transition))();
        D_max += 2 * D_max * xt::amax(xt::abs(response->relaxed))() + 3 * t * t;
    }
    const double schwarz_tol = 1e-15;

    // Same-center terms can dwarf the net gradient. Keep guard digits through
    // cancellation and assign shell-pair rows cyclically for repeatable sums.
    const int nT = omp_get_max_threads();
    std::vector<xt::xtensor<long double, 2>> grad_local(
        nT, xt::zeros<long double>({static_cast<std::size_t>(natm), static_cast<std::size_t>(3)}));

    std::vector<std::vector<double>> scratch(nT);
    const auto t_two_e = LogClock::now();
    ATV_DEBUG("[gradient] two_e engine=native block-deriv natm={} basis={} "
              "blocks={} block_pairs={}",
              natm, n, bpl.blocks.size(), n_bpairs);

#pragma omp parallel for schedule(static, 1)
    for (int left = 0; left < n_bpairs; ++left)
    {
        const int tid = omp_get_thread_num();
        auto& Gl = grad_local[tid];
        const auto& bp_l = bpl.pairs[left];
        const auto& Bsi = bpl.blocks[bp_l.si];
        const auto& Bsj = bpl.blocks[bp_l.sj];
        const int na = Bsi.n_cart;
        const int nb = Bsj.n_cart;
        const int i0 = Bsi.ao_start;
        const int j0 = Bsj.ao_start;
        const int atom_i = block_to_atom[bp_l.si];
        const int atom_j = block_to_atom[bp_l.sj];
        const bool diag_bra = (bp_l.si == bp_l.sj);

        for (int right = 0; right <= left; ++right)
        {
            const auto& bp_r = bpl.pairs[right];
            if (bp_l.schwarz * bp_r.schwarz * D_max < schwarz_tol)
                continue;

            const auto& Bsk = bpl.blocks[bp_r.si];
            const auto& Bsl = bpl.blocks[bp_r.sj];
            const int nc = Bsk.n_cart;
            const int nd = Bsl.n_cart;
            const int k0 = Bsk.ao_start;
            const int l0 = Bsl.ao_start;
            const int atom_k = block_to_atom[bp_r.si];
            const int atom_l = block_to_atom[bp_r.sj];
            // A simultaneous displacement of all four shells is a translation.
            if (atom_i == atom_j && atom_i == atom_k && atom_i == atom_l)
                continue;
            const bool diag_ket = (bp_r.si == bp_r.sj);
            const bool same_pair = (left == right);
            const int bra_ket_m = same_pair ? 1 : 2;
            const int block_n = na * nb * nc * nd;

            // For a 3+1 quartet only the lone shell needs differentiation.
            // The other atom receives its negative by translation invariance.
            const int atoms[] = {atom_i, atom_j, atom_k, atom_l};
            int lone = -1;
            if (atom_i == atom_j)
            {
                if (atom_k == atom_i)
                {
                    lone = 3;
                }
                else if (atom_l == atom_i)
                {
                    lone = 2;
                }
            }
            else if (atom_k == atom_l)
            {
                if (atom_i == atom_k)
                {
                    lone = 1;
                }
                else if (atom_j == atom_k)
                {
                    lone = 0;
                }
            }
            const int stride = 3 * block_n;
            const int count = lone >= 0 ? 1 : 3;
            auto& buf = scratch[tid];
            buf.assign(static_cast<std::size_t>(stride) * count * (beta_lr != 0.0 ? 2 : 1), 0.0);
            double* deriv_A = buf.data();
            double* lr_A = deriv_A + static_cast<std::ptrdiff_t>(stride) * count;
            if (lone >= 0)
            {
                native::rys_eri_block_deriv(Bsi, Bsj, Bsk, Bsl, lone, deriv_A);
            }
            else
            {
                derivatives.accumulate_abc(left, right, deriv_A, deriv_A + stride,
                                           deriv_A + std::ptrdiff_t{2} * stride);
            }
            if (beta_lr != 0.0)
            {
                for (int h = 0; h < count; ++h)
                {
                    native::rys_eri_erf_block_deriv(Bsi, Bsj, Bsk, Bsl, lone >= 0 ? lone : h, rsh.mu,
                                                    lr_A + static_cast<std::ptrdiff_t>(h) * stride);
                }
            }
            // Multiplicities are BLOCK-level: within a canonical shell-block
            // quartet we iterate every AO tuple and rely on
            // `mult_left * mult_right * bra_ket_m` — all three at block-level —
            // to account for the 8-fold ERI permutation symmetry. An additional
            // AO-level canonical check would over-restrict and under-count
            // off-diagonal contributions.
            const int mult_left = diag_bra ? 1 : 2;
            const int mult_right = diag_ket ? 1 : 2;
            const int mult = mult_left * mult_right * bra_ket_m;

            for (int ia = 0; ia < na; ++ia)
            {
                const int i = i0 + ia;
                for (int ib = 0; ib < nb; ++ib)
                {
                    const int j = j0 + ib;

                    for (int ic = 0; ic < nc; ++ic)
                    {
                        const int k = k0 + ic;
                        for (int id = 0; id < nd; ++id)
                        {
                            const int l = l0 + id;

                            // Coulomb factor (J): +0.5·mult·P_ij·P_kl
                            const double factor_J = 0.5 * mult * P_total(i, j) * P_total(k, l);

                            // Unscaled exchange density factor. Bare and
                            // erf-attenuated integral derivatives carry their
                            // respective alpha and beta weights below. The
                            // grid XC carries the semilocal contribution.
                            //
                            // Canonical enumeration of (ij|kl) uses 8-fold
                            // ERI symmetry, but the exchange density product
                            // P(i,k)·P(j,l) is NOT symmetric under i↔j or
                            // k↔l. Symmetrize (average over the 8 perms):
                            //   sym_factor = ½·[P(i,k)·P(j,l) + P(j,k)·P(i,l)]
                            // so canonical + mult recovers the full sum.
                            // Both exchange operators use that same factor.
                            double factor_K = 0.0;
                            if (do_exchange)
                            {
                                if (restricted)
                                {
                                    factor_K = -0.25 * mult * 0.5 *
                                               (P_total(i, k) * P_total(j, l) + P_total(j, k) * P_total(i, l));
                                }
                                else
                                {
                                    factor_K = -0.5 * mult * 0.5 *
                                               (Pa(i, k) * Pa(j, l) + Pa(j, k) * Pa(i, l) + Pb(i, k) * Pb(j, l) +
                                                Pb(j, k) * Pb(i, l));
                                }
                            }
                            const double factor = factor_J + alpha_hf * factor_K +
                                                  (response ? mult * response->weight(P_total, i, j, k, l) : 0.0);
                            const double factor_lr = beta_lr * factor_K;
                            if (std::abs(factor) + std::abs(factor_lr) < 1e-18)
                                continue;

                            const int ao_idx = ((ia * nb + ib) * nc + ic) * nd + id;
                            for (int axis = 0; axis < 3; ++axis)
                            {
                                const int idx = axis * block_n + ao_idx;
                                const double dA = deriv_A[idx];
                                if (lone >= 0)
                                {
                                    double term = factor * dA;
                                    if (beta_lr != 0.0)
                                        term += factor_lr * lr_A[idx];
                                    Gl(atoms[lone], axis) += term;
                                    // The partner shell lies on the other atom.
                                    Gl(atoms[lone ^ 1], axis) -= term;
                                    continue;
                                }
                                const double dB = deriv_A[stride + idx];
                                const double dC = deriv_A[2 * stride + idx];
                                const double dD = -(dA + dB + dC);
                                Gl(atom_i, axis) += factor * dA;
                                Gl(atom_j, axis) += factor * dB;
                                Gl(atom_k, axis) += factor * dC;
                                Gl(atom_l, axis) += factor * dD;
                                if (beta_lr != 0.0)
                                {
                                    const double a = factor_lr * lr_A[idx];
                                    const double b = factor_lr * lr_A[stride + idx];
                                    const double c = factor_lr * lr_A[2 * stride + idx];
                                    Gl(atom_i, axis) += a;
                                    Gl(atom_j, axis) += b;
                                    Gl(atom_k, axis) += c;
                                    Gl(atom_l, axis) -= a + b + c;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Round once after combining the extended-precision partial gradients.
    for (int atom = 0; atom < natm; ++atom)
    {
        for (int axis = 0; axis < 3; ++axis)
        {
            long double sum = grad(atom, axis);
            for (const auto& Gl : grad_local)
                sum += Gl(atom, axis);
            grad(atom, axis) = static_cast<double>(sum);
        }
    }

    ATV_DEBUG("[gradient] two_e block-deriv done ms={:.1f}", elapsed_ms(t_two_e));
    ATV_DEBUG("[gradient] two_e contraction total_ms={:.1f}", elapsed_ms(t_total));
}

} // namespace ATV::cpu::scf
