/// @file cpu/scf/internal/hamiltonian_builder.cpp
/// @brief Method-dispatched Fock build (RHF / UHF / RKS / UKS).

#include "atomiverse/cpu/scf/internal/hamiltonian_builder.h"

#include "ao_transform.h"

#include <algorithm>
#include <optional>
#include <stdexcept>

#include <xtensor/generators/xbuilder.hpp>
#include <xtensor/misc/xmanipulation.hpp>
#include <xtensor/reducers/xreducer.hpp>

#include "atomiverse/core/log.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/vv10.h"
#include "atomiverse/cpu/scf/xc_grid_engine.h"

namespace ATV::cpu::scf::internal
{

void HamiltonianBuilder::prepare(const internal::IntegralView& integrals, bool is_hf, xc::XCType xc_type,
                                 double hybrid_alpha_override, GridLevel grid_level, int n_radial, int n_angular,
                                 const MolecularGrid* fixed_grid, RI ri, AuxBasis aux_basis, Coulomb coulomb,
                                 int cfmm_order, double cfmm_threshold, double max_memory_mb, bool mpi, bool vv10)
{
    // New geometry: invalidate the AO-on-grid cache so the first KS step()
    // rebuilds Phi/dPhi against the grid built below.
    xc_basis_.built = false;
    is_hf_ = is_hf;
    xc_type_ = xc_type;
    exchange_ = is_hf ? xc::RshExchangeParams{1.0} : xc::rsh_exchange_params(xc_type);
    if (!is_hf && hybrid_alpha_override >= 0.0)
        exchange_.alpha = hybrid_alpha_override;
    mpi_ = mpi;
    nlc_.reset();
    exact_ = ExactJK{};
    exact_lr_ = ExactJK{};

    coulomb_ = coulomb;
    // Coulomb::RI with ri==None is treated as RI-J (member-driven seam).
    if (coulomb_ == Coulomb::RI && ri == RI::None)
        ri = RI::J;
    if (coulomb_ == Coulomb::CFMM && ri != RI::None)
    {
        throw std::runtime_error("HamiltonianBuilder: Coulomb::CFMM is mutually exclusive with "
                                 "RI::J/JK — pick one J route (CFMM multipole or density fitting).");
    }

    ri_ = ri;
    // RI-J fits only Coulomb. RI-JK also fits bare exchange, but neither
    // replaces the attenuated exchange of a range-separated functional.
    if (ri_ == RI::None && !is_hf)
    {
        // Keep screened KS Coulomb increments below the energy resolution.
        exact_.prepare(integrals, max_memory_mb, mpi, 0.0, 1e-16, exchange_.beta != 0.0);
    }
    else if (ri_ == RI::None || (ri_ == RI::J && exchange_.alpha > 0.0))
    {
        exact_.prepare(integrals, max_memory_mb, mpi);
    }
    if (exchange_.beta != 0.0)
        exact_lr_.prepare(integrals, max_memory_mb, mpi, exchange_.mu);
    if (ri_ != RI::None)
    {
        if (integrals.shells.empty())
        {
            throw std::runtime_error("HamiltonianBuilder: RI requested but the integral pack "
                                     "carries no shell workspace.");
        }
        const auto t_df = LogClock::now();
        df_ = std::make_unique<DensityFitting>(integrals.shells, integrals.atoms, aux_basis);
        ATV_INFO("[scf] density-fitting workspace built n_ao={} n_aux={} "
                 "ms={:.1f}",
                 df_->n_ao(), df_->n_aux(), elapsed_ms(t_df));
    }
    else
    {
        df_.reset();
    }

    if (coulomb_ == Coulomb::CFMM)
    {
        if (integrals.shells.empty())
        {
            throw std::runtime_error("HamiltonianBuilder: Coulomb::CFMM requested but the integral "
                                     "pack carries no shell workspace.");
        }
        const auto t_cfmm = LogClock::now();
        cfmm_ = std::make_unique<CfmmJ>(integrals.shells, cfmm_order, cfmm_threshold);
        cfmm_->prepare();
        ATV_INFO("[scf] CFMM-J workspace built n_ao={} n_dist={} order={} "
                 "thr={:.1e} ms={:.1f}",
                 integrals.shells.size(), cfmm_->n_distributions(), cfmm_order, cfmm_threshold, elapsed_ms(t_cfmm));
    }
    else
    {
        cfmm_.reset();
    }

    if (!is_hf && !integrals.atoms.empty())
    {
        if (fixed_grid != nullptr)
        {
            // Externally supplied grid: used by the fixed-grid FD KS
            // gradient oracle so the +/- displacements share one grid.
            grid_ = *fixed_grid;
            ATV_INFO("[scf] grid build skipped: using supplied fixed grid points={}", grid_.points.size());
        }
        else
        {
            const auto t_grid = LogClock::now();
            ATV_INFO("[scf] grid build start natm={} level={} radial={} angular={}", integrals.atoms.size(),
                     static_cast<int>(grid_level), n_radial, n_angular);
            const auto grid_atoms = integrals.elemental_atoms();
            grid_ =
                MolecularGrid(grid_atoms.data(), static_cast<int>(grid_atoms.size()), grid_level, n_radial, n_angular);
            ATV_INFO("[scf] grid build done points={} ms={:.1f}", grid_.points.size(), elapsed_ms(t_grid));
        }
        if (vv10)
        {
            nlc_ = std::make_shared<VV10>();
            nlc_->prepare(grid_.points.size(), integrals.n_ao_cart());
        }
    }
}

void HamiltonianBuilder::correct_coulomb(const IntegralView& integrals, const RealMatrix& total, RealMatrix& J) const
{
    if (!cfmm_ || cfmm_->far_pairs().empty())
        return;
    if (!integrals.spherical())
    {
        cfmm_->apply_far_correction(total, J);
        return;
    }
    const auto density = transform_ao_matrix(total, integrals.c2s);
    RealMatrix correction = xt::zeros<double>(density.shape());
    cfmm_->apply_far_correction(density, correction);
    J += transform_ao_matrix(correction, xt::transpose(integrals.c2s));
}

FockResult HamiltonianBuilder::step(const internal::IntegralView& integrals, bool restricted, const RealMatrix& P_alpha,
                                    const RealMatrix& P_beta, const ATV::electronic::XcFunctional* functional) const
{
    FockResult out;
    const RealMatrix& Hcore = integrals.Hcore;

    // Spherical-basis bridge: density fitting, CFMM and the XC grid work in
    // the Cartesian engine space (they walk pack.shells). Their densities are
    // converted to engine space and their operators sandwiched back with
    // `c2s`; the exact J/K engine takes and returns working-basis matrices.
    const bool sph = integrals.spherical();
    const auto& Csp = integrals.c2s;
    const auto to_eng = [&](const RealMatrix& M) { return sph ? transform_ao_matrix(M, Csp) : M; };
    const auto to_ao = [&](RealMatrix M) {
        if (sph)
            return transform_ao_matrix(M, xt::transpose(Csp));
        return M;
    };

    // Restricted convention: P_alpha is the FULL doubly occupied density
    // (P_beta aliased). Unrestricted: P_alpha and P_beta each carry one spin.
    const RealMatrix P_total = restricted ? P_alpha : RealMatrix(P_alpha + P_beta);

    const double alpha_hf = exchange_.alpha;
    const bool want_k = alpha_hf > static_cast<double>(0);
    const bool exact_j = ri_ == RI::None;
    const bool exact_k = want_k && ri_ != RI::JK;

    // ── One exact pass: J of the total density and every scaled exchange.
    // Restricted: K_s = (alpha/2) K[P_total] so F = H + J - K_s and
    // E_K = -1/2 Tr[P_total K_s]. Unrestricted: K_s = alpha K[P_sigma].
    RealMatrix J;
    RealMatrix K_alpha;
    RealMatrix K_beta;
    std::vector<JKRequest> requests;
    // Equal spin densities have identical exchange. Keep the original
    // alpha channel so its incremental history remains usable after a split.
    const bool shared_exchange = !mpi_ && !restricted && exact_k && P_alpha.shape() == P_beta.shape() &&
                                 std::equal(P_alpha.begin(), P_alpha.end(), P_beta.begin());
    if (restricted)
    {
        if (exact_j || exact_k)
            requests.push_back({&P_total, exact_j ? &J : nullptr, exact_k ? &K_alpha : nullptr, 0.5 * alpha_hf, 0});
    }
    else
    {
        if (exact_j)
            requests.push_back({&P_total, &J, nullptr, 1.0, 0});
        if (exact_k)
        {
            requests.push_back({&P_alpha, nullptr, &K_alpha, alpha_hf, 1});
            if (!shared_exchange)
                requests.push_back({&P_beta, nullptr, &K_beta, alpha_hf, 2});
        }
    }
    if (!requests.empty())
        exact_.step(requests);

    if (shared_exchange)
        K_beta = K_alpha;

    correct_coulomb(integrals, P_total, J);
    if (ri_ != RI::None)
    {
        const RealMatrix Pt_eng = to_eng(P_total);
        J = to_ao(df_->j_fitted(Pt_eng));
        if (want_k && !exact_k)
        {
            if (restricted)
            {
                K_alpha = 0.5 * alpha_hf * to_ao(df_->k_fitted_from_density(Pt_eng));
            }
            else
            {
                K_alpha = alpha_hf * to_ao(df_->k_fitted_from_density(to_eng(P_alpha)));
                K_beta = alpha_hf * to_ao(df_->k_fitted_from_density(to_eng(P_beta)));
            }
        }
    }

    out.J = J;
    out.F_alpha = Hcore + J;
    if (want_k)
    {
        if (restricted)
        {
            out.F_alpha -= K_alpha;
            out.E_exact_exchange = (-0.5) * xt::sum(P_total * K_alpha)();
        }
        else
        {
            out.F_beta = out.F_alpha - K_beta;
            out.F_alpha -= K_alpha;
            out.E_exact_exchange = (-0.5) * (xt::sum(P_alpha * K_alpha)() + xt::sum(P_beta * K_beta)());
        }
    }
    else if (!restricted)
    {
        out.F_beta = out.F_alpha;
    }
    if (exchange_.beta != 0.0)
        subtract_long_range_exchange_(restricted, P_total, P_alpha, P_beta, out);
    if (is_hf_)
    {
        // HF carries its exchange inside F; the energy reads it from F.
        out.E_exact_exchange = 0;
        if (restricted)
            out.F_beta = out.F_alpha;
        return out;
    }

    add_exchange_correlation_(integrals, restricted, P_alpha, P_beta, functional, out);
    return out;
}

void HamiltonianBuilder::subtract_long_range_exchange_(bool restricted, const RealMatrix& P_total,
                                                       const RealMatrix& P_alpha, const RealMatrix& P_beta,
                                                       FockResult& out) const
{
    // beta*K[erf(mu r)/r], with the spin conventions of step().
    RealMatrix Klr_alpha;
    RealMatrix Klr_beta;
    std::vector<JKRequest> lr;
    if (restricted)
    {
        lr.push_back({&P_total, nullptr, &Klr_alpha, 0.5 * exchange_.beta, 0});
    }
    else
    {
        lr.push_back({&P_alpha, nullptr, &Klr_alpha, exchange_.beta, 0});
        lr.push_back({&P_beta, nullptr, &Klr_beta, exchange_.beta, 1});
    }
    exact_lr_.step(lr);
    if (restricted)
    {
        out.F_alpha -= Klr_alpha;
        out.E_exact_exchange -= 0.5 * xt::sum(P_total * Klr_alpha)();
    }
    else
    {
        out.F_alpha -= Klr_alpha;
        out.F_beta -= Klr_beta;
        out.E_exact_exchange -= 0.5 * (xt::sum(P_alpha * Klr_alpha)() + xt::sum(P_beta * Klr_beta)());
    }
}

void HamiltonianBuilder::add_exchange_correlation_(const internal::IntegralView& integrals, bool restricted,
                                                   const RealMatrix& P_alpha, const RealMatrix& P_beta,
                                                   const ATV::electronic::XcFunctional* functional,
                                                   FockResult& out) const
{
    const bool sph = integrals.spherical();
    const auto& Csp = integrals.c2s;
    const auto to_eng = [&](const RealMatrix& M) { return sph ? transform_ao_matrix(M, Csp) : M; };
    const auto to_ao = [&](RealMatrix M) {
        if (sph)
            return transform_ao_matrix(M, xt::transpose(Csp));
        return M;
    };
    // ── Kohn-Sham exchange-correlation on the cached AO-on-grid basis.
    // Geometry-fixed AO-on-grid cache: build Phi/dPhi once per geometry
    // (first KS iteration, or when the LDA/GGA flavor changes) and reuse it
    // across all SCF iterations.
    std::optional<xc::BuiltinXc> builtin;
    if (!functional)
    {
        builtin.emplace(xc_type_);
        functional = &*builtin;
    }
    const bool needs_gradients = (static_cast<unsigned>(functional->ingredients()) & 6u) != 0;
    if (!xc_basis_.built || xc_basis_.gga != needs_gradients)
        xc_basis_.build(grid_, integrals.shells, integrals.n_ao_cart(), needs_gradients);
    const RealMatrix Pa_xc = restricted ? RealMatrix(0.5 * to_eng(P_alpha)) : to_eng(P_alpha);
    const RealMatrix Pb_xc = restricted ? Pa_xc : to_eng(P_beta);
    auto xc =
        evaluate_xc_batched(xc_basis_, grid_, Pa_xc, Pb_xc, *functional,
                            restricted ? ATV::electronic::XcSpin::Restricted : ATV::electronic::XcSpin::Collinear);
    if (nlc_)
    {
        RealMatrix potential = xt::zeros<double>(Pa_xc.shape());
        out.E_nlc = nlc_->add(xc_basis_, grid_, Pa_xc, Pb_xc, potential);
        xc.Vxc_alpha.plus_assign(potential);
        if (!restricted)
            xc.Vxc_beta.plus_assign(potential);
    }
    if (restricted)
    {
        out.F_alpha += to_ao(xc.Vxc_alpha);
        out.F_beta = out.F_alpha;
    }
    else
    {
        out.F_alpha += to_ao(xc.Vxc_alpha);
        out.F_beta += to_ao(xc.Vxc_beta);
    }
    out.E_xc_grid = xc.E_xc + out.E_nlc;
    out.int_n_alpha = xc.n_alpha_integrated;
    out.int_n_beta = xc.n_beta_integrated;
}

} // namespace ATV::cpu::scf::internal
