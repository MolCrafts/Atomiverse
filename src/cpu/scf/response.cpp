#include "atomiverse/cpu/units/frame.h"
/// @file cpu/scf/response.cpp
/// @brief CPHF nuclear Hessian and static polarizability. The kernels moved off
///        `RHF`; the algebra is unchanged.

#include "atomiverse/cpu/scf/response.h"
#include "internal/derivative_basis.h"

#include "atomiverse/cpu/scf/internal/x2c_hessian.h"
#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <xtensor-blas/xlinalg.hpp>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/internal/becke_grid.h"
#include "atomiverse/cpu/scf/internal/cphf_pack.h"
#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include "atomiverse/cpu/scf/internal/integral_derivatives.h"
#include "atomiverse/cpu/scf/internal/one_electron.h"
#include "atomiverse/cpu/scf/internal/orbital_hessian.h"
#include "atomiverse/cpu/scf/internal/stability.h"
#include "atomiverse/cpu/scf/internal/ucphf_pack.h"
#include "atomiverse/cpu/scf/internal/uhf_polarizability.h"
#include "atomiverse/cpu/scf/internal/uks_lsda_hessian.h"
#include "atomiverse/cpu/scf/methods.h"
#include "atomiverse/cpu/scf/nuclear_hessian.h"
#include "atomiverse/cpu/scf/post_hf.h"

namespace ATV::cpu::scf
{
namespace
{

MultipoleIntegrals field_moments(const internal::IntegralView& pack)
{
    // Length-gauge dipole about the center of nuclear charge — same origin
    // as ExternalField / MultipoleObserver (origin-free for neutral systems
    // only after response; keep the convention for charged systems).
    double origin[3] = {0.0, 0.0, 0.0};
    double zsum = 0.0;
    for (const auto& A : pack.atoms)
    {
        const auto z = static_cast<double>(A.Z);
        zsum += z;
        origin[0] += z * A.pos[0];
        origin[1] += z * A.pos[1];
        origin[2] += z * A.pos[2];
    }
    if (zsum == 0.0)
    {
        throw std::invalid_argument("Polarizability::run: total nuclear charge is zero — center of "
                                    "nuclear charge is undefined");
    }
    origin[0] /= zsum;
    origin[1] /= zsum;
    origin[2] /= zsum;

    return MultipoleIntegrals{pack.shells.data(), static_cast<int>(pack.shells.size()), origin};
}

} // namespace

template <typename Method>
Hessian<Method>::Hessian(Method& mf, bool grid_response) : mf_(&mf), grid_response_(grid_response)
{
    if (!grid_response && !std::is_same_v<Method, UKS>)
        throw std::invalid_argument("Fixed-grid Hessians require analytic UKS LSDA");
}

template <typename Method>
Polarizability<Method>::Polarizability(Method& mf) : mf_(&mf)
{
}

template <typename Method>
vib::HessianResult Hessian<Method>::run(Frame& frame, const SCFInitialGuess* guess)
{
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) { return run(native, guess); });
    Method& mf = *mf_;
    if (mf.density_fitting() != RI::None)
    {
        throw std::runtime_error("Hessian::run: the analytic Hessian is not wired for density "
                                 "fitting (RI) — derivative three-center integrals are a "
                                 "follow-up chain link; use set_density_fitting(RI::None)");
    }

    // Fresh SCF at this geometry (writes the eV energy to frame.meta).
    mf.calc_energy(frame, guess);

    const SlaterDeterminant& det = mf.determinant();
    const internal::IntegralView pack = mf.integral_view_();
    // Shared guard: non-convergence and ECP packs.
    check_hessian_preconditions("Hessian::run", mf.converged(), mf.stop_reason(), pack);

    // Dense working-dimension ERI (stability() precedent): reuse the
    // materialized tensor when the run kept one, else rebuild.
    xt::xtensor<double, 4> working;
    if (!pack.ERI.size())
        working = pack.eri_working();
    const auto& eri = pack.ERI.size() ? pack.ERI : working;

    // The shared kernel throws std::invalid_argument when
    // n_virt = 0 (no occ→virt response exists, e.g. He/STO-3G).
    const internal::OrbitalHessian oh{det, eri};

    // Skeleton first derivatives: dS plus the derivative Fock
    // F^{(x)} = dh_core + G^{(x)}[P].
    const IntegralDerivPack dpack{pack};
    const xt::xtensor<double, 2> P = det.density_total();
    std::optional<internal::X2cHessian> x2c;
    xt::xtensor<double, 4> dF;
    if (mf.x2c())
    {
        dF = internal::x2c_hcore_gradient(pack.S, pack.T, pack.V, pack.W, dpack.dS, dpack.dT, dpack.dV,
                                          pvp_nuclear_deriv(pack), internal::kLightSpeedAU, &x2c.emplace());
    }
    else
    {
        dF = dpack.dT + dpack.dV;
    }
    accumulate_two_electron_fock_derivative(dF, pack, P);

    // CPHF solve (3N right-hand sides) + Hessian assembly [Hartree/Bohr²].
    internal::CphfPack cphf{det, oh, pack, eri, dpack.dS, dF};
    cphf.solve();
    const xt::xtensor<double, 2> H_ha = cphf.hessian(x2c ? &*x2c : nullptr);

    // Frame/vib working units: eV/Å² (vib::HessianResult contract).
    const int natm = frame.nlocal();

    // ── Dipole derivatives (atomic polar tensor) for IR intensities ─────
    // ∂μ_a/∂R_{A,j} = −Tr[∂P/∂R_{A,j}·r_a] − Tr[P·∂r_a/∂R_{A,j}] + Z_A δ_{aj}
    // Reuses the CPHF density response ∂P/∂x (solved above); the dipole-
    // integral derivative ∂⟨μ|r_a|ν⟩/∂R is central-differenced (the dipole
    // matrix is a cheap 1e block — same semi-numerical pattern as the ECP
    // gradient). Contract in Cartesian space using the dual density map.
    xt::xtensor<double, 2> apt = xt::zeros<double>({3 * natm, 3});
    {
        const int n = pack.n_ao_cart();
        xt::xtensor<double, 2> pc;
        const auto& density = internal::cartesian_density(pack, P, pc);
        const double origin[3] = {0.0, 0.0, 0.0}; // origin-free for neutral dμ/dR
        const MultipoleIntegrals mp0{pack.shells.data(), n, origin};
        const double h = 1e-4; // Bohr
        for (int A = 0; A < natm; ++A)
        {
            for (int j = 0; j < 3; ++j)
            {
                const int x = 3 * A + j;
                const xt::xtensor<double, 2> dP = cphf.density_response(x);
                std::vector<native::Shell> shp = pack.shells;
                std::vector<native::Shell> shm = pack.shells;
                xt::xtensor<double, 2> dpc;
                const auto& response = internal::cartesian_density(pack, dP, dpc);
                for (int k = 0; k < n; ++k)
                {
                    if (pack.shell_atom[k] == A)
                    {
                        shp[k].center[j] += h;
                        shm[k].center[j] -= h;
                    }
                }
                const MultipoleIntegrals mpp{shp.data(), n, origin};
                const MultipoleIntegrals mpm{shm.data(), n, origin};
                for (int a = 0; a < 3; ++a)
                {
                    const xt::xtensor<double, 2> dr = (mpp.dipole(a) - mpm.dipole(a)) / (2.0 * h);
                    apt(x, a) = -xt::sum(response * mp0.dipole(a))() - xt::sum(density * dr)() +
                                (a == j ? pack.atoms[A].Z : 0.0);
                }
            }
        }
    }

    const double to_ev_ang2 = units::kHartreeInEv / (units::kBohrInAngstrom * units::kBohrInAngstrom);
    vib::HessianResult out;
    out.n_atoms = natm;
    out.hessian = H_ha * to_ev_ang2;
    out.dipole_derivatives = std::move(apt);
    return out;
}

template <typename Method>
xt::xtensor<double, 2> Polarizability<Method>::run() const
{
    const Method& mf = *mf_;
    if (!mf.has_result())
    {
        throw std::runtime_error("Polarizability::run: no SCF result — call "
                                 "calc_energy(frame) first");
    }

    const SlaterDeterminant& det = mf.determinant();
    const internal::IntegralView pack = mf.integral_view_();
    xt::xtensor<double, 4> working;
    if (!pack.ERI.size())
        working = pack.eri_working();
    const auto& eri = pack.ERI.size() ? pack.ERI : working;

    // Singlet (A+B) — throws std::invalid_argument when n_virt = 0.
    const internal::OrbitalHessian oh{det, eri};

    const RealMatrix& C = det.coefficients(SlaterDeterminant::Spin::alpha);
    const RealVector& f = det.occupations(SlaterDeterminant::Spin::alpha);
    const int n = static_cast<int>(C.shape()[0]);
    const int n_mo = static_cast<int>(C.shape()[1]);
    std::vector<int> occ;
    std::vector<int> virt;
    for (int p = 0; p < n_mo; ++p)
        (f(p) == 1.0 ? occ : virt).push_back(p);
    const int no = static_cast<int>(occ.size());
    const int nv = static_cast<int>(virt.size());
    if (no != oh.n_occ() || nv != oh.n_virt())
    {
        throw std::runtime_error("Polarizability::run: occ/virt split "
                                 "disagrees with OrbitalHessian");
    }

    RealMatrix Co = xt::zeros<double>({n, no});
    RealMatrix Cv = xt::zeros<double>({n, nv});
    for (int i = 0; i < no; ++i)
    {
        for (int mu = 0; mu < n; ++mu)
            Co(mu, i) = C(mu, occ[static_cast<std::size_t>(i)]);
    }
    for (int a = 0; a < nv; ++a)
    {
        for (int mu = 0; mu < n; ++mu)
            Cv(mu, a) = C(mu, virt[static_cast<std::size_t>(a)]);
    }

    const auto mi = field_moments(pack);
    const int nov = nv * no;
    // B^a_ai = ⟨a|r_a|i⟩ = (C_vᵀ r_a C_o)_ai  [Bohr]; matches ExternalField
    // ∂h/∂F_a (electron charge −1 a.u. → h += F · r).
    xt::xtensor<double, 2> B = xt::zeros<double>({3, nov});
    for (int axis = 0; axis < 3; ++axis)
    {
        xt::xtensor<double, 2> D = mi.dipole(axis);
        if (pack.spherical())
        {
            const auto& c2s = pack.c2s;
            D = xt::linalg::dot(xt::transpose(c2s), xt::xtensor<double, 2>(xt::linalg::dot(D, c2s)));
        }
        const RealMatrix r_vo = xt::linalg::dot(xt::transpose(Cv), xt::linalg::dot(D, Co));
        for (int a = 0; a < nv; ++a)
        {
            for (int i = 0; i < no; ++i)
                B(axis, a * no + i) = r_vo(a, i);
        }
    }

    // Solve ¹(A+B) U^b = −B^b for b = x,y,z (dense — nov is tiny for the
    // textbook cases that exercise this API; nuclear CPHF reuses CG for 3N).
    const RealMatrix Aplus = oh.dense_plus(internal::Channel::singlet);
    RealMatrix rhs = xt::zeros<double>({nov, 3});
    for (int b = 0; b < 3; ++b)
    {
        for (int p = 0; p < nov; ++p)
            rhs(p, b) = -B(b, p);
    }
    const auto checked_norm = [](const RealMatrix& m) {
        if (!xt::all(xt::isfinite(m)))
            throw std::runtime_error("Polarizability::run: nonfinite CPHF matrix");
        return xt::linalg::norm(m, xt::linalg::normorder::inf);
    };
    const double h_norm = checked_norm(Aplus);
    const double b_norm = checked_norm(rhs);
    const RealMatrix U = xt::linalg::solve(Aplus, rhs);
    const double scale = h_norm * checked_norm(U) + b_norm;
    const RealMatrix residual = xt::linalg::dot(Aplus, U) - rhs;
    // Cross multiplication also requires an exact zero residual at zero scale.
    if (!std::isfinite(scale) || checked_norm(residual) > 1e-11 * scale)
        throw std::runtime_error("Polarizability::run: excessive CPHF residual");

    // α_ab = −4 Σ_ai U^b_ai ⟨a|r_a|i⟩  [a.u.].
    xt::xtensor<double, 2> alpha = xt::zeros<double>({3, 3});
    for (int a = 0; a < 3; ++a)
    {
        for (int b = 0; b < 3; ++b)
        {
            double acc = 0.0;
            for (int p = 0; p < nov; ++p)
                acc += U(p, b) * B(a, p);
            alpha(a, b) = -4.0 * acc;
        }
    }
    if (!xt::all(xt::isfinite(alpha)))
        throw std::runtime_error("Polarizability::run: nonfinite response");
    // Check reciprocity on the raw tensor before removing roundoff.
    for (int a = 0; a < 3; ++a)
    {
        for (int b = 0; b < a; ++b)
        {
            if (std::abs(alpha(a, b) - alpha(b, a)) > 1e-10)
                throw std::runtime_error("Polarizability::run: asymmetric response");
            const double s = 0.5 * alpha(a, b) + 0.5 * alpha(b, a);
            alpha(a, b) = s;
            alpha(b, a) = s;
        }
    }
    return alpha;
}

template <>
xt::xtensor<double, 2> Polarizability<UHF>::run() const
{
    const UHF& mf = *mf_;
    if (!mf.has_result() || !mf.converged())
        throw std::runtime_error("Polarizability: converge UHF with calc_energy(frame) first");
    const auto pack = mf.integral_view_();
    if (mf.density_fitting() != RI::None || mf.coulomb() != Coulomb::Direct || mf.exact_exchange() ||
        mf.xc_functional() || mf.vv10())
        throw std::invalid_argument("Polarizability: use UHF with bare exact Coulomb and exchange");
    if (mf.x2c() || pack.has_ecp || pack.solvent_eps != 0 || !pack.embed_charges.empty() ||
        pack.external_field != std::array<double, 3>{})
        throw std::invalid_argument("Polarizability: use nonrelativistic all-electron UHF in field-free vacuum");
    if (mf.mom() != MomStyle::Off || mf.is_cpmd() || mf.is_xl_bomd())
    {
        throw std::invalid_argument(
            "Polarizability: run stationary Aufbau UHF without occupation locking or propagation");
    }

    internal::ExactJK local;
    const auto* jk = mf.post_hf_coulomb_cache_();
    if (!jk)
    {
        local.prepare(pack, mf.max_memory_mb());
        jk = &local;
    }
    return internal::UhfPolarizability(mf.determinant(), pack, *jk).solve(field_moments(pack));
}

namespace
{
/// Numerical-zero guard on the stability eigenvalues [Hartree].
constexpr double kStabilityZeroTol = 1e-8;
/// Rotation amplitude [rad] of the leading external-instability component.
constexpr double kRotationTheta = 0.3490658503988659;
} // namespace

template <typename Method>
Stability<Method>::Stability(const Method& mf) : mf_(&mf)
{
}

template <typename Method>
StabilityResult Stability<Method>::run() const
{
    const Method& mf = *mf_;
    if (!mf.has_result())
        throw std::runtime_error("Stability::run: no SCF result — call calc_energy(frame) first");

    const SlaterDeterminant& det = mf.determinant();
    const auto pack = mf.integral_view_();
    const auto no_ref = det.n_electrons(SlaterDeterminant::Spin::alpha);
    const auto nv_ref = det.occupations(SlaterDeterminant::Spin::alpha).size() - no_ref;
    StabilityResult out;
    internal::StabilityAnalysis::Root triplet;
    const auto solve = [&](const auto& analysis) {
        out.internal_eigenvalue = analysis.lowest_pair(internal::Channel::singlet).value;
        triplet = analysis.lowest_pair(internal::Channel::triplet);
    };
    if (no_ref * nv_ref > internal::StabilityAnalysis::default_dense_threshold)
    {
        internal::ExactJK local;
        const auto* jk = mf.post_hf_coulomb_cache_();
        if (!jk)
        {
            local.prepare(pack, mf.max_memory_mb());
            jk = &local;
        }
        solve(internal::StabilityResponse(det, *jk));
    }
    else
    {
        xt::xtensor<double, 4> working;
        if (pack.ERI.size() == 0)
            working = pack.eri_working();
        const auto& eri = pack.ERI.size() ? pack.ERI : working;
        const internal::OrbitalHessian hessian{det, eri};
        solve(internal::StabilityAnalysis(hessian));
    }
    out.external_eigenvalue = triplet.value;
    const auto& mode = triplet.vector;
    out.internal_stable = out.internal_eigenvalue >= -kStabilityZeroTol;
    out.external_stable = out.external_eigenvalue >= -kStabilityZeroTol;

    const RealMatrix& C = det.coefficients(SlaterDeterminant::Spin::alpha);
    out.rotated_C = C;
    if (out.external_stable)
        return out;

    const RealVector& f = det.occupations(SlaterDeterminant::Spin::alpha);
    const int n_mo = static_cast<int>(C.shape()[1]);
    std::vector<int> occ;
    std::vector<int> virt;
    for (int p = 0; p < n_mo; ++p)
        (f(p) > 0.0 ? occ : virt).push_back(p);
    const int no = static_cast<int>(occ.size());
    const int nv = static_cast<int>(virt.size());

    double x_max = 0.0;
    for (std::size_t k = 0; k < mode.size(); ++k)
        x_max = std::max(x_max, std::abs(mode(k)));
    const double scale = kRotationTheta / x_max;

    RealMatrix K = xt::zeros<double>({static_cast<std::size_t>(n_mo), static_cast<std::size_t>(n_mo)});
    for (int a = 0; a < nv; ++a)
    {
        for (int i = 0; i < no; ++i)
        {
            const double k_ai = scale * mode(a * no + i);
            K(virt[static_cast<std::size_t>(a)], occ[static_cast<std::size_t>(i)]) = k_ai;
            K(occ[static_cast<std::size_t>(i)], virt[static_cast<std::size_t>(a)]) = -k_ai;
        }
    }

    RealMatrix U = xt::eye<double>(static_cast<std::size_t>(n_mo));
    RealMatrix term = U;
    for (int k = 1; k <= 40; ++k)
    {
        term = xt::linalg::dot(term, K) / static_cast<double>(k);
        U = U + term;
        double t_max = 0.0;
        for (int r = 0; r < n_mo; ++r)
        {
            for (int c = 0; c < n_mo; ++c)
                t_max = std::max(t_max, std::abs(term(r, c)));
        }
        if (t_max < 1e-16)
            break;
    }
    out.rotated_C = xt::linalg::dot(C, U);
    return out;
}

template <>
vib::HessianResult Hessian<UHF>::run(Frame& frame, const SCFInitialGuess* guess)
{
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) { return run(native, guess); });
    UHF& mf = *mf_;
    if (mf.x2c())
    {
        throw std::runtime_error("Hessian::run: the analytic CPHF Hessian is not implemented for "
                                 "x2c=true (second derivatives of the one-electron X2C Hamiltonian). "
                                 "This path still differentiates T+V.");
    }
    if (mf.density_fitting() != RI::None)
    {
        throw std::runtime_error("Hessian::run: the analytic Hessian is not wired for density "
                                 "fitting (RI) — derivative three-center integrals are a "
                                 "follow-up chain link; use set_density_fitting(RI::None)");
    }

    // Fresh UHF, then UCPHF.
    mf.calc_energy(frame, guess);

    const SlaterDeterminant& det = mf.determinant();
    const internal::IntegralView pack = mf.integral_view_();
    check_hessian_preconditions("Hessian::run", mf.converged(), mf.stop_reason(), pack);

    using Spin = SlaterDeterminant::Spin;
    const RealMatrix Pa = det.density(Spin::alpha);
    const RealMatrix Pb = det.density(Spin::beta);

    const IntegralDerivPack dpack{pack};
    xt::xtensor<double, 4> dFa = dpack.dT + dpack.dV;
    xt::xtensor<double, 4> dFb = dpack.dT + dpack.dV;
    accumulate_two_electron_fock_derivative_uhf(dFa, dFb, pack, Pa, Pb);

    internal::ExactJK local;
    const auto* jk = mf.post_hf_coulomb_cache_();
    if (!jk)
    {
        local.prepare(pack, mf.max_memory_mb());
        jk = &local;
    }
    internal::UCphfPack cphf{det, pack, *jk, dpack.dS, dFa, dFb};
    cphf.solve();
    const xt::xtensor<double, 2> H_ha = cphf.hessian();

    const int natm = frame.nlocal();
    const double to_ev_ang2 = units::kHartreeInEv / (units::kBohrInAngstrom * units::kBohrInAngstrom);
    vib::HessianResult out;
    out.n_atoms = natm;
    out.hessian = H_ha * to_ev_ang2;
    return out;
}

namespace
{

void require_exact_eri(RI ri)
{
    if (ri != RI::None)
    {
        throw std::runtime_error("Hessian::run: the analytic Hessian is not wired for density "
                                 "fitting (RI) — use set_density_fitting(RI::None)");
    }
}

template <typename Method>
GradientResult forces_or_throw(Method& method, Frame& frame, const SCFInitialGuess* guess)
{
    const GradientResult g = method.calc_forces(frame, guess);
    if (!method.converged())
        throw std::runtime_error("Hessian::run: SCF failed on a displaced geometry");
    return g;
}

template <typename Method, typename Prepare, typename ForcesAt>
vib::HessianResult finite_difference_hessian(Method& mf, bool solvated, Frame& frame, const SCFInitialGuess* guess,
                                             Prepare prepare, ForcesAt forces_at)
{
    require_exact_eri(mf.density_fitting());
    if (solvated || mf.mom() != MomStyle::Off)
    {
        throw std::invalid_argument("Hessian::run: the finite-difference Hessian supports neither a continuum solvent "
                                    "nor a MOM reference");
    }
    if (mf.vv10())
        throw std::invalid_argument("Hessian::run: VV10 has no forces to differentiate");
    mf.calc_energy(frame, guess);
    if (!mf.converged())
    {
        throw std::runtime_error("Hessian::calc_energy: SCF did not converge — no reference "
                                 "wavefunction to differentiate (" +
                                 mf.stop_reason() + ")");
    }
    prepare();
    vib::HessianResult out = central_difference_nuclear_hessian(frame, forces_at);
    mf.calc_energy(frame, guess);
    return out;
}

} // namespace

template <>
vib::HessianResult Hessian<RKS>::run(Frame& frame, const SCFInitialGuess* guess)
{
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) { return run(native, guess); });
    RKS& mf = *mf_;
    // FD of analytic RKS forces. Full CPKS is not this path.
    return finite_difference_hessian(
        mf, mf.solvent_eps_ > 0, frame, guess, [] {},
        [&](Frame& f) -> GradientResult {
            RKS s(mf.basis(), mf.xc_functional(), mf.charge());
            s.copy_settings_(mf);
            return forces_or_throw(s, f, nullptr);
        });
}

template <>
vib::HessianResult Hessian<ROHF>::run(Frame& frame, const SCFInitialGuess* guess)
{
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) { return run(native, guess); });
    ROHF& mf = *mf_;
    // Differentiate analytic forces.
    return finite_difference_hessian(
        mf, mf.solvent_eps_ > 0, frame, guess, [] {},
        [&](Frame& f) -> GradientResult {
            ROHF s(mf.basis(), mf.n_alpha(), mf.n_beta(), mf.charge());
            s.copy_settings_(mf);
            return forces_or_throw(s, f, nullptr);
        });
}

template <>
vib::HessianResult Hessian<UKS>::run(Frame& frame, const SCFInitialGuess* guess)
{
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) { return run(native, guess); });
    UKS& mf = *mf_;
    if (mf.xc() == xc::XCType::LSDA && mf.exact_exchange().value_or(0.) == 0 && !mf.vv10() &&
        mf.density_fitting() == RI::None && mf.coulomb() == Coulomb::Direct &&
        angular_convention(mf.basis()) == basis_data::AngularConvention::Cartesian && !mf.x2c() && !mf.dispersion() &&
        mf.ecp().empty() && mf.ghost_atoms().empty() && mf.solvent_eps_ == 0 && mf.point_charges().empty() &&
        mf.external_field() == std::array<double, 3>{} && mf.mom() == MomStyle::Off && !mf.is_cpmd() &&
        !mf.is_xl_bomd())
    {
        mf.calc_energy(frame, guess);
        const auto pack = mf.integral_view_();
        check_hessian_preconditions("Hessian::run", mf.converged(), mf.stop_reason(), pack);
        internal::ExactJK local;
        const auto* jk = mf.post_hf_coulomb_cache_();
        if (!jk)
        {
            local.prepare(pack, mf.max_memory_mb());
            jk = &local;
        }
        const auto atoms = pack.elemental_atoms();
        const MolecularGrid grid(atoms.data(), frame.nlocal(), mf.grid_level(), mf.n_radial(), mf.n_angular());
        vib::HessianResult out;
        out.n_atoms = frame.nlocal();
        const internal::BeckeGrid becke(atoms.data(), frame.nlocal(), mf.grid_level());
        out.hessian = internal::uks_lsda_hessian(pack, *jk, mf.determinant(), grid, grid_response_ ? &becke : nullptr,
                                                 mf.max_memory_mb());
        out.hessian *= units::kHartreeInEv / (units::kBohrInAngstrom * units::kBohrInAngstrom);
        return out;
    }
    if (!grid_response_)
        throw std::invalid_argument("Fixed-grid Hessians require analytic UKS LSDA");
    SCFInitialGuess ref_guess;
    return finite_difference_hessian(
        mf, mf.solvent_eps_ > 0, frame, guess,
        [&] {
            using Spin = SlaterDeterminant::Spin;
            ref_guess.P_alpha = mf.determinant().density(Spin::alpha);
            ref_guess.P_beta = mf.determinant().density(Spin::beta);
            ref_guess.has_alpha = true;
            ref_guess.has_beta = true;
        },
        [&](Frame& f) -> GradientResult {
            UKS s(mf.basis(), mf.n_alpha(), mf.n_beta(), mf.xc_functional(), mf.charge());
            s.copy_settings_(mf);
            return forces_or_throw(s, f, &ref_guess);
        });
}

namespace
{
template <class Method>
void check_mp2_hessian(const MP2<Method>& mp, const Method& ref, bool solvated, bool periodic)
{
    if (solvated)
        throw std::invalid_argument("MP2 Hessian does not support continuum solvation");
    if (mp.frozen() != 0 || mp.os_scale() != 1 || mp.ss_scale() != 1 || ref.density_fitting() != RI::None ||
        ref.coulomb() != Coulomb::Direct ||
        angular_convention(ref.basis()) != basis_data::AngularConvention::Cartesian || periodic || ref.x2c() ||
        ref.dispersion() || !ref.ecp().empty() || !ref.ghost_atoms().empty() || !ref.point_charges().empty() ||
        ref.external_field() != std::array<double, 3>{} || ref.mom() != MomStyle::Off || ref.is_cpmd() ||
        ref.is_xl_bomd())
    {
        throw std::invalid_argument(std::string("MP2 Hessian requires molecular Cartesian ") +
                                    (std::is_same_v<Method, RHF> ? "RHF" : "UHF") +
                                    ", frozen=0, unscaled all-electron MP2 and no reference extensions");
    }
}
} // namespace

template <>
vib::HessianResult Hessian<MP2<RHF>>::run(Frame& frame, const SCFInitialGuess* guess)
{
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) { return run(native, guess); });
    const auto& ref = *mf_->mf_;
    check_mp2_hessian(*mf_, ref, ref.solvent_eps_ > 0.0, ref.periodic());
    mf_->calc_energy(frame, guess);
    return central_difference_nuclear_hessian(frame, [&](Frame& displaced) {
        RHF fresh(ref.basis(), ref.charge());
        fresh.copy_settings_(ref);
        return MP2<RHF>{fresh}.calc_forces(displaced, guess);
    });
}

template <>
vib::HessianResult Hessian<MP2<UHF>>::run(Frame& frame, const SCFInitialGuess* guess)
{
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) { return run(native, guess); });
    const auto& ref = *mf_->mf_;
    check_mp2_hessian(*mf_, ref, ref.solvent_eps_ > 0.0, false);
    mf_->calc_energy(frame, guess);

    // Both signs start on the same spin solution. Never replace the bound
    // determinant or the correlated energy with a displaced result.
    using Spin = SlaterDeterminant::Spin;
    SCFInitialGuess seed;
    seed.P_alpha = ref.determinant().density(Spin::alpha);
    seed.P_beta = ref.determinant().density(Spin::beta);
    seed.has_alpha = true;
    seed.has_beta = true;
    return central_difference_nuclear_hessian(frame, [&](Frame& displaced) {
        UHF fresh(ref.basis(), ref.n_alpha(), ref.n_beta(), ref.charge());
        fresh.copy_settings_(ref);
        return MP2<UHF>{fresh}.calc_forces(displaced, &seed);
    });
}

template class Hessian<MP2<UHF>>;
template class Hessian<MP2<RHF>>;
template class Hessian<RHF>;
template class Hessian<UHF>;
template class Hessian<RKS>;
template class Hessian<UKS>;
template class Hessian<ROHF>;
template class Stability<RHF>;
template class Polarizability<RHF>;
template Polarizability<UHF>::Polarizability(UHF&);

} // namespace ATV::cpu::scf
