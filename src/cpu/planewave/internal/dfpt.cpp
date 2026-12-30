/// @file cpu/planewave/internal/dfpt.cpp
/// @brief DFPT force constants of the plane-wave method at Γ and at any q.
///
/// Implements the dynamical-matrix assembly of
/// Baroni–de Gironcoli–Dal Corso–Giannozzi, Rev. Mod. Phys. 73, 515 (2001),
/// with ψ at k and Δψ at k + q:
///
///   C[Iα][Jβ] = C_ion (analytic Ewald Hessian)
///             + Σ_{k,i} w f ⟨ψ_i|∂²V_ext^{(I)}/∂R_α∂R_β|ψ_i⟩ δ_IJ
///             + Σ_{k,i} w f p ⟨Δψ_i^{(Jβ)}|∂V_ext^{(Iα)}|ψ_i⟩,
///
/// p = 2 at Γ, where Δψ also stands for its time-reversed partner and the
/// result is real, else 1. Δψ solves the self-consistent Sternheimer response
/// `P_c (H − ε_i) P_c |Δψ⟩ = −P_c (ΔV_bare + ΔV_H[Δn] + K_xc[Δn])|ψ_i⟩`
/// solved by conduction-space projected preconditioned CG. Pure LDA uses a
/// local \(f_{\mathrm{xc}}\) table; pure GGA applies \(K_{\mathrm{xc}}\) by
/// central FD of the same `XCBuilder::step` operator as the ground-state SCF.
///
/// Grid/sphere conventions deliberately mirror the ground-state SCF
/// (`density_builder` / `veff_builder` / `apply_hamiltonian`): every
/// multiplicative potential is restricted to the Γ density G-sphere before
/// being applied on the FFT grid, so the DFPT Hessian is the exact second
/// derivative of the *discretized* total energy the analytic forces
/// differentiate once (FD-vs-DFPT gate in `reg_dfpt-phonon-si`).

#include "atomiverse/cpu/planewave/internal/dfpt.h"
#include "atomiverse/cpu/planewave/internal/convergence.h"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/log.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/planewave/internal/davidson.h"
#include "atomiverse/cpu/planewave/internal/ewald.h"
#include "atomiverse/cpu/planewave/internal/ground_state.h"
#include "atomiverse/cpu/planewave/internal/metallic_response.h"
#include "atomiverse/cpu/planewave/internal/nc_potential.h"
#include "atomiverse/cpu/planewave/internal/projector_harmonics.h"
#include "atomiverse/cpu/planewave/internal/pw_setup.h"
#include "atomiverse/cpu/planewave/internal/pw_subspace.h"
#include "atomiverse/cpu/planewave/internal/response_mixer.h"
#include "atomiverse/cpu/planewave/internal/xc_builder.h"
#include "atomiverse/cpu/planewave/internal/xc_quadrature.h"
#include "atomiverse/cpu/planewave/rounded_units.h"
#include "atomiverse/cpu/xc/xc_functional.h"
#include "atomiverse/electronic/smearing.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace ATV::cpu::pw::internal
{

namespace
{

using Cx = std::complex<AccReal>;

// ── G-sphere ↔ full c2c FFT-grid staging (density_builder conventions) ──

void pad_sphere_to_grid(const PWWorkspace& ws, const GVectorList& gv, int ng, const Cx* f, fftw_complex* grid)
{
    const int nx = ws.fft_nx;
    const int ny = ws.fft_ny;
    const int nz = ws.fft_nz;
    const int nr = ws.nr;
    for (int i = 0; i < nr; ++i)
        grid[i][0] = grid[i][1] = 0;
    for (int ig = 0; ig < ng; ++ig)
    {
        const int ix = ((gv.h[ig] % nx) + nx) % nx;
        const int iy = ((gv.k[ig] % ny) + ny) % ny;
        const int iz = ((gv.l[ig] % nz) + nz) % nz;
        const int idx = ix + nx * (iy + ny * iz);
        if (idx >= 0 && idx < nr)
        {
            grid[idx][0] = f[ig].real();
            grid[idx][1] = f[ig].imag();
        }
    }
}

void extract_sphere_from_grid(const PWWorkspace& ws, const GVectorList& gv, int ng, const fftw_complex* grid, Cx* f)
{
    const int nx = ws.fft_nx;
    const int ny = ws.fft_ny;
    const int nz = ws.fft_nz;
    for (int ig = 0; ig < ng; ++ig)
    {
        const int ix = ((gv.h[ig] % nx) + nx) % nx;
        const int iy = ((gv.k[ig] % ny) + ny) % ny;
        const int iz = ((gv.l[ig] % nz) + nz) % nz;
        const int idx = ix + nx * (iy + ny * iz);
        f[ig] = Cx(static_cast<AccReal>(grid[idx][0]), static_cast<AccReal>(grid[idx][1]));
    }
}

/// A complex value as the field type of the assembly: its real part at q = 0,
/// the value itself at finite q.
template <class Scalar>
Scalar component(Cx z)
{
    if constexpr (std::is_same_v<Scalar, AccReal>)
    {
        return z.real();
    }
    else
    {
        return z;
    }
}
AccReal conjugate(AccReal x) { return x; }
Cx conjugate(Cx z) { return std::conj(z); }

/// Field f(r) = Σ_G f(G) e^{iGr} of density-sphere coefficients. A real field
/// drops the imaginary part, which is rounding noise for Hermitian
/// coefficients.
template <class Scalar>
void sphere_to_grid(const PWWorkspace& ws, const GVectorList& gv0, const Cx* fg, Scalar* fr, fftw_complex* work)
{
    pad_sphere_to_grid(ws, gv0, gv0.count(), fg, work);
    ws.fft->c2c_bwd(work);
    for (int i = 0; i < ws.nr; ++i)
        fr[i] = component<Scalar>(Cx(work[i][0], work[i][1]));
}

/// Density-sphere coefficients f(G) = (1/N) Σ_r f(r) e^{−iGr}.
template <class Scalar>
void grid_to_sphere(const PWWorkspace& ws, const GVectorList& gv0, const Scalar* fr, Cx* fg, fftw_complex* work)
{
    for (int i = 0; i < ws.nr; ++i)
    {
        work[i][0] = std::real(fr[i]);
        work[i][1] = std::imag(fr[i]);
    }
    ws.fft->c2c_fwd(work);
    extract_sphere_from_grid(ws, gv0, gv0.count(), work, fg);
    const AccReal inv_nr = static_cast<AccReal>(1) / static_cast<AccReal>(ws.nr);
    for (int ig = 0; ig < gv0.count(); ++ig)
        fg[ig] *= inv_nr;
}

std::complex<AccReal> im_l_factor(int l)
{
    const auto phase = minus_i_power(l); // (−i)^l, throws for l > 3
    return {phase.re, phase.im};
}

/// Per-(band, atom, projector, m) KB contraction bundle on the bound
/// k-sphere: c = ⟨β|ψ⟩, s_α = Σ q_α β*ψ (∂c/∂R_α = i s_α) and the six
/// second-moment sums t_αβ = Σ q_α q_β β*ψ (∂²c/∂R_α∂R_β = −t_αβ).
struct KbMoments
{
    Cx c;
    Cx s[3];
    Cx t[3][3];
};

/// Evaluate KB moments of `psi` for every (m) of one projector of one atom.
/// `want_t` skips the second moments when only c/s are needed.
void kb_moments(PWProjectorView ws, std::size_t ia, std::size_t ip, const Cx* psi, bool want_t,
                std::vector<KbMoments>& out)
{
    const auto& gv = ws.modes;
    const auto& proj = ws.projectors[ia][ip];
    const int l = proj.l;
    const int nm = n_m_for_l(l);
    const AccReal pref = static_cast<AccReal>(4.0 * M_PI) / std::sqrt(ws.volume);
    const auto im_l = im_l_factor(l);
    const AccReal ax = ws.positions[ia][0];
    const AccReal ay = ws.positions[ia][1];
    const AccReal az = ws.positions[ia][2];

    out.assign(static_cast<std::size_t>(nm), KbMoments{});
    std::vector<AccReal> ylm(static_cast<std::size_t>(nm));

    for (int ig = 0; ig < ws.modes.count(); ++ig)
    {
        const AccReal fl = proj.f_G[ig];
        if (fl == static_cast<AccReal>(0))
            continue;
        const AccReal qx = gv.g[ig][0] + gv.kvec[0];
        const AccReal qy = gv.g[ig][1] + gv.kvec[1];
        const AccReal qz = gv.g[ig][2] + gv.kvec[2];
        const AccReal qr = std::sqrt(qx * qx + qy * qy + qz * qz);
        const AccReal phase = qx * ax + qy * ay + qz * az;
        const AccReal cos_p = std::cos(phase);
        const AccReal sin_p = std::sin(phase);
        compute_ylm(qx, qy, qz, qr, l, ylm.data());
        const AccReal q[3] = {qx, qy, qz};

        for (int m = 0; m < nm; ++m)
        {
            const Cx beta = pref * im_l * ylm[static_cast<std::size_t>(m)] * fl * Cx(cos_p, -sin_p);
            const Cx bp = std::conj(beta) * psi[ig];
            auto& mo = out[static_cast<std::size_t>(m)];
            mo.c += bp;
            for (int a = 0; a < 3; ++a)
                mo.s[a] += q[a] * bp;
            if (want_t)
            {
                for (int a = 0; a < 3; ++a)
                {
                    for (int b = a; b < 3; ++b)
                        mo.t[a][b] += q[a] * q[b] * bp;
                }
            }
        }
    }
    if (want_t)
    {
        for (auto& mo : out)
        {
            for (int a = 0; a < 3; ++a)
            {
                for (int b = 0; b < a; ++b)
                    mo.t[a][b] = mo.t[b][a];
            }
        }
    }
}

/// Accumulate ∂V_nl^{(I,α)} ψ for atom `ia`, axis `alpha`, from a band on the
/// k sphere to the k + q sphere: Σ_{p,m} i D β(k+q+G) (s_α − (k+q+G)_α c), with
/// the moments c and s taken at k. The two spheres are one at q = 0.
void add_dnl_psi(PWProjectorView ws_k, PWProjectorView ws_kq, std::size_t ia, int alpha, const Cx* psi_k, Cx* out_kq)
{
    if (ws_k.projectors.empty() || ia >= ws_k.projectors.size())
        return;
    if (ws_kq.projectors.empty() || ia >= ws_kq.projectors.size())
        return;
    const auto& gv_kq = ws_kq.modes;
    const AccReal pref = static_cast<AccReal>(4.0 * M_PI) / std::sqrt(ws_kq.volume);
    const AccReal ax = ws_kq.positions[ia][0];
    const AccReal ay = ws_kq.positions[ia][1];
    const AccReal az = ws_kq.positions[ia][2];

    std::vector<KbMoments> mo;
    const std::size_t nproj = std::min(ws_k.projectors[ia].size(), ws_kq.projectors[ia].size());
    for (std::size_t ip = 0; ip < nproj; ++ip)
    {
        const auto& proj_k = ws_k.projectors[ia][ip];
        const auto& proj_kq = ws_kq.projectors[ia][ip];
        const AccReal D = proj_k.d;
        if (D == static_cast<AccReal>(0))
            continue;
        const int l = proj_k.l;
        const int nm = n_m_for_l(l);
        const auto im_l = im_l_factor(l);
        kb_moments(ws_k, ia, ip, psi_k, /*want_t=*/false, mo);

        std::vector<AccReal> ylm(static_cast<std::size_t>(nm));
        for (int ig = 0; ig < ws_kq.modes.count(); ++ig)
        {
            const AccReal fl = proj_kq.f_G[ig];
            if (fl == static_cast<AccReal>(0))
                continue;
            const AccReal qx = gv_kq.g[ig][0] + gv_kq.kvec[0];
            const AccReal qy = gv_kq.g[ig][1] + gv_kq.kvec[1];
            const AccReal qz = gv_kq.g[ig][2] + gv_kq.kvec[2];
            const AccReal qr = std::sqrt(qx * qx + qy * qy + qz * qz);
            const AccReal q[3] = {qx, qy, qz};
            const AccReal phase = qx * ax + qy * ay + qz * az;
            const AccReal cos_p = std::cos(phase);
            const AccReal sin_p = std::sin(phase);
            compute_ylm(qx, qy, qz, qr, l, ylm.data());
            for (int m = 0; m < nm; ++m)
            {
                const Cx beta = pref * im_l * ylm[static_cast<std::size_t>(m)] * fl * Cx(cos_p, -sin_p);
                const auto& mm = mo[static_cast<std::size_t>(m)];
                out_kq[ig] += Cx(0, 1) * D * beta * (mm.s[alpha] - q[alpha] * mm.c);
            }
        }
    }
}

AccReal lda_fxc_at(AccReal rho, cpu::xc::XCType xc)
{
    if (rho < static_cast<AccReal>(1e-10))
        return static_cast<AccReal>(0);
    const auto r = static_cast<double>(rho);
    const double h = std::max(1e-6 * r, 1e-12);
    const double vp = cpu::xc::evaluate_xc(xc, (r + h) / 2.0, (r + h) / 2.0).vrho_alpha;
    const double vm = cpu::xc::evaluate_xc(xc, (r - h) / 2.0, (r - h) / 2.0).vrho_alpha;
    return static_cast<AccReal>((vp - vm) / (2.0 * h));
}

/// Local collinear LSDA kernel ∂v_σ/∂n_σ' at one grid point: ↑↑, ↑↓, ↓↑, ↓↓.
std::array<AccReal, 4> lda_spin_fxc(AccReal rho_up, AccReal rho_dn, cpu::xc::XCType xc)
{
    const double ru = std::max(static_cast<double>(rho_up), 1e-14);
    const double rd = std::max(static_cast<double>(rho_dn), 1e-14);
    const double h = std::max(1e-6 * std::max(ru, rd), 1e-12);
    const auto vpu = cpu::xc::evaluate_xc(xc, ru + h, rd);
    const auto vmu = cpu::xc::evaluate_xc(xc, ru - h, rd);
    const auto vpd = cpu::xc::evaluate_xc(xc, ru, rd + h);
    const auto vmd = cpu::xc::evaluate_xc(xc, ru, rd - h);
    return {static_cast<AccReal>((vpu.vrho_alpha - vmu.vrho_alpha) / (2.0 * h)),
            static_cast<AccReal>((vpd.vrho_alpha - vmd.vrho_alpha) / (2.0 * h)),
            static_cast<AccReal>((vpu.vrho_beta - vmu.vrho_beta) / (2.0 * h)),
            static_cast<AccReal>((vpd.vrho_beta - vmd.vrho_beta) / (2.0 * h))};
}

/// Square matrix over Cartesian atomic coordinates 3·atom + axis, row-major.
template <class Scalar>
struct CoordinateMatrix
{
    explicit CoordinateMatrix(int dimension) : dim(dimension), values(static_cast<std::size_t>(dimension) * dimension)
    {
    }
    CoordinateMatrix(int dimension, std::vector<Scalar> rows) : dim(dimension), values(std::move(rows)) {}
    Scalar& operator()(int row, int column) { return values[static_cast<std::size_t>(row) * dim + column]; }

    int dim;
    std::vector<Scalar> values;
};

/// Hermitian projection C ← (C + C†)/2.
/// @return Largest |C − C†|/2 before it.
template <class Scalar>
AccReal symmetrize(CoordinateMatrix<Scalar>& C)
{
    AccReal asymmetry = 0;
    for (int i = 0; i < C.dim; ++i)
    {
        for (int j = i; j < C.dim; ++j)
        {
            const Scalar upper = C(i, j);
            const Scalar lower = conjugate(C(j, i));
            asymmetry = std::max(std::abs(upper - lower) * static_cast<AccReal>(0.5), asymmetry);
            const Scalar average = static_cast<AccReal>(0.5) * (upper + lower);
            C(i, j) = average;
            C(j, i) = conjugate(average);
        }
    }
    return asymmetry;
}

/// Cartesian wavevector [1/Bohr] of reciprocal-lattice coordinates.
Vec3 cartesian_q(const cpu::Box& box_bohr, const Vec3& q_frac)
{
    const auto recip = box_bohr.recip_cell();
    return {recip(0, 0) * q_frac[0] + recip(0, 1) * q_frac[1] + recip(0, 2) * q_frac[2],
            recip(1, 0) * q_frac[0] + recip(1, 1) * q_frac[1] + recip(1, 2) * q_frac[2],
            recip(2, 0) * q_frac[0] + recip(2, 1) * q_frac[1] + recip(2, 2) * q_frac[2]};
}

} // namespace

// ── Ewald force constants ────────────────────────────────────────────

namespace
{

/// Ions of one cell with the split Coulomb sum of the ground state [Bohr].
struct IonLattice
{
    IonLattice(const std::vector<Vec3>& pos_ang, const std::vector<AccReal>& ionic_charges, const cpu::Box& cell)
        : ewald(pos_ang, ionic_charges, cell), charges(ionic_charges)
    {
        box.set_cell(cell.cell() * static_cast<AccReal>(units::kAngstromInBohr));
    }

    [[nodiscard]] int count() const { return static_cast<int>(charges.size()); }
    [[nodiscard]] AccReal charge_product(int i, int j) const { return charges[i] * charges[j]; }
    [[nodiscard]] Vec3 separation(int i, int j) const { return ewald.positions_bohr()[i] - ewald.positions_bohr()[j]; }
    /// Images per direction that hold every pair inside the real-space cutoff.
    [[nodiscard]] int image_range() const
    {
        const auto narrowest = std::min({box.face_height(0), box.face_height(1), box.face_height(2)});
        return static_cast<int>(std::ceil(ewald.real_cutoff() / narrowest)) + 1;
    }
    /// Index range that holds every reciprocal vector up to a cutoff.
    [[nodiscard]] int reciprocal_range(AccReal cutoff) const
    {
        const auto widest = std::max({box.lengths()[0], box.lengths()[1], box.lengths()[2]});
        return static_cast<int>(cutoff * widest / (static_cast<AccReal>(2) * units::pi)) + 1;
    }

    EwaldSummation ewald;
    std::span<const AccReal> charges;
    cpu::Box box;
};

/// Cartesian second derivatives of erfc(αr)/r at separation @p d, or nothing
/// outside (0, r_cut).
std::optional<std::array<AccReal, 9>> screened_coulomb_curvature(const EwaldSummation& ewald, const Vec3& d)
{
    const AccReal r = d.norm();
    if (!(r > static_cast<AccReal>(0)) || r >= ewald.real_cutoff())
        return std::nullopt;
    const AccReal alpha = ewald.alpha();
    const AccReal two_alpha_over_sqrt_pi = static_cast<AccReal>(2) * alpha / std::sqrt(static_cast<AccReal>(units::pi));
    const AccReal inv_r = static_cast<AccReal>(1) / r;
    const AccReal inv_r2 = inv_r * inv_r;
    const AccReal erfc_ar = std::erfc(alpha * r);
    const AccReal gauss = std::exp(-alpha * alpha * r * r);
    const AccReal phi1 = -erfc_ar * inv_r2 - two_alpha_over_sqrt_pi * gauss * inv_r;
    const AccReal phi2 =
        static_cast<AccReal>(2) * erfc_ar * inv_r2 * inv_r +
        two_alpha_over_sqrt_pi * gauss * (static_cast<AccReal>(2) * inv_r2 + static_cast<AccReal>(2) * alpha * alpha);
    std::array<AccReal, 9> curvature{};
    for (int a = 0; a < 3; ++a)
    {
        for (int b = 0; b < 3; ++b)
        {
            const AccReal ra = d[a] * inv_r;
            const AccReal rb = d[b] * inv_r;
            const AccReal delta = a == b ? 1 : 0;
            curvature[3 * a + b] = phi2 * ra * rb + phi1 * inv_r * (delta - ra * rb);
        }
    }
    return curvature;
}

/// Pairs i < j in real space. The image L of atom i carries e^{−iq·L} between
/// the two atoms. The same-atom blocks do not depend on q.
template <class Scalar>
void add_real_space_pairs(CoordinateMatrix<Scalar>& C, const IonLattice& ions, const Vec3& q)
{
    for (int i = 0; i < ions.count(); ++i)
    {
        for (int j = i + 1; j < ions.count(); ++j)
        {
            const AccReal zz = ions.charge_product(i, j);
            for_each_image(ions.image_range(), [&](int h, int k, int l) {
                const Vec3 L = lattice_vector(ions.box.cell(), h, k, l);
                const auto curvature = screened_coulomb_curvature(ions.ewald, ions.separation(i, j) + L);
                if (!curvature)
                    return;
                const AccReal angle = -q.dot(L);
                const auto phase = component<Scalar>(Cx(std::cos(angle), std::sin(angle)));
                for (int ab = 0; ab < 9; ++ab)
                {
                    const int a = ab / 3;
                    const int b = ab % 3;
                    const AccReal val = zz * (*curvature)[ab];
                    C(3 * i + a, 3 * i + b) += val;
                    C(3 * j + a, 3 * j + b) += val;
                    C(3 * i + a, 3 * j + b) -= val * phase;
                    C(3 * j + a, 3 * i + b) -= val * conjugate(phase);
                }
            });
        }
    }
}

/// An atom and its own images: Σ_{L≠0} Φ(L)(e^{iq·L} − 1), zero at q = 0.
void add_real_space_self(CoordinateMatrix<Cx>& C, const IonLattice& ions, const Vec3& q)
{
    for (int i = 0; i < ions.count(); ++i)
    {
        const AccReal zz = ions.charge_product(i, i);
        for_each_image(ions.image_range(), [&](int h, int k, int l) {
            const Vec3 L = lattice_vector(ions.box.cell(), h, k, l);
            const auto curvature = screened_coulomb_curvature(ions.ewald, L);
            if (!curvature)
                return;
            const AccReal angle = q.dot(L);
            const Cx change = Cx(std::cos(angle), std::sin(angle)) - Cx(1, 0);
            for (int ab = 0; ab < 9; ++ab)
                C(3 * i + ab / 3, 3 * i + ab % 3) += zz * (*curvature)[ab] * change;
        });
    }
}

/// Reciprocal space over K = G + q ≠ 0 with |K| below the ionic cutoff:
/// (4π/Ω) e^{−K²/4α²}/K² Z_i Z_j K_a K_b e^{iK·(R_i−R_j)}. The same-atom blocks
/// follow from the acoustic sum rule.
template <class Scalar>
void add_reciprocal_space(CoordinateMatrix<Scalar>& C, const IonLattice& ions, const Vec3& q)
{
    const AccReal cutoff = ions.ewald.reciprocal_cutoff();
    const AccReal alpha = ions.ewald.alpha();
    const AccReal four_alpha2 = static_cast<AccReal>(4) * alpha * alpha;
    const AccReal scale = static_cast<AccReal>(4) * static_cast<AccReal>(units::pi) / ions.box.volume();
    const auto recip = ions.box.recip_cell();
    for_each_image(ions.reciprocal_range(cutoff + q.norm()), [&](int h, int k, int l) {
        const Vec3 K = lattice_vector(recip, h, k, l) + q;
        const AccReal k2 = K.norm_squared();
        if (k2 < static_cast<AccReal>(1e-16) || k2 > cutoff * cutoff)
            return;
        const AccReal coeff = scale * std::exp(-k2 / four_alpha2) / k2;
        for (int i = 0; i < ions.count(); ++i)
        {
            for (int j = i + 1; j < ions.count(); ++j)
            {
                const AccReal angle = K.dot(ions.separation(i, j));
                const Scalar fac =
                    coeff * ions.charge_product(i, j) * component<Scalar>(Cx(std::cos(angle), std::sin(angle)));
                for (int a = 0; a < 3; ++a)
                {
                    for (int b = 0; b < 3; ++b)
                    {
                        const Scalar val = fac * K[a] * K[b];
                        C(3 * i + a, 3 * j + b) += val;
                        C(3 * j + a, 3 * i + b) += conjugate(val);
                        C(3 * i + a, 3 * i + b) -= val;
                        C(3 * j + a, 3 * j + b) -= conjugate(val);
                    }
                }
            }
        }
    });
}

/// The lattice sums used primary-cell representatives. Restore the gauge of the
/// electronic perturbations e^{−i(G+q)·R} at the given positions:
/// C_ij(raw) = e^{iq·(T_i−T_j)} C_ij(primary).
void restore_atomic_gauge(CoordinateMatrix<Cx>& C, const IonLattice& ions, const std::vector<Vec3>& pos_ang,
                          const Vec3& q)
{
    const auto a2b = static_cast<AccReal>(units::kAngstromInBohr);
    std::vector<Cx> image_phase;
    for (int i = 0; i < ions.count(); ++i)
    {
        AccReal angle = 0;
        for (int d = 0; d < 3; ++d)
            angle += q[d] * (pos_ang[i][d] * a2b - ions.ewald.positions_bohr()[i][d]);
        image_phase.emplace_back(std::cos(angle), std::sin(angle));
    }
    for (int row = 0; row < C.dim; ++row)
    {
        for (int column = 0; column < C.dim; ++column)
            C(row, column) *= image_phase[row / 3] * std::conj(image_phase[column / 3]);
    }
}

} // namespace

std::vector<AccReal> ewald_dynamical_matrix(const std::vector<Vec3>& pos_ang, const std::vector<AccReal>& charges,
                                            const cpu::Box& cell)
{
    CoordinateMatrix<AccReal> C(3 * static_cast<int>(charges.size()));
    if (charges.empty())
        return C.values;
    const IonLattice ions(pos_ang, charges, cell);
    if (ions.box.volume() <= 0)
        return C.values;
    add_real_space_pairs(C, ions, Vec3::zeros());
    add_reciprocal_space(C, ions, Vec3::zeros());
    return C.values;
}

std::vector<std::complex<AccReal>> ewald_dynamical_matrix_q(const std::vector<Vec3>& pos_ang,
                                                            const std::vector<AccReal>& charges, const cpu::Box& cell,
                                                            const Vec3& q_frac)
{
    for (int d = 0; d < 3; ++d)
    {
        if (!std::isfinite(q_frac[d]))
            throw std::invalid_argument("Ewald Hessian: q must be finite");
    }
    // Γ uses the identical accumulation and needs no second Ewald assembly.
    if (std::abs(q_frac[0]) < static_cast<AccReal>(1e-14) && std::abs(q_frac[1]) < static_cast<AccReal>(1e-14) &&
        std::abs(q_frac[2]) < static_cast<AccReal>(1e-14))
    {
        const auto gamma = ewald_dynamical_matrix(pos_ang, charges, cell);
        return {gamma.begin(), gamma.end()};
    }
    CoordinateMatrix<Cx> C(3 * static_cast<int>(charges.size()));
    if (charges.empty())
        return C.values;
    const IonLattice ions(pos_ang, charges, cell);
    if (ions.box.volume() <= 0)
        return C.values;
    const Vec3 q = cartesian_q(ions.box, q_frac);
    add_real_space_pairs(C, ions, q);
    add_real_space_self(C, ions, q);
    add_reciprocal_space(C, ions, q);
    restore_atomic_gauge(C, ions, pos_ang, q);
    symmetrize(C);
    return C.values;
}

std::vector<std::vector<int>> gamma_translations(const cpu::Box& box_bohr, const PWIons& ions, const GVectorList& modes,
                                                 bool gga, std::span<const Cx> density, AccReal tol)
{
    const int atoms = static_cast<int>(ions.positions.size());
    std::vector<Vec3> sites;
    sites.reserve(ions.positions.size());
    for (const auto& position : ions.positions)
        sites.push_back(box_bohr.to_fractional(position));

    // A translation must send site 0 to a site of the same species. Test
    // fractional coordinates modulo lattice vectors, including tilted cells.
    constexpr AccReal roundoff = 64 * std::numeric_limits<AccReal>::epsilon();
    const auto integral = [](AccReal x) { return std::abs(x - std::round(x)) <= roundoff; };
    const std::array grid{modes.nx, modes.ny, modes.nz};
    std::vector<std::vector<int>> translations;
    for (int target = 1; target < atoms; ++target)
    {
        if (ions.atom_species[target] != ions.atom_species[0])
            continue;
        const Vec3 shift = sites[target] - sites[0];
        bool compatible = true;
        for (int d = 0; d < 3; ++d)
        {
            const int n = grid[d];
            compatible =
                compatible && integral(shift[d] * n) && integral(shift[d] * xc_quadrature_dimension(n, gga, modes));
        }
        if (!compatible)
            continue;

        std::vector<int> permutation;
        std::vector<bool> used(sites.size());
        for (int i = 0; i < atoms; ++i)
        {
            const Vec3 moved = sites[i] + shift;
            for (int j = 0; j < atoms; ++j)
            {
                if (used[j] || ions.atom_species[j] != ions.atom_species[i])
                    continue;
                const Vec3 delta = moved - sites[j];
                if (integral(delta[0]) && integral(delta[1]) && integral(delta[2]))
                {
                    permutation.push_back(j);
                    used[j] = true;
                    break;
                }
            }
            if (static_cast<int>(permutation.size()) <= i)
                break;
        }
        if (permutation.size() != sites.size())
            continue;

        // A symmetry-broken SCF solution need not follow the ions. Test
        // ||T rho - rho||_2 in the same Fourier norm as SCF convergence.
        AccReal error2 = 0;
        for (int ig = 0; ig < modes.count(); ++ig)
        {
            const auto phase = modes.h[ig] * shift[0] + modes.k[ig] * shift[1] + modes.l[ig] * shift[2];
            const auto difference = 2 * std::sin(units::pi * phase);
            error2 += difference * difference * std::norm(density[ig]);
        }
        if (error2 <= tol * tol)
            translations.push_back(std::move(permutation));
    }
    return translations;
}

// ── Sternheimer conduction-space CG ─────────────────────────────────

int sternheimer_cg(const PWWorkspace& ws, const Cx* occ_wfc, int n_occ, AccReal eps, const Cx* rhs, Cx* x, AccReal tol,
                   int max_iter, fftw_complex* work_buf)
{
    const int ng = ws.n_g;

    // Project x -= U(U†x) with the band-major frozen orbitals.
    std::vector<Cx> overlap(static_cast<std::size_t>(n_occ));
    const auto project = [&](Cx* vector) {
        if (n_occ == 0)
            return;
        constexpr int column = 1;
        constexpr double one[] = {1, 0};
        constexpr double zero[] = {0, 0};
        constexpr double minus[] = {-1, 0};
        const auto* u = reinterpret_cast<const double*>(occ_wfc);
        auto* v = reinterpret_cast<double*>(vector);
        auto* weights = reinterpret_cast<double*>(overlap.data());
        zgemm_("C", "N", &n_occ, &column, &ng, one, u, &ng, v, &ng, zero, weights, &n_occ);
        zgemm_("N", "N", &ng, &column, &n_occ, minus, u, &ng, weights, &n_occ, one, v, &ng);
    };
    // p lies in the complement, so p†QAp = p†Ap. Project the updated
    // residual once instead of projecting both Ap and the residual.
    auto apply_A = [&](const Cx* in, Cx* out) {
        pw_apply_h(ws, in, out, work_buf);
        for (int ig = 0; ig < ng; ++ig)
            out[ig] -= eps * in[ig];
    };
    auto precond = [&](const Cx* r, Cx* z) {
        for (int ig = 0; ig < ng; ++ig)
        {
            AccReal denom = ws.gvec->ekin[ig] - eps;
            denom = std::max(denom, static_cast<AccReal>(0.35));
            z[ig] = r[ig] / denom;
        }
        project(z);
    };
    auto dot_re = [&](const Cx* a, const Cx* b) {
        AccReal s = 0;
        for (int ig = 0; ig < ng; ++ig)
            s += (std::conj(a[ig]) * b[ig]).real();
        return s;
    };

    std::vector<Cx> b(static_cast<std::size_t>(ng));
    std::copy(rhs, rhs + ng, b.begin());
    // For a nearly in-band perturbation the first projection leaves
    // O(epsilon * ||rhs||) in the null space. Reproject so the error
    // scales with ||Q rhs||, the norm in the relative stopping test.
    project(b.data());
    project(b.data());
    project(x);

    const AccReal b_norm = std::sqrt(std::max(dot_re(b.data(), b.data()), static_cast<AccReal>(0)));
    if (b_norm < static_cast<AccReal>(1e-300))
    {
        std::fill(x, x + ng, Cx(0, 0));
        return 0;
    }
    const AccReal stop = tol * b_norm;

    std::vector<Cx> r(static_cast<std::size_t>(ng));
    std::vector<Cx> z(static_cast<std::size_t>(ng));
    std::vector<Cx> p(static_cast<std::size_t>(ng));
    std::vector<Cx> Ap(static_cast<std::size_t>(ng));

    apply_A(x, Ap.data());
    for (int ig = 0; ig < ng; ++ig)
        r[static_cast<std::size_t>(ig)] = b[static_cast<std::size_t>(ig)] - Ap[static_cast<std::size_t>(ig)];
    // The warm start can likewise leave a null-space residual.
    project(r.data());
    if (std::sqrt(std::max(dot_re(r.data(), r.data()), static_cast<AccReal>(0))) <= stop)
        return 0; // The projected initial guess already satisfies this solve.
    precond(r.data(), z.data());
    p = z;
    AccReal rz = dot_re(r.data(), z.data());

    for (int it = 1; it <= max_iter; ++it)
    {
        apply_A(p.data(), Ap.data());
        const AccReal pAp = dot_re(p.data(), Ap.data());
        if (!(pAp > static_cast<AccReal>(0)))
        {
            ATV_WARN("[pw][dfpt] sternheimer CG lost positive-definiteness "
                     "(pAp={}); returning current iterate",
                     pAp);
            return max_iter + 1;
        }
        const AccReal a = rz / pAp;
        for (int ig = 0; ig < ng; ++ig)
        {
            x[ig] += a * p[static_cast<std::size_t>(ig)];
            r[static_cast<std::size_t>(ig)] -= a * Ap[static_cast<std::size_t>(ig)];
        }
        // Only the conduction component is a residual of Q(H - ε)Q.
        // Roundoff in the discarded component must not drive the next step.
        project(r.data());
        const AccReal r_norm = std::sqrt(std::max(dot_re(r.data(), r.data()), static_cast<AccReal>(0)));
        if (r_norm <= stop)
        {
            project(x);
            return it;
        }
        precond(r.data(), z.data());
        const AccReal rz_new = dot_re(r.data(), z.data());
        const AccReal beta = rz_new / rz;
        rz = rz_new;
        for (int ig = 0; ig < ng; ++ig)
            p[static_cast<std::size_t>(ig)] = z[static_cast<std::size_t>(ig)] + beta * p[static_cast<std::size_t>(ig)];
    }
    project(x);
    return max_iter + 1;
}

// ── Response assembly ────────────────────────────────────────────────

namespace
{

/// Pure semi-local XC only (LSDA + pure GGA). Hybrids need an exact-exchange
/// response.
bool dfpt_xc_supported(cpu::xc::XCType xc) { return cpu::xc::hybrid_exchange_fraction(xc) == 0.0; }

/// Refuse partially filled bands, which respond through transitions between
/// them. Only the restricted Γ assembly has that term (`MetallicResponse`).
void require_whole_occupations(std::span<const AccReal> occ, AccReal full)
{
    for (const auto f : occ)
    {
        if (std::abs(f) > 1e-6 * full && std::abs(f - full) > 1e-6 * full)
        {
            throw std::invalid_argument("DFPT: a band is partially filled. This is supported for "
                                        "spin_polarized = false at Gamma or at a q that fits a "
                                        "supercell of at most 8 cells. Otherwise lower degauss until "
                                        "every band is full or empty");
        }
    }
}

/// How many bands one spin channel needs, and how many of them fixed
/// occupations fill.
struct BandCount
{
    int electrons;
    int bands;
    std::array<int, 2> filled;
};

BandCount count_bands(const cpu::Frame& frame, const PW& method, const char* where)
{
    const int electrons = internal::assign_nc_species(frame, method.potentials()).n_elec;
    const bool smeared = method.smearing() != ATV::electronic::Smearing::none;
    const int with_empty = std::max((electrons + 1) / 2, 1) + method.extra_bands();
    if (method.spin_polarized())
    {
        const auto filled = collinear_occupations(electrons, method.multiplicity(), where);
        const int bands = std::max({filled[0], filled[1], 1});
        return {electrons, smeared ? std::max(with_empty, bands) : bands, filled};
    }
    if (smeared)
        return {electrons, with_empty, {}};
    if (electrons % 2 != 0)
        throw std::invalid_argument(std::string(where) + ": odd electron count needs spin/smearing");
    const int bands = std::max(electrons / 2, 1);
    return {electrons, bands, {bands, bands}};
}

/// Bands of one Bloch Hamiltonian in ascending energy, kept while the
/// workspace moves on to other k-points.
struct BandBlock
{
    std::vector<Cx> wfc;      ///< Coefficients, n_bands × ng, row-major.
    std::vector<AccReal> eps; ///< Eigenvalues [Ha].
    std::vector<AccReal> occ; ///< Electrons per band; signed for Methfessel–Paxton.
    int ng = 0;

    [[nodiscard]] int count() const { return static_cast<int>(eps.size()); }
    [[nodiscard]] const Cx* band(int b) const { return wfc.data() + static_cast<std::ptrdiff_t>(b) * ng; }
    /// Filled bands when every band is full or empty: the lowest ones.
    [[nodiscard]] int filled() const
    {
        return static_cast<int>(std::ranges::count_if(occ, [](AccReal f) { return f >= static_cast<AccReal>(0.5); }));
    }
};

/// Diagonalize the frozen Hamiltonian of @p ws at one k-point.
BandBlock solve_bands(DavidsonSolver& davidson, PWWorkspace& ws, PWKPointView point, int n_bands)
{
    ws.bind(point);
    // A matching column length need not mean the same k or reciprocal basis.
    ws.wfc.resize({static_cast<std::size_t>(0)});
    davidson.solve_frozen(ws);
    BandBlock block;
    block.ng = ws.n_g;
    block.eps.assign(ws.eigenvalues.begin(), ws.eigenvalues.begin() + n_bands);
    block.wfc.reserve(static_cast<std::size_t>(n_bands) * ws.n_g);
    for (int b = 0; b < n_bands; ++b)
    {
        for (int ig = 0; ig < ws.n_g; ++ig)
            block.wfc.push_back(ws.wfc(b, ig));
    }
    return block;
}

/// Fixed or smeared occupations of all blocks of one calculation.
class Filling
{
  public:
    explicit Filling(const PW& method)
        : kind_(method.smearing()),
          width_(static_cast<AccReal>(method.degauss()) * static_cast<AccReal>(rounded_units::rydberg_to_hartree)),
          order_(method.mp_order()), full_(method.spin_polarized() ? 1 : 2)
    {
    }
    [[nodiscard]] bool smeared() const { return kind_ != ATV::electronic::Smearing::none; }
    /// Electrons in a full band: 2 restricted, 1 per spin channel.
    [[nodiscard]] AccReal full() const { return full_; }

    /// Fermi level shared by all blocks, ordered by spin channel, then k-point.
    void find_level(std::span<const BandBlock> blocks, std::span<const AccReal> k_weights, int electrons)
    {
        std::vector<AccReal> energies;
        std::vector<AccReal> weights;
        for (std::size_t i = 0; i < blocks.size(); ++i)
        {
            energies.insert(energies.end(), blocks[i].eps.begin(), blocks[i].eps.end());
            weights.insert(weights.end(), blocks[i].eps.size(), k_weights[i % k_weights.size()]);
        }
        mu_ = find_fermi_level(energies, weights, static_cast<AccReal>(electrons), width_, kind_, order_, full_);
    }
    /// Occupy a block at the shared level, or its lowest @p filled bands.
    void fill(BandBlock& block, int filled) const
    {
        for (int b = 0; b < block.count(); ++b)
        {
            const AccReal share =
                smeared() ? smear_f_spinor(block.eps[b], mu_, width_, kind_, order_) : static_cast<AccReal>(b < filled);
            block.occ.push_back(full_ * share);
        }
    }
    /// Response of the partially filled bands of one block.
    [[nodiscard]] MetallicResponse metallic_response(const BandBlock& block) const
    {
        return {block.eps, block.occ, mu_, width_, kind_, order_};
    }

  private:
    ATV::electronic::Smearing kind_;
    AccReal width_; // [Ha]
    int order_;
    AccReal full_;
    AccReal mu_ = 0; // [Ha]
};

/// Exchange-correlation response kernel K_xc of the ground-state density:
/// one channel for the total density, or two for α and β.
///
/// LDA uses a local table. GGA takes the central difference of the discrete
/// ground-state potential of `XCBuilder`, gradients included.
class XcKernel
{
  public:
    XcKernel(const PWWorkspace& ws, const GVectorList& gv0, cpu::xc::XCType functional, int channels)
        : functional_(functional), channels_(channels), density_(channels)
    {
        for (int s = 0; s < channels; ++s)
        {
            const auto& rho = channels == 1 ? ws.rho_G : ws.rho_spin_G[s];
            density_[s].assign(rho.begin(), rho.begin() + gv0.count());
        }
        if (!cpu::xc::is_gga(functional))
            tabulate_(ws, gv0);
    }

    /// Set @p dv to K_xc[Δn] of every channel. The caller owns @p builder,
    /// which GGA needs prepared, and the scratch.
    template <class Scalar>
    void apply(XCBuilder& builder, const PWWorkspace& ws, const GVectorList& gv0,
               std::span<const std::vector<Scalar>> dn, std::span<std::vector<Scalar>> dv, std::vector<Cx>& dn_g,
               fftw_complex* work) const
    {
        if (!table_.empty())
        {
            for (int s = 0; s < channels_; ++s)
            {
                for (std::size_t i = 0; i < dn[s].size(); ++i)
                {
                    dv[s][i] = channels_ == 1 ? table_[0][i] * dn[0][i]
                                              : table_[2 * static_cast<std::size_t>(s)][i] * dn[0][i] +
                                                    table_[2 * static_cast<std::size_t>(s) + 1][i] * dn[1][i];
                }
                grid_to_sphere(ws, gv0, dv[s].data(), dn_g.data(), work);
                sphere_to_grid(ws, gv0, dn_g.data(), dv[s].data(), work);
            }
        }
        else if constexpr (std::is_same_v<Scalar, AccReal>)
        {
            differentiate_(builder, ws, gv0, dn, dv, work);
        }
        else
        {
            // The kernel is real: the two parts respond separately.
            std::vector<std::vector<AccReal>> part(dn.size(), std::vector<AccReal>(dn[0].size()));
            auto image = part;
            for (const bool imaginary : {false, true})
            {
                for (int s = 0; s < channels_; ++s)
                {
                    std::ranges::transform(dn[s], part[s].begin(),
                                           [&](Cx z) { return imaginary ? z.imag() : z.real(); });
                }
                differentiate_(builder, ws, gv0, part, image, work);
                for (int s = 0; s < channels_; ++s)
                {
                    for (std::size_t i = 0; i < dn[s].size(); ++i)
                        dv[s][i] = imaginary ? Cx(dv[s][i].real(), image[s][i]) : Cx(image[s][i], 0);
                }
            }
        }
    }

  private:
    void tabulate_(const PWWorkspace& ws, const GVectorList& gv0)
    {
        const auto nr = static_cast<std::size_t>(ws.nr);
        device::FftBuffer<fftw_complex> work(nr);
        std::vector<std::vector<AccReal>> rho(channels_, std::vector<AccReal>(nr));
        for (int s = 0; s < channels_; ++s)
        {
            sphere_to_grid(ws, gv0, density_[s].data(), rho[s].data(), work.data());
            for (auto& value : rho[s])
                value = std::max(value, static_cast<AccReal>(0));
        }
        table_.assign(static_cast<std::size_t>(channels_) * channels_, std::vector<AccReal>(nr));
        for (std::size_t i = 0; i < nr; ++i)
        {
            if (channels_ == 1)
            {
                table_[0][i] = lda_fxc_at(rho[0][i], functional_);
                continue;
            }
            const auto kernel = lda_spin_fxc(rho[0][i], rho[1][i], functional_);
            for (std::size_t c = 0; c < kernel.size(); ++c)
                table_[c][i] = kernel[c];
        }
    }

    /// Central difference of the potential along a real Δn. The step keeps the
    /// largest density change near 1e-5 e/Bohr³.
    void differentiate_(XCBuilder& builder, const PWWorkspace& ws, const GVectorList& gv0,
                        std::span<const std::vector<AccReal>> dn, std::span<std::vector<AccReal>> dv,
                        fftw_complex* work) const
    {
        std::vector<std::vector<Cx>> dn_g(dn.size(), std::vector<Cx>(static_cast<std::size_t>(gv0.count())));
        std::vector<XCBuilder::ResponseChannel> channels;
        AccReal largest = 0;
        for (std::size_t s = 0; s < dn.size(); ++s)
        {
            grid_to_sphere(ws, gv0, dn[s].data(), dn_g[s].data(), work);
            for (const auto value : dn[s])
                largest = std::max(largest, std::abs(value));
            channels.push_back({density_[s], dn_g[s], dv[s]});
        }
        auto step = static_cast<AccReal>(1e-3);
        if (largest > static_cast<AccReal>(1e-20))
            step = std::max(std::min(step, static_cast<AccReal>(1e-5) / largest), static_cast<AccReal>(1e-8));
        builder.response(ws, functional_, channels, step);
    }

    cpu::xc::XCType functional_;
    int channels_;
    std::vector<std::vector<Cx>> density_;    // ρ_σ(G)
    std::vector<std::vector<AccReal>> table_; // ∂v_σ/∂n_σ'(r) of LDA, row-major in (σ, σ'); empty for GGA
};

/// Density sphere with every vector shifted to G + q; Miller indices stay.
GVectorList shifted_sphere(const GVectorList& gv0, const Vec3& q)
{
    GVectorList out = gv0;
    for (auto& g : out.g)
        g = g + q;
    return out;
}

/// Bare local perturbations, one field per coordinate Iα [Ha/Bohr]:
/// ΔV(r) = Σ_G −i K_α v(K) e^{−iK·R_I} e^{iG·r} with K = G + q.
template <class Scalar>
std::vector<std::vector<Scalar>> bare_local_perturbations(const PWWorkspace& ws, const GVectorList& gv0,
                                                          const GVectorList& shifted, const PWIons& ions,
                                                          std::span<const std::vector<AccReal>> form_factors)
{
    device::FftBuffer<fftw_complex> work(static_cast<std::size_t>(ws.nr));
    std::vector<std::vector<Scalar>> out;
    std::vector<Cx> dv_g(static_cast<std::size_t>(gv0.count()));
    for (std::size_t ia = 0; ia < ions.atom_species.size(); ++ia)
    {
        const auto& v = form_factors[ions.atom_species[ia]];
        for (int axis = 0; axis < 3; ++axis)
        {
            for (int ig = 0; ig < gv0.count(); ++ig)
            {
                const AccReal phase = shifted.g[ig].dot(ws.atom_pos_bohr[ia]);
                dv_g[ig] = Cx(0, -1) * shifted.g[ig][axis] * v[ig] * Cx(std::cos(phase), -std::sin(phase));
            }
            sphere_to_grid(ws, gv0, dv_g.data(), out.emplace_back(static_cast<std::size_t>(ws.nr)).data(), work.data());
        }
    }
    return out;
}

/// Same-atom second derivative of the local potential in the ground-state
/// density: −Ω Σ_G K_a K_b ρ*(G) v(K) e^{−iK·R}.
template <class Scalar>
void add_local_curvature(CoordinateMatrix<Scalar>& C, const PWWorkspace& ws, const GVectorList& shifted,
                         const PWIons& ions, std::span<const std::vector<AccReal>> form_factors)
{
    for (std::size_t ia = 0; ia < ions.atom_species.size(); ++ia)
    {
        const auto& v = form_factors[ions.atom_species[ia]];
        const int first = 3 * static_cast<int>(ia);
        for (int ig = 0; ig < shifted.count(); ++ig)
        {
            const Vec3& K = shifted.g[ig];
            const AccReal phase = K.dot(ws.atom_pos_bohr[ia]);
            const auto term =
                component<Scalar>(std::conj(Cx(ws.rho_G[ig])) * (v[ig] * Cx(std::cos(phase), -std::sin(phase))));
            for (int a = 0; a < 3; ++a)
            {
                for (int b = 0; b < 3; ++b)
                    C(first + a, first + b) -= ws.omega * K[a] * K[b] * term;
            }
        }
    }
}

/// Same-atom second derivative of the projectors in one band.
template <class Scalar>
void add_nonlocal_curvature(CoordinateMatrix<Scalar>& C, const PWProjectorView& kb, const Cx* psi, AccReal weight)
{
    std::vector<KbMoments> moments;
    for (std::size_t ia = 0; ia < kb.projectors.size(); ++ia)
    {
        const int first = 3 * static_cast<int>(ia);
        for (std::size_t ip = 0; ip < kb.projectors[ia].size(); ++ip)
        {
            const AccReal coupling = kb.projectors[ia][ip].d;
            if (coupling == static_cast<AccReal>(0))
                continue;
            kb_moments(kb, ia, ip, psi, /*want_t=*/true, moments);
            for (const auto& m : moments)
            {
                for (int a = 0; a < 3; ++a)
                {
                    for (int b = 0; b < 3; ++b)
                    {
                        C(first + a, first + b) += weight * coupling *
                                                   (static_cast<AccReal>(-2) * (m.t[a][b] * std::conj(m.c)).real() +
                                                    static_cast<AccReal>(2) * (m.s[a] * std::conj(m.s[b])).real());
                    }
                }
            }
        }
    }
}

/// Column @p mu of the projector response of one band:
/// w ⟨Δψ^{(μ)}|∂V_nl^{(ν)}|ψ⟩ for every coordinate ν.
template <class Scalar>
void add_nonlocal_response(CoordinateMatrix<Scalar>& C, int mu, const PWProjectorView& kb, const PWProjectorView& kb_q,
                           const Cx* psi, const Cx* dpsi, AccReal weight)
{
    std::vector<KbMoments> moments;
    std::vector<KbMoments> response;
    for (std::size_t ia = 0; ia < std::min(kb.projectors.size(), kb_q.projectors.size()); ++ia)
    {
        const std::size_t n_proj = std::min(kb.projectors[ia].size(), kb_q.projectors[ia].size());
        for (std::size_t ip = 0; ip < n_proj; ++ip)
        {
            const AccReal coupling = kb.projectors[ia][ip].d;
            if (coupling == static_cast<AccReal>(0))
                continue;
            kb_moments(kb, ia, ip, psi, false, moments);
            kb_moments(kb_q, ia, ip, dpsi, false, response);
            for (std::size_t m = 0; m < moments.size(); ++m)
            {
                for (int b = 0; b < 3; ++b)
                {
                    // i D (conj(c_Δ) s_b − conj(s_Δb) c)
                    const Cx element =
                        Cx(0, 1) * coupling *
                        (std::conj(response[m].c) * moments[m].s[b] - std::conj(response[m].s[b]) * moments[m].c);
                    C(3 * static_cast<int>(ia) + b, mu) += weight * component<Scalar>(element);
                }
            }
        }
    }
}

/// The method on every point of its mesh. A perturbation of finite q
/// treats k and −k differently, so a folded mesh would lose half its response.
PW with_full_mesh(const PW& method)
{
    PW full = copy_pw_params(method);
    auto mesh = method.k_points();
    mesh.time_reversal = false;
    full.set_k_points(mesh);
    return full;
}

/// What all perturbations share: the ground state, its bands at k and k + q
/// and the bare perturbations. Read-only while they are solved. A real Scalar
/// is the assembly at Γ, where the bands at k serve both ends.
template <class Scalar>
class FrozenGroundState
{
    static constexpr bool at_gamma = std::is_same_v<Scalar, AccReal>;

  public:
    FrozenGroundState(const cpu::Frame& frame, const PW& method, const Vec3& q_frac, const char* where)
        : count(count_bands(frame, method, where)),
          ground(at_gamma ? solve_ground_state(frame, method) : solve_ground_state(frame, with_full_mesh(method))),
          channels(method.spin_polarized() ? 2 : 1), kernel(*ground.workspace, ground.setup->gv0, method.xc(), channels)
    {
        auto& ws = *ground.workspace;
        cpu::Box box;
        box.set_cell(frame.box.cell() * static_cast<AccReal>(units::kAngstromInBohr));
        const Vec3 q = cartesian_q(box, q_frac);
        if (at_gamma && channels == 1 && ground.scf.converged)
        {
            translations = gamma_translations(box, ground.setup->ions, modes(), cpu::xc::is_gga(method.xc()),
                                              ws.density().total, method.tol());
        }
        // Δψ at q = 0 also stands for its time-reversed partner. At finite q
        // the partner is the separate perturbation −q.
        partner = q.norm_squared() < static_cast<AccReal>(1e-20) ? 2 : 1;

        DavidsonSolver davidson{count.bands, final_band_solve_target(band_residual_target(method.tol())),
                                kFinalSolveSweeps, true};
        davidson.prepare(ws);
        Filling filling(method);
        bands = solve_mesh_(davidson, mesh());
        if (filling.smeared())
            filling.find_level(bands, mesh().kg.weights, count.electrons);
        const bool with_transitions = at_gamma && channels == 1 && filling.smeared();
        occupy_(bands, filling, !with_transitions);
        if (with_transitions)
        {
            for (const auto& block : bands)
                metallic.push_back(filling.metallic_response(block));
        }
        if constexpr (!at_gamma)
        {
            std::vector<Vec3> points;
            for (const auto& k : mesh().kg.kpoints)
                points.push_back(k + q_frac);
            shifted_mesh = make_pw_k_mesh(ground.setup->ions, frame.box, method.ecut_ry(), points);
            shifted_bands = solve_mesh_(davidson, shifted_mesh);
            occupy_(shifted_bands, filling, true);
        }

        ws.bind({modes()});
        shifted = shifted_sphere(modes(), q);
        form_factors = nc_vloc_to_gspace(ground.setup->ions.species, shifted, ws.omega);
        bare = bare_local_perturbations<Scalar>(ws, modes(), shifted, ground.setup->ions, form_factors);
    }

    [[nodiscard]] const GVectorList& modes() const { return ground.setup->gv0; }
    [[nodiscard]] const PWKMesh& mesh() const { return ground.setup->mesh; }
    /// Spheres, projectors and bands at k + q.
    [[nodiscard]] const PWKMesh& mesh_q() const { return at_gamma ? mesh() : shifted_mesh; }
    [[nodiscard]] const std::vector<BandBlock>& bands_q() const { return at_gamma ? bands : shifted_bands; }
    [[nodiscard]] std::size_t k_points() const { return mesh().kg.kpoints.size(); }
    [[nodiscard]] PWProjectorView projectors(const PWKMesh& at, std::size_t ik) const
    {
        const auto point = at.point(ik);
        return {point.modes, point.projectors, ground.workspace->atom_pos_bohr, ground.workspace->omega};
    }

    /// Second derivatives in the unperturbed density and bands.
    void add_curvature(CoordinateMatrix<Scalar>& C) const
    {
        add_local_curvature(C, *ground.workspace, shifted, ground.setup->ions, form_factors);
        for (std::size_t i = 0; i < bands.size(); ++i)
        {
            const auto ik = i % k_points();
            const int last = metallic.empty() ? bands[i].filled() : bands[i].count();
            for (int b = 0; b < last; ++b)
            {
                add_nonlocal_curvature(C, projectors(mesh(), ik), bands[i].band(b),
                                       mesh().kg.weights[ik] * bands[i].occ[b]);
            }
        }
    }

    BandCount count;
    GroundState ground;
    int channels; ///< Spin channels of the density.
    XcKernel kernel;
    AccReal partner = 1;
    std::vector<BandBlock> bands; ///< By spin channel, then k-point.
    /// Transitions between the bands of each block; empty unless a restricted
    /// calculation at Γ has smearing.
    std::vector<MetallicResponse> metallic;
    std::vector<std::vector<int>> translations;
    GVectorList shifted; ///< G + q on the density sphere.
    std::vector<std::vector<AccReal>> form_factors;
    std::vector<std::vector<Scalar>> bare;

    PWKMesh shifted_mesh; ///< Points k + q; empty at Γ, like `shifted_bands`.
    std::vector<BandBlock> shifted_bands;

  private:
    std::vector<BandBlock> solve_mesh_(DavidsonSolver& davidson, const PWKMesh& points)
    {
        auto& ws = *ground.workspace;
        std::vector<BandBlock> blocks;
        for (int s = 0; s < channels; ++s)
        {
            ws.V_eff_r = ground.v_eff_r[s];
            for (std::size_t ik = 0; ik < k_points(); ++ik)
                blocks.push_back(solve_bands(davidson, ws, points.point(ik), count.bands));
        }
        return blocks;
    }
    void occupy_(std::vector<BandBlock>& blocks, const Filling& filling, bool whole) const
    {
        for (std::size_t i = 0; i < blocks.size(); ++i)
        {
            filling.fill(blocks[i], count.filled[i / k_points()]);
            if (whole)
                require_whole_occupations(blocks[i].occ, filling.full());
        }
    }
};

/// Stopping rules of the response and of its inner linear solves.
struct ResponseLimits
{
    AccReal tol;
    int max_iter;
    AccReal cg_tol;
    int cg_max_iter;

    void check(const char* where) const
    {
        if (!(tol > 0) || !(cg_tol > 0) || max_iter < 1 || cg_max_iter < 1)
            throw std::invalid_argument(std::string(where) + ": invalid response/CG parameters");
    }
};

/// Self-consistent response to one coordinate at a time, with the scratch of
/// one worker.
template <class Scalar>
class PerturbationSolver
{
    using Fields = std::vector<std::vector<Scalar>>;

  public:
    /// @param ws Workspace of this worker on the frozen potential.
    PerturbationSolver(const FrozenGroundState<Scalar>& state, PWWorkspace& ws, const PW& method, ResponseLimits limits,
                       AccReal mix_beta)
        : state_(state), ws_(ws), limits_(limits), point_volume_(ws.omega / static_cast<AccReal>(ws.nr)),
          builder_(method.rounded_pw92()),
          mixer_(static_cast<std::size_t>(ws.nr), static_cast<std::size_t>(state.channels), mix_beta,
                 method.pulay_depth()),
          orbital_(static_cast<std::size_t>(ws.nr)), response_(static_cast<std::size_t>(ws.nr)),
          dn_(state.channels, std::vector<Scalar>(static_cast<std::size_t>(ws.nr))), dn_new_(dn_), dv_(dn_),
          dv_xc_(dn_), dv_hartree_(dn_[0]), dn_total_(dn_[0]), dn_g_(static_cast<std::size_t>(state.modes().count())),
          dpsi_(state.bands.size() * state.count.bands)
    {
        if (cpu::xc::is_gga(method.xc()))
            builder_.prepare(ws);
        if (!state.metallic.empty())
        {
            for (const auto& block : state.bands)
            {
                perturbed_.emplace_back(block.wfc.size());
                weighted_.emplace_back(block.wfc.size());
                overlaps_.emplace_back(static_cast<std::size_t>(block.count()) * block.count());
            }
        }
    }

    /// Solve coordinate @p mu.
    /// @return True when the density converged and, with smearing at Γ, every
    ///         linear solve too.
    bool solve(int mu)
    {
        reset_();
        bool complete = true;
        for (int iteration = 1; iteration <= limits_.max_iter; ++iteration)
        {
            screen_(mu);
            const int stalled = state_.metallic.empty() ? respond_(mu) : respond_with_transitions_(mu);
            ws_.bind({state_.modes()});
            if (stalled > 0)
            {
                ATV_WARN("[pw][dfpt] {} CG solves not converged (mu={} iter={})", stalled, mu, iteration);
                complete = complete && state_.metallic.empty();
            }
            const AccReal delta = std::sqrt(squared_change_() * point_volume_);
            if (delta < limits_.tol)
            {
                dn_ = dn_new_;
                ATV_DEBUG("[pw][dfpt] response mu={} converged iter={} delta={:.3e}", mu, iteration, delta);
                return complete;
            }
            mix_();
            update_induced_potential_();
        }
        ATV_WARN("[pw][dfpt] response mu={} not converged after {} iters", mu, limits_.max_iter);
        return false;
    }

    /// Add the response terms of the solved coordinate to column @p mu.
    void add_response(CoordinateMatrix<Scalar>& C, int mu)
    {
        sum_channels_();
        for (int nu = 0; nu < C.dim; ++nu)
        {
            Scalar sum = 0;
            for (std::size_t i = 0; i < dn_total_.size(); ++i)
                sum += dn_total_[i] * conjugate(state_.bare[nu][i]);
            C(nu, mu) += sum * point_volume_;
        }
        for (std::size_t i = 0; i < state_.bands.size(); ++i)
        {
            const auto& block = state_.bands[i];
            const auto ik = i % state_.k_points();
            const auto kb = state_.projectors(state_.mesh(), ik);
            const auto kb_q = state_.projectors(state_.mesh_q(), ik);
            const AccReal weight = state_.mesh().kg.weights[ik];
            if (!state_.metallic.empty())
            {
                for (int b = 0; b < block.count(); ++b)
                    add_nonlocal_response(C, mu, kb, kb_q, block.band(b), column_(weighted_[i], block, b), weight * 2);
                continue;
            }
            for (int b = 0; b < block.filled(); ++b)
            {
                add_nonlocal_response(C, mu, kb, kb_q, block.band(b), dpsi_[i * block.count() + b].data(),
                                      weight * block.occ[b] * state_.partner);
            }
        }
    }

  private:
    static Cx* column_(std::vector<Cx>& matrix, const BandBlock& block, int b)
    {
        return matrix.data() + static_cast<std::ptrdiff_t>(b) * block.ng;
    }

    void reset_()
    {
        mixer_.reset();
        for (auto* fields : {&dn_, &dv_xc_})
        {
            for (auto& field : *fields)
                std::ranges::fill(field, 0);
        }
        std::ranges::fill(dv_hartree_, 0);
        for (auto& x : dpsi_)
            x.clear();
    }

    /// ΔV = ΔV_bare + ΔV_H + ΔV_xc.
    void screen_(int mu)
    {
        const auto& bare = state_.bare[mu];
        for (int s = 0; s < state_.channels; ++s)
        {
            for (std::size_t i = 0; i < bare.size(); ++i)
            {
                // The Hartree and XC terms of a restricted response are one field.
                dv_[s][i] = state_.channels == 1 ? bare[i] + (dv_hartree_[i] + dv_xc_[s][i])
                                                 : bare[i] + dv_hartree_[i] + dv_xc_[s][i];
            }
        }
    }

    /// (ΔV_scr + ∂V_nl) ψ of a band at k on the sphere at k + q.
    void perturb_(std::size_t ik, const Cx* psi, const std::vector<Scalar>& dv, int mu, Cx* out)
    {
        const auto kb = state_.projectors(state_.mesh(), ik);
        const auto kb_q = state_.projectors(state_.mesh_q(), ik);
        auto* grid = orbital_.data();
        pad_sphere_to_grid(ws_, kb.modes, kb.modes.count(), psi, grid);
        ws_.fft->c2c_bwd(grid);
        for (int i = 0; i < ws_.nr; ++i)
        {
            const Cx value = dv[i] * Cx(grid[i][0], grid[i][1]);
            grid[i][0] = value.real();
            grid[i][1] = value.imag();
        }
        ws_.fft->c2c_fwd(grid);
        extract_sphere_from_grid(ws_, kb_q.modes, kb_q.modes.count(), grid, out);
        const AccReal inv_nr = static_cast<AccReal>(1) / static_cast<AccReal>(ws_.nr);
        for (int ig = 0; ig < kb_q.modes.count(); ++ig)
            out[ig] *= inv_nr;
        add_dnl_psi(kb, kb_q, static_cast<std::size_t>(mu / 3), mu % 3, psi, out);
    }

    /// Solve (H − ε) x = −P_c rhs at the bound point.
    /// @return 1 when the solve stopped early, else 0.
    int solve_band_(const BandBlock& bands_q, int projected, AccReal eps, std::vector<Cx>& rhs, std::vector<Cx>& x)
    {
        for (auto& value : rhs)
            value = -value;
        const int iterations = sternheimer_cg(ws_, bands_q.wfc.data(), projected, eps, rhs.data(), x.data(),
                                              limits_.cg_tol, limits_.cg_max_iter, response_.data());
        return iterations > limits_.cg_max_iter ? 1 : 0;
    }

    /// Δn(r) += w ψ*(r) Δψ(r).
    void add_density_(std::size_t ik, const Cx* psi, const Cx* dpsi, AccReal weight, std::vector<Scalar>& dn)
    {
        const auto& modes = state_.mesh().gv_k[ik];
        const auto& modes_q = state_.mesh_q().gv_k[ik];
        auto* orbital = orbital_.data();
        auto* response = response_.data();
        pad_sphere_to_grid(ws_, modes, modes.count(), psi, orbital);
        ws_.fft->c2c_bwd(orbital);
        pad_sphere_to_grid(ws_, modes_q, modes_q.count(), dpsi, response);
        ws_.fft->c2c_bwd(response);
        for (int i = 0; i < ws_.nr; ++i)
        {
            if constexpr (std::is_same_v<Scalar, AccReal>)
            {
                dn[i] += weight * (orbital[i][0] * response[i][0] + orbital[i][1] * response[i][1]);
            }
            else
            {
                dn[i] += weight * std::conj(Cx(orbital[i][0], orbital[i][1])) * Cx(response[i][0], response[i][1]);
            }
        }
    }

    /// Δψ and Δn of bands that are all full or empty.
    /// @return Linear solves that stopped early.
    int respond_(int mu)
    {
        int stalled = 0;
        for (std::size_t i = 0; i < state_.bands.size(); ++i)
        {
            const auto s = i / state_.k_points();
            const auto ik = i % state_.k_points();
            if (ik == 0)
            {
                ws_.V_eff_r = state_.ground.v_eff_r[s];
                std::ranges::fill(dn_new_[s], 0);
            }
            const auto& block = state_.bands[i];
            const auto& block_q = state_.bands_q()[i];
            std::vector<Cx> rhs(static_cast<std::size_t>(block_q.ng));
            ws_.bind(state_.mesh_q().point(ik));
            for (int b = 0; b < block.filled(); ++b)
            {
                auto& x = dpsi_[i * block.count() + b];
                x.resize(rhs.size());
                perturb_(ik, block.band(b), dv_[s], mu, rhs.data());
                stalled += solve_band_(block_q, block_q.filled(), block.eps[b], rhs, x);
                add_density_(ik, block.band(b), x.data(),
                             state_.mesh().kg.weights[ik] * block.occ[b] * state_.partner / ws_.omega, dn_new_[s]);
            }
        }
        return stalled;
    }

    /// The same for partially filled bands. The linear solves cover what lies
    /// outside the computed bands; transitions between those are explicit.
    int respond_with_transitions_(int mu)
    {
        std::ranges::fill(dn_new_[0], 0);
        ChargeConstraint charge;
        for (std::size_t ik = 0; ik < state_.bands.size(); ++ik)
        {
            const auto& block = state_.bands[ik];
            for (int b = 0; b < block.count(); ++b)
                perturb_(ik, block.band(b), dv_[0], mu, column_(perturbed_[ik], block, b));
            state_.metallic[ik].project(block.ng, block.wfc.data(), perturbed_[ik].data(), overlaps_[ik].data(),
                                        state_.mesh().kg.weights[ik], charge);
        }
        const auto shift = charge.shift();
        int stalled = 0;
        for (std::size_t ik = 0; ik < state_.bands.size(); ++ik)
        {
            const auto& block = state_.bands[ik];
            ws_.bind(state_.mesh().point(ik));
            state_.metallic[ik].apply(block.ng, block.wfc.data(), overlaps_[ik].data(), shift, weighted_[ik].data());
            for (int b = 0; b < block.count(); ++b)
            {
                auto& x = dpsi_[ik * block.count() + b];
                x.resize(static_cast<std::size_t>(block.ng));
                // A tail below roundoff has no measurable complement term. Its
                // transitions between the bands still enter.
                if (std::abs(block.occ[b]) > std::numeric_limits<AccReal>::epsilon())
                {
                    const Cx* vu = column_(perturbed_[ik], block, b);
                    std::vector<Cx> rhs(vu, vu + block.ng);
                    stalled += solve_band_(block, block.count(), block.eps[b], rhs, x);
                }
                // Density and projector terms use y_i = f_i x_i + (U δf)_i/2.
                Cx* y = column_(weighted_[ik], block, b);
                for (int ig = 0; ig < block.ng; ++ig)
                    y[ig] += block.occ[b] * x[ig];
                add_density_(ik, block.band(b), y, state_.mesh().kg.weights[ik] * 2 / ws_.omega, dn_new_[0]);
            }
        }
        return stalled;
    }

    /// Σ_r Σ_σ |Δn_new − Δn|².
    [[nodiscard]] AccReal squared_change_() const
    {
        AccReal sum = 0;
        for (std::size_t i = 0; i < dn_[0].size(); ++i)
        {
            AccReal point = 0;
            for (std::size_t s = 0; s < dn_.size(); ++s)
                point += std::norm(dn_new_[s][i] - dn_[s][i]);
            sum += point;
        }
        return sum;
    }

    void mix_()
    {
        if (state_.channels == 1)
        {
            mixer_.template mix<Scalar>({{dn_[0], dn_new_[0]}});
        }
        else
        {
            mixer_.template mix<Scalar>({{dn_[0], dn_new_[0]}, {dn_[1], dn_new_[1]}});
        }
    }

    void sum_channels_()
    {
        dn_total_ = dn_[0];
        if (state_.channels == 2)
            std::ranges::transform(dn_[0], dn_[1], dn_total_.begin(), std::plus{});
    }

    /// ΔV_H(G) = 4π Δn(G)/|G + q|² without the uniform mode, and ΔV_xc = K_xc[Δn].
    void update_induced_potential_()
    {
        sum_channels_();
        const auto& modes = state_.modes();
        grid_to_sphere(ws_, modes, dn_total_.data(), dn_g_.data(), orbital_.data());
        for (int ig = 0; ig < modes.count(); ++ig)
        {
            const AccReal k2 = state_.shifted.g[ig].norm_squared();
            if (k2 < static_cast<AccReal>(1e-16))
            {
                dn_g_[ig] = 0;
            }
            else
            {
                dn_g_[ig] *= static_cast<AccReal>(4) * static_cast<AccReal>(units::pi) / k2;
            }
        }
        sphere_to_grid(ws_, modes, dn_g_.data(), dv_hartree_.data(), orbital_.data());
        state_.kernel.template apply<Scalar>(builder_, ws_, modes, dn_, dv_xc_, dn_g_, orbital_.data());
    }

    const FrozenGroundState<Scalar>& state_;
    PWWorkspace& ws_;
    ResponseLimits limits_;
    AccReal point_volume_;
    XCBuilder builder_;
    ResponseMixer mixer_;
    device::FftBuffer<fftw_complex> orbital_, response_;
    Fields dn_, dn_new_, dv_, dv_xc_; // one field per spin channel
    std::vector<Scalar> dv_hartree_, dn_total_;
    std::vector<Cx> dn_g_;
    std::vector<std::vector<Cx>> dpsi_; // Δψ by block and band, kept as the next initial guess
    // With transitions between the bands, by k-point: ΔV U, y and U†ΔV U.
    std::vector<std::vector<Cx>> perturbed_, weighted_, overlaps_;
};

/// Workspace of another worker on the same frozen potential, without orbitals.
PWWorkspace clone_frozen(const GroundState& ground)
{
    const auto& ws = *ground.workspace;
    PWWorkspace out;
    out.bind({ground.setup->gv0});
    out.omega = ws.omega;
    out.atom_pos_bohr = ws.atom_pos_bohr;
    out.nr = ws.nr;
    out.nc = ws.nc;
    out.fft_nx = ws.fft_nx;
    out.fft_ny = ws.fft_ny;
    out.fft_nz = ws.fft_nz;
    out.fft = std::make_unique<FFTPlan3D>(ws.fft_nx, ws.fft_ny, ws.fft_nz);
    out.V_eff_r = ground.v_eff_r[0];
    return out;
}

/// Solve every coordinate and add its column of the matrix.
/// @return True when all of them converged.
template <class Scalar>
bool add_all_responses(CoordinateMatrix<Scalar>& C, const FrozenGroundState<Scalar>& state, const PW& method,
                       ResponseLimits limits, AccReal mix_beta)
{
    // A restricted calculation at Γ solves its coordinates in parallel: each
    // writes only its own column, on scratch of the worker. The others leave
    // the threads to the transforms.
    const bool parallel = std::is_same_v<Scalar, AccReal> && state.channels == 1;
    // At q = 0 a lattice translation T leaves each k unchanged. The
    // common Bloch phase cancels in the response, so C(Ti,Tj) = C(i,j)
    // for Cartesian 3x3 blocks. Solve three columns per orbit, then scatter
    // the translated columns in O(N²) without imposing a sum rule.
    const int atoms = C.dim / 3;
    std::vector<int> representatives;
    std::vector<const std::vector<int>*> image(atoms);
    for (int i = 0; i < atoms; ++i)
    {
        if (image[i])
            continue;
        representatives.push_back(i);
        for (const auto& permutation : state.translations)
        {
            const int j = permutation[i];
            if (j > i && !image[j])
                image[j] = &permutation;
        }
    }
    const int columns = 3 * static_cast<int>(representatives.size());
    const int workers = parallel ? std::min(columns, device::max_team()) : 1;
    const auto solve_columns = [&](int worker, PWWorkspace& ws) {
        PerturbationSolver<Scalar> solver(state, ws, method, limits, mix_beta);
        bool converged = true;
        for (int column = worker; column < columns; column += workers)
        {
            const int atom = representatives[column / 3];
            const int mu = 3 * atom + column % 3;
            converged = solver.solve(mu) && converged;
            solver.add_response(C, mu);
            for (const auto& permutation : state.translations)
            {
                const int j = permutation[atom];
                if (image[j] != &permutation)
                    continue;
                for (int nu = 0; nu < C.dim; ++nu)
                    C(3 * permutation[nu / 3] + nu % 3, 3 * j + mu % 3) = C(nu, mu);
            }
        }
        return converged;
    };
    if (workers == 1)
        return solve_columns(0, *state.ground.workspace);

    bool converged = true;
    std::vector<std::exception_ptr> failures(static_cast<std::size_t>(workers));
#ifdef _OPENMP
#pragma omp parallel for num_threads(workers) reduction(&& : converged)
#endif
    for (int worker = 0; worker < workers; ++worker)
    {
#ifdef _OPENMP
        // Keep nested FFT planning and applications within the outer team.
        omp_set_num_threads(1);
#endif
        try
        {
            if (worker == 0)
            {
                converged = solve_columns(worker, *state.ground.workspace) && converged;
                continue;
            }
            auto ws = clone_frozen(state.ground);
            converged = solve_columns(worker, ws) && converged;
        }
        catch (...)
        {
            failures[worker] = std::current_exception();
        }
    }
    for (const auto& failure : failures)
    {
        if (failure)
            std::rethrow_exception(failure);
    }
    return converged;
}

template <class Scalar>
CoordinateMatrix<Scalar> ionic_matrix(const cpu::Frame& frame, const PWIons& ions, const Vec3& q_frac)
{
    const auto x = frame.span(kAtom_x);
    const auto y = frame.span(kAtom_y);
    const auto z = frame.span(kAtom_z);
    std::vector<Vec3> positions;
    positions.reserve(frame.nlocal());
    for (int i = 0; i < frame.nlocal(); ++i)
        positions.emplace_back(static_cast<AccReal>(x[i]), static_cast<AccReal>(y[i]), static_cast<AccReal>(z[i]));
    if constexpr (std::is_same_v<Scalar, AccReal>)
    {
        return {3 * frame.nlocal(), ewald_dynamical_matrix(positions, ions.ionic_charges, frame.box)};
    }
    else
    {
        return {3 * frame.nlocal(), ewald_dynamical_matrix_q(positions, ions.ionic_charges, frame.box, q_frac)};
    }
}

/// Force constants at Γ (real) or q (complex): ionic, frozen-density and
/// response terms, projected on a Hermitian matrix.
template <class Scalar, class Output>
Output assemble_force_constants(const cpu::Frame& frame, const PW& method, const Vec3& q_frac, ResponseLimits limits,
                                AccReal mix_beta, const char* where)
{
    if (!dfpt_xc_supported(method.xc()))
    {
        throw std::invalid_argument(std::string(where) + ": hybrid XC unsupported (pure LSDA / pure GGA only; no "
                                                         "exact-exchange response)");
    }
    limits.check(where);
    if (!(mix_beta > 0) || mix_beta > 1)
        throw std::invalid_argument(std::string(where) + ": mix_beta must be in (0, 1]");
    if (frame.nlocal() <= 0)
        throw std::invalid_argument(std::string(where) + ": frame has no atoms");

    const FrozenGroundState<Scalar> state(frame, method, q_frac, where);
    auto C = ionic_matrix<Scalar>(frame, state.ground.setup->ions, q_frac);
    state.add_curvature(C);
    Output out;
    out.scf_converged = state.ground.scf.converged;
    out.response_converged = add_all_responses(C, state, method, limits, mix_beta);
    out.max_asymmetry = symmetrize(C);
    out.force_constants = std::move(C.values);
    return out;
}

} // namespace

DfptGammaOutput dfpt_gamma_force_constants(const cpu::Frame& frame, const PW& method, AccReal response_tol,
                                           int response_max_iter, AccReal cg_tol, int cg_max_iter, AccReal mix_beta)
{
    return assemble_force_constants<AccReal, DfptGammaOutput>(frame, method, Vec3::zeros(),
                                                              {response_tol, response_max_iter, cg_tol, cg_max_iter},
                                                              mix_beta, "dfpt_gamma_force_constants");
}

DfptQOutput dfpt_q_force_constants(const cpu::Frame& frame, const PW& method, const Vec3& q_frac, AccReal response_tol,
                                   int response_max_iter, AccReal cg_tol, int cg_max_iter, AccReal mix_beta)
{
    return assemble_force_constants<Cx, DfptQOutput>(frame, method, q_frac,
                                                     {response_tol, response_max_iter, cg_tol, cg_max_iter}, mix_beta,
                                                     "dfpt_q_force_constants");
}

} // namespace ATV::cpu::pw::internal
