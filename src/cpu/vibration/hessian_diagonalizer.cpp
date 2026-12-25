/// @file cpu/vibration/hessian_diagonalizer.cpp
/// @brief cpu::vib::HessianDiagonalizer — based on PySCF
///        `pyscf/hessian/thermo.py::harmonic_analysis`.
///
/// Reproduces `_get_TR`, `_get_rotor_type`, `rotation_const`, the QR
/// translation/rotation projector, the projected diagonalization, and
/// the `freq_au -> cm^-1` conversion. A Cartesian Rayleigh quotient
/// refines soft eigenvalues before conversion.

#include "atomiverse/cpu/vibration/hessian_diagonalizer.h"

#include "atomiverse/cpu/vibration/internal/rigid_basis.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/containers/xtensor.hpp>
#include <xtensor/views/xview.hpp>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/vibration/nist_constants.h"

namespace ATV {
namespace cpu {
namespace vib {

namespace {

/// @brief PySCF `harmonic_analysis` linear-dependence threshold.
constexpr double kLindepThreshold = 1e-7;

} // namespace

internal::Rotor::Rotor(const std::vector<double>& mass,
                       const std::vector<double>& r0) {
    const int n = static_cast<int>(mass.size());
    const int dim = 3 * n;
    // Mass-centered atomic coordinates in Bohr (PySCF works in Bohr).
    // r0 is the equilibrium geometry in Angstrom (link 1).
    for (int i = 0; i < n; ++i)
        mass_sum += mass[i];
    double center[3] = {0.0, 0.0, 0.0};
    for (int i = 0; i < n; ++i)
        for (int d = 0; d < 3; ++d)
            center[d] += mass[i] * r0[3 * i + d];
    for (int d = 0; d < 3; ++d)
        center[d] /= mass_sum;

    coords.resize(dim);
    for (int i = 0; i < n; ++i)
        for (int d = 0; d < 3; ++d)
            coords[3 * i + d] =
                (r0[3 * i + d] - center[d]) * units::kAngstromInBohr;

    // im = einsum('z,zr,zs->rs', mass, r, r)
    xt::xtensor<double, 2> im = xt::zeros<double>({3, 3});
    for (int z = 0; z < n; ++z)
        for (int r = 0; r < 3; ++r)
            for (int s = 0; s < 3; ++s)
                im(r, s) += mass[z] * coords[3 * z + r] * coords[3 * z + s];
    // im = eye(3) * im.trace() - im
    const double tr = im(0, 0) + im(1, 1) + im(2, 2);
    for (int r = 0; r < 3; ++r)
        for (int s = 0; s < 3; ++s)
            im(r, s) = (r == s ? tr : 0.0) - im(r, s);

    auto [moments, vectors] = xt::linalg::eigh(im);
    // PySCF _get_TR places the smallest moment on the z-axis.
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            axes[3 * r + c] = vectors(r, 2 - c);

    // unit_im = ATOMIC_MASS * BOHR_SI^2 ; unit_hz = HBAR / (4*pi*unit_im)
    const double unit_im = nist::ATOMIC_MASS * nist::BOHR_SI * nist::BOHR_SI;
    const double unit_hz = nist::HBAR / (4.0 * nist::PI * unit_im);
    for (int i = 0; i < 3; ++i) {
        // Inertia is positive semidefinite. A linear rotor's zero moment
        // can round slightly negative after rotating the molecule.
        if (moments(i) > 0.0)
            constants[i] = unit_hz / moments(i) * 1e-9; // GHz
        else
            constants[i] = std::numeric_limits<double>::infinity();
    }

    // PySCF _get_rotor_type thresholds in GHz.
    if (constants[0] > 1e8 && constants[1] > 1e8 && constants[2] > 1e8)
        rank = 3;
    else if (constants[0] > 1e8 && constants[1] - constants[2] < 1e-3)
        rank = 5;
    else
        rank = 6;
}

internal::RigidBasis::RigidBasis(const std::vector<double>& mass,
                                 const std::vector<double>& r0) {
    const int n = static_cast<int>(mass.size());
    const int dim = 3 * n;
    const Rotor rotor(mass, r0);
    rank = rotor.rank;
    const auto& coords = rotor.coords;
    const auto& paxes_rev = rotor.axes;
    std::vector<double> massp(n);
    for (int i = 0; i < n; ++i)
        massp[i] = std::sqrt(mass[i]);

    auto& TR = columns;
    for (auto& v : TR)
        v.assign(dim, 0.0);

    // Translational modes: Tx,Ty,Tz = massp ⊗ unit axis.
    for (int i = 0; i < n; ++i) {
        TR[0][3 * i + 0] = massp[i];
        TR[1][3 * i + 1] = massp[i];
        TR[2][3 * i + 2] = massp[i];
    }

    // ex,ey,ez = paxes.T  (rows of paxes^T == columns of paxes_rev).
    const double ex[3] = {paxes_rev[0], paxes_rev[3], paxes_rev[6]};
    const double ey[3] = {paxes_rev[1], paxes_rev[4], paxes_rev[7]};
    const double ez[3] = {paxes_rev[2], paxes_rev[5], paxes_rev[8]};

    // coords_in_rot_frame = coords.dot(paxes)
    // cx,cy,cz are the columns of that product.
    for (int m = 0; m < n; ++m) {
        double c[3] = {0.0, 0.0, 0.0};
        for (int k = 0; k < 3; ++k)
            for (int r = 0; r < 3; ++r)
                c[k] += coords[3 * m + r] * paxes_rev[3 * r + k];
        const double cx = c[0], cy = c[1], cz = c[2];
        // Rx = massp * (cy*ez - cz*ey), etc.
        for (int d = 0; d < 3; ++d) {
            TR[3][3 * m + d] = massp[m] * (cy * ez[d] - cz * ey[d]);
            TR[4][3 * m + d] = massp[m] * (cz * ex[d] - cx * ez[d]);
            TR[5][3 * m + d] = massp[m] * (cx * ey[d] - cy * ex[d]);
        }
    }
}

void HessianDiagonalizer::launch(const cpu::LaunchContext& ctx) {
    const int n = ws_->n_atoms;
    const int dim = 3 * n;
    if (ctx.step < 2 * dim)
        return; // not the finalize pass yet.
    if (!ws_->mass_weighted)
        return; // MassWeighting must run first.

    if (n < 2) {
        // No genuine vibrational modes for a single atom.
        ws_->frequencies = xt::zeros<double>({0});
        ws_->normal_modes = xt::zeros<double>({dim, 0});
        ws_->n_imaginary = 0;
        ws_->is_linear = false;
        return;
    }

    const std::vector<double>& mass = ws_->mass_amu;

    const internal::RigidBasis rigid(mass, ws_->r0);
    const int n_tr = rigid.rank;
    ws_->is_linear = n_tr == 5;

    // ── Mass-weighted Hessian (produced by MassWeighting) ──────────────
    xt::xtensor<double, 2> h = xt::zeros<double>({dim, dim});
    for (int i = 0; i < dim; ++i)
        for (int j = 0; j < dim; ++j)
            h(i, j) = ws_->hessian_mw(i, j);

    xt::xtensor<double, 1> force_const_au;
    xt::xtensor<double, 2> mode; // columns are eigenvectors in the full basis.

    if (n_tr > 0) {
        // TRspace.T has shape [3N, n_tr]; QR-orthonormalize it.
        xt::xtensor<double, 2> TRspaceT = xt::zeros<double>({dim, n_tr});
        for (int c = 0; c < n_tr; ++c) {
            const std::vector<double>& v = rigid.columns[c];
            for (int r = 0; r < dim; ++r)
                TRspaceT(r, c) = v[r];
        }
        auto qr = xt::linalg::qr(TRspaceT);
        const xt::xtensor<double, 2>& q = std::get<0>(qr); // [3N, n_tr]

        // P = I - q q^T
        xt::xtensor<double, 2> P = xt::zeros<double>({dim, dim});
        for (int i = 0; i < dim; ++i)
            P(i, i) = 1.0;
        xt::xtensor<double, 2> qqt = xt::linalg::dot(q, xt::transpose(q));
        P = P - qqt;

        // w, v = eigh(P); bvec = v[:, w > LINDEP_THRESHOLD]
        auto [w, v] = xt::linalg::eigh(P);
        std::vector<int> keep;
        for (int i = 0; i < dim; ++i)
            if (w(i) > kLindepThreshold)
                keep.push_back(i);
        const int nb = static_cast<int>(keep.size());

        xt::xtensor<double, 2> bvec = xt::zeros<double>({dim, nb});
        for (int c = 0; c < nb; ++c)
            for (int r = 0; r < dim; ++r)
                bvec(r, c) = v(r, keep[c]);

        // h_proj = bvec^T h bvec  -> [nb, nb]
        xt::xtensor<double, 2> h_proj =
            xt::linalg::dot(xt::transpose(bvec), xt::linalg::dot(h, bvec));

        auto [fc, m_small] = xt::linalg::eigh(h_proj); // [nb], [nb,nb]
        force_const_au = fc;
        // mode = bvec.dot(m_small) -> lift back to [3N, nb]
        mode = xt::linalg::dot(bvec, m_small);
    } else {
        // ATOM: no TR projection, diagonalize the full mass-weighted H.
        auto [fc, m_full] = xt::linalg::eigh(h);
        force_const_au = fc;
        mode = m_full;
    }

    // ── Force constants -> wavenumbers ─────────────────────────────────
    // freq_au = sqrt(force_const_au); imaginary modes (lambda<0) reported
    // as negative wavenumbers (imaginary_freq=False convention).
    const int n_modes = static_cast<int>(force_const_au.size());
    const double au2cm = nist::au2wavenumber();
    ws_->frequencies = xt::zeros<double>({n_modes});
    // Projection and eigensolve introduce absolute errors on the scale of
    // the stiffest mode. When this can cost half the significant digits,
    // recompute the Rayleigh quotient in the original Cartesian basis.
    const double scale = std::max(std::abs(force_const_au(0)),
                                  std::abs(force_const_au(n_modes - 1)));
    const double soft =
        dim * std::sqrt(std::numeric_limits<double>::epsilon()) * scale;
    // The displacement pass is complete. Reuse its force scratch.
    auto& displacement = ws_->f_plus;
    for (int i = 0; i < n_modes; ++i) {
        double lambda = force_const_au(i);
        if (std::abs(lambda) < soft) {
            long double norm = 0;
            for (int j = 0; j < dim; ++j) {
                const long double q = mode(j, i);
                displacement[j] = mode(j, i) / std::sqrt(mass[j / 3]);
                norm += q * q;
            }
            long double curvature = 0;
            for (int j = 0; j < dim; ++j) {
                long double row = 0;
                for (int k = 0; k < dim; ++k)
                    row += static_cast<long double>(ws_->hessian(j, k))
                           * displacement[k];
                curvature += displacement[j] * row;
            }
            lambda = static_cast<double>(
                curvature / norm * nist::EV_PER_ANG2_TO_HARTREE_PER_BOHR2);
        }
        // A refined near-degenerate pair can exchange order.
        int pos = i;
        while (pos > 0 && lambda < force_const_au(pos - 1)) {
            force_const_au(pos) = force_const_au(pos - 1);
            for (int j = 0; j < dim; ++j)
                std::swap(mode(j, pos), mode(j, pos - 1));
            --pos;
        }
        force_const_au(pos) = lambda;
    }
    int n_imag = 0;
    for (int i = 0; i < n_modes; ++i) {
        const double lambda = force_const_au(i);
        if (lambda < 0.0) {
            ws_->frequencies(i) = -std::sqrt(-lambda) * au2cm;
            ++n_imag;
        } else {
            ws_->frequencies(i) = std::sqrt(lambda) * au2cm;
        }
    }
    ws_->n_imaginary = n_imag;

    // Normal modes lifted to the full 3N Cartesian basis.
    ws_->normal_modes = xt::zeros<double>({dim, n_modes});
    for (int i = 0; i < dim; ++i)
        for (int k = 0; k < n_modes; ++k)
            ws_->normal_modes(i, k) = mode(i, k);
}

} // namespace vib
} // namespace cpu
} // namespace ATV
