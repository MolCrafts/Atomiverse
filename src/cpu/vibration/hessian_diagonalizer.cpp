/// @file cpu/vibration/hessian_diagonalizer.cpp
/// @brief cpu::vib::HessianDiagonalizer implementation.
///
/// Rotor classification, the QR translation/rotation projector, the projected
/// diagonalization, and the conversion to cm^-1. A Cartesian Rayleigh quotient
/// refines soft eigenvalues before conversion.

#include "atomiverse/cpu/vibration/hessian_diagonalizer.h"

#include "atomiverse/cpu/linalg/internal/lapack.h"
#include "atomiverse/cpu/vibration/internal/rigid_basis.h"
#include "atomiverse/cpu/vibration/internal/soft_modes.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/containers/xtensor.hpp>
#include <xtensor/core/xnoalias.hpp>
#include <xtensor/views/xview.hpp>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/vibration/nist_constants.h"

namespace ATV::cpu::vib
{

internal::Rotor::Rotor(const std::vector<double>& mass, const std::vector<double>& r0)
{
    const int n = static_cast<int>(mass.size());
    const int dim = 3 * n;
    // Mass-centered atomic coordinates in Bohr (in Bohr). r0 is the equilibrium
    // geometry in Angstrom (link 1).
    for (int i = 0; i < n; ++i)
        mass_sum += mass[i];
    double center[3] = {0.0, 0.0, 0.0};
    for (int i = 0; i < n; ++i)
    {
        for (int d = 0; d < 3; ++d)
            center[d] += mass[i] * r0[3 * i + d];
    }
    for (double& d : center)
        d /= mass_sum;

    coords.resize(dim);
    for (int i = 0; i < n; ++i)
    {
        for (int d = 0; d < 3; ++d)
            coords[3 * i + d] = (r0[3 * i + d] - center[d]) * units::kAngstromInBohr;
    }

    // im = einsum('z,zr,zs->rs', mass, r, r)
    xt::xtensor<double, 2> im = xt::zeros<double>({3, 3});
    for (int z = 0; z < n; ++z)
    {
        for (int r = 0; r < 3; ++r)
        {
            for (int s = 0; s < 3; ++s)
                im(r, s) += mass[z] * coords[3 * z + r] * coords[3 * z + s];
        }
    }
    // im = eye(3) * im.trace() - im
    const double tr = im(0, 0) + im(1, 1) + im(2, 2);
    for (int r = 0; r < 3; ++r)
    {
        for (int s = 0; s < 3; ++s)
            im(r, s) = (r == s ? tr : 0.0) - im(r, s);
    }

    auto [moments, vectors] = xt::linalg::eigh(im);
    // The smallest moment lies on the z-axis.
    for (int r = 0; r < 3; ++r)
    {
        for (int c = 0; c < 3; ++c)
            axes[3 * r + c] = vectors(r, 2 - c);
    }

    // unit_im = ATOMIC_MASS * BOHR_SI^2 ; unit_hz = HBAR / (4*pi*unit_im)
    const double unit_im = nist::ATOMIC_MASS * nist::BOHR_SI * nist::BOHR_SI;
    const double unit_hz = nist::HBAR / (4.0 * nist::PI * unit_im);
    for (int i = 0; i < 3; ++i)
    {
        // Inertia is positive semidefinite. A linear rotor's zero moment
        // can round slightly negative after rotating the molecule.
        if (moments(i) > 0.0)
        {
            constants[i] = unit_hz / moments(i) * 1e-9; // GHz
        }
        else
        {
            constants[i] = std::numeric_limits<double>::infinity();
        }
    }

    // Rotor classification thresholds in GHz.
    if (constants[0] > 1e8 && constants[1] > 1e8 && constants[2] > 1e8)
    {
        rank = 3;
    }
    else if (constants[0] > 1e8 && constants[1] - constants[2] < 1e-3)
    {
        rank = 5;
    }
    else
    {
        rank = 6;
    }
}

internal::RigidBasis::RigidBasis(const std::vector<double>& mass, const std::vector<double>& r0)
{
    const int n = static_cast<int>(mass.size());
    const int dim = 3 * n;
    const Rotor rotor(mass, r0);
    rank = rotor.rank;
    mass_sum = rotor.mass_sum;
    constants = rotor.constants;
    const auto& coords = rotor.coords;
    const auto& paxes_rev = rotor.axes;
    std::vector<double> massp(n);
    for (int i = 0; i < n; ++i)
        massp[i] = std::sqrt(mass[i]);

    auto& TR = columns;
    for (auto& v : TR)
        v.assign(dim, 0.0);

    // Translational modes: Tx,Ty,Tz = massp ⊗ unit axis.
    for (int i = 0; i < n; ++i)
    {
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
    for (int m = 0; m < n; ++m)
    {
        double c[3] = {0.0, 0.0, 0.0};
        for (int k = 0; k < 3; ++k)
        {
            for (int r = 0; r < 3; ++r)
                c[k] += coords[3 * m + r] * paxes_rev[3 * r + k];
        }
        const double cx = c[0];
        const double cy = c[1];
        const double cz = c[2];
        // Rx = massp * (cy*ez - cz*ey), etc.
        for (int d = 0; d < 3; ++d)
        {
            TR[3][3 * m + d] = massp[m] * (cy * ez[d] - cz * ey[d]);
            TR[4][3 * m + d] = massp[m] * (cz * ex[d] - cx * ez[d]);
            TR[5][3 * m + d] = massp[m] * (cx * ey[d] - cy * ex[d]);
        }
    }
}

void HessianDiagonalizer::launch(const cpu::LaunchContext& ctx)
{
    const int n = ws_->n_atoms;
    const int dim = ws_->dimension();
    if (ctx.step < ws_->final_step())
        return; // not the finalize pass yet.
    if (!ws_->mass_weighted)
        return; // MassWeighting must run first.

    const double au2cm = nist::au2wavenumber();
    auto wavenumber = [&](double lambda) {
        if (!std::isfinite(lambda))
            throw std::runtime_error("Hessian: nonfinite eigenvalue");
        if (lambda < 0)
            ++ws_->n_imaginary;
        return std::copysign(std::sqrt(std::abs(lambda)) * au2cm, lambda);
    };
    ws_->n_imaginary = 0;
    if (!ws_->mobile.empty())
    {
        // Rigid motion against fixed anchors can cost energy. Keep the entire
        // restricted spectrum, including exact zeros and unstable directions.
        const int lwork = static_cast<int>(ws_->lapack_work.size());
        int info = 0;
        dsyev_("V", "U", &dim, ws_->hessian_mw.data(), &dim, ws_->frequencies.data(), ws_->lapack_work.data(), &lwork,
               &info);
        if (info != 0)
            throw std::runtime_error("Partial Hessian eigensolve failed");
        for (double& value : ws_->frequencies)
            value = wavenumber(value);
        // LAPACK columns are rows in the overwritten row-major symmetric buffer.
        for (int i = 0; i < dim; ++i)
        {
            const auto row = ws_->mobile[i];
            for (int j = 0; j < dim; ++j)
            {
                const double q = ws_->hessian_mw(j, i);
                if (!std::isfinite(q))
                    throw std::runtime_error("Partial Hessian: nonfinite eigenvector");
                ws_->normal_modes(row, j) = q;
            }
        }
        return;
    }

    if (n < 2)
    {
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

    // Q = [rigid, U]. As in the CUDA solver, apply the Householder
    // reflectors directly. The trailing block of Q^T H Q is U^T H U.
    using Matrix = xt::xtensor<double, 2, xt::layout_type::column_major>;
    Matrix qr = xt::empty<double>({dim, n_tr});
    for (int c = 0; c < n_tr; ++c)
        std::copy_n(rigid.columns[c].data(), dim, qr.data() + static_cast<std::ptrdiff_t>(c) * dim);
    std::array<double, 6> tau{};
    if (xt::lapack::geqrf(qr, tau) != 0)
        throw std::runtime_error("Hessian: rigid basis QR failed");

    // Displacements are complete. The 3N force buffer covers DORMQR
    // on either side and is free again before soft-mode refinement.
    auto& work = ws_->f_plus;
    Matrix h = ws_->hessian_mw;
    auto apply_q = [&](char side, char trans, int cols) {
        if (cxxlapack::ormqr<xt::blas_index_t>(side, trans, dim, cols, n_tr, qr.data(), dim, tau.data(), h.data(), dim,
                                               work.data(), dim) != 0)
            throw std::runtime_error("Hessian: rigid basis transform failed");
    };
    apply_q('L', 'T', dim);
    apply_q('R', 'N', dim);
    auto [force_const_au, projected] = xt::linalg::eigh(xt::view(h, xt::range(n_tr, dim), xt::range(n_tr, dim)));

    // The eigensolve consumed the projected block. Reuse the first
    // n_modes columns of h to lift and refine Q [0; v] in place.
    const int n_modes = dim - n_tr;
    auto mode = xt::view(h, xt::all(), xt::range(0, n_modes));
    xt::view(h, xt::range(0, n_tr), xt::range(0, n_modes)) = 0.0;
    xt::noalias(xt::view(h, xt::range(n_tr, dim), xt::range(0, n_modes))) = projected;
    apply_q('L', 'N', n_modes);

    // ── Force constants -> wavenumbers ─────────────────────────────────
    // freq_au = sqrt(force_const_au); imaginary modes (lambda<0) reported
    // as negative wavenumbers (imaginary_freq=False convention).
    ws_->frequencies = xt::zeros<double>({n_modes});
    // Projection and eigensolve introduce absolute errors on the scale of
    // the stiffest mode. When this can cost half the significant digits,
    // recompute the Rayleigh quotient in the original Cartesian basis.
    const double scale = std::max(std::abs(force_const_au(0)), std::abs(force_const_au(n_modes - 1)));
    const double soft = dim * std::sqrt(std::numeric_limits<double>::epsilon()) * scale;
    // The displacement pass is complete. Reuse its force scratch.
    auto& displacement = ws_->f_plus;
    auto curvature = [&](int left, int right) {
        for (int j = 0; j < dim; ++j)
            displacement[j] = mode(j, right) / std::sqrt(mass[j / 3]);
        internal::Curvature sum{};
        for (int j = 0; j < dim; ++j)
        {
            internal::Curvature row{};
            for (int k = 0; k < dim; ++k)
                row = row + internal::Curvature{ws_->hessian(j, k), 0, 0}.scaled(displacement[k]);
            double q = mode(j, left);
            row.norm = q * q;
            sum = sum + row.scaled(q / std::sqrt(mass[j / 3]));
        }
        return sum;
    };
    // Preserve the original spectral gaps until all pair choices are made.
    for (int i = 0; i < n_modes; ++i)
    {
        ws_->frequencies(i) = force_const_au(i);
        if (std::abs(force_const_au(i)) >= soft)
            continue;
        auto a = curvature(i, i);
        if (!internal::soft_pair(force_const_au.data(), n_modes, i, soft))
        {
            ws_->frequencies(i) = a.value();
            continue;
        }
        internal::SoftRotation rot(a, curvature(i, i + 1), curvature(i + 1, i + 1));
        ws_->frequencies(i) = rot.first;
        ws_->frequencies(i + 1) = rot.second;
        for (int j = 0; j < dim; ++j)
        {
            double x = mode(j, i);
            double y = mode(j, i + 1);
            mode(j, i) = rot.c * x - rot.s * y;
            mode(j, i + 1) = rot.s * x + rot.c * y;
        }
        ++i;
    }
    for (int i = 0; i < n_modes; ++i)
    {
        const double lambda = ws_->frequencies(i);
        // A refined near-degenerate pair can exchange order.
        int pos = i;
        while (pos > 0 && lambda < force_const_au(pos - 1))
        {
            force_const_au(pos) = force_const_au(pos - 1);
            for (int j = 0; j < dim; ++j)
                std::swap(mode(j, pos), mode(j, pos - 1));
            --pos;
        }
        force_const_au(pos) = lambda;
    }
    for (int i = 0; i < n_modes; ++i)
        ws_->frequencies(i) = wavenumber(force_const_au(i));

    ws_->normal_modes = mode;
}

} // namespace ATV::cpu::vib
