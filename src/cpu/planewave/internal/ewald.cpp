/// @file cpu/planewave/internal/ewald.cpp
/// @brief 3D Ewald summation implementation (energy + ionic forces).

#include "atomiverse/cpu/planewave/internal/ewald.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/planewave/rounded_units.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>
#include <string>

namespace ATV::cpu::pw::internal
{

namespace
{
constexpr int virial_a[6] = {0, 1, 2, 0, 0, 1};
constexpr int virial_b[6] = {0, 1, 2, 1, 2, 2};

struct TotalCharge
{
    AccReal absolute = 0; ///< Σ |q|
    AccReal net = 0;      ///< Σ q
};

/// Refuse input without a finite sum.
TotalCharge check_input(const std::vector<Vec3>& pos_ang, const std::vector<AccReal>& charges, const cpu::Box& cell)
{
    if (pos_ang.size() != charges.size() || charges.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    {
        throw std::invalid_argument("Ewald: positions and charges must have "
                                    "matching representable sizes");
    }
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            if (!std::isfinite(cell.cell()(i, j)))
                throw std::invalid_argument("Ewald: cell must be finite");
        }
    }
    if (!std::isfinite(cell.volume()) || cell.volume() <= 0)
        throw std::invalid_argument("Ewald: cell volume must be finite and positive");
    TotalCharge total;
    for (std::size_t i = 0; i < charges.size(); ++i)
    {
        if (!std::isfinite(charges[i]))
            throw std::invalid_argument("Ewald: charges must be finite");
        total.absolute += std::abs(charges[i]);
        total.net += charges[i];
        for (int d = 0; d < 3; ++d)
        {
            if (!std::isfinite(pos_ang[i][d]))
                throw std::invalid_argument("Ewald: positions must be finite");
        }
    }
    if (!std::isfinite(total.absolute * total.absolute))
        throw std::invalid_argument("Ewald: charge scale exceeds the representable range");
    return total;
}

/// Images per direction that cover @p extent cells.
int checked_image_range(AccReal extent, const char* what)
{
    if (!std::isfinite(extent) || extent > static_cast<AccReal>(std::numeric_limits<int>::max() - 2))
        throw std::invalid_argument(std::string("Ewald: ") + what + " image domain is not representable");
    return static_cast<int>(extent) + 1;
}

} // namespace

EwaldSummation::EwaldSummation(const std::vector<Vec3>& pos_ang, const std::vector<AccReal>& charges,
                               const cpu::Box& cell)
{
    const auto total = check_input(pos_ang, charges, cell);
    const auto a2b = static_cast<AccReal>(rounded_units::angstrom_to_bohr);
    cpu::Box cell_bohr;
    cell_bohr.set_cell(cell.cell() * a2b);
    positions_bohr_.reserve(charges.size());
    for (const auto& position : pos_ang)
    {
        auto& p = positions_bohr_.emplace_back(position * a2b);
        for (int d = 0; d < 3; ++d)
        {
            if (!std::isfinite(p[d]))
                throw std::invalid_argument("Ewald: converted position exceeds the representable range");
        }
        // Periodic image reduction belongs to the same physical owner as the
        // sums. It also bounds every pair's fractional displacement, so the
        // precision-domain image box remains valid for unwrapped MD input.
        cell_bohr.wrap_into(p[0], p[1], p[2],
                            /*image=*/nullptr); // private copy
    }

    forces_bohr_.assign(charges.size(), Vec3::zeros());
    choose_domains_(total.absolute, cell_bohr);
    e_background_ = -static_cast<AccReal>(units::pi) * total.net * total.net /
                    (static_cast<AccReal>(2) * alpha_ * alpha_ * cell_bohr.volume());
    for (int axis = 0; axis < 3; ++axis)
        virial_ha_[axis] = e_background_;
    if (total.absolute == 0)
        return;
    sum_real_space_(charges, cell_bohr);
    sum_reciprocal_space_(charges, cell_bohr);
    // Position-independent self term.
    for (const auto q : charges)
        e_self_ -= q * q * alpha_ / std::sqrt(static_cast<AccReal>(units::pi));
}

/// Splitting and cutoffs of both sums from the cell and the charge scale.
void EwaldSummation::choose_domains_(AccReal q_abs, const cpu::Box& cell_bohr)
{
    const AccReal min_face = std::min({cell_bohr.face_height(0), cell_bohr.face_height(1), cell_bohr.face_height(2)});
    const AccReal vol = cell_bohr.volume();
    const AccReal diagonal = cell_bohr.lengths().norm();
    if (!std::isfinite(vol) || vol <= 0 || !std::isfinite(min_face) || min_face <= 0 || !std::isfinite(diagonal))
        throw std::invalid_argument("Ewald: converted cell must be finite and nonsingular");

    // Cell-based splitting balances the two sums; it does not set accuracy.
    alpha_ = std::sqrt(-std::log(static_cast<AccReal>(2e-17))) / (diagonal * static_cast<AccReal>(0.5));
    const AccReal alpha = alpha_;

    // In Hartree, the reciprocal-tail bound is
    // Q_abs^2*alpha/sqrt(pi)*erfc(G_cut/(2*alpha)). Use sum |q| so the bound
    // also applies to neutral mixed-sign systems. The real-space continuum tail
    // has scale pi*Q_abs^2/(volume*alpha^2). A conservative lattice envelope
    // and Gaussian polynomial provide derivative headroom; the same
    // dimensionless Gaussian domain controls both sums and Hessians.
    constexpr auto tail_accuracy_ha = static_cast<AccReal>(1e-14);
    const AccReal q2 = q_abs * q_abs;
    const AccReal recip_scale = q2 * alpha / std::sqrt(static_cast<AccReal>(units::pi));
    const AccReal real_scale = static_cast<AccReal>(units::pi) * q2 / (vol * alpha * alpha);
    const AccReal lattice_envelope =
        std::pow(static_cast<AccReal>(1) + static_cast<AccReal>(2) / (alpha * min_face), 3);
    const AccReal scale = std::max(recip_scale, real_scale) * lattice_envelope;
    if (!std::isfinite(alpha) || alpha <= 0 || !std::isfinite(scale))
        throw std::invalid_argument("Ewald: cell/charge scale cannot define finite precision domains");
    auto s = static_cast<AccReal>(6);
    while (recip_scale * std::erfc(s) > tail_accuracy_ha ||
           scale * (static_cast<AccReal>(1) + s * s * s * s) * std::exp(-s * s) > tail_accuracy_ha)
        s += static_cast<AccReal>(0.25);
    real_cutoff_ = s / alpha;
    reciprocal_cutoff_ = static_cast<AccReal>(2) * alpha * s;
}

void EwaldSummation::sum_real_space_(std::span<const AccReal> charges, const cpu::Box& cell_bohr)
{
    const AccReal narrowest = std::min({cell_bohr.face_height(0), cell_bohr.face_height(1), cell_bohr.face_height(2)});
    const int images = checked_image_range(std::ceil(real_cutoff_ / narrowest), "real-space");
    const AccReal two_alpha_over_sqrt_pi =
        static_cast<AccReal>(2) * alpha_ / std::sqrt(static_cast<AccReal>(units::pi));

    for (std::size_t i = 0; i < charges.size(); ++i)
    {
        for (std::size_t j = i; j < charges.size(); ++j)
        {
            const AccReal half = i == j ? static_cast<AccReal>(0.5) : static_cast<AccReal>(1);
            const Vec3 separation = positions_bohr_[i] - positions_bohr_[j];
            for_each_image(images, [&](int h, int k, int l) {
                const Vec3 dr = separation + lattice_vector(cell_bohr.cell(), h, k, l);
                const AccReal r = dr.norm();
                if (r == 0 && i != j && charges[i] != 0 && charges[j] != 0)
                    throw std::invalid_argument("Ewald: distinct nonzero point charges coincide periodically");
                if (!(r > static_cast<AccReal>(0)) || r >= real_cutoff_)
                    return;
                const AccReal erfc_ar = std::erfc(alpha_ * r);
                e_real_ += half * charges[i] * charges[j] * erfc_ar / r;

                // d/dr [erfc(αr)/r] = −erfc/r² − (2α/√π) e^{−α²r²}/r, and F_i = −∂E/∂R_i.
                const AccReal inv_r = static_cast<AccReal>(1) / r;
                const AccReal inv_r2 = inv_r * inv_r;
                const AccReal dE_dr =
                    -erfc_ar * inv_r2 - two_alpha_over_sqrt_pi * std::exp(-alpha_ * alpha_ * r * r) * inv_r;
                const AccReal pref = -half * charges[i] * charges[j] * dE_dr * inv_r; // multiplies dr
                // Affine motion strains both lattice images and ionic
                // positions. Self images contribute virial even though their
                // total atomic force is zero.
                for (int lane = 0; lane < 6; ++lane)
                    virial_ha_[lane] += pref * dr[virial_a[lane]] * dr[virial_b[lane]];
                const Vec3 f = dr * pref;
                forces_bohr_[i] = forces_bohr_[i] + f;
                if (i != j)
                    forces_bohr_[j] = forces_bohr_[j] - f;
            });
        }
    }
}

void EwaldSummation::sum_reciprocal_space_(std::span<const AccReal> charges, const cpu::Box& cell_bohr)
{
    const auto lengths = cell_bohr.lengths();
    const int images = checked_image_range(reciprocal_cutoff_ * std::max({lengths[0], lengths[1], lengths[2]}) /
                                               (static_cast<AccReal>(2) * units::pi),
                                           "reciprocal");
    const auto recip = cell_bohr.recip_cell();
    const AccReal four_alpha2 = static_cast<AccReal>(4) * alpha_ * alpha_;
    const AccReal vol = cell_bohr.volume();
    const AccReal two_pi_over_vol = static_cast<AccReal>(2) * static_cast<AccReal>(units::pi) / vol;
    const AccReal four_pi_over_vol = static_cast<AccReal>(4) * static_cast<AccReal>(units::pi) / vol;

    for_each_image(images, [&](int h, int k, int l) {
        if (h == 0 && k == 0 && l == 0)
            return;
        const Vec3 g = lattice_vector(recip, h, k, l);
        const AccReal g2 = g.norm_squared();
        if (g2 > reciprocal_cutoff_ * reciprocal_cutoff_)
            return;
        std::complex<AccReal> sg(0, 0);
        for (std::size_t i = 0; i < charges.size(); ++i)
        {
            const AccReal phase = g.dot(positions_bohr_[i]);
            sg += std::complex<AccReal>(charges[i] * std::cos(phase), -charges[i] * std::sin(phase));
        }
        const AccReal sgn = std::norm(sg);
        const AccReal gauss = std::exp(-g2 / four_alpha2);
        e_recip_ += sgn * gauss / g2;
        // The structure factor is invariant at fixed fractional coordinates.
        // Differentiate 1/Omega, 1/G^2 and the Gaussian.
        const AccReal eg = two_pi_over_vol * sgn * gauss / g2;
        const AccReal metric = static_cast<AccReal>(2) / g2 + static_cast<AccReal>(2) / four_alpha2;
        for (int lane = 0; lane < 6; ++lane)
        {
            const int a = virial_a[lane];
            const int b = virial_b[lane];
            virial_ha_[lane] +=
                eg * ((a == b ? static_cast<AccReal>(1) : static_cast<AccReal>(0)) - metric * g[a] * g[b]);
        }

        // F_i,α = (4π/Ω) Z_i Σ_G G_α (exp/G²) (Sr sin + Si cos)
        // from E = (2π/Ω) Σ exp/G² |S|²  (see header notes)
        const AccReal coeff = four_pi_over_vol * gauss / g2;
        for (std::size_t i = 0; i < charges.size(); ++i)
        {
            const AccReal phase = g.dot(positions_bohr_[i]);
            const AccReal scale = coeff * charges[i] * (sg.real() * std::sin(phase) + sg.imag() * std::cos(phase));
            forces_bohr_[i] = forces_bohr_[i] + g * scale;
        }
    });
    e_recip_ *= two_pi_over_vol;
}

} // namespace ATV::cpu::pw::internal
