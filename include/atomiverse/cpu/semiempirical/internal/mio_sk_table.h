/// @file cpu/semiempirical/internal/mio_sk_table.h
/// @brief Reader for transcribed mio-1-1 Slater–Koster tables.
///
/// Internal — not a public API. Data live in `basis_data/dftb_mio_*_tables.h`
/// (SK grid in Bohr, integrals in Hartree). This header owns the one
/// **interpolation + unit convention** every DFTB method must share: Neville
/// interpolation on the uniform Bohr grid, the 5th-order taper past the last
/// point, and the cubic / 5th-order repulsive spline. Methods differ in what
/// they do with H⁰/S (SCC or not) — never in how the parameters are read.
///
/// Ordered pair (Z_A, Z_B) is the SKF filename left–right: `H_sps` is s on A
/// and p on B. For p_A–s_B the caller reads `hopping_sp(Z_B, Z_A, r)` and
/// applies the usual directed angular sign.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/semiempirical/basis_data/dftb_mio_sk_tables.h"

namespace ATV::cpu::semiempirical::internal
{

// The additional ordered pairs have the same sp and spline data as CHNO.
// Only the directions with d on the right need sd and pd columns.
struct MioDPair
{
    basis_data::MioSkPairData sp;
    const double* channels[2][6]; // H, S: sd sigma, pd sigma/pi, dd sigma/pi/delta
};

/// @brief The mio-1-1 parameter set for one ordered element pair.
///
/// Stateless w.r.t. geometry (grids are static `constexpr`); holds a pointer
/// into `kMioSkPairs`. Public units are Atomiverse — Å in, eV out.
class MioSkTable
{
  public:
    /// @brief Look up the transcribed table for ordered (Z_A, Z_B).
    /// @param za Atomic number of the first (row) centre.
    /// @param zb Atomic number of the second (column) centre.
    /// @throws std::runtime_error if the pair is not among H/C/N/O/P/S.
    MioSkTable(int za, int zb)
        : d_(za > 8 || zb > 8 ? lookup_d(za, zb) : nullptr), data_(d_ ? &d_->sp : &lookup(za, zb))
    {
    }

    // H [eV] or overlap, and its radial derivative per Angstrom.
    template <bool Derivative>
    [[nodiscard]] double d_channel(int matrix, int channel, double r) const
    {
        if (d_ == nullptr || matrix < 0 || matrix > 1 || channel < 0 || channel >= 6 ||
            d_->channels[matrix][channel] == nullptr)
        {
            throw std::invalid_argument("MioSkTable: requested d channel is absent for this ordered pair");
        }
        const auto* tab = d_->channels[matrix][channel];
        const double scale = matrix == 0 ? units::kHartreeInEv : 1.;
        if constexpr (Derivative)
            return scale * grid_derivative(tab, r);
        return scale * grid_value(tab, r * units::kAngstromInBohr);
    }

    /// @brief Use an ordered sp grid with the same interpolation convention.
    explicit MioSkTable(const basis_data::MioSkPairData& data) : data_(&data) {}

    /// @brief Range of the tabulated H⁰/S grid, including the taper.
    /// @return Separation beyond which H⁰ and S are identically zero [Å].
    [[nodiscard]] double cutoff() const
    {
        return (static_cast<double>(data_->n_grid) * data_->grid_dist_bohr + basis_data::kMioSk_distFudge_Bohr) *
               units::kBohrInAngstrom;
    }

    [[nodiscard]] double hopping_ss(double r_A) const
    {
        return grid_value(data_->H_sss, r_A * units::kAngstromInBohr) * units::kHartreeInEv;
    }
    [[nodiscard]] double hopping_sp(double r_A) const
    {
        return grid_value(data_->H_sps, r_A * units::kAngstromInBohr) * units::kHartreeInEv;
    }
    [[nodiscard]] double hopping_pps(double r_A) const
    {
        return grid_value(data_->H_pps, r_A * units::kAngstromInBohr) * units::kHartreeInEv;
    }
    [[nodiscard]] double hopping_ppp(double r_A) const
    {
        return grid_value(data_->H_ppp, r_A * units::kAngstromInBohr) * units::kHartreeInEv;
    }

    [[nodiscard]] double overlap_ss(double r_A) const { return grid_value(data_->S_sss, r_A * units::kAngstromInBohr); }
    [[nodiscard]] double overlap_sp(double r_A) const { return grid_value(data_->S_sps, r_A * units::kAngstromInBohr); }
    [[nodiscard]] double overlap_pps(double r_A) const
    {
        return grid_value(data_->S_pps, r_A * units::kAngstromInBohr);
    }
    [[nodiscard]] double overlap_ppp(double r_A) const
    {
        return grid_value(data_->S_ppp, r_A * units::kAngstromInBohr);
    }

    [[nodiscard]] double d_hopping_ss_dr(double r_A) const
    {
        return grid_derivative(data_->H_sss, r_A) * units::kHartreeInEv;
    }
    [[nodiscard]] double d_hopping_sp_dr(double r_A) const
    {
        return grid_derivative(data_->H_sps, r_A) * units::kHartreeInEv;
    }
    [[nodiscard]] double d_hopping_pps_dr(double r_A) const
    {
        return grid_derivative(data_->H_pps, r_A) * units::kHartreeInEv;
    }
    [[nodiscard]] double d_hopping_ppp_dr(double r_A) const
    {
        return grid_derivative(data_->H_ppp, r_A) * units::kHartreeInEv;
    }
    [[nodiscard]] double d_overlap_ss_dr(double r_A) const { return grid_derivative(data_->S_sss, r_A); }
    [[nodiscard]] double d_overlap_sp_dr(double r_A) const { return grid_derivative(data_->S_sps, r_A); }
    [[nodiscard]] double d_overlap_pps_dr(double r_A) const { return grid_derivative(data_->S_pps, r_A); }
    [[nodiscard]] double d_overlap_ppp_dr(double r_A) const { return grid_derivative(data_->S_ppp, r_A); }

    /// @brief Pair repulsive energy from the mio-1-1 spline.
    /// @param r_A Nuclear separation [Å].
    /// @return E_rep(r) [eV]; zero at or beyond the spline cutoff.
    [[nodiscard]] double repulsive(double r_A) const
    {
        const double rr = r_A * units::kAngstromInBohr;
        if (rr < 1e-12 || rr >= data_->rep_cutoff_bohr)
            return 0.0;
        if (rr < data_->x_start_bohr[0])
        {
            const double e_ha = std::exp(-data_->exp_coeffs[0] * rr + data_->exp_coeffs[1]) + data_->exp_coeffs[2];
            return e_ha * units::kHartreeInEv;
        }
        std::size_t lo = 0;
        std::size_t hi = data_->n_spline;
        while (hi - lo > 1)
        {
            const std::size_t mid = (lo + hi) / 2;
            if (data_->x_start_bohr[mid] <= rr)
            {
                lo = mid;
            }
            else
            {
                hi = mid;
            }
        }
        const std::size_t i_match = lo;
        const double dr = rr - data_->x_start_bohr[i_match];
        double e_ha = 0.0;
        if (i_match + 1 < data_->n_spline)
        {
            const double* c = &data_->sp_coeffs[4 * i_match];
            e_ha = c[0] + c[1] * dr + c[2] * dr * dr + c[3] * dr * dr * dr;
        }
        else
        {
            double xh = 1.0;
            for (int ii = 0; ii < 6; ++ii)
            {
                e_ha += data_->sp_last_coeffs[ii] * xh;
                xh *= dr;
            }
        }
        return e_ha * units::kHartreeInEv;
    }

    /// @brief Radial derivative of the mio-1-1 repulsive spline.
    /// @param r_A Nuclear separation [Å].
    /// @return dE_rep/dr [eV/Å].
    [[nodiscard]] double d_repulsive_dr(double r_A) const
    {
        const double rr = r_A * units::kAngstromInBohr;
        if (rr < 1e-12 || rr >= data_->rep_cutoff_bohr)
            return 0.0;
        double de_drr_ha = 0.0;
        if (rr < data_->x_start_bohr[0])
        {
            de_drr_ha = -data_->exp_coeffs[0] * std::exp(-data_->exp_coeffs[0] * rr + data_->exp_coeffs[1]);
        }
        else
        {
            std::size_t lo = 0;
            std::size_t hi = data_->n_spline;
            while (hi - lo > 1)
            {
                const std::size_t mid = (lo + hi) / 2;
                if (data_->x_start_bohr[mid] <= rr)
                {
                    lo = mid;
                }
                else
                {
                    hi = mid;
                }
            }
            const std::size_t i_match = lo;
            const double dr = rr - data_->x_start_bohr[i_match];
            if (i_match + 1 < data_->n_spline)
            {
                const double* c = &data_->sp_coeffs[4 * i_match];
                de_drr_ha = c[1] + 2.0 * c[2] * dr + 3.0 * c[3] * dr * dr;
            }
            else
            {
                const double* c = data_->sp_last_coeffs;
                de_drr_ha = c[1] + 2.0 * c[2] * dr + 3.0 * c[3] * dr * dr + 4.0 * c[4] * dr * dr * dr +
                            5.0 * c[5] * dr * dr * dr * dr;
            }
        }
        return de_drr_ha * units::kHartreeInEv * units::kAngstromInBohr;
    }

  private:
    static const MioDPair* lookup_d(int za, int zb);
    const MioDPair* d_ = nullptr;
    const basis_data::MioSkPairData* data_;

    static const basis_data::MioSkPairData& lookup(int za, int zb)
    {
        for (const auto& kMioSkPair : basis_data::kMioSkPairs)
        {
            if (kMioSkPair.za == za && kMioSkPair.zb == zb)
                return kMioSkPair;
        }
        throw std::runtime_error("MioSkTable: no mio-1-1 table for pair Z=" + std::to_string(za) + "-" +
                                 std::to_string(zb));
    }

    double grid_derivative(const double* tab, double r_A) const
    {
        constexpr double h = 1.0e-5; // Å
        const double rp = (r_A + h) * units::kAngstromInBohr;
        const double rm = std::max(r_A - h, 1.0e-8) * units::kAngstromInBohr;
        return (grid_value(tab, rp) - grid_value(tab, rm)) / (2.0 * h);
    }

    static constexpr int nInterNew = 8;
    static double poly_interp(const double* xp, const double* yp, double xx)
    {
        constexpr int nn = nInterNew;
        // Eight interpolation nodes, indexed from one.
        std::array<double, nn + 1> X{};
        std::array<double, nn + 1> C{};
        std::array<double, nn + 1> D{};
        for (int i = 1; i <= nn; ++i)
        {
            X[static_cast<std::size_t>(i)] = xp[i - 1];
            C[static_cast<std::size_t>(i)] = yp[i - 1];
            D[static_cast<std::size_t>(i)] = yp[i - 1];
        }
        int iCl = static_cast<int>(std::ceil((xx - X[1]) / std::abs(X[2] - X[1])));
        iCl = std::max(iCl, 1);
        iCl = std::min(iCl, nn);
        double yy = yp[iCl - 1];
        iCl = iCl - 1;
        for (int mm = 1; mm <= nn - 1; ++mm)
        {
            for (int ii = 1; ii <= nn - mm; ++ii)
            {
                double rTmp = X[static_cast<std::size_t>(ii)] - X[static_cast<std::size_t>(ii) + mm];
                rTmp = (C[static_cast<std::size_t>(ii) + 1] - D[static_cast<std::size_t>(ii)]) / rTmp;
                C[static_cast<std::size_t>(ii)] = (X[static_cast<std::size_t>(ii)] - xx) * rTmp;
                D[static_cast<std::size_t>(ii)] = (X[static_cast<std::size_t>(ii) + mm] - xx) * rTmp;
            }
            double dyy = 0.0;
            if (2 * iCl < nn - mm)
            {
                dyy = C[static_cast<std::size_t>(iCl) + 1];
            }
            else
            {
                dyy = D[static_cast<std::size_t>(iCl)];
                iCl = iCl - 1;
            }
            yy += dyy;
        }
        return yy;
    }

    double grid_value(const double* tab, double r_bohr) const
    {
        constexpr int nRightInterNew = 4;
        constexpr double deltaR = 1.0e-5;
        const int leng = static_cast<int>(data_->n_grid);
        const double incr = data_->grid_dist_bohr;
        const double rMax = static_cast<double>(leng) * incr + basis_data::kMioSk_distFudge_Bohr;
        const int ind = static_cast<int>(std::floor(r_bohr / incr));
        if (r_bohr >= rMax)
            return 0.0;
        if (ind < leng)
        {
            int iLast = std::min(leng, ind + nRightInterNew);
            iLast = std::max(iLast, nInterNew);
            double xa[nInterNew];
            double ya[nInterNew];
            for (int ii = 1; ii <= nInterNew; ++ii)
            {
                xa[ii - 1] = static_cast<double>(iLast - nInterNew + ii) * incr;
                ya[ii - 1] = tab[iLast - nInterNew + ii - 1];
            }
            return poly_interp(xa, ya, r_bohr);
        }
        const double dr = r_bohr - rMax;
        const int iLast = leng;
        double xa[nInterNew];
        double ya[nInterNew];
        for (int ii = 1; ii <= nInterNew; ++ii)
        {
            xa[ii - 1] = static_cast<double>(iLast - nInterNew + ii) * incr;
            ya[ii - 1] = tab[iLast - nInterNew + ii - 1];
        }
        const double y0 = poly_interp(xa, ya, xa[nInterNew - 1] - deltaR);
        const double y2 = poly_interp(xa, ya, xa[nInterNew - 1] + deltaR);
        const double y1 = ya[nInterNew - 1];
        const double y1p = (y2 - y0) / (2.0 * deltaR);
        const double y1pp = (y2 + y0 - 2.0 * y1) / (deltaR * deltaR);
        const double dx = -basis_data::kMioSk_distFudge_Bohr;
        const double invdx = -1.0 / basis_data::kMioSk_distFudge_Bohr;
        const double dx1 = y1p * dx;
        const double dx2 = y1pp * dx * dx;
        const double dd = 10.0 * y1 - 4.0 * dx1 + 0.5 * dx2;
        const double ee = -15.0 * y1 + 7.0 * dx1 - 1.0 * dx2;
        const double ff = 6.0 * y1 - 3.0 * dx1 + 0.5 * dx2;
        const double xr = dr * invdx;
        return ((ff * xr + ee) * xr + dd) * xr * xr * xr;
    }
};

} // namespace ATV::cpu::semiempirical::internal
