/// @file src/core/pppm_accuracy.cpp
/// @brief Accuracy → (α, mesh) for ik PPPM.
///
/// Scope and deviations: core/pppm_accuracy.h.
#include "atomiverse/core/pppm_accuracy.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "atomiverse/core/pppm_ik.h"
#include "atomiverse/core/units.h"

namespace ATV::longrange
{
namespace
{

constexpr int kLarge = 10000;      // iterations of the α adjustment
constexpr double kSmall = 0.00001; // |f| convergence [force]
constexpr int kOffset = 16384;     // grid size bound

// Coefficients of the ik error estimate [order][m], JCP 109, 7698 (1998).
double acons(int order, int m)
{
    static const double a[8][7] = {
        {0, 0, 0, 0, 0, 0, 0},
        {2.0 / 3.0, 0, 0, 0, 0, 0, 0},
        {1.0 / 50.0, 5.0 / 294.0, 0, 0, 0, 0, 0},
        {1.0 / 588.0, 7.0 / 1440.0, 21.0 / 3872.0, 0, 0, 0, 0},
        {1.0 / 4320.0, 3.0 / 1936.0, 7601.0 / 2271360.0, 143.0 / 28800.0, 0, 0, 0},
        {1.0 / 23232.0, 7601.0 / 13628160.0, 143.0 / 69120.0, 517231.0 / 106536960.0, 106640677.0 / 11737571328.0, 0,
         0},
        {691.0 / 68140800.0, 13.0 / 57600.0, 47021.0 / 35512320.0, 9694607.0 / 2095994880.0,
         733191589.0 / 59609088000.0, 326190917.0 / 11700633600.0, 0},
        {1.0 / 345600.0, 3617.0 / 35512320.0, 745739.0 / 838397952.0, 56399353.0 / 12773376000.0,
         25091609.0 / 1560084480.0, 1755948832039.0 / 36229939200000.0, 4887769399.0 / 37838389248.0},
    };
    return a[order][m];
}

// Check before converting a spacing or a tilted count to an integer.
int grid_count(double intervals)
{
    if (!(intervals >= 0.0 && intervals < kOffset - 1))
        throw std::invalid_argument("pppm_from_accuracy: PPPM grid is too large");
    return static_cast<int>(intervals) + 1;
}

// The restricted-triclinic box of a cell (core/pppm_ik.h pppm_reduced_box) with
// its inverse and the transposed maps.
struct ReducedBox
{
    double h[6] = {};
    double h_inv[6] = {};
    bool triclinic = false;
    [[nodiscard]] double prd(int d) const { return h[d]; }
    // KSpace::lamda2xT: v = H^T λ with the tilts as |tilt|.
    void lamda2xT(const double* lamda, double* v) const
    {
        const double l0 = lamda[0];
        const double l1 = lamda[1];
        const double l2 = lamda[2];
        v[0] = h[0] * l0;
        v[1] = std::fabs(h[5]) * l0 + h[1] * l1;
        v[2] = std::fabs(h[4]) * l0 + std::fabs(h[3]) * l1 + h[2] * l2;
    }
    // KSpace::x2lamdaT: λ = H^{-T} v.
    void x2lamdaT(const double* v, double* lamda) const
    {
        const double v0 = v[0];
        const double v1 = v[1];
        const double v2 = v[2];
        lamda[0] = h_inv[0] * v0;
        lamda[1] = h_inv[5] * v0 + h_inv[1] * v1;
        lamda[2] = h_inv[4] * v0 + h_inv[3] * v1 + h_inv[2] * v2;
    }
};

ReducedBox reduced_box(const double* cell)
{
    ReducedBox box;
    double* h = box.h;
    pppm_reduced_box(cell, h);
    if (!(h[0] > 0) || !(h[1] > 0) || !(h[2] > 0))
        throw std::invalid_argument("pppm_from_accuracy: cell must have a positive volume");
    // Inverse of the upper-triangular cell matrix.
    double* hi = box.h_inv;
    hi[0] = 1.0 / h[0];
    hi[1] = 1.0 / h[1];
    hi[2] = 1.0 / h[2];
    hi[3] = -h[3] / (h[1] * h[2]);
    hi[4] = (h[3] * h[5] - h[1] * h[4]) / (h[0] * h[1] * h[2]);
    hi[5] = -h[5] / (h[0] * h[1]);
    box.triclinic = h[3] != 0.0 || h[4] != 0.0 || h[5] != 0.0;
    return box;
}

// The state carried between the mesh choice, the α adjustment and the final
// estimate.
struct Solver
{
    ReducedBox box;
    int order = 6;
    long long natoms = 0;
    double q2 = 0.0;       // qsqsum · qqrd2e [energy·length]
    double cutoff = 0.0;   // [Å]
    double accuracy = 0.0; // absolute [force]
    double g_ewald = 0.0;  // [1/Å]
    int n[3] = {0, 0, 0};
    double h[3] = {0, 0, 0};

    [[nodiscard]] double volume() const { return box.prd(0) * box.prd(1) * box.prd(2); }

    [[nodiscard]] double estimate(double hd, double prd) const
    {
        return pppm_estimate_ik_error(hd, prd, natoms, q2, g_ewald, order);
    }

    // Reciprocal-space force error estimate for ik differentiation.
    [[nodiscard]] double df_kspace() const
    {
        const double lprx = estimate(h[0], box.prd(0));
        const double lpry = estimate(h[1], box.prd(1));
        const double lprz = estimate(h[2], box.prd(2));
        return std::sqrt(lprx * lprx + lpry * lpry + lprz * lprz) / std::numbers::sqrt3;
    }

    [[nodiscard]] double df_rspace() const
    {
        return 2.0 * q2 * std::exp(-g_ewald * g_ewald * cutoff * cutoff) /
               std::sqrt(static_cast<double>(natoms) * cutoff * volume());
    }

    // Real-space minus reciprocal-space error, the function whose root is α.
    [[nodiscard]] double newton_raphson_f() const { return df_rspace() - df_kspace(); }

    // Forward difference [f(g + step) - f(g)] / step. Evaluate the increments
    // before subtracting the real and reciprocal errors: direct subtraction of
    // rounded errors amplifies cell-rotation roundoff.
    [[nodiscard]] double derivf() const
    {
        constexpr double step = 1e-6;
        const double upper = g_ewald + step;
        const double dg = upper - g_ewald;
        const double real_change = df_rspace() * std::expm1(-dg * (upper + g_ewald) * cutoff * cutoff);

        // Each term of the squared ik error is proportional to g^power,
        // power = 2*order + 2*m + 1. Its increment is the upper term
        // times 1 - (g/upper)^power, also for very small relative steps.
        const double log_ratio = std::log1p(-dg / upper);
        double square_change = 0.0;
        double upper_square = 0.0;
        for (int d = 0; d < 3; ++d)
        {
            const double x = h[d] * upper;
            const double prd = box.prd(d);
            const double weight = std::pow(x, 2 * order) / (prd * prd * prd);
            for (int m = 0; m < order; ++m)
            {
                const double term = weight * acons(order, m) * std::pow(x, 2 * m);
                upper_square += term;
                square_change -= term * std::expm1((2 * order + 2 * m + 1) * log_ratio);
            }
        }
        // sqrt(A) - sqrt(B) = (A - B) / (sqrt(A) + sqrt(B)).
        const double prefactor = upper * std::sqrt(2.0 * units::pi) / (3.0 * natoms);
        const double upper_error = q2 * std::sqrt(prefactor * upper_square);
        const double sum_error = upper_error + df_kspace();
        const double mesh_change = sum_error > 0.0 ? (q2 * prefactor * square_change) * (q2 / sum_error) : 0.0;
        return (real_change - mesh_change) / step;
    }

    // Newton iteration for the α that balances the two errors.
    void adjust_gewald()
    {
        for (int i = 0; i < kLarge; ++i)
        {
            const double dfx = derivf();
            if (dfx == 0.0 || dfx != dfx)
                break;
            double dx = newton_raphson_f() / dfx;
            while (g_ewald - dx <= 0.0)
                dx *= 0.5;
            g_ewald -= dx;
            if (std::fabs(newton_raphson_f()) < kSmall)
                return;
        }
        throw std::runtime_error("pppm_from_accuracy: could not solve for the Ewald parameter");
    }

    // Smallest mesh that meets the accuracy, for ik differentiation of a fully
    // periodic cell.
    void set_grid_global(bool gridflag)
    {
        const double xprd = box.prd(0);
        const double yprd = box.prd(1);
        const double zprd = box.prd(2);
        if (!gridflag)
        {
            h[0] = h[1] = h[2] = 1.0 / g_ewald;
            // The error is evaluated before the mesh grows (the loop exits one
            // point past the first passing h).
            const double prd[3] = {xprd, yprd, zprd};
            for (int d = 0; d < 3; ++d)
            {
                n[d] = grid_count(prd[d] / h[d]);
                double err = estimate(h[d], prd[d]);
                while (err > accuracy)
                {
                    err = estimate(h[d], prd[d]);
                    ++n[d];
                    h[d] = prd[d] / n[d];
                    if (n[d] >= kOffset)
                        throw std::invalid_argument("pppm_from_accuracy: PPPM grid is too large");
                }
            }
            if (box.triclinic)
            {
                double tmp[3] = {n[0] / xprd, n[1] / yprd, n[2] / zprd};
                box.lamda2xT(tmp, tmp);
                for (int d = 0; d < 3; ++d)
                    n[d] = grid_count(tmp[d]);
            }
        }
        for (int& d : n)
        {
            if (d >= kOffset)
                throw std::invalid_argument("pppm_from_accuracy: PPPM grid is too large");
            d = pppm_fft_size(std::max(d, order + 1));
        }
        if (!box.triclinic)
        {
            h[0] = xprd / n[0];
            h[1] = yprd / n[1];
            h[2] = zprd / n[2];
        }
        else
        {
            double tmp[3] = {static_cast<double>(n[0]), static_cast<double>(n[1]), static_cast<double>(n[2])};
            box.x2lamdaT(tmp, tmp);
            for (int d = 0; d < 3; ++d)
                h[d] = 1.0 / tmp[d];
        }
        for (int d : n)
        {
            if (d >= kOffset)
                throw std::invalid_argument("pppm_from_accuracy: PPPM grid is too large");
        }
    }
};

} // namespace

double pppm_estimate_ik_error(double h, double prd, long long natoms, double q2, double alpha, int order)
{
    if (order < 1 || order > kPppmAccuracyMaxOrder)
        throw std::invalid_argument("pppm_estimate_ik_error: order must be in [1, 7]");
    if (natoms == 0)
        return 0.0;
    double sum = 0.0;
    for (int m = 0; m < order; ++m)
        sum += acons(order, m) * std::pow(h * alpha, 2.0 * m);
    return q2 * std::pow(h * alpha, static_cast<double>(order)) *
           std::sqrt(alpha * prd * std::sqrt(2.0 * units::pi) * sum / static_cast<double>(natoms)) / (prd * prd);
}

PppmAccuracyResult pppm_from_accuracy(const PppmAccuracyRequest& req)
{
    const bool relative = req.kind == PppmAccuracyKind::relative;
    if (!(req.accuracy > 0.0) || !std::isfinite(req.accuracy))
        throw std::invalid_argument("pppm_from_accuracy: accuracy must be finite and > 0");
    if (relative && req.accuracy > 1.0)
        throw std::invalid_argument("pppm_from_accuracy: accuracy must be in (0, 1] (relative)");
    if (!(req.cutoff > 0.0) || !std::isfinite(req.cutoff))
        throw std::invalid_argument("pppm_from_accuracy: cutoff must be finite and > 0");
    if (req.order < 3 || req.order > kPppmAccuracyMaxOrder)
        throw std::invalid_argument("pppm_from_accuracy: order must be in [3, 7], got " + std::to_string(req.order));
    if (req.natoms <= 0)
        throw std::invalid_argument("pppm_from_accuracy: natoms must be > 0");
    if (!(req.qsqsum >= 0.0) || !std::isfinite(req.qsqsum))
        throw std::invalid_argument("pppm_from_accuracy: qsqsum must be finite and >= 0");
    const bool any_mesh = req.mesh[0] > 0 || req.mesh[1] > 0 || req.mesh[2] > 0;
    const bool gridflag = req.mesh[0] > 0 && req.mesh[1] > 0 && req.mesh[2] > 0;
    if ((any_mesh && !gridflag) || req.mesh[0] < 0 || req.mesh[1] < 0 || req.mesh[2] < 0)
        throw std::invalid_argument("pppm_from_accuracy: mesh must be all zero (derive) or all > 0");
    if (!std::isfinite(req.alpha))
        throw std::invalid_argument("pppm_from_accuracy: alpha must be finite");
    const bool gewaldflag = req.alpha > 0.0;

    Solver s;
    s.box = reduced_box(req.cell);
    s.order = req.order;
    s.natoms = req.natoms;
    s.cutoff = req.cutoff;
    // Unit force between two charges and Σq² in the request's units.
    const units::UnitSystem& us = req.unit_system;
    const double two_charge_force = us.two_charge_force();
    if (!(two_charge_force > 0.0) || !(us.coulomb_constant() > 0.0))
    {
        throw std::invalid_argument("pppm_from_accuracy: unit system two_charge_force and qqrd2e "
                                    "must be > 0");
    }
    s.q2 = req.qsqsum * us.coulomb_constant();
    s.accuracy = relative ? req.accuracy * two_charge_force : req.accuracy;

    // Initial α estimate.
    if (!gewaldflag)
    {
        if (s.q2 == 0.0)
            throw std::invalid_argument("pppm_from_accuracy: an uncharged system needs a fixed alpha");
        double g = s.accuracy * std::sqrt(static_cast<double>(s.natoms) * s.cutoff * s.volume()) / (2.0 * s.q2);
        if (g >= 1.0)
        {
            g = (1.35 - 0.15 * std::log(s.accuracy)) / s.cutoff;
        }
        else
        {
            g = std::sqrt(-std::log(g)) / s.cutoff;
        }
        if (!(g > 0.0) || !std::isfinite(g))
            throw std::invalid_argument("pppm_from_accuracy: target gives no finite positive alpha");
        s.g_ewald = g;
    }
    else
    {
        s.g_ewald = req.alpha;
    }
    if (gridflag)
    {
        for (int d = 0; d < 3; ++d)
            s.n[d] = req.mesh[d];
    }

    s.set_grid_global(gridflag);
    if (!gewaldflag)
        s.adjust_gewald();

    PppmAccuracyResult out;
    out.alpha = s.g_ewald;
    for (int d = 0; d < 3; ++d)
        out.mesh[d] = s.n[d];
    out.order = s.order;
    out.df_kspace = s.df_kspace();
    out.df_real = s.df_rspace();
    // Final error estimate; the real-space part is evaluated analytically, so
    // it adds no table term.
    out.accuracy_absolute = std::sqrt(out.df_kspace * out.df_kspace + out.df_real * out.df_real);
    out.accuracy_relative = out.accuracy_absolute / two_charge_force;
    return out;
}

} // namespace ATV::longrange
