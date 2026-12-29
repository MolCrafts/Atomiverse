/// @file src/cpu/vibration/phonon_dispersion.cpp
/// @brief Fourier dynamical matrix + \(\omega(\mathbf{q})\) [cm⁻¹].

#include "atomiverse/cpu/vibration/phonon_dispersion.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/containers/xtensor.hpp>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/internal/cartesian_hessian.h"
#include "atomiverse/cpu/electronic/spectrum.h"
#include "atomiverse/cpu/vibration/atomic_masses.h"
#include "atomiverse/cpu/vibration/internal/phonon_dimensions.h"
#include "atomiverse/cpu/vibration/nist_constants.h"
#include "atomiverse/cpu/vibration/supercell.h"

namespace ATV::cpu::vib
{

namespace
{

constexpr double kTwoPi = 6.28318530717958647692;

/// @brief Encode home-cell unit atom → supercell index at (ia,ib,ic).
int encode_sc(int ia, int ib, int ic, int iu, int n_unit, int nb, int nc)
{
    return ((ia * nb + ib) * nc + ic) * n_unit + iu;
}

// First column of the home block equivalent to the pair (origin, partner).
int home_offset(int origin, int partner, int width, int na, int nb, int nc)
{
    const int a = (partner / (nb * nc) - origin / (nb * nc) + na) % na;
    const int b = (partner / nc % nb - origin / nc % nb + nb) % nb;
    const int c = (partner % nc - origin % nc + nc) % nc;
    return encode_sc(a, b, c, 0, width, nb, nc);
}

// Fold equivalent origins once per path. For relative cell R, use the
// mean of H(S, S+R) over S (indices modulo the supercell). At Gamma this
// sums all cell pairs, preserving symmetry and the projected row sums.
xt::xtensor<double, 2> average_cell_origins(const xt::xtensor<double, 2>& h, int n, int na, int nb, int nc)
{
    const int cells = na * nb * nc;
    const int width = 3 * n;
    xt::xtensor<long double, 2> sums = xt::zeros<long double>({width, width * cells});
    for (int origin = 0; origin < cells; ++origin)
    {
        for (int partner = 0; partner < cells; ++partner)
        {
            const int offset = home_offset(origin, partner, width, na, nb, nc);
            for (int i = 0; i < width; ++i)
            {
                for (int j = 0; j < width; ++j)
                    sums(i, offset + j) += h(origin * width + i, partner * width + j);
            }
        }
    }
    return xt::cast<double>(sums / cells);
}

using Translation = std::array<int, 3>;
using QPoint = std::array<double, 3>;
using Matrix = xt::xtensor<std::complex<double>, 2>;

// For a shortest separation of length r, every tied image lies within
// r / face_height of the origin along each fractional coordinate. This
// bound also covers skew cells where rounding each coordinate fails.
void shortest_translations(const cpu::Box& super, const Vec3& delta, Translation cell, Translation repeats,
                           std::vector<Translation>& images)
{
    Vec3 nearest = delta;
    super.min_image(nearest[0], nearest[1], nearest[2]);
    const double r = nearest.norm();
    const double tol = 64 * std::numeric_limits<double>::epsilon() * std::max(r, delta.norm());
    const auto frac = super.to_fractional(delta);
    Translation lo;
    Translation hi;
    for (int d = 0; d < 3; ++d)
    {
        const double bound = (r + tol) / super.face_height(d);
        const double lower = std::ceil(-frac[d] - bound);
        const double upper = std::floor(-frac[d] + bound);
        // Both the loop increment and cell + image * repeats must fit.
        constexpr double limit = std::numeric_limits<int>::max();
        if (!(lower <= upper && lower >= -limit / repeats[d] && upper < limit &&
              upper <= (limit - cell[d]) / repeats[d]))
            throw std::invalid_argument("PhononDispersion: lattice image outside the index range");
        lo[d] = static_cast<int>(lower);
        hi[d] = static_cast<int>(upper);
    }
    images.clear();
    for (int a = lo[0]; a <= hi[0]; ++a)
    {
        for (int b = lo[1]; b <= hi[1]; ++b)
        {
            for (int c = lo[2]; c <= hi[2]; ++c)
            {
                const auto shift =
                    super.to_cartesian({static_cast<double>(a), static_cast<double>(b), static_cast<double>(c)});
                if ((delta + shift).norm() <= r + tol)
                    images.push_back({cell[0] + a * repeats[0], cell[1] + b * repeats[1], cell[2] + c * repeats[2]});
            }
        }
    }
    if (images.empty())
        throw std::runtime_error("PhononDispersion: no shortest lattice image found");
}

struct FourierSum
{
    const xt::xtensor<double, 2>& hessian;
    const cpu::Frame& unit;
    int na, nb, nc;

    struct Block
    {
        int i, j, partner;
        double weight;
    };
    std::map<Translation, std::vector<Block>> groups;

    void interpolate_images()
    {
        const Translation repeats{na, nb, nc};
        auto lattice = unit.box.cell();
        for (int d = 0; d < 3; ++d)
        {
            for (int k = 0; k < 3; ++k)
                lattice(k, d) *= repeats[d];
        }
        cpu::Box super;
        super.set_cell(lattice);
        if (!(super.volume() > 0))
        {
            throw std::invalid_argument("PhononDispersion: interpolation "
                                        "requires a periodic unit cell");
        }
        const int n = unit.nlocal();
        const auto x = unit.span(kAtom_x);
        const auto y = unit.span(kAtom_y);
        const auto z = unit.span(kAtom_z);
        std::vector<Translation> images;
        for (int a = 0; a < na; ++a)
        {
            for (int b = 0; b < nb; ++b)
            {
                for (int c = 0; c < nc; ++c)
                {
                    const auto offset =
                        unit.box.to_cartesian({static_cast<double>(a), static_cast<double>(b), static_cast<double>(c)});
                    for (int i = 0; i < n; ++i)
                    {
                        for (int j = 0; j < n; ++j)
                        {
                            const Vec3 delta{x[j] - x[i], y[j] - y[i], z[j] - z[i]};
                            shortest_translations(super, offset + delta, {a, b, c}, repeats, images);
                            const int partner = encode_sc(a, b, c, j, n, nb, nc);
                            for (const auto& t : images)
                                groups[t].push_back({i, j, partner, 1.0 / images.size()});
                        }
                    }
                }
            }
        }
    }

    Matrix at(const QPoint& q)
    {
        const int n = unit.nlocal();
        Matrix C = xt::zeros<std::complex<double>>({3 * n, 3 * n});
        auto phase = [&](int a, int b, int c) { return std::polar(1.0, kTwoPi * (q[0] * a + q[1] * b + q[2] * c)); };
        auto add = [&](int i, int j, int partner, std::complex<double> w) {
            for (int a = 0; a < 3; ++a)
            {
                for (int b = 0; b < 3; ++b)
                    C(3 * i + a, 3 * j + b) += hessian(3 * i + a, 3 * partner + b) * w;
            }
        };
        // All periodic images have identical phases on the supercell grid.
        // Preserve the raw sum and accumulation order for DFPT callers.
        if (q[0] * na == std::round(q[0] * na) && q[1] * nb == std::round(q[1] * nb) &&
            q[2] * nc == std::round(q[2] * nc))
        {
            for (int a = 0; a < na; ++a)
            {
                for (int b = 0; b < nb; ++b)
                {
                    for (int c = 0; c < nc; ++c)
                    {
                        const auto w = phase(a, b, c);
                        for (int i = 0; i < n; ++i)
                        {
                            for (int j = 0; j < n; ++j)
                                add(i, j, encode_sc(a, b, c, j, n, nb, nc), w);
                        }
                    }
                }
            }
        }
        else
        {
            if (groups.empty())
                interpolate_images();
            for (const auto& [t, blocks] : groups)
            {
                const auto w = phase(t[0], t[1], t[2]);
                for (const auto& block : blocks)
                    add(block.i, block.j, block.partner, w * block.weight);
            }
        }
        return C;
    }
};

/// @brief Mass-weighted Hermitian dynamical matrix at one q [Hartree/Bohr²/amu].
Matrix dynamical_matrix_q(Matrix D, const std::vector<double>& mass)
{
    const int dim = static_cast<int>(D.shape(0));
    for (int i = 0; i < dim; ++i)
    {
        for (int j = 0; j < dim; ++j)
        {
            D(i, j) *= nist::EV_PER_ANG2_TO_HARTREE_PER_BOHR2 *
                       (1.0 / std::sqrt(mass[static_cast<std::size_t>(i / 3)])) *
                       (1.0 / std::sqrt(mass[static_cast<std::size_t>(j / 3)]));
        }
    }

    // Enforce Hermiticity (numerical FD noise).
    for (int p = 0; p < dim; ++p)
    {
        for (int q = p; q < dim; ++q)
        {
            const auto s = 0.5 * (D(p, q) + std::conj(D(q, p)));
            D(p, q) = s;
            D(q, p) = std::conj(s);
        }
    }
    return D;
}

/// @brief Eigenvalues of a Hermitian matrix via the real 2n embedding.
///
/// For \(H = A + iB\) (A symmetric, B skew), the real symmetric block matrix
/// \(\begin{bmatrix}A & -B\\ B & A\end{bmatrix}\) has each eigenvalue of H
/// with multiplicity two. Returns the unique eigenvalues (ascending), taking
/// the even-index of the paired spectrum after sort.
std::vector<double> hermitian_eigenvalues(const xt::xtensor<std::complex<double>, 2>& H)
{
    const int n = static_cast<int>(H.shape(0));
    if (n == 0)
        return {};
    if (static_cast<int>(H.shape(1)) != n)
        throw std::invalid_argument("hermitian_eigenvalues: matrix must be square");

    xt::xtensor<double, 2> R = xt::zeros<double>({2 * n, 2 * n});
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            const double a = H(i, j).real();
            const double b = H(i, j).imag();
            // [ A, -B ; B, A ]
            R(i, j) = a;
            R(i, j + n) = -b;
            R(i + n, j) = b;
            R(i + n, j + n) = a;
        }
    }

    auto [evals, evecs] = xt::linalg::eigh(R);
    // Paired spectrum: after ascending sort, take every other value by
    // averaging each consecutive pair (they should match to roundoff).
    std::vector<double> lam(static_cast<std::size_t>(n));
    for (int k = 0; k < n; ++k)
    {
        const double e0 = evals(2 * k);
        const double e1 = evals(2 * k + 1);
        lam[static_cast<std::size_t>(k)] = 0.5 * (e0 + e1);
    }
    return lam;
}

std::vector<double> lambdas_to_cm(const std::vector<double>& lambdas)
{
    const double au2cm = nist::au2wavenumber();
    std::vector<double> w(lambdas.size());
    for (std::size_t k = 0; k < lambdas.size(); ++k)
    {
        const double lambda = lambdas[k];
        if (lambda < 0.0)
        {
            w[k] = -std::sqrt(-lambda) * au2cm;
        }
        else
        {
            w[k] = std::sqrt(lambda) * au2cm;
        }
    }
    std::ranges::sort(w);
    return w;
}

std::vector<double> omega_at_q(Matrix C, const std::vector<double>& mass)
{
    auto D = dynamical_matrix_q(std::move(C), mass);
    auto lam = hermitian_eigenvalues(D);
    return lambdas_to_cm(lam);
}

void validate_inputs(const xt::xtensor<double, 2>& hessian_sc, const cpu::Frame& unit, int na, int nb, int nc)
{
    const int n_unit = unit.nlocal();
    const int n_sc = internal::supercell_atoms(n_unit, na, nb, nc);
    const int dim = 3 * n_sc;
    if (hessian_sc.shape(0) != static_cast<std::size_t>(dim) || hessian_sc.shape(1) != static_cast<std::size_t>(dim))
    {
        throw std::invalid_argument("PhononDispersion: hessian shape [" + std::to_string(hessian_sc.shape(0)) + "," +
                                    std::to_string(hessian_sc.shape(1)) + "] does not match 3 N_sc = " +
                                    std::to_string(dim) + " (N_unit=" + std::to_string(n_unit) + ", supercell " +
                                    std::to_string(na) + "x" + std::to_string(nb) + "x" + std::to_string(nc) + ")");
    }
}

void validate_geometry(const Frame& unit, const Frame& supercell, int na, int nb, int nc)
{
    if (supercell.nlocal() != unit.nlocal() * na * nb * nc)
        throw std::invalid_argument("PhononDispersion: supercell atom count does not match repeats");
    for (const auto* frame : {&unit, &supercell})
    {
        const auto& box = frame->box;
        if (box.periodic() != std::array{true, true, true} || !(box.volume() > 0) || !std::isfinite(box.volume()) ||
            !std::isfinite(box.cell().norm()))
            throw std::invalid_argument("PhononDispersion: supply fully periodic nonsingular cells");
        if (!frame->has("atoms", kAtom_atomic_number.key))
            throw std::invalid_argument("PhononDispersion: supply atoms.atomic_number in both frames");
    }

    const auto expected = expand_supercell(unit, na, nb, nc);
    const double tolerance = 64 * std::numeric_limits<StorageReal>::epsilon() * expected.box.cell().norm();
    if (!std::isfinite(tolerance) || !((supercell.box.cell() - expected.box.cell()).norm() <= tolerance))
        throw std::invalid_argument("PhononDispersion: supercell lattice must match the diagonal repeats");
    const auto species = supercell.span(kAtom_atomic_number);
    const auto basis = expected.span(kAtom_atomic_number);
    const auto x = supercell.span(kAtom_x);
    const auto y = supercell.span(kAtom_y);
    const auto z = supercell.span(kAtom_z);
    const auto ex = expected.span(kAtom_x);
    const auto ey = expected.span(kAtom_y);
    const auto ez = expected.span(kAtom_z);
    for (int i = 0; i < supercell.nlocal(); ++i)
    {
        Vec3 delta{x[i] - ex[i], y[i] - ey[i], z[i] - ez[i]};
        if (!std::isfinite(delta.norm()))
            throw std::invalid_argument("PhononDispersion: supply finite Cartesian positions");
        expected.box.min_image(delta[0], delta[1], delta[2]);
        if (species[i] != basis[i] || !(delta.norm() <= tolerance))
            throw std::invalid_argument("PhononDispersion: supercell sites must follow image then basis order");
    }
}

// Translation invariance means H(R,S) = H(0,S-R mod repeats). Compare contiguous
// rows within each block, including entries the Fourier sum never reads.
void validate_blocks(const xt::xtensor<double, 2>& h, int n, int na, int nb, int nc)
{
    const int width = 3 * n;
    const int cells = na * nb * nc;
    for (int r = 0; r < cells; ++r)
    {
        for (int s = 0; s < cells; ++s)
        {
            const int home = home_offset(r, s, width, na, nb, nc);
            for (int i = 0; i < width; ++i)
            {
                const int row = r * width + i;
                for (int j = 0; j < width; ++j)
                {
                    const int col = s * width + j;
                    const double value = h(row, col);
                    const double reference = h(i, home + j);
                    if (std::abs(value - reference) > 1e-10 * std::max(1.0, std::abs(reference)))
                        throw std::invalid_argument("PhononDispersion: Hessian blocks must agree under translation");
                }
            }
        }
    }
}

std::vector<double> masses_from_frame(const cpu::Frame& unit)
{
    const int n = unit.nlocal();
    std::vector<double> mass(static_cast<std::size_t>(n));
    const auto type = unit.span(kAtom_atomic_number);
    for (int i = 0; i < n; ++i)
        mass[static_cast<std::size_t>(i)] = mass_amu(static_cast<int>(type[i]));
    return mass;
}

} // namespace

xt::xtensor<std::complex<double>, 2> PhononDispersion::force_constants_at_q(const xt::xtensor<double, 2>& hessian_sc,
                                                                            const cpu::Frame& unit, int na, int nb,
                                                                            int nc, const std::array<double, 3>& q_frac,
                                                                            double* max_asymmetry) const
{
    validate_inputs(hessian_sc, unit, na, nb, nc);
    const int dim = 3 * unit.nlocal();
    auto C = FourierSum{hessian_sc, unit, na, nb, nc, {}}.at(q_frac);

    if (max_asymmetry)
    {
        double asymmetry = 0;
        for (int i = 0; i < dim; ++i)
        {
            for (int j = i; j < dim; ++j)
                asymmetry = std::max(asymmetry, 0.5 * std::abs(C(i, j) - std::conj(C(j, i))));
        }
        *max_asymmetry = asymmetry;
    }
    return C;
}

void PhononDispersion::set_qfrac(std::vector<std::array<double, 3>> qfrac)
{
    for (const auto& q : qfrac)
    {
        if (!std::ranges::all_of(q, [](double x) { return std::isfinite(x); }))
            throw std::invalid_argument("PhononDispersion: qfrac must contain finite fractional coordinates");
    }
    qfrac_ = std::move(qfrac);
}

void PhononDispersion::set_diamond_path(int n_seg) { qfrac_ = electronic::fcc_band_path(n_seg); }

PhononDispersionResult PhononDispersion::compute(const xt::xtensor<double, 2>& hessian_sc, const cpu::Frame& unit,
                                                 int na, int nb, int nc, bool average_origins) const
{
    validate_inputs(hessian_sc, unit, na, nb, nc);
    const int n_unit = unit.nlocal();
    const auto mass = masses_from_frame(unit);

    PhononDispersionResult out;
    if (qfrac_.empty())
    {
        PhononDispersion path;
        path.set_diamond_path();
        out.qfrac = std::move(path.qfrac_);
    }
    else
    {
        out.qfrac = qfrac_;
    }
    out.n_atoms_unit = n_unit;
    out.n_branches = 3 * n_unit;
    out.na = na;
    out.nb = nb;
    out.nc = nc;
    out.frequencies_cm.reserve(out.qfrac.size());

    xt::xtensor<double, 2> averaged;
    const bool fold = average_origins && na * nb * nc > 1;
    if (fold)
        averaged = average_cell_origins(hessian_sc, n_unit, na, nb, nc);
    FourierSum sum{fold ? averaged : hessian_sc, unit, na, nb, nc, {}};
    for (const auto& q : out.qfrac)
        out.frequencies_cm.push_back(omega_at_q(sum.at(q), mass));
    return out;
}

PhononDispersionResult PhononDispersion::compute_from_cartesian(const Frame& unit, const Frame& supercell,
                                                                const xt::xtensor<double, 2>& hessian, int na, int nb,
                                                                int nc) const
{
    ATV::internal::validate_cartesian_hessian(hessian, internal::phonon_dimension(unit.nlocal(), na, nb, nc));
    validate_geometry(unit, supercell, na, nb, nc);
    validate_blocks(hessian, unit.nlocal(), na, nb, nc);
    return compute(hessian, unit, na, nb, nc);
}

std::vector<double> PhononDispersion::frequencies_at_q(const xt::xtensor<double, 2>& hessian_sc, const cpu::Frame& unit,
                                                       int na, int nb, int nc,
                                                       const std::array<double, 3>& q_frac) const
{
    validate_inputs(hessian_sc, unit, na, nb, nc);
    const auto mass = masses_from_frame(unit);
    FourierSum sum{hessian_sc, unit, na, nb, nc, {}};
    return omega_at_q(sum.at(q_frac), mass);
}

} // namespace ATV::cpu::vib
