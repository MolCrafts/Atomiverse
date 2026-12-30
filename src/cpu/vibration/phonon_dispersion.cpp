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

#include <xtensor/containers/xtensor.hpp>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/internal/cartesian_hessian.h"
#include "atomiverse/cpu/electronic/spectrum.h"
#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/linalg/internal/lapack.h"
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

// JOBZ=N consumes D in place. Column-major interpretation transposes
// the Hermitian matrix, preserving eigenvalues but conjugating modes.
// ZHEEVD needs only N+1 complex, N real and one integer work entry here.
std::vector<double> hermitian_eigenvalues(Matrix D)
{
    const int n = static_cast<int>(D.shape(0));
    const int lwork = n + 1;
    const int liwork = 1;
    std::vector<std::complex<double>> work(lwork);
    std::vector<double> rwork(n);
    std::vector<double> values(n);
    int iwork = 0;
    int info = 0;
    zheevd_("N", "L", &n, reinterpret_cast<double*>(D.data()), &n, values.data(),
            reinterpret_cast<double*>(work.data()), &lwork, rwork.data(), &n, &iwork, &liwork, &info);
    if (info != 0)
        throw std::runtime_error("PhononDispersion: zheevd failed with info=" + std::to_string(info));
    return values;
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
    // Signed square root preserves ascending eigenvalue and column order.
    return w;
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
    if (!unit.has("atoms", kAtom_atomic_number.key))
        throw std::invalid_argument("PhononDispersion: supply atoms.atomic_number for mass weighting");
    const auto type = unit.span(kAtom_atomic_number);
    for (int i = 0; i < n; ++i)
        mass[static_cast<std::size_t>(i)] = mass_amu(static_cast<int>(type[i]));
    return mass;
}

using Tensor = std::array<std::array<double, 3>, 3>;

// Validate the full response even when the batch probes a single axis.
std::array<double, 9> response_cholesky(const std::vector<Tensor>& born, const Tensor& dielectric)
{
    std::array<double, 9> eps{};
    for (int a = 0; a < 3; ++a)
    {
        for (int b = 0; b < 3; ++b)
        {
            const double e = dielectric[a][b];
            if (!std::isfinite(e) || std::abs(e - dielectric[b][a]) >
                                         64 * std::numeric_limits<double>::epsilon() * std::max(1.0, std::abs(e)))
                throw std::invalid_argument("PhononDispersion: supply a finite symmetric dielectric tensor");
            eps[3 * b + a] = e;
            long double sum = 0;
            long double scale = 0;
            for (const auto& z : born)
            {
                if (!std::isfinite(z[a][b]))
                    throw std::invalid_argument("PhononDispersion: supply finite born_charges");
                sum += z[a][b];
                scale += std::abs(z[a][b]);
            }
            if (std::abs(sum) > 1e-12L * std::max(1.0L, scale))
                throw std::invalid_argument("PhononDispersion: born_charges must sum to zero componentwise");
        }
    }
    constexpr int order = 3;
    int info = 0;
    dpotrf_("L", &order, eps.data(), &order, &info);
    if (info != 0)
        throw std::invalid_argument("PhononDispersion: supply a positive definite dielectric tensor");
    return eps;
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
                                                 int na, int nb, int nc, bool average_origins, bool with_modes) const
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
    const auto count = out.qfrac.size();
    out.frequencies_cm.reserve(count);
    if (with_modes)
    {
        const auto n = static_cast<std::size_t>(out.n_branches);
        // The largest ZHEEVD workspace in eigh_hermitian is LRWORK = 2n² + 5n + 17.
        if (n > (std::numeric_limits<int>::max() - 17) / (2 * n + 5) ||
            count > std::numeric_limits<std::ptrdiff_t>::max() / sizeof(std::complex<double>) / n / n)
            throw std::invalid_argument("PhononDispersion: mode arrays or eigensolver workspace exceed index range");
        const std::array shape{count, n, n};
        out.dynamical_matrices.emplace(shape);
        out.polarizations.emplace(shape);
    }

    xt::xtensor<double, 2> averaged;
    const bool fold = average_origins && na * nb * nc > 1;
    if (fold)
        averaged = average_cell_origins(hessian_sc, n_unit, na, nb, nc);
    FourierSum sum{fold ? averaged : hessian_sc, unit, na, nb, nc, {}};
    // Real force constants give D(-q) = conj(D(q)), so conjugating a whole
    // eigenbasis preserves even degenerate subspaces. Solve once per exact
    // pair and keep only its output index. Nearby q points remain distinct.
    std::map<QPoint, std::size_t> solved;
    for (std::size_t iq = 0; iq < count; ++iq)
    {
        const auto& q = out.qfrac[iq];
        const QPoint opposite{-q[0], -q[1], -q[2]};
        const auto [it, first] = solved.try_emplace(std::min(q, opposite), iq);
        if (!first)
        {
            const auto source = it->second;
            out.frequencies_cm.push_back(out.frequencies_cm[source]);
            if (with_modes)
            {
                const bool reverse = q != out.qfrac[source];
                const auto size = static_cast<std::size_t>(out.n_branches) * out.n_branches;
                for (auto* data : {out.dynamical_matrices->data(), out.polarizations->data()})
                {
                    const auto* begin = data + source * size;
                    std::transform(begin, begin + size, data + iq * size,
                                   [reverse](auto z) { return reverse ? std::conj(z) : z; });
                }
            }
            continue;
        }
        auto D = dynamical_matrix_q(sum.at(q), mass);
        std::vector<double> values;
        if (with_modes)
        {
            Matrix vectors;
            linalg::eigh_hermitian(D, values, vectors);
            const auto offset = iq * D.size();
            std::copy_n(D.data(), D.size(), out.dynamical_matrices->data() + offset);
            std::copy_n(vectors.data(), vectors.size(), out.polarizations->data() + offset);
        }
        else
        {
            values = hermitian_eigenvalues(std::move(D));
        }
        out.frequencies_cm.push_back(lambdas_to_cm(values));
    }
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
    return lambdas_to_cm(hermitian_eigenvalues(dynamical_matrix_q(sum.at(q_frac), mass)));
}

std::vector<std::vector<double>> PhononDispersion::gamma_frequencies_cm(
    const xt::xtensor<double, 2>& hessian_sc, const cpu::Frame& unit, int na, int nb, int nc,
    const std::vector<std::array<double, 3>>& directions, const std::vector<Tensor>& born_charges,
    const Tensor& dielectric, bool average_origins) const
{
    validate_inputs(hessian_sc, unit, na, nb, nc);
    const int n = unit.nlocal();
    const int dim = 3 * n;
    const double volume = unit.box.volume() / (nist::BOHR * nist::BOHR * nist::BOHR);
    if (!std::isfinite(volume) || volume <= 0 ||
        std::ranges::find(unit.box.periodic(), false) != unit.box.periodic().end())
        throw std::invalid_argument("PhononDispersion: supply a fully periodic unit cell with positive finite volume");
    if (directions.empty())
        throw std::invalid_argument("PhononDispersion: supply at least one Cartesian direction");
    if (born_charges.size() != static_cast<std::size_t>(n))
        throw std::invalid_argument("PhononDispersion: supply one Born tensor per unit atom");
    const auto lower = response_cholesky(born_charges, dielectric);
    ATV::internal::validate_cartesian_hessian(hessian_sc, std::size_t{3} * n * na * nb * nc);
    const auto mass = masses_from_frame(unit);
    std::vector<double> inv_sqrt(n);
    for (int i = 0; i < n; ++i)
        inv_sqrt[i] = 1.0 / std::sqrt(mass[i]);

    xt::xtensor<double, 2> averaged;
    const bool fold = average_origins && na * nb * nc > 1;
    if (fold)
        averaged = average_cell_origins(hessian_sc, n, na, nb, nc);
    FourierSum sum{fold ? averaged : hessian_sc, unit, na, nb, nc, {}};
    const auto base = dynamical_matrix_q(sum.at({0, 0, 0}), mass);

    // Gonze & Lee, Phys. Rev. B 55, 10355 (1997). At Γ the analytic
    // matrix is real symmetric. Add 4π vvᵀ/(Ω dᵀεd) to one triangle,
    // with v = Zᵀd/√m in the same amu convention as the analytic term.
    std::vector<double> matrix(base.size());
    std::vector<double> v(dim);
    std::vector<double> eigenvalues(dim);
    const int lwork = 3 * dim - 1; // DSYEV minimum for dim >= 3
    std::vector<double> work(lwork);
    std::vector<std::vector<double>> rows;
    rows.reserve(directions.size());
    for (auto d : directions)
    {
        const double scale = std::max({std::abs(d[0]), std::abs(d[1]), std::abs(d[2])});
        if (scale == 0 || !std::ranges::all_of(d, [](double x) { return std::isfinite(x); }))
            throw std::invalid_argument("PhononDispersion: supply finite nonzero Cartesian directions");
        for (auto& x : d)
            x /= scale;

        // dᵀεd = ‖Lᵀd‖² avoids cancellation between terms of the quadratic form.
        double screening = 0;
        for (int j = 0; j < 3; ++j)
        {
            double component = 0;
            for (int i = j; i < 3; ++i)
                component += lower[3 * j + i] * d[i];
            screening += component * component;
        }
        const double alpha = 4 * nist::PI / volume / screening;
        if (!(alpha > 0) || !std::isfinite(alpha))
            throw std::invalid_argument("PhononDispersion: check the cell volume and dielectric scale");
        for (int i = 0; i < n; ++i)
        {
            const auto& z = born_charges[i];
            for (int b = 0; b < 3; ++b)
                v[3 * i + b] = (d[0] * z[0][b] + d[1] * z[1][b] + d[2] * z[2][b]) * inv_sqrt[i];
        }
        for (int j = 0; j < dim; ++j)
        {
            const double factor = alpha * v[j];
            auto* column = matrix.data() + static_cast<std::size_t>(j) * dim;
            for (int i = j; i < dim; ++i)
                column[i] = base(j, i).real() + factor * v[i];
        }
        int info = 0;
        dsyev_("N", "L", &dim, matrix.data(), &dim, eigenvalues.data(), work.data(), &lwork, &info);
        if (info != 0)
            throw std::runtime_error("PhononDispersion: Γ eigensolve failed with info=" + std::to_string(info));
        if (!std::ranges::all_of(eigenvalues, [](double x) { return std::isfinite(x); }))
            throw std::invalid_argument("PhononDispersion: nonfinite Γ spectrum, check IFC and Born tensor scales");
        rows.push_back(lambdas_to_cm(eigenvalues));
    }
    return rows;
}

} // namespace ATV::cpu::vib
