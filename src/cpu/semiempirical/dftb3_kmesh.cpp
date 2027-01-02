#include "atomiverse/cpu/semiempirical/internal/dftb3_kmesh.h"
#include "dftb2_hamiltonian.h"
#include <numeric>

#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/semiempirical/internal/dftb2_filling.h"

namespace ATV::cpu::semiempirical::internal
{
template <class T>
Dftb3KMesh::Matrices<T>::Matrices(std::size_t n)
{
    for (auto* matrix : {&h0, &s, &c, &p})
    {
        matrix->resize({n, n});
        matrix->fill(T{});
    }
}

Dftb3KMesh::Point::Point(std::size_t n, const cpu::electronic::KPoint& k, Image extent)
    : weight(k.weight), matrices(std::in_place_type<Matrices<double>>, 0), filling(n)
{
    eps.resize({n});
    if (std::ranges::all_of(k.frac, [](double x) { return std::remainder(x, .5) == 0.; }))
    {
        real.emplace(n);
        matrices.emplace<Matrices<double>>(n);
    }
    else
    {
        lower.resize(n * n);
        tau.resize(n);
        transformed_diagonal.resize(n);
        matrices.emplace<Matrices<Complex>>(n);
    }
    for (int i = -extent[0]; i <= extent[0]; ++i)
    {
        for (int j = -extent[1]; j <= extent[1]; ++j)
        {
            for (int l = -extent[2]; l <= extent[2]; ++l)
            {
                phases.push_back(dftb2::bloch_phase(k.frac, i, j, l));
            }
        }
    }
}

Dftb3KMesh::Dftb3KMesh(int n, double occupied, const std::vector<cpu::electronic::KPoint>& points, const Box& box,
                       double reach)
    : n_(n), occupied_(occupied)
{
    if (!(occupied >= 0.5 && occupied <= n) || 1. + 6. * n + 2. * n * n > std::numeric_limits<int>::max())
    {
        throw std::invalid_argument("3ob: invalid Bloch matrix size");
    }
    for (int d = 0; d < 3; ++d)
    {
        extent_[d] = 1 + static_cast<int>(std::ceil(reach / box.face_height(d)));
    }
    points_.reserve(points.size());
    for (const auto& k : points)
    {
        points_.emplace_back(n, k, extent_);
    }
    levels_.reserve(points.size() * n);
    if (std::ranges::any_of(points_, [](const Point& p) { return !p.real; }))
    {
        // Share divide-and-conquer scratch across points, with space for
        // a blocked reflector application after the tridiagonal solve.
        work_.resize(64 * static_cast<std::size_t>(n));
        rwork_.resize(1 + 5 * n + 2 * n * n);
        iwork_.resize(3 + 5 * n);
    }
}

bool Dftb3KMesh::fits(int n, int occupied, const Box& box, double reach) const
{
    for (int d = 0; d < 3; ++d)
    {
        if (extent_[d] < 1 + std::ceil(reach / box.face_height(d)))
            return false;
    }
    return n == n_ && occupied == occupied_;
}

std::size_t Dftb3KMesh::index(Image image) const
{
    std::size_t idx = 0;
    for (int d = 0; d < 3; ++d)
    {
        if (std::abs(image[d]) > extent_[d])
        {
            throw std::logic_error("3ob: rebuild for the new cell");
        }
        idx = idx * (2 * extent_[d] + 1) + static_cast<std::size_t>(image[d] + extent_[d]);
    }
    return idx;
}

void Dftb3KMesh::reset(const linalg::RealMatrix& onsite)
{
    for (auto& k : points_)
    {
        std::visit(
            [&](auto& m) {
                m.h0.fill(0.);
                m.s.fill(0.);
                for (int i = 0; i < n_; ++i)
                {
                    m.h0(i, i) = onsite(i, i);
                    m.s(i, i) = 1.;
                }
            },
            k.matrices);
    }
}

// Rows a <= b are unique, except that a self block receives both +T and
// -T. Write BA with the conjugate phase of AB, including its diagonal.
void Dftb3KMesh::add_block(Image image, int a, int b, int na, int nb, const linalg::RealMatrix& h,
                           const linalg::RealMatrix& s)
{
    const auto id = index(image);
    // The two centres occupy equal halves of the local matrix (sp or spd).
    const auto second = h.shape(1) / 2;
    for (auto& k : points_)
    {
        std::visit(
            [&](auto& m) {
                using T = std::decay_t<decltype(m.h0)>::value_type;
                T phase{};
                if constexpr (std::is_same_v<T, double>)
                {
                    phase = k.phases[id].real();
                }
                else
                {
                    phase = std::conj(k.phases[id]);
                }
                for (int i = 0; i < na; ++i)
                {
                    for (int j = 0; j < nb; ++j)
                    {
                        if (b + j >= a + i)
                        {
                            m.h0(b + j, a + i) += phase * h(i, second + j);
                            m.s(b + j, a + i) += phase * s(i, second + j);
                        }
                    }
                }
            },
            k.matrices);
    }
}

void Dftb3KMesh::factor()
{
    for (auto& k : points_)
    {
        if (k.real)
        {
            k.real->factor(std::get<Matrices<double>>(k.matrices).s);
            continue;
        }
        auto& m = std::get<Matrices<Complex>>(k.matrices);
        std::copy_n(m.s.data(), m.s.size(), k.lower.data());
        int info = 0;
        zpotrf_("L", &n_, reinterpret_cast<double*>(k.lower.data()), &n_, &info);
        if (info)
        {
            throw std::runtime_error("3ob: Bloch overlap is not positive definite");
        }

        // S = L L†. Cache A = L^-1 H0 L^-† once per geometry. Keep the
        // original lower H0 for the band energy and store A transposed
        // in its unused upper triangle, with a separate real diagonal.
        std::copy_n(m.h0.data(), m.h0.size(), m.c.data());
        constexpr int type = 1;
        zhegst_(&type, "L", &n_, reinterpret_cast<double*>(m.c.data()), &n_, reinterpret_cast<double*>(k.lower.data()),
                &n_, &info);
        if (info)
        {
            throw std::runtime_error("3ob: overlap transformation failed");
        }
        for (int j = 0; j < n_; ++j)
        {
            k.transformed_diagonal[j] = m.c(j, j).real();
            for (int i = j + 1; i < n_; ++i)
            {
                m.h0(j, i) = m.c(i, j);
            }
        }
    }
}

// Zero-temperature filling in electron pairs. A common gap needs no sort.
// Otherwise order all bands and give a degenerate Fermi group one fraction.
void Dftb3KMesh::fill()
{
    const int pairs = static_cast<int>(occupied_);
    if (pairs != occupied_)
        throw std::invalid_argument("3ob: odd electron count requires thermal filling");
    constexpr double tol = 1e-12; // Ha
    double top = -std::numeric_limits<double>::infinity();
    double bottom = std::numeric_limits<double>::infinity();
    for (auto& k : points_)
    {
        top = std::max(top, k.eps(pairs - 1));
        if (pairs < n_)
        {
            bottom = std::min(bottom, k.eps(pairs));
        }
    }
    if (bottom > top + tol)
    {
        for (auto& k : points_)
        {
            k.count = pairs;
            std::fill_n(k.filling.begin(), pairs, 1.);
        }
        return;
    }
    levels_.clear();
    for (auto& k : points_)
    {
        k.count = 0;
        for (int j = 0; j < n_; ++j)
        {
            levels_.push_back({k.eps(j), &k, j});
        }
    }
    std::ranges::sort(levels_, {}, &Level::energy);
    long double remaining = occupied_;
    for (auto first = levels_.begin(); first != levels_.end() && remaining > 0;)
    {
        auto end = first;
        long double capacity = 0;
        while (end != levels_.end() && end->energy <= first->energy + tol)
        {
            capacity += end->point->weight;
            ++end;
        }
        const double f = capacity > remaining ? static_cast<double>(remaining / capacity) : 1.;
        for (auto it = first; it != end; ++it)
        {
            auto& k = *it->point;
            k.filling[it->band] = f;
            k.count = std::max(k.count, it->band + 1);
        }
        remaining -= capacity;
        first = end;
    }
}

void Dftb3KMesh::fill(Dftb2Filling& thermal)
{
    // Stage all spectra in eV for one chemical potential. Keep eps in
    // Hartree for the energy-weighted density.
    for (std::size_t i = 0; i < points_.size(); ++i)
    {
        auto& k = points_[i];
        for (int j = 0; j < n_; ++j)
            k.filling[j] = k.eps(j) * units::kHartreeInEv;
        thermal.set_spectrum(i, k.filling);
    }
    thermal.fill(occupied_);
    for (std::size_t i = 0; i < points_.size(); ++i)
    {
        auto& k = points_[i];
        k.count = thermal.active_columns(i);
        // Point::density applies spin degeneracy and k weight.
        for (int j = 0; j < n_; ++j)
            k.filling[j] = 0.5 * thermal.occupations()[i * n_ + j];
    }
}

void Dftb3KMesh::solve(const std::vector<double>& half_shift, Dftb2Filling* thermal)
{
    const int lw = static_cast<int>(work_.size());
    auto* work = reinterpret_cast<double*>(work_.data());
    for (auto& k : points_)
    {
        if (k.real)
        {
            auto& solver = *k.real;
            auto& m = std::get<Matrices<double>>(k.matrices);
            for (int j = 0; j < n_; ++j)
            {
                for (int i = j; i < n_; ++i)
                {
                    m.c(i, j) = m.h0(i, j) + m.s(i, j) * (half_shift[i] + half_shift[j]);
                }
            }
            solver.diagonalize(m.c, k.eps);
            continue;
        }
        auto& m = std::get<Matrices<Complex>>(k.matrices);
        // For diagonal half-shift D, L^-1 (D S + S D) L^-† = 2D + X + X†,
        // X = L^-1 (D L - L D) is strictly lower triangular. Solve only
        // the trailing rows of each column panel (n³/6 complex multiply-adds
        // plus O(panel * n²) edge work).
        constexpr int panel = 64;
        constexpr double one[] = {1., 0.};
        for (int first = 0; first < n_ - 1; first += panel)
        {
            const int rows = n_ - first - 1;
            const int cols = std::min(panel, rows);
            for (int j = first; j < first + cols; ++j)
            {
                for (int i = first + 1; i <= j; ++i)
                {
                    m.c(i, j) = 0.;
                }
                for (int i = j + 1; i < n_; ++i)
                {
                    m.c(i, j) = (half_shift[i] - half_shift[j]) * k.lower[j * n_ + i];
                }
            }
            const auto offset = static_cast<std::size_t>(first + 1) * (n_ + 1);
            ztrsm_("L", "L", "N", "N", &rows, &cols, one, reinterpret_cast<double*>(&k.lower[offset]), &n_,
                   reinterpret_cast<double*>(&m.c(first + 1, first)), &n_);
        }
        for (int j = 0; j < n_; ++j)
        {
            m.c(j, j) = k.transformed_diagonal[j] + 2 * half_shift[j];
            for (int i = j + 1; i < n_; ++i)
            {
                m.c(i, j) += m.h0(j, i);
            }
        }
        auto* c = reinterpret_cast<double*>(m.c.data());
        int info = 0;
        // Split the Hermitian solve at T = Q† H' Q. Keep Q in c and tau,
        // and the eigenvectors of T in the still unused density buffer.
        // All energies are needed to decide occupations across points.
        auto* off = rwork_.data();
        const int lr = static_cast<int>(rwork_.size()) - n_;
        const int li = static_cast<int>(iwork_.size());
        zhetrd_("L", &n_, c, &n_, k.eps.data(), off, reinterpret_cast<double*>(k.tau.data()), work, &lw, &info);
        if (!info)
        {
            zstedc_("I", &n_, k.eps.data(), off, reinterpret_cast<double*>(m.p.data()), &n_, work, &lw, off + n_, &lr,
                    iwork_.data(), &li, &info);
        }
        if (info || !std::ranges::all_of(k.eps, [](double x) { return std::isfinite(x); }))
        {
            throw std::runtime_error("3ob: complex diagonalization failed");
        }
    }
    if (thermal)
    {
        fill(*thermal);
    }
    else
    {
        fill();
    }
    for (auto& k : points_)
    {
        if (k.real)
        {
            k.real->backtransform(std::get<Matrices<double>>(k.matrices).c, k.count);
        }
        else if (k.count)
        {
            // C = L^-† Q Z. Applying Q only to occupied columns costs
            // O(n² count), including any fractionally filled Fermi group.
            auto& m = std::get<Matrices<Complex>>(k.matrices);
            auto* c = reinterpret_cast<double*>(m.p.data());
            int info = 0;
            zunmtr_("L", "L", "N", &n_, &k.count, reinterpret_cast<double*>(m.c.data()), &n_,
                    reinterpret_cast<double*>(k.tau.data()), c, &n_, work, &lw, &info);
            if (info)
            {
                throw std::runtime_error("3ob: complex orbital transformation failed");
            }
            constexpr double one[] = {1., 0.};
            ztrsm_("L", "L", "C", "N", &n_, &k.count, one, reinterpret_cast<double*>(k.lower.data()), &n_, c, &n_);
            std::swap(m.c, m.p);
        }
        k.density(n_, false);
    }
}

// C is scaled once by sqrt(f). After SCC, reuse H0 to hold cP-W from
// columns sqrt(c-epsilon) C. Both products are Hermitian rank-k updates.
void Dftb3KMesh::Point::density(int n, bool weighted)
{
    std::visit(
        [&](auto& m) {
            auto& out = weighted ? m.h0 : m.p;
            if (!count)
            {
                out.fill(0.);
                return;
            }
            for (int j = 0; j < count; ++j)
            {
                const double scale = std::sqrt(weighted ? eps(count - 1) - eps(j) : filling[j]);
                if (scale != 1.)
                {
                    for (int i = 0; i < n; ++i)
                    {
                        m.c(i, j) *= scale;
                    }
                }
            }
            const double alpha = 2 * weight;
            constexpr double zero = 0.;
            if constexpr (std::is_same_v<decltype(m.p), linalg::RealMatrix>)
            {
                linalg::internal::syrk_lower('N', n, count, alpha, m.c.data(), n, zero, out.data(), n);
            }
            else
            {
                zherk_("L", "N", &n, &count, &alpha, reinterpret_cast<double*>(m.c.data()), &n, &zero,
                       reinterpret_cast<double*>(out.data()), &n);
            }
        },
        matrices);
}

void Dftb3KMesh::populations(std::vector<double>& diag) const
{
    std::ranges::fill(diag, 0.);
    for (const auto& k : points_)
    {
        std::visit(
            [&](const auto& m) {
                for (int j = 0; j < n_; ++j)
                {
                    double sum = std::real(m.p(j, j) * m.s(j, j));
                    for (int i = j + 1; i < n_; ++i)
                    {
                        const double ps = std::real(m.p(i, j) * std::conj(m.s(i, j)));
                        sum += ps;
                        diag[i] += ps;
                    }
                    diag[j] += sum;
                }
            },
            k.matrices);
    }
    const double total = std::accumulate(diag.begin(), diag.end(), 0.);
    if (!std::isfinite(total) || std::abs(total - 2 * occupied_) > 1e-9 * occupied_)
    {
        throw std::runtime_error("3ob: weighted population does not conserve electrons");
    }
}

double Dftb3KMesh::eigenvalue_sum() const
{
    double sum = 0.;
    for (const auto& k : points_)
    {
        for (int i = 0; i < k.count; ++i)
            sum += 2 * k.weight * k.filling[i] * k.eps(i);
    }
    return sum;
}

double Dftb3KMesh::band_energy() const
{
    double sum = 0;
    for (const auto& k : points_)
    {
        std::visit(
            [&](const auto& m) {
                for (int j = 0; j < n_; ++j)
                {
                    sum += std::real(m.p(j, j) * m.h0(j, j));
                    for (int i = j + 1; i < n_; ++i)
                    {
                        sum += 2 * std::real(m.p(i, j) * std::conj(m.h0(i, j)));
                    }
                }
            },
            k.matrices);
    }
    return sum;
}

double Dftb3KMesh::store_occupations(std::vector<double>& out) const
{
    double count = 0.;
    out.resize(occupation_count());
    auto first = out.begin();
    for (const auto& k : points_)
    {
        std::transform(k.filling.begin(), k.filling.begin() + k.count, first, [](double f) { return 2. * f; });
        std::fill(first + k.count, first + n_, 0.);
        count += k.weight * std::accumulate(first, first + k.count, 0.);
        first += n_;
    }
    return count;
}

void Dftb3KMesh::weight_density()
{
    for (auto& k : points_)
    {
        k.density(n_, true);
    }
}

void Dftb3KMesh::project(Image image, int a, int b, int na, int nb, Block& p, Block& w) const
{
    const auto id = index(image);
    p.fill(0.);
    w.fill(0.);
    for (const auto& k : points_)
    {
        if (!k.count)
        {
            continue;
        }
        const auto phase = k.phases[id];
        const double shift = k.eps(k.count - 1);
        std::visit(
            [&](const auto& m) {
                for (int i = 0; i < na; ++i)
                {
                    for (int j = 0; j < nb; ++j)
                    {
                        const auto index_ab = nb * i + j;
                        // A self-image block straddles the diagonal. Only the
                        // lower triangle of P and cP-W has been populated.
                        const int row = std::max(b + j, a + i);
                        const int col = std::min(b + j, a + i);
                        const auto factor = b + j < a + i ? std::conj(phase) : phase;
                        const double pop = std::real(factor * m.p(row, col));
                        p[index_ab] += pop;
                        w[index_ab] += shift * pop - std::real(factor * m.h0(row, col));
                    }
                }
            },
            k.matrices);
    }
}
} // namespace ATV::cpu::semiempirical::internal
