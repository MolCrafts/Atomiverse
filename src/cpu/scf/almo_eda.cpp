/// @file cpu/scf/almo_eda.cpp
/// @brief Khaliullin et al., J. Phys. Chem. A 111, 8753 (2007), doi:10.1021/jp073685z.
#include "atomiverse/cpu/scf/almo_eda.h"

#include "atomiverse/core/internal/scope_exit.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/linalg/internal/lapack.h"
#include "atomiverse/cpu/scf/internal/almo_orbitals.h"
#include "atomiverse/cpu/scf/internal/correlation_controls.h"
#include "atomiverse/cpu/scf/internal/dimer_fragments.h"
#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include "atomiverse/cpu/scf/internal/mean_field_energy.h"
#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cpu/scf/stages/scf_converged.h"
#include "atomiverse/cpu/units/frame.h"
#include "internal/energy_sum.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>

namespace ATV::cpu::scf
{
namespace internal
{
using linalg::internal::gemm;
namespace
{
// G = L L^T. Right multiplication by L^-T gives normalized columns without
// forming an inverse. A tiny pivot relative to a normalized column loses rank.
void normalize(RealMatrix& gram, double* columns, int n, int k)
{
    int info = 0;
    dpotrf_("L", &k, gram.data(), &k, &info);
    if (info != 0)
        throw std::runtime_error("EDA: singular occupied overlap");
    for (int i = 0; i < k; ++i)
    {
        const double pivot = gram.data()[static_cast<std::size_t>(i) * (k + 1)];
        if (!(pivot > std::sqrt(std::numeric_limits<double>::epsilon())) || !std::isfinite(pivot))
            throw std::runtime_error("EDA: rank-deficient occupied overlap");
    }
    constexpr double one = 1;
    dtrsm_("R", "L", "T", "N", &n, &k, &one, gram.data(), &k, columns, &n);
}
} // namespace

AlmoProjector::AlmoProjector(std::size_t n, std::size_t occupied)
    : sc_({n, occupied}), dual_({n, occupied}), gram_({occupied, occupied}), density_({n, n}), gradient_({n, occupied})
{
}

const RealMatrix& AlmoProjector::density(const RealMatrix& c, const RealMatrix& s)
{
    if (c.shape() != dual_.shape() || s.shape() != density_.shape())
        throw std::invalid_argument("EDA: inconsistent occupied dimensions");
    const int n = static_cast<int>(c.shape(0));
    const int k = static_cast<int>(c.shape(1));
    gemm('N', 'N', n, k, n, 1, s.data(), n, c.data(), n, 0, sc_.data(), n);
    gemm('T', 'N', k, k, n, 1, c.data(), n, sc_.data(), n, 0, gram_.data(), k);
    std::copy_n(c.data(), c.size(), dual_.data());
    normalize(gram_, dual_.data(), n, k);
    gemm('N', 'T', n, n, k, 2, dual_.data(), n, dual_.data(), n, 0, density_.data(), n);
    constexpr double one = 1;
    dtrsm_("R", "L", "N", "N", &n, &k, &one, gram_.data(), &k, dual_.data(), &n);
    return density_;
}

const RealMatrix& AlmoProjector::gradient(const RealMatrix& f)
{
    // dE/dC = 4 (I - S C D^T) F D. Reuse the occupied square buffer.
    const int n = static_cast<int>(dual_.shape(0));
    const int k = static_cast<int>(dual_.shape(1));
    gemm('N', 'N', n, k, n, 4, f.data(), n, dual_.data(), n, 0, gradient_.data(), n);
    gemm('T', 'N', k, k, n, 1, dual_.data(), n, gradient_.data(), n, 0, gram_.data(), k);
    gemm('N', 'N', n, k, k, -1, sc_.data(), n, gram_.data(), k, 1, gradient_.data(), n);
    return gradient_;
}

AlmoBlock::AlmoBlock(RealMatrix local, int start, int count)
    : local_(std::move(local)), start_(start), count_(count), solver_(static_cast<int>(local_.shape(1))),
      w_(local_.shape()), work_(local_.shape()), metric_({local_.shape(1), local_.shape(1)}), h_(metric_.shape()),
      coefficients_({local_.shape(1), static_cast<std::size_t>(count)})
{
}

void AlmoBlock::update(const RealMatrix& c, const RealMatrix& s, const RealMatrix& f, RealMatrix& next)
{
    const int n = static_cast<int>(c.shape(0));
    const int m = static_cast<int>(local_.shape(1));
    const int other = static_cast<int>(c.shape(1)) - count_;
    double* out = next.data() + static_cast<std::size_t>(n) * start_;
    if (count_ == m)
    {
        std::copy_n(c.data() + static_cast<std::size_t>(n) * start_, static_cast<std::size_t>(n) * count_, out);
        return;
    }
    // B is locally normalized. W = (I - B B^T S) T spans the same union
    // with B as T does. Apply the projector as two low-rank products.
    const double* b = c.data() + (start_ == 0 ? static_cast<std::size_t>(n) * count_ : 0);
    gemm('N', 'N', n, m, n, 1, s.data(), n, local_.data(), n, 0, w_.data(), n);
    gemm('T', 'N', other, m, n, 1, b, n, w_.data(), n, 0, work_.data(), other);
    std::copy_n(local_.data(), local_.size(), w_.data());
    gemm('N', 'N', n, m, other, -1, b, n, work_.data(), other, 1, w_.data(), n);
    auto project = [&](const RealMatrix& a, RealMatrix& result) {
        gemm('N', 'N', n, m, n, 1, a.data(), n, w_.data(), n, 0, work_.data(), n);
        gemm('T', 'N', m, m, n, 1, w_.data(), n, work_.data(), n, 0, result.data(), m);
    };
    project(s, metric_);
    project(f, h_);
    solver_.solve(h_, metric_);
    // Keep T u, not W u. Normalize in T coordinates where T^T S T = I.
    std::copy_n(solver_.eigenvectors().data(), coefficients_.size(), coefficients_.data());
    gemm('T', 'N', count_, count_, m, 1, coefficients_.data(), m, coefficients_.data(), m, 0, h_.data(), count_);
    normalize(h_, coefficients_.data(), m, count_);
    gemm('N', 'N', n, count_, m, 1, local_.data(), n, coefficients_.data(), m, 0, out, n);
}

void AlmoBlock::restrict_gradient(const RealMatrix& gradient, double* out) const
{
    const int n = static_cast<int>(local_.shape(0));
    const int m = static_cast<int>(local_.shape(1));
    gemm('T', 'N', m, count_, n, 1, local_.data(), n, gradient.data() + static_cast<std::size_t>(n) * start_, n, 0, out,
         m);
}

AlmoProduct almo_product(const Frame& frame, const IntegralView& ints, const std::array<AlmoMonomer, 2>& fragments)
{
    const int n = ints.n_basis;
    const int occupied = ints.n_occ();
    const int split = static_cast<int>(fragments[0].occupied.shape(1));
    if (split + fragments[1].occupied.shape(1) != static_cast<std::size_t>(occupied))
        throw std::invalid_argument("EDA: inconsistent occupied ranks");

    std::array<std::vector<int>, 2> rows;
    const auto mask = frame.span(kAtomGroupMask);
    int ao = 0;
    for (const auto& block : blocks_from_shells(ints.shells))
    {
        const int atom = ints.shell_atom.at(block.ao_start);
        auto& indices = rows.at(mask[atom] - 1);
        const int width = ints.spherical() ? 2 * block.l + 1 : block.n_cart;
        for (int i = 0; i < width; ++i)
            indices.push_back(ao++);
    }
    if (ao != n)
        throw std::invalid_argument("EDA: inconsistent dimer AO dimension");
    RealMatrix c = xt::zeros<double>({n, occupied});
    std::array<RealMatrix, 2> local;
    std::array<RealMatrix, 2> density;
    for (int x = 0; x < 2; ++x)
    {
        const auto& mon = fragments[x];
        const auto& idx = rows[x];
        if (idx.size() != mon.occupied.shape(0) || idx.size() != mon.x.shape(1))
            throw std::invalid_argument("EDA: inconsistent monomer AO dimension");
        const int first = x == 0 ? 0 : split;
        local[x] = xt::zeros<double>({static_cast<std::size_t>(n), idx.size()});
        for (std::size_t i = 0; i < idx.size(); ++i)
        {
            for (std::size_t j = 0; j < idx.size(); ++j)
                local[x](idx[i], j) = mon.x(i, j);
            for (std::size_t j = 0; j < mon.occupied.shape(1); ++j)
                c(idx[i], first + j) = mon.occupied(i, j);
        }
        density[x].resize({static_cast<std::size_t>(n), static_cast<std::size_t>(n)});
        const auto* block = c.data() + static_cast<std::size_t>(first) * n;
        gemm('N', 'T', n, n, static_cast<int>(mon.occupied.shape(1)), 2, block, n, block, n, 0, density[x].data(), n);
    }

    return {std::move(c), std::move(local), std::move(density), std::move(rows)};
}

double almo_electrostatic(const IntegralView& ints, const std::array<AlmoMonomer, 2>& fragments,
                          const AlmoProduct& product, const RealMatrix& jb)
{
    const auto& density = product.density;
    // Product of isolated determinants: nuclear and core differences plus
    // Tr[P_A J(P_B)]. No interfragment exchange before antisymmetrization.
    EnergySum electrostatic;
    electrostatic.add(ints.V_nuc);
    for (int x = 0; x < 2; ++x)
    {
        const auto& mon = fragments[x];
        const auto& idx = product.rows[x];
        electrostatic.add(-mon.nuclear);
        for (std::size_t i = 0; i < idx.size(); ++i)
        {
            for (std::size_t j = 0; j < idx.size(); ++j)
                electrostatic.add(density[x](idx[i], idx[j]) * (ints.Hcore(idx[i], idx[j]) - mon.core(i, j)));
        }
    }

    electrostatic.add_products(density[0].data(), jb.data(), jb.size());
    return electrostatic.value();
}

namespace
{
class Polarization final : public cpu::Component
{
  public:
    Polarization(const IntegralView& ints, const ExactJK& jk, RealMatrix c, std::array<RealMatrix, 2> local, int split,
                 const RealMatrix& pb, RealMatrix& jb)
        : jk_(jk), s_(ints.S), core_(ints.Hcore), nuclear_(ints.V_nuc), c_(std::move(c)), next_(c_.shape()),
          projector_(c_.shape(0), c_.shape(1)), offset_(local[0].shape(1) * split),
          error_({offset_ + local[1].shape(1) * (c_.shape(1) - split), std::size_t{1}}),
          a_(std::move(local[0]), 0, split), b_(std::move(local[1]), split, static_cast<int>(c_.shape(1)) - split),
          f_(s_.shape())
    {
        const auto& p = projector_.density(c_, s_);
        jk_.compute(std::array{JKRequest{&p, &j_, &k_}, JKRequest{&pb, &jb}});
        measure(p);
    }

    [[nodiscard]] std::string name() const override { return "almo_polarize"; }
    [[nodiscard]] const double& energy() const { return energy_; }
    [[nodiscard]] const RealMatrix& error() const { return error_; }

    void launch(const LaunchContext& /*ctx*/) override
    {
        a_.update(c_, s_, f_, next_);
        b_.update(c_, s_, f_, next_);
        std::swap(c_, next_);
        const auto& p = projector_.density(c_, s_);
        jk_.compute(p, j_, k_);
        measure(p);
    }

  private:
    void measure(const RealMatrix& p)
    {
        for (std::size_t i = 0; i < f_.size(); ++i)
            f_.data()[i] = core_.data()[i] + j_.data()[i] - .5 * k_.data()[i];
        energy_ = mean_field_energy_at_density(true, true, core_, f_, f_, j_, p, p, 0, 0, nuclear_, 0, 0).total;
        const auto& g = projector_.gradient(f_);
        a_.restrict_gradient(g, error_.data());
        b_.restrict_gradient(g, error_.data() + offset_);
        if (!std::isfinite(energy_) || !std::ranges::all_of(error_, [](double v) { return std::isfinite(v); }))
            throw std::runtime_error("EDA: nonfinite constrained energy or gradient");
    }

    const ExactJK& jk_;
    RealMatrix s_, core_;
    double nuclear_;
    RealMatrix c_, next_;
    AlmoProjector projector_;
    std::size_t offset_;
    RealMatrix error_;
    AlmoBlock a_, b_;
    RealMatrix f_, j_, k_;
    double energy_{};
};

class BlockSCF final : public cpu::Driver<ATV::scf::Phase>
{
    bool uses_electronic_frame() const override { return true; }
    bool phase_wants_forces(ATV::scf::Phase /*phase*/) const override { return false; }
    void validate_components() const override {}

  public:
    int solve(Frame& frame, Polarization& update, ScfConverged& criterion, int cap)
    {
        on(ATV::scf::Phase::density).add_ref(update);
        add_criterion_ref(criterion);
        set_serial_on_replica();
        build();
        setup_pass(frame);
        const ATV::detail::ScopeExit teardown([this] { teardown_pass(); });
        for (int it = 0; it < cap; ++it)
        {
            mutable_outer_status().reset();
            step_once(it);
            if (poll_criteria_(it) != ATV::Verdict::Continue)
            {
                if (converged())
                    return it + 1;
                break;
            }
        }
        throw std::runtime_error("EDA: constrained SCF did not converge");
    }
};
} // namespace
} // namespace internal

EDA::EDA(BasisSet basis, double tol, int max_iter) : basis_(basis), tol_(tol), max_iter_(max_iter)
{
    internal::check_tolerance("EDA", tol);
    internal::check_max_iter("EDA", max_iter);
}

EDAResult EDA::calc_energy(const Frame& frame) const
{
    if (units::needs_conversion(frame, "electronic"))
        return calc_energy(units::convert(frame, "electronic"));
    const internal::DimerFragments pair(frame, {0, 0}, "EDA");
    auto solve = [&](RHF& method, const Frame& geometry, const char* leg) {
        method.set_convergence(tol_, tol_);
        method.calc_energy(geometry);
        if (!method.converged() || !std::isfinite(method.energy()))
            throw std::runtime_error(std::string("EDA: ") + leg + " RHF did not converge to a finite energy");
        if (method.n_dropped_ || method.integral_view_().has_ecp)
            throw std::invalid_argument(std::string("EDA: ") + leg + " requires a full-rank all-electron basis");
    };
    auto isolate = [&](int index) {
        RHF method(basis_, 0, tol_, max_iter_);
        solve(method, pair.monomer(index), index == 0 ? "monomer A" : "monomer B");
        const auto view = method.integral_view_();
        return internal::AlmoMonomer{
            internal::gather_occupied_columns(method.determinant(), SlaterDeterminant::Spin::alpha), method.X_,
            view.Hcore, method.energy(), view.V_nuc};
    };
    const std::array fragments{isolate(0), isolate(1)};
    RHF dimer(basis_, 0, tol_, max_iter_);
    solve(dimer, frame, "dimer");
    const auto ints = dimer.integral_view_();
    auto initial = internal::almo_product(frame, ints, fragments);
    const int split = static_cast<int>(fragments[0].occupied.shape(1));

    // Ordinary RHF prepares ExactJK with its default 1e-13 Schwarz cutoff.
    // Reuse the same integrals at every level, including the relaxed dimer.
    const auto* jk = dimer.post_hf_coulomb_cache_();
    std::optional<internal::ExactJK> owned;
    if (!jk)
    {
        jk = &owned.emplace();
        owned->prepare(ints);
    }

    RealMatrix jb;
    internal::Polarization step(ints, *jk, std::move(initial.occupied), std::move(initial.local), split,
                                initial.density[1], jb);
    const double e0 = fragments[0].energy + fragments[1].energy;
    const double product = e0 + internal::almo_electrostatic(ints, fragments, initial, jb);
    const double frozen = step.energy();
    if (!std::isfinite(product))
        throw std::runtime_error("EDA: nonfinite product energy");
    ScfConverged criterion(tol_, tol_, true, step.energy(), step.error(), step.error());
    Frame work(frame);
    const int iterations = internal::BlockSCF{}.solve(work, step, criterion, max_iter_);
    if (step.energy() > frozen + tol_ || dimer.energy() > step.energy() + tol_)
        throw std::runtime_error("EDA: variational order violated for frozen, block or relaxed energy");
    return {e0, product, frozen, step.energy(), dimer.energy(), iterations, criterion.diis_error()};
}
} // namespace ATV::cpu::scf
