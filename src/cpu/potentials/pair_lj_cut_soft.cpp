#include "atomiverse/cpu/potentials/pair_lj_cut_soft.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "atomiverse/core/pair_kernel.h"
#include "atomiverse/cpu/device/team.h"

namespace ATV::cpu
{
PairLJCutSoft::PairLJCutSoft(const std::map<std::pair<int, int>, std::vector<double>>& coeffs, double cutoff,
                             double alpha, double n, bool shift, std::array<double, 3> special)
    : PairPotential(0), weights_(special), partials_(coeffs.size())
{
    if (!(cutoff > 0 && std::isfinite(cutoff) && alpha > 0 && std::isfinite(alpha) && n >= 1 && std::isfinite(n)))
        throw std::invalid_argument("lj/cut/soft needs finite cutoff > 0, alpha > 0 and n >= 1");
    for (double w : special)
    {
        if (!(w >= 0 && w <= 1))
            throw std::invalid_argument("lj/cut/soft requires special weights in [0,1]");
    }

    for (const auto& [key, v] : coeffs)
    {
        const auto [i, j] = key;
        if (i < 0 || j < 0 || (i != j && coeffs.contains({j, i})))
            throw std::invalid_argument("lj/cut/soft requires unique unordered nonnegative type pairs");
        width_ = std::max(width_, static_cast<std::size_t>(std::max(i, j)) + 1);
        if ((v.size() != 3 && v.size() != 4) || !(v[0] >= 0 && v[1] > 0) || (v.size() == 4 && v[3] <= 0) ||
            !std::ranges::all_of(v, [](double x) { return std::isfinite(x); }))
        {
            throw std::invalid_argument(
                "lj/cut/soft needs finite epsilon >= 0, sigma > 0, lambda and optional cutoff > 0");
        }
        potentials::internal::checked_coupling("lj/cut/soft", v[2], 2);
    }
    if (coeffs.empty() || coeffs.size() != width_ * (width_ + 1) / 2)
        throw std::invalid_argument("lj/cut/soft needs every type pair starting at zero, including cross coefficients");

    table_.resize(width_ * width_);
    std::size_t bin = 0;
    for (const auto& [key, v] : coeffs)
    {
        const auto [i, j] = key;
        const double rc = v.size() == 4 ? v[3] : cutoff;
        const double q = rc * rc;
        const double inverse = 1 / std::pow(v[1], 6);
        const double lambda = v[2];
        const potentials::internal::BeutlerKernel core(lambda, alpha, 2);
        const double a = 4 * v[0] * std::pow(lambda, n);
        const double da = 4 * v[0] * n * (n == 1 ? 1 : std::pow(lambda, n - 1));
        const double t = shift ? 1 / (q * q * q * inverse + core.offset) : 0;
        const double gc = t * (t - 1);
        const double hc = t * t * (1 - 2 * t);
        if (!std::isnormal(q) || !std::isnormal(inverse) || !std::isfinite(da) || !std::isfinite(a * core.slope) ||
            !std::isfinite(hc) || (lambda != 1 && core.offset == 0))
            throw std::invalid_argument("lj/cut/soft cannot represent derived coefficients");
        table_[i * width_ + j] = table_[j * width_ + i] =
            Entry{q, inverse, core.offset, a, da, a * core.slope, gc, hc, lambda, bin++};
        set_pair_cutoff_(std::max(pair_cutoff(), rc));
    }
}

const PairLJCutSoft::Entry& PairLJCutSoft::entry(int i, int j) const
{
    if (static_cast<std::size_t>(i) >= width_ || static_cast<std::size_t>(j) >= width_)
        throw std::out_of_range("lj/cut/soft type outside coefficient table");
    return table_[i * width_ + j];
}

double PairLJCutSoft::coupling(int i, int j) const { return entry(i, j).lambda; }

double PairLJCutSoft::dU_dlambda(int i, int j) const
{
    if (!available_)
        throw std::logic_error("lj/cut/soft needs a successful evaluation before dU_dlambda");
    return partials_[entry(i, j).bin];
}

std::span<const GhostField> PairLJCutSoft::declare_ghosts() const
{
    static constexpr std::array fields = {GhostField::read_stable(kAtom_type, "PairLJCutSoft")};
    return fields;
}

namespace
{
std::size_t derivative_slots()
{
    const auto team = static_cast<std::size_t>(device::max_team());
    return team == 1 ? 1 : team * md::PairRowPartition::kChunksPerThread;
}
} // namespace

void PairLJCutSoft::build(const BuildContext& ctx)
{
    available_ = false;
    loop_.build(ctx);
    special_.build(ctx.frame, weights_[0], weights_[1], weights_[2]);
    // Separate adjacent writers even when the vector base is unaligned.
    stride_ = partials_.size() + 64 / sizeof(double);
    scratch_.resize(stride_ * derivative_slots());
}

void PairLJCutSoft::compute(const LaunchContext& ctx)
{
    available_ = false;
    const auto& f = ctx.frame;
    if (!f.has("atoms", kAtom_type.key))
        throw std::invalid_argument("lj/cut/soft requires atoms.type_id");
    const int* types = f.span(kAtom_type).data();
    for (int i = 0; i < f.n_total(); ++i)
    {
        if (static_cast<std::size_t>(types[i]) >= width_)
            throw std::invalid_argument("lj/cut/soft needs coefficients for every atoms.type_id");
    }

    const double rc2 = pair_cutoff() * pair_cutoff();
    const auto& list = md::PairLoop::covering_list(ctx, rc2, "lj/cut/soft");
    const auto view = special_.rows(f, list);
    if (ctx.runtime.md.chunk_forces != nullptr && stride_ * derivative_slots() > scratch_.size())
        throw std::logic_error("lj/cut/soft needs a rebuild after increasing the thread count");
    std::ranges::fill(scratch_, 0.);
    struct Kernel
    {
        const Entry* table;
        std::size_t width;
        const int* type;
        double outer;
        const double* scales;
        double* scratch;
        std::size_t stride;
        [[nodiscard]] double cutoff_sq() const { return outer; }
        [[nodiscard]] const Entry* row(int i) const { return table + width * type[i]; }
        [[nodiscard]] bool singular_at_zero(int i, int j) const
        {
            const auto& e = row(i)[type[j]];
            return e.offset == 0 && e.amplitude != 0;
        }
        [[nodiscard]] md::PairTerm term(const Entry* coeff, const md::PairSite& p, double w,
                                        const md::PairChunk& chunk) const
        {
            const auto& e = coeff[type[p.j]];
            const double q = p.r2;
            if (q >= e.rc2 || (e.amplitude == 0 && e.derivative == 0))
                return {};
            // Beutler et al., Chem. Phys. Lett. 222, 529 (1994).
            // D = (r/sigma)^6 + alpha(1-lambda)^2. With t = 1/D,
            // h = d(t^2-t)/dD supplies both radial and coupling derivatives.
            const double u = q * q * e.inverse_sigma6;
            const double t = 1 / (q * u + e.offset);
            const double g = t * (t - 1) - e.gc;
            const double h = t * t * (1 - 2 * t);
            scratch[stride * chunk.slot + e.bin] += w * (e.derivative * g + e.slope * (h - e.hc));
            return {-6 * w * e.amplitude * u * h, w * e.amplitude * g};
        }
        md::PairTerm operator()(const Entry* coeff, const md::PairSite& p, const md::PairChunk& chunk) const
        {
            return term(coeff, p, scales ? scales[p.entry] : 1, chunk);
        }
    };
    const Kernel kernel{table_.data(), width_, types, rc2, view.scales, scratch_.data(), stride_};
    auto totals = view.direct
                      ? loop_.run(ctx, view.rows, internal::SpecialPairRows::Direct{kernel, special_.topology(f)})
                      : loop_.run(ctx, view.rows, kernel);
    totals.flush_to(ctx);
    std::ranges::fill(partials_, 0.);
    for (std::size_t base = 0; base < scratch_.size(); base += stride_)
    {
        for (std::size_t k = 0; k < partials_.size(); ++k)
            partials_[k] += scratch_[base + k];
    }
    available_ = true;
}
} // namespace ATV::cpu
