/// Dispersion PPPM: r⁻⁶ mesh sum with ik differentiation, and its real-space
/// pair partner.
#include "atomiverse/cpu/longrange/lj_pme.h"
#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/device/chunked_range.h"
#include "atomiverse/cpu/device/fft_threads.h"
#include "atomiverse/cpu/longrange/pme_spline.h"
#include "atomiverse/cpu/potentials/pair_loop.h"
#include "atomiverse/cpu/potentials/special_scale.h"
#include "internal/periodicity.h"
#include <algorithm>
#include <complex>
#include <string>
#include <utility>
#include <xsimd/xsimd.hpp>

namespace ATV::cpu
{
namespace
{
using namespace longrange::internal;
struct RealKernel
{
    const LJTypeTable& table;
    const md::SpecialScaleTable& special;
    const int* type;
    const TagInt* tag;
    double alpha;
    [[nodiscard]] double cutoff_sq() const { return table.cutoff() * table.cutoff(); }
    [[nodiscard]] int row(int i) const { return i; }

    // PairLoop pads the compacted distances past the final SIMD batch.
    void prepare(int /*unused*/, const double* r2, int n, md::PairChunk& chunk) const
    {
        using B = xsimd::batch<double>;
        const B alpha_sq(alpha * alpha);
        for (int k = 0; k < n; k += B::size)
        {
            const auto damping = lj_damping(alpha_sq * B::load_aligned(r2 + k));
            damping.quadratic.store_aligned(chunk.a + k);
            damping.cubic.store_aligned(chunk.b + k);
        }
    }

    md::PairTerm operator()(int i, const md::PairSite& p, const md::PairChunk& chunk) const
    {
        const double scale = tag ? special.scale(tag[i], tag[p.j]) : 1.;
        const LJDamping<double> damping{chunk.a[p.k], chunk.b[p.k]};
        const auto term = lj_screened(p.r2, damping, scale, table(type[i], type[p.j]));
        return {term.fpair, term.energy};
    }
};

struct Stencil
{
    int index[3][7];
    double weight[3][7];
    template <class Visit>
    void each(int order, Visit visit) const
    {
        for (int x = 0; x < order; ++x)
        {
            for (int y = 0; y < order; ++y)
            {
                const int base = index[0][x] + index[1][y];
                const double w = weight[0][x] * weight[1][y];
                for (int z = 0; z < order; ++z)
                    visit(base + index[2][z], w * weight[2][z]);
            }
        }
    }
};
} // namespace

struct PairLJPME::State
{
    State() = default;
    State(const State&) = delete;
    State& operator=(const State&) = delete;
    State(State&&) = delete;
    State& operator=(State&&) = delete;
    longrange::internal::LJChannels mixing;
    md::PairLoop loop;
    md::SpecialScaleTable special;
    std::vector<Stencil> stencil;
    std::vector<int> counts, current;
    int points = 0, modes = 0;
    const Box* box_identity = nullptr;
    std::uint64_t cell_revision = 0;
    std::vector<longrange::PppmHalfMode> spectral;
    std::vector<double> field;
    std::vector<std::complex<double>> rho, gradient;
    fftw_plan forward = nullptr, inverse = nullptr;
    ~State()
    {
        std::scoped_lock lock(device::fft_planner_mutex());
        if (forward)
            fftw_destroy_plan(forward);
        if (inverse)
            fftw_destroy_plan(inverse);
    }

    void plan(const std::array<int, 3>& mesh)
    {
        const int channels = mixing.channels;
        points = mesh[0] * mesh[1] * mesh[2];
        modes = mesh[0] * mesh[1] * (mesh[2] / 2 + 1);
        spectral.resize(modes);
        const auto batch = static_cast<std::size_t>(channels);
        field.resize(3 * batch * points);
        rho.resize(batch * modes);
        gradient.resize(3 * batch * modes);
        std::scoped_lock lock(device::fft_planner_mutex());
        device::ensure_fft_threads(points);
        forward = fftw_plan_many_dft_r2c(3, mesh.data(), channels, field.data(), nullptr, 1, points,
                                         reinterpret_cast<fftw_complex*>(rho.data()), nullptr, 1, modes, FFTW_ESTIMATE);
        inverse = fftw_plan_many_dft_c2r(3, mesh.data(), 3 * channels, reinterpret_cast<fftw_complex*>(gradient.data()),
                                         nullptr, 1, modes, field.data(), nullptr, 1, points, FFTW_ESTIMATE);
        if (!forward || !inverse)
            throw std::runtime_error("PairLJPME: FFT planning failed");
    }

    template <bool Tilted>
    void fill_modes(const PairLJPME& pair, const double* geometry)
    {
        const auto& mesh = pair.mesh_;
        const int nz = mesh[2] / 2 + 1;
        const int order = pair.order_;
        double gf[7]{};
        longrange::pppm_gf_b_fill(order, gf);
#pragma omp parallel for if (modes > 32768)
        for (int j = 0; j < modes; ++j)
        {
            const int m[] = {j / nz / mesh[1], j / nz % mesh[1], j % nz};
            spectral[j] = lj_half_mode<Tilted>(m, mesh.data(), geometry, pair.alpha_, order, gf);
        }
    }

    void refresh(const Box& box, const PairLJPME& pair)
    {
        if (box_identity == &box && cell_revision == box.revision())
            return;
        if (!(box.volume() > 0) || !std::isfinite(box.volume()))
            throw std::invalid_argument("PairLJPME: supply a finite positive cell volume");
        for (int d = 0; d < 3; ++d)
        {
            const double height = box.face_height(d);
            if (!std::isfinite(height) || height <= 2 * pair.table_.cutoff())
                throw std::invalid_argument("PairLJPME: each face height must exceed twice the cutoff");
        }
        if (modes)
        {
            require_periodicity(box);
            if (box.is_orthorhombic())
            {
                const double lengths[] = {box.length(0), box.length(1), box.length(2)};
                fill_modes<false>(pair, lengths);
            }
            else
            {
                double inv[9];
                for (int d = 0; d < 3; ++d)
                {
                    for (int r = 0; r < 3; ++r)
                        inv[3 * d + r] = box.inv_cell()(d, r);
                }
                fill_modes<true>(pair, inv);
            }
        }
        box_identity = &box;
        cell_revision = box.revision();
    }

    void assign(const Frame& f, const std::array<int, 3>& mesh, int order)
    {
        const int channels = mixing.channels;
        const int stride[] = {mesh[1] * mesh[2], mesh[2], 1};
        const auto x = f.span(kAtom_x);
        const auto y = f.span(kAtom_y);
        const auto z = f.span(kAtom_z);
        const auto type = f.span(kAtom_type);
        std::fill_n(field.begin(), static_cast<std::size_t>(channels) * points, 0.);
        for (int i = 0; i < f.nlocal(); ++i)
        {
            const auto fractional = f.box.to_fractional({x[i], y[i], z[i]});
            auto& site = stencil[i];
            for (int d = 0; d < 3; ++d)
            {
                const double s = fractional[d];
                if (!std::isfinite(s))
                {
                    throw std::invalid_argument("PairLJPME: supply a finite coordinate for atom " + std::to_string(i) +
                                                " on axis " + "xyz"[d]);
                }
                double frac = 0;
                double derivative[7];
                const int base = longrange::pppm_particle_map((s - std::floor(s)) * mesh[d], order, frac) +
                                 longrange::pppm_stencil_lower(order);
                longrange::bspline(frac, order, site.weight[d], derivative);
                for (int t = 0; t < order; ++t)
                    site.index[d][t] = ((base + t + mesh[d]) % mesh[d]) * stride[d];
            }
            for (int a = 0; a < channels; ++a)
            {
                const double w = mixing.weights[static_cast<std::size_t>(type[i]) * channels + a];
                if (w == 0)
                    continue;
                double* grid = field.data() + static_cast<std::size_t>(a) * points;
                site.each(order, [&](int j, double v) { grid[j] += w * v; });
            }
        }
    }

    // NOLINTNEXTLINE(readability-function-cognitive-complexity): the loops over the modes of one mesh, which share its tables
    double solve(const LaunchContext& ctx, int nz, int order)
    {
        const int channels = mixing.channels;
        auto& f = ctx.frame;
        const double invV = 1 / f.box.volume();
        fftw_execute(forward);
        constexpr int blocks = 64;
        const device::ChunkedRange range(modes, blocks);
        std::array<double, 7> partial[blocks]{};
        // Unnormalized transforms. Interior z frequencies stand for two modes.
#pragma omp parallel for schedule(static) if (device::team_for(modes, 4096) > 1)
        for (long block = 0; block < range.chunks(); ++block)
        {
            std::array<double, 7> sum{};
            for (long j = range.begin(block); j < range.end(block); ++j)
            {
                const auto& mode = spectral[j];
                double norm = 0;
                for (int a = 0; a < channels; ++a)
                {
                    std::complex<double> phi{};
                    if (mixing.coupling.empty())
                    {
                        phi = rho[static_cast<std::size_t>(channels - 1 - a) * modes + j];
                    }
                    else
                    {
                        for (int b = 0; b < channels; ++b)
                        {
                            phi += mixing.coupling[static_cast<std::size_t>(a) * channels + b] *
                                   rho[static_cast<std::size_t>(b) * modes + j];
                        }
                    }
                    const auto density = rho[static_cast<std::size_t>(a) * modes + j];
                    norm += std::real(std::conj(density) * phi);
                    if (ctx.forces_requested)
                    {
                        const std::complex<double> minus_i_phi{phi.imag() * invV, -phi.real() * invV};
                        for (int d = 0; d < 3; ++d)
                            gradient[static_cast<std::size_t>(3 * a + d) * modes + j] = mode.ik[d] * minus_i_phi;
                    }
                }
                const long z = j % (nz / 2 + 1);
                const double w = (z == 0 || 2 * z == nz ? .5 : 1.) * invV * norm;
                sum[0] += w * mode.green;
                if (ctx.stress_requested)
                {
                    for (int d = 0; d < 6; ++d)
                        sum[1 + d] += w * mode.virial[d];
                }
            }
            partial[block] = sum;
        }
        std::array<double, 7> sum{};
        for (const auto& values : partial)
        {
            for (int d = 0; d < 7; ++d)
                sum[d] += values[d];
        }
        if (ctx.stress_requested)
        {
            for (int d = 0; d < 6; ++d)
                f.meta.get(kStress)[d] += sum[1 + d] + (d < 3 ? mixing.zero * invV : 0);
        }
        if (ctx.forces_requested)
        {
            fftw_execute(inverse);
            const auto* type = f.span(kAtom_type).data();
            auto* fx = f.span(kAtom_fx).data();
            auto* fy = f.span(kAtom_fy).data();
            auto* fz = f.span(kAtom_fz).data();
#pragma omp parallel for if (f.nlocal() > 1024)
            for (int i = 0; i < f.nlocal(); ++i)
            {
                double force[3] = {};
                for (int a = 0; a < channels; ++a)
                {
                    const double w = mixing.weights[static_cast<std::size_t>(type[i]) * channels + a];
                    if (w == 0)
                        continue;
                    const auto* grid = field.data() + static_cast<std::size_t>(3 * a) * points;
                    stencil[i].each(order, [&](int j, double v) {
                        for (int d = 0; d < 3; ++d)
                            force[d] += w * v * grid[static_cast<std::size_t>(d) * points + j];
                    });
                }
                fx[i] += force[0];
                fy[i] += force[1];
                fz[i] += force[2];
            }
        }
        return sum[0] + mixing.zero * invV + mixing.self;
    }
};

PairLJPME::PairLJPME(PairLJPME&&) noexcept = default;
PairLJPME::~PairLJPME() = default;

PairLJPME::PairLJPME(const std::vector<LJTypeCoeff>& rows, double cutoff, double alpha, std::array<int, 3> mesh,
                     int order, longrange::LJMix mix, longrange::LJPart part, std::array<double, 3> special)
    : PairPotential(cutoff), table_(rows, cutoff),
      cross_(longrange::internal::resolve_lj_table(table_, rows, cutoff, alpha, mesh, order, mix, special)),
      alpha_(alpha), mesh_(mesh), order_(order), mix_(mix), part_(part), special_(special)
{
}

void PairLJPME::build(const BuildContext& ctx)
{
    if (multi_rank_dd(ctx.runtime))
        throw std::invalid_argument("PairLJPME: single rank required");
    state_ = std::make_unique<State>();
    auto& s = *state_;
    const auto& f = ctx.frame;
    s.counts =
        longrange::internal::lj_type_counts(table_, {f.span(kAtom_type).data(), static_cast<std::size_t>(f.nlocal())});
    s.current.resize(s.counts.size());
    if (part_ != longrange::LJPart::reciprocal)
    {
        if (auto* arena = ctx.runtime.md.chunk_forces)
            arena->reserve(device::max_team(), f.capacity());
        s.special.set_weights(special_);
        s.special.rebuild(f, f.nlocal());
        if (s.special.active() && s.special.tag_count() != static_cast<std::size_t>(f.nlocal()))
            throw std::invalid_argument("PairLJPME: special weights require unique atom tags");
    }
    if (part_ != longrange::LJPart::real)
    {
        s.mixing.resolve(table_, s.counts, mix_, cross_, alpha_);
        s.stencil.resize(f.nlocal());
        s.plan(mesh_);
    }
    s.refresh(f.box, *this);
}

void PairLJPME::compute(const LaunchContext& ctx)
{
    auto& s = *state_;
    auto& f = ctx.frame;
    s.refresh(f.box, *this);
    const int* type = f.span(kAtom_type);
    std::ranges::fill(s.current, 0);
    for (int i = 0; i < f.nlocal(); ++i)
    {
        if (type[i] < 0 || type[i] >= table_.n_types())
            throw std::invalid_argument("PairLJPME: unknown Frame type");
        ++s.current[type[i]];
    }
    if (s.current != s.counts)
        throw std::invalid_argument("PairLJPME: rebuild after type population changes");
    double energy = 0;
    if (part_ != longrange::LJPart::reciprocal)
    {
        const auto* pairs = ctx.runtime.md.pair_list;
        if (!pairs)
            throw std::runtime_error("PairLJPME: add a NeighborList");
        const RealKernel kernel{table_, s.special, type,
                                s.special.active() ? std::as_const(f).span(kAtom_tag).data() : nullptr, alpha_};
        const auto sums = s.loop.run(ctx, md::PairRows::of(*pairs), kernel);
        energy += sums.energy;
        if (ctx.stress_requested)
            sums.virial.flush_to(f.meta.get(kStress));
    }
    if (s.modes)
    {
        s.assign(f, mesh_, order_);
        energy += s.solve(ctx, mesh_[2], order_);
    }
    f.meta.get(kEnergy) += energy;
    f.meta.get(kEnergyPair) += energy;
}
void PairLJPME::destroy(const DestroyContext& /*ctx*/) { state_.reset(); }
} // namespace ATV::cpu
