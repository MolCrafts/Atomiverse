/// Dispersion PPPM after LAMMPS src/KSPACE/pppm_disp.cpp (make_rho,
/// poisson_ik, fieldforce, calc_csum) and pair_lj_long_coul_long.cpp,
/// c7ae612a9497437412cb787b78769570f48653dd.
/// LAMMPS: Copyright (2003) Sandia Corporation. GPL-2.0-only.
#include "atomiverse/cpu/longrange/lj_pme.h"
#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/device/chunked_range.h"
#include "atomiverse/cpu/device/fftw_threads.h"
#include "atomiverse/cpu/longrange/pme_spline.h"
#include "atomiverse/cpu/potentials/pair_loop.h"
#include "atomiverse/cpu/potentials/special_scale.h"
#include <complex>
#include <limits>

namespace ATV::cpu {
namespace {
using namespace longrange::internal;
struct RealKernel {
    const LJTypeTable& table;
    const md::SpecialScaleTable& special;
    const int* type;
    const TagInt* tag;
    double alpha;
    double cutoff_sq() const { return table.cutoff() * table.cutoff(); }
    int row(int i) const { return i; }
    md::PairTerm operator()(int i, const md::PairSite& p,
                            const md::PairChunk&) const {
        const double scale = tag ? special.scale(tag[i], tag[p.j]) : 1.;
        const auto term =
            lj_screened(p.r2, alpha, scale, table(type[i], type[p.j]));
        return {term.fpair, term.energy};
    }
};

struct Stencil {
    int index[3][7];
    double weight[3][7];
    template <class Visit>
    void each(int order, Visit visit) const {
        for (int x = 0; x < order; ++x)
            for (int y = 0; y < order; ++y) {
                const int base = index[0][x] + index[1][y];
                const double w = weight[0][x] * weight[1][y];
                for (int z = 0; z < order; ++z)
                    visit(base + index[2][z], w * weight[2][z]);
            }
    }
};
} // namespace

struct PairLJPME::State {
    longrange::internal::LJChannels mixing;
    md::PairLoop loop;
    md::SpecialScaleTable special;
    std::vector<Stencil> stencil;
    std::vector<int> counts, current;
    int points = 0, modes = 0;
    std::array<double, 3> lengths{};
    std::vector<longrange::PppmHalfMode> spectral;
    std::vector<double> field;
    std::vector<std::complex<double>> rho, gradient;
    fftw_plan forward = nullptr, inverse = nullptr;
    ~State() {
        std::lock_guard lock(device::fftw_planner_mutex());
        if (forward)
            fftw_destroy_plan(forward);
        if (inverse)
            fftw_destroy_plan(inverse);
    }

    void plan(const std::array<int, 3>& mesh) {
        const int channels = mixing.channels;
        points = mesh[0] * mesh[1] * mesh[2];
        modes = mesh[0] * mesh[1] * (mesh[2] / 2 + 1);
        spectral.resize(modes);
        const auto batch = static_cast<std::size_t>(channels);
        field.resize(3 * batch * points);
        rho.resize(batch * modes);
        gradient.resize(3 * batch * modes);
        std::lock_guard lock(device::fftw_planner_mutex());
        device::ensure_fftw_threads(points);
        forward = fftw_plan_many_dft_r2c(
            3, mesh.data(), channels, field.data(), nullptr, 1, points,
            reinterpret_cast<fftw_complex*>(rho.data()), nullptr, 1, modes,
            FFTW_ESTIMATE);
        inverse = fftw_plan_many_dft_c2r(
            3, mesh.data(), 3 * channels,
            reinterpret_cast<fftw_complex*>(gradient.data()), nullptr, 1, modes,
            field.data(), nullptr, 1, points, FFTW_ESTIMATE);
        if (!forward || !inverse)
            throw std::runtime_error("PairLJPME: FFTW planning failed");
    }

    void refresh(const Box& box, const PairLJPME& pair) {
        const std::array<double, 3> next = {box.length(0), box.length(1),
                                            box.length(2)};
        if (!box.is_orthorhombic() || !(box.volume() > 0)
            || !std::isfinite(box.volume())
            || *std::min_element(next.begin(), next.end())
                   <= 2 * pair.table_.cutoff())
            throw std::invalid_argument(
                "PairLJPME: use a periodic orthorhombic box with each length > "
                "twice the cutoff");
        if (next == lengths || !modes)
            return;
        lengths = next;
        const auto& mesh = pair.mesh_;
        const int nz = mesh[2] / 2 + 1;
        double gf[7];
        longrange::pppm_gf_b_fill(pair.order_, gf);
#pragma omp parallel for if (modes > 32768)
        for (int j = 0; j < modes; ++j) {
            const int m[] = {j / nz / mesh[1], j / nz % mesh[1], j % nz};
            spectral[j] = lj_half_mode(m, mesh.data(), lengths.data(),
                                       pair.alpha_, pair.order_, gf);
        }
    }

    void assign(const Frame& f, const std::array<int, 3>& mesh, int order) {
        const int channels = mixing.channels;
        const int stride[] = {mesh[1] * mesh[2], mesh[2], 1};
        const auto x = f.span(kAtom_x), y = f.span(kAtom_y),
                   z = f.span(kAtom_z);
        const auto type = f.span(kAtom_type);
        std::fill_n(field.begin(), std::size_t(channels) * points, 0.);
        for (int i = 0; i < f.nlocal(); ++i) {
            const double r[] = {x[i], y[i], z[i]};
            auto& site = stencil[i];
            for (int d = 0; d < 3; ++d) {
                const double s = r[d] / lengths[d];
                double frac, derivative[7];
                const int base = longrange::pppm_particle_map(
                                     (s - std::floor(s)) * mesh[d], order, frac)
                                 + longrange::pppm_stencil_lower(order);
                longrange::bspline(frac, order, site.weight[d], derivative);
                for (int t = 0; t < order; ++t)
                    site.index[d][t] =
                        ((base + t + mesh[d]) % mesh[d]) * stride[d];
            }
            for (int a = 0; a < channels; ++a) {
                const double w =
                    mixing.weights[std::size_t(type[i]) * channels + a];
                if (w == 0)
                    continue;
                double* grid = field.data() + std::size_t(a) * points;
                site.each(order, [&](int j, double v) { grid[j] += w * v; });
            }
        }
    }

    double solve(const LaunchContext& ctx, int nz, int order) {
        const int channels = mixing.channels;
        auto& f = ctx.frame;
        const double invV = 1 / f.box.volume();
        fftw_execute(forward);
        constexpr int blocks = 64;
        const device::ChunkedRange range(modes, blocks);
        std::array<double, 7> partial[blocks]{};
        // Unnormalized transforms. Interior z frequencies stand for two modes.
#pragma omp parallel for schedule(static) if (device::team_for(modes, 4096) > 1)
        for (long block = 0; block < range.chunks(); ++block) {
            std::array<double, 7> sum{};
            for (long j = range.begin(block); j < range.end(block); ++j) {
                const auto& mode = spectral[j];
                double norm = 0;
                for (int a = 0; a < channels; ++a) {
                    std::complex<double> phi{};
                    if (mixing.coupling.empty()) {
                        phi = rho[std::size_t(channels - 1 - a) * modes + j];
                    } else {
                        for (int b = 0; b < channels; ++b)
                            phi +=
                                mixing.coupling[std::size_t(a) * channels + b]
                                * rho[std::size_t(b) * modes + j];
                    }
                    const auto density = rho[std::size_t(a) * modes + j];
                    norm += std::real(std::conj(density) * phi);
                    if (ctx.forces_requested) {
                        const std::complex<double> minus_i_phi{
                            phi.imag() * invV, -phi.real() * invV};
                        for (int d = 0; d < 3; ++d)
                            gradient[std::size_t(3 * a + d) * modes + j] =
                                mode.ik[d] * minus_i_phi;
                    }
                }
                const int z = j % (nz / 2 + 1);
                const double w =
                    (z == 0 || 2 * z == nz ? .5 : 1.) * invV * norm;
                sum[0] += w * mode.green;
                if (ctx.stress_requested)
                    for (int d = 0; d < 6; ++d)
                        sum[1 + d] += w * mode.virial[d];
            }
            partial[block] = sum;
        }
        std::array<double, 7> sum{};
        for (const auto& values : partial)
            for (int d = 0; d < 7; ++d)
                sum[d] += values[d];
        if (ctx.stress_requested)
            for (int d = 0; d < 6; ++d)
                f.meta.get(kStress)[d] +=
                    sum[1 + d] + (d < 3 ? mixing.zero * invV : 0);
        if (ctx.forces_requested) {
            fftw_execute(inverse);
            const auto type = f.span(kAtom_type);
            auto fx = f.span(kAtom_fx), fy = f.span(kAtom_fy),
                 fz = f.span(kAtom_fz);
#pragma omp parallel for if (f.nlocal() > 1024)
            for (int i = 0; i < f.nlocal(); ++i) {
                double force[3] = {};
                for (int a = 0; a < channels; ++a) {
                    const double w =
                        mixing.weights[std::size_t(type[i]) * channels + a];
                    if (w == 0)
                        continue;
                    const auto* grid =
                        field.data() + std::size_t(3 * a) * points;
                    stencil[i].each(order, [&](int j, double v) {
                        for (int d = 0; d < 3; ++d)
                            force[d] +=
                                w * v * grid[std::size_t(d) * points + j];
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

PairLJPME::PairLJPME(std::vector<LJTypeCoeff> rows, double cutoff, double alpha,
                     std::array<int, 3> mesh, int order, longrange::LJMix mix,
                     longrange::LJPart part, std::array<double, 3> special)
    : table_(rows, cutoff), alpha_(alpha), mesh_(mesh), order_(order),
      mix_(mix), part_(part), special_(special) {
    if (!(alpha > 0) || !std::isfinite(alpha) || order < 3 || order > 7)
        throw std::invalid_argument(
            "PairLJPME: require finite alpha > 0 and order 3..7");
    int size = 1;
    for (int n : mesh) {
        if (n < order || n > std::numeric_limits<int>::max() / size)
            throw std::invalid_argument(
                "PairLJPME: mesh must cover the stencil and fit int indexing");
        size *= n;
    }
    for (double w : special)
        if (!(w >= 0 && w <= 1))
            throw std::invalid_argument(
                "PairLJPME: special mixing.weights must be in [0,1]");
    for (const auto& r : rows) {
        if (r.cutoff && *r.cutoff != cutoff)
            throw std::invalid_argument("PairLJPME: use a common cutoff");
        cross_ |= r.type_i != r.type_j;
    }
    table_.build(0, false);
    if (mix == longrange::LJMix::geometric) {
        for (int i = 0; i < table_.n_types(); ++i)
            for (int j = 0; j < i; ++j) {
                const auto& a = table_(i, i);
                const auto& b = table_(j, j);
                if (a.cut_lj && b.cut_lj)
                    table_.set_coeff({i, j, std::sqrt(a.epsilon * b.epsilon),
                                      std::sqrt(a.sigma * b.sigma)});
            }
        for (const auto& r : rows)
            if (r.type_i != r.type_j)
                table_.set_coeff(r);
        table_.build(0, false);
    }
}

void PairLJPME::build(const BuildContext& ctx) {
    if (multi_rank_dd(ctx.runtime))
        throw std::invalid_argument("PairLJPME: single rank required");
    state_ = std::make_unique<State>();
    auto& s = *state_;
    const auto& f = ctx.frame;
    const int nt = table_.n_types();
    s.counts.resize(nt);
    s.current.resize(nt);
    const auto type = f.span(kAtom_type);
    for (int i = 0; i < f.nlocal(); ++i) {
        int t = type[i];
        if (t < 0 || t >= nt || !table_(t, t).cut_lj)
            throw std::invalid_argument(
                "PairLJPME: supply a diagonal LJ row for each Frame type");
        ++s.counts[t];
    }
    std::vector<int> types;
    for (int t = 0; t < nt; ++t)
        if (s.counts[t])
            types.push_back(t);
    if (types.empty())
        throw std::invalid_argument("PairLJPME: empty Frame");
    if (part_ != longrange::LJPart::reciprocal) {
        if (auto* arena = ctx.runtime.md.chunk_forces)
            arena->reserve(device::max_team(), f.capacity());
        s.special.s12 = special_[0];
        s.special.s13 = special_[1];
        s.special.s14 = special_[2];
        s.special.rebuild(f, f.nlocal());
        if (s.special.active()
            && s.special.tag_to_owner.size() != std::size_t(f.nlocal()))
            throw std::invalid_argument(
                "PairLJPME: special mixing.weights require unique atom tags");
    }
    if (part_ != longrange::LJPart::real) {
        s.mixing.resolve(table_, types, s.counts, mix_, cross_, alpha_);
        s.stencil.resize(f.nlocal());
        s.plan(mesh_);
    }
    s.refresh(f.box, *this);
}

void PairLJPME::launch(const LaunchContext& ctx) {
    auto& s = *state_;
    auto& f = ctx.frame;
    s.refresh(f.box, *this);
    const int* type = f.span(kAtom_type);
    std::fill(s.current.begin(), s.current.end(), 0);
    for (int i = 0; i < f.nlocal(); ++i) {
        if (type[i] < 0 || type[i] >= table_.n_types())
            throw std::invalid_argument("PairLJPME: unknown Frame type");
        ++s.current[type[i]];
    }
    if (s.current != s.counts)
        throw std::invalid_argument(
            "PairLJPME: rebuild after type population changes");
    double energy = 0;
    if (part_ != longrange::LJPart::reciprocal) {
        const auto* pairs = ctx.runtime.md.pair_list;
        if (!pairs)
            throw std::runtime_error("PairLJPME: add a NeighborList");
        const RealKernel kernel{
            table_, s.special, type,
            s.special.active() ? f.span(kAtom_tag).data() : nullptr, alpha_};
        const auto sums = s.loop.run(ctx, md::PairRows::of(*pairs), kernel);
        energy += sums.energy;
        if (ctx.stress_requested)
            sums.virial.flush_to(f.meta.get(kStress));
    }
    if (s.modes) {
        s.assign(f, mesh_, order_);
        energy += s.solve(ctx, mesh_[2], order_);
    }
    f.meta.get(kEnergy) += energy;
    f.meta.get(kEnergyPair) += energy;
}
void PairLJPME::destroy(const DestroyContext&) { state_.reset(); }
} // namespace ATV::cpu
