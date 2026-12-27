/// @brief Periodic PBE TS following Quantum ESPRESSO 7.6 Modules/tsvdw.f90.
/// See regressions/pw/ts-dispersion for the sparse chain rule and units.
#include "atomiverse/cpu/planewave/internal/ts_dispersion.h"
#include "atomiverse/cpu/planewave/qe_units.h"
#include <algorithm>
#include <numbers>

namespace ATV::cpu::pw::internal {
namespace ts = ATV::pw::internal::ts;

TsRadial::TsRadial(const NcPotentialData& nc) : table(5001) {
    const auto& r = nc.r;
    const int n = r.size();
    if (n < 7 || nc.rho_atom.size() != r.size())
        throw std::invalid_argument("PW TS requires UPF atomic density on at "
                                    "least seven radial samples");
    std::vector<AccReal> moment(n);
    for (int i = 0; i < n; ++i)
        moment[i] = nc.rho_atom[i] * r[i] * r[i] * r[i];
    const double reference =
        nc.integrate_radial(std::span(moment).first(n - (n % 2 == 0)));
    if (!(reference > 0))
        throw std::invalid_argument("PW TS requires positive free atom moment");
    free_volume = 0;
    cutoff = 0;
    for (int i = 2; i < n; i += 2) {
        free_volume +=
            (moment[i - 2] * nc.rab[i - 2] + 4 * moment[i - 1] * nc.rab[i - 1]
             + moment[i] * nc.rab[i])
            / 3;
        if (i >= 4 && free_volume >= 0.99 * reference) {
            cutoff = r[i];
            break;
        }
    }
    if (!(cutoff > 0))
        throw std::invalid_argument("PW TS: no radial cutoff");
    const bool uniform = std::abs(nc.rab.front() - nc.rab.back()) < 1e-6;
    if ((uniform && r.front() != 0) || (!uniform && r.front() <= 0))
        throw std::invalid_argument(
            "PW TS requires a uniform or logarithmic UPF grid");
    const double dx = uniform ? nc.rab[0] : std::log(r[1] / r[0]);
    std::vector<double> f(n), second(n), work(n);
    for (int i = uniform ? 1 : 0; i < n; ++i)
        f[i] = nc.rho_atom[i] / (4 * std::numbers::pi * r[i] * r[i]);
    if (uniform)
        f[0] = 3 * (f[1] - f[2]) + f[3];

    // Clamped cubic spline. Only the two endpoint slopes from QE Num1stDer
    // enter CubSplCoeff. Differentiate on the native mesh before resampling.
    auto endpoint = [&](int i, int sign) {
        constexpr int coeff[] = {-147, 360, -450, 400, -225, 72, -10};
        double sum = 0;
        for (int j = 0; j < 7; ++j)
            sum += coeff[j] * f[i + sign * j];
        return sign * sum / (60 * dx * (uniform ? 1 : r[i]));
    };
    auto slope = [&](int i) { return (f[i + 1] - f[i]) / (r[i + 1] - r[i]); };
    second[0] = -0.5;
    work[0] = 3 * (slope(0) - endpoint(0, 1)) / (r[1] - r[0]);
    for (int i = 1; i < n - 1; ++i) {
        const double width = r[i + 1] - r[i - 1], p = (r[i] - r[i - 1]) / width,
                     q = 2 + p * second[i - 1];
        second[i] = (p - 1) / q;
        work[i] = (6 * (slope(i) - slope(i - 1)) / width - p * work[i - 1]) / q;
    }
    second.back() =
        (3 * (endpoint(n - 1, -1) - slope(n - 2)) / (r.back() - r[n - 2])
         - 0.5 * work[n - 2])
        / (1 + 0.5 * second[n - 2]);
    for (int i = n - 2; i >= 0; --i)
        second[i] = second[i] * second[i + 1] + work[i];
    spacing = (cutoff + 1) / 5000;
    int i = 0;
    for (int j = 1; j <= 5000; ++j) {
        const double x = j * spacing;
        while (i + 1 < n && r[i + 1] <= x)
            ++i;
        if (i + 1 == n)
            break;
        const double h = r[i + 1] - r[i], t = x - r[i];
        const double b = slope(i) - h * (2 * second[i] + second[i + 1]) / 6,
                     c = second[i] / 2,
                     d = (second[i + 1] - second[i]) / (6 * h);
        table[j] = {f[i] + t * (b + t * (c + t * d)),
                    b + t * (2 * c + 3 * t * d)};
    }
    table[0] = {3 * (table[1].rho - table[2].rho) + table[3].rho,
                3 * (table[1].slope - table[2].slope) + table[3].slope};
}

TsRadial::Sample TsRadial::sample(double r) const {
    if (r > cutoff)
        return {};
    const double x = r / spacing;
    const int i = int(x);
    return {std::lerp(table[i].rho, table[i + 1].rho, x - i),
            std::lerp(table[i].slope, table[i + 1].slope, x - i)};
}

namespace {
Vec3 minimum_image(Vec3 s) {
    for (int k = 0; k < 3; ++k)
        s[k] -= std::round(s[k]);
    return s;
}
void add_virial(std::array<double, 6>& w, const Vec3& d, const Vec3& force) {
    constexpr int a[] = {0, 1, 2, 0, 0, 1}, b[] = {0, 1, 2, 1, 2, 2};
    for (int k = 0; k < 6; ++k)
        w[k] += force[a[k]] * d[b[k]];
}
template <class Image>
void visit_shell(int shell, Image image) {
    if (!shell)
        image(0, 0, 0);
    else
        for (int edge : {-shell, shell}) {
            for (int i = -shell; i <= shell; ++i)
                for (int j = -shell; j <= shell; ++j) {
                    image(edge, i, j);
                    if (std::abs(i) < shell) {
                        image(i, edge, j);
                        if (std::abs(j) < shell)
                            image(i, j, edge);
                    }
                }
        }
}
} // namespace

TsRadial::CutoffBox TsRadial::cutoff_box(const Box& cell,
                                         const Vec3& position_bohr,
                                         const int (&dims)[3]) const {
    const auto pos =
        cell.to_fractional(position_bohr / qe_units::angstrom_to_bohr);
    CutoffBox box;
    for (int k = 0; k < 3; ++k) {
        const double x = pos[k] - std::floor(pos[k]);
        box.pos[k] = x;
        const double range = std::min(
            0.5, cutoff / (cell.face_height(k) * qe_units::angstrom_to_bohr));
        // Include both cutoff faces, but visit each periodic point only once.
        box.lo[k] = int(std::ceil((x - range) * dims[k]));
        const int hi = int(std::floor((x + range) * dims[k]));
        box.width[k] = std::min(dims[k], hi - box.lo[k] + 1);
    }
    return box;
}

TsGeometry::TsGeometry(const Frame& frame, const PWSetup& setup,
                       double tolerance)
    : cell_(frame.box.cell() * qe_units::angstrom_to_bohr),
      tolerance_(tolerance) {
    const auto& ions = setup.ions;
    const int count = frame.nlocal();
    const int nx = setup.gv0.nx, ny = setup.gv0.ny, nz = setup.gv0.nz;
    if (!(tolerance_ > 0) || !std::isfinite(tolerance_))
        throw std::invalid_argument(
            "PW TS requires positive finite shell tolerance");
    const int grid = nx * ny * nz;
    if (count <= 0 || !(frame.box.volume() > 0) || grid <= 0)
        throw std::invalid_argument(
            "PW TS requires atoms and a periodic FFT grid");
    dv_ = ions.vol_bohr / grid;
    reduced_dv_ =
        ions.vol_bohr / (((nx + 1) / 2) * ((ny + 1) / 2) * ((nz + 1) / 2));
    points_.resize(count);
    std::vector<TsRadial> radial;
    std::vector<ts::Element> elements;
    for (const auto& nc : ions.species) {
        elements.push_back(ts::element(nc->atomic_number));
        radial.emplace_back(*nc);
    }
    std::vector<double> sum(grid);
    std::vector<Vec3> sites(count);
    for (int a = 0; a < count; ++a) {
        const auto kind = ions.atom_species[a];
        const auto& profile = radial[kind];
        free_.push_back(profile.free_volume);
        radius0_.push_back(elements[kind].radius);
        auto& site = sites[a];
        const int dims[] = {nx, ny, nz};
        const auto box = profile.cutoff_box(frame.box, ions.positions[a], dims);
        site = Vec3{box.pos[0], box.pos[1], box.pos[2]};
        const auto& lo = box.lo;
        for (int b = 0; b <= a; ++b)
            pairs_.push_back(
                {a, b, cell_ * minimum_image(site - sites[b]),
                 ts::mixed_c6(elements[kind], elements[ions.atom_species[b]])});
        for (int iz = lo[2]; iz < lo[2] + box.width[2]; ++iz)
            for (int iy = lo[1]; iy < lo[1] + box.width[1]; ++iy)
                for (int ix = lo[0]; ix < lo[0] + box.width[0]; ++ix) {
                    const int x = fft_index(ix, nx), y = fft_index(iy, ny),
                              z = fft_index(iz, nz);
                    const Vec3 d =
                        cell_
                        * minimum_image(
                            Vec3{double(x) / nx, double(y) / ny, double(z) / nz}
                            - site);
                    const double r = d.norm();
                    if (r > profile.cutoff)
                        continue;
                    const auto [rho, slope] = profile.sample(r);
                    const int g = x + nx * (y + ny * z);
                    sum[g] += rho;
                    const double r3 = r * r * r;
                    points_[a].push_back({g, ((x | y | z) & 1) == 0, r3 * rho,
                                          3 * r * r * rho + r3 * slope, slope,
                                          d});
                }
    }
    for (auto& row : points_)
        for (auto& point : row) {
            const double s = sum[point.grid];
            if (!(s > 0))
                throw std::invalid_argument(
                    "PW TS: nonpositive promolecule density");
            point.q /= s;
            point.direct /= s;
            point.response /= s;
        }
}

TsDispersion::TsDispersion(const Frame& frame, const PWSetup& setup,
                           double tolerance)
    : TsGeometry(frame, setup, tolerance) {
    const auto count = points_.size();
    const int nx = setup.gv0.nx, ny = setup.gv0.ny, nz = setup.gv0.nz;
    const int grid = nx * ny * nz;
    density_.resize(grid);
    potential_.resize(grid);
    spectrum_.resize((nx / 2 + 1) * ny * nz);
    radius_.resize(count);
    adjoint_.resize(count);
    term.forces_ha_bohr.resize(count);
    // A shell has 24s²+2 images, all at least (s-1/2) h away. Estimate
    // storage using free C6. This sizes a cache, never truncates the sum.
    min_height_ = std::min({frame.box.face_height(0), frame.box.face_height(1),
                            frame.box.face_height(2)})
                  * qe_units::angstrom_to_bohr;
    double strength = 0;
    for (const auto& pair : pairs_)
        strength += pair.c6;
    const double estimate =
        std::ceil(std::pow(
            26 * strength / (tolerance_ * std::pow(min_height_, 6)), 0.25))
        + 2;
    if (!std::isfinite(estimate)
        || estimate > moments_.max_size() / pairs_.size())
        throw std::length_error("PW TS: image shell count overflow");
    moments_.resize(static_cast<std::size_t>(estimate) * pairs_.size());
}

void TsDispersion::sum_images(const PWResult& result) {
    // Split each shell into disjoint faces. For a self pair keep one of
    // each +/- image pair. Both volume derivatives still act on that atom.
    const double max_radius = *std::max_element(radius_.begin(), radius_.end());
    for (int shell = 0;; ++shell) {
        double energy = 0;
        // D2 damping and its derivative are exactly 1 and 0 beyond the
        // saturation point. Recheck against the current radii every sweep.
        constexpr double saturation = 1
                                      + ATV::pw::internal::d2::kSaturation
                                            / ATV::pw::internal::d2::kSteepness;
        const bool saturated =
            (shell - 0.5) * min_height_ >= saturation * 0.94 * 2 * max_radius;
        Moment* cache = saturated
                                && static_cast<std::size_t>(shell)
                                       < moments_.size() / pairs_.size()
                            ? moments_.data() + shell * pairs_.size()
                            : nullptr;
        if (cache && cache[0].energy == 0) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (std::size_t j = 0; j < pairs_.size(); ++j) {
                const auto& pair = pairs_[j];
                auto& m = cache[j];
                visit_shell(shell, [&](int x, int y, int z) {
                    if (pair.a == pair.b && (x ? x : (y ? y : z)) < 0)
                        return;
                    const auto d =
                        pair.offset
                        + cell_ * Vec3{double(x), double(y), double(z)};
                    const double inv = 1 / d.norm_squared();
                    const double e = -inv * inv * inv;
                    m.energy += e;
                    if (pair.a != pair.b) {
                        const Vec3 f = d * (6 * e * inv);
                        for (int k = 0; k < 3; ++k)
                            m.force[k] += f[k];
                        add_virial(m.virial, d, f);
                    }
                });
            }
        }
        for (std::size_t j = 0; j < pairs_.size(); ++j) {
            const auto& [a, b, offset, c6] = pairs_[j];
            if (!shell && a == b)
                continue;
            const double radii = radius_[a] + radius_[b];
            const ATV::pw::internal::d2::D2Pair scaled{
                c6 * result.ts_ratios[a] * result.ts_ratios[b], 0.94 * radii};
            if (cache) {
                const auto& m = cache[j];
                const double e = scaled.c6 * m.energy;
                energy += e;
                adjoint_[a] += e / result.ts_volumes[a];
                adjoint_[b] += e / result.ts_volumes[b];
                for (int k = 0; k < 3; ++k) {
                    term.forces_ha_bohr[a][k] += scaled.c6 * m.force[k];
                    term.forces_ha_bohr[b][k] -= scaled.c6 * m.force[k];
                }
                for (int k = 0; k < 6; ++k)
                    term.virial_ha[k] += scaled.c6 * m.virial[k];
                continue;
            }
            auto image = [&](int x, int y, int z) {
                if (a == b && (x ? x : (y ? y : z)) < 0)
                    return;
                const Vec3 d =
                    offset + cell_ * Vec3{double(x), double(y), double(z)};
                const double r2 = d.norm_squared();
                if (!(r2 > 0))
                    throw std::invalid_argument("PW TS: coincident atoms");
                const auto pair = ATV::pw::internal::d2::pair(scaled, r2);
                energy += pair.energy;
                for (int i : {a, b})
                    adjoint_[i] += ts::volume_derivative(
                        pair, r2, radius_[i] / radii, result.ts_volumes[i]);
                const Vec3 f = d * (-2 * pair.derivative);
                if (a != b)
                    for (int k = 0; k < 3; ++k) {
                        term.forces_ha_bohr[a][k] += f[k];
                        term.forces_ha_bohr[b][k] -= f[k];
                    }
                // QE tsvdw_energy applies the direct cell derivative only to
                // unlike sites. Self images still contribute to dE/dV.
                if (a != b)
                    add_virial(term.virial_ha, d, f);
            };
            visit_shell(shell, image);
        }
        term.energy_ha += energy;
        if (!std::isfinite(energy))
            throw std::domain_error("PW TS: nonfinite image energy");
        if (shell > 0 && std::abs(energy) <= tolerance_)
            break;
    }
}

void TsDispersion::evaluate(std::span<const AccReal> density,
                            PWResult& result) {
    if (density.size() != density_.size())
        throw std::invalid_argument("PW TS: density grid size mismatch");
    const int count = points_.size();
    result.ts_volumes.resize(count);
    result.ts_ratios.resize(count);
    for (int a = 0; a < count; ++a) {
        double volume = 0;
        for (const auto& p : points_[a])
            if (p.reduced)
                volume += p.q * density[p.grid];
        volume *= reduced_dv_;
        if (!(volume > 0) || !std::isfinite(volume))
            throw std::domain_error("PW TS: invalid effective volume");
        result.ts_volumes[a] = volume;
        result.ts_ratios[a] = volume / free_[a];
        radius_[a] = radius0_[a] * std::cbrt(result.ts_ratios[a]);
    }
    term.energy_ha = 0;
    term.virial_ha = {};
    std::fill(term.forces_ha_bohr.begin(), term.forces_ha_bohr.end(),
              std::array<double, 3>{});
    std::fill(adjoint_.begin(), adjoint_.end(), 0);
    sum_images(result);
    result.ts_energy_ha = term.energy_ha;
    auto* u = potential_.data();
    std::fill_n(u, density.size(), 0);
    for (int a = 0; a < count; ++a)
        for (const auto& p : points_[a])
            u[p.grid] += adjoint_[a] * p.q;
    // Differentiate both numerator and shared denominator at fixed
    // fractional grid coordinates. QE uses the full grid here.
    for (int a = 0; a < count; ++a) {
        for (const auto& p : points_[a]) {
            const double r = p.delta.norm();
            const Vec3 direction = r < 1e-12 ? Vec3{1, 1, 1} : p.delta / r;
            const Vec3 f =
                direction
                * (dv_ * density[p.grid]
                   * (adjoint_[a] * p.direct - u[p.grid] * p.response));
            for (int k = 0; k < 3; ++k)
                term.forces_ha_bohr[a][k] += f[k];
            add_virial(term.virial_ha, p.delta, f * (-1));
        }
    }
}

double TsDispersion::step(const PWSetup& setup, PWWorkspace& ws,
                          PWResult& result) {
    auto* grid = spectrum_.data();
    const auto& gv = setup.gv0;
    auto index = [&](int i, bool& conjugate) {
        return half_complex_index(gv.h[i], gv.k[i], gv.l[i], gv.nx, gv.ny,
                                  gv.nz, conjugate);
    };
    for (int i = 0; i < ws.nc; ++i)
        grid[i][0] = grid[i][1] = 0;
    for (int i = 0; i < ws.n_g; ++i) {
        bool conjugate;
        auto& g = grid[index(i, conjugate)];
        g[0] = ws.rho_G[i].real();
        g[1] = (conjugate ? -1 : 1) * ws.rho_G[i].imag();
    }
    ws.fft->c2r_consume(grid, density_.data());
    evaluate({density_.data(), static_cast<std::size_t>(ws.nr)}, result);
    ws.fft->r2c(potential_.data(), grid);
    double integral = 0;
    for (int i = 0; i < ws.n_g; ++i) {
        bool conjugate;
        const auto& g = grid[index(i, conjugate)];
        const auto u = std::complex<AccReal>(g[0], conjugate ? -g[1] : g[1])
                       / AccReal(ws.nr);
        // PWWorkspace and the final band extraction both view this storage.
        ws.ts_local_G[i] = setup.V_loc_G[i] + u;
        integral += std::real(std::conj(ws.rho_G[i]) * u);
    }
    ws.V_loc_G = ws.ts_local_G;
    return term.energy_ha - ws.omega * integral;
}
} // namespace ATV::cpu::pw::internal
