#include "atomiverse/cpu/potentials/pb_molecular.h"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/potentials/internal/pb_grid.h"
#include "atomiverse/cpu/units/frame.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <mutex>
#include <numbers>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <utility>

namespace ATV::cpu
{
namespace
{
using Field = std::vector<double>;
using Shape = std::array<int, 3>;

// The halo is always zero in the iterates. Prescribed voltages enter the RHS once.
struct Grid
{
    Shape n;
    int row, plane, size;
};

Grid lattice(const Shape& n)
{
    int count = 1;
    for (int side : n)
    {
        if (side < 1 || side > std::numeric_limits<int>::max() / count - 2)
        {
            throw std::invalid_argument(
                "PbMolecular: supply positive grid dimensions fitting signed indexing with halos");
        }
        count *= side + 2;
    }
    return {n, n[0] + 2, (n[0] + 2) * (n[1] + 2), count};
}

template <class Visit>
void interior(const Grid& g, Visit visit)
{
    for (int z = 1; z <= g.n[2]; ++z)
    {
        for (int y = 1; y <= g.n[1]; ++y)
        {
            const int base = z * g.plane + y * g.row;
            // Each visitor writes only its own node and reads neighbors from a separate field.
#ifdef _OPENMP
#pragma omp simd
#endif
            for (int x = 1; x <= g.n[0]; ++x)
            {
                visit(base + x);
            }
        }
    }
}

// A restriction stencil centered on every second node. Its transpose is trilinear
// prolongation. Odd and even dimensions both keep the Dirichlet halo untouched.
template <class Visit>
void coarse_nodes(const Grid& fine, const Grid& coarse, Visit visit)
{
    for (int z = 1; z <= coarse.n[2]; ++z)
    {
        for (int y = 1; y <= coarse.n[1]; ++y)
        {
            for (int x = 1; x <= coarse.n[0]; ++x)
            {
                visit(2 * (z * fine.plane + y * fine.row + x), z * coarse.plane + y * coarse.row + x);
            }
        }
    }
}

double restrict_node(const Grid& g, const Field& f, int i)
{
    const auto line = [&](int j) { return f[j] + 0.5 * (f[j - 1] + f[j + 1]); };
    const auto slab = [&](int j) { return line(j) + 0.5 * (line(j - g.row) + line(j + g.row)); };
    return slab(i) + 0.5 * (slab(i - g.plane) + slab(i + g.plane));
}

class Level
{
  public:
    explicit Level(Grid grid) : g_(grid), x_(grid.size), scratch_(grid.size), diag_(grid.size), inverse_(grid.size)
    {
        for (auto& e : edge_)
            e.resize(grid.size);
        if (*std::ranges::min_element(grid.n) >= 5)
        {
            Shape n = grid.n;
            for (int& side : n)
                side = (side - 1) / 2;
            const auto coarse = lattice(n);
            coarse_ = std::make_unique<Level>(coarse);
            restricted_.resize(coarse.size);
            dielectric_.resize(coarse.size);
            screening_.resize(coarse.size);
        }
    }

    void setup(double uniform, const Field& eps, const Field& salt)
    {
        uniform_ = uniform;
        if (uniform == 0)
        {
            const Shape stride{1, g_.row, g_.plane};
            for (int d = 0; d < 3; ++d)
            {
                for (int i = 0; i < g_.size - stride[d]; ++i)
                {
                    edge_[d][i] = internal::pb_edge(eps[i], eps[i + stride[d]]);
                }
            }
            interior(g_, [&](int i) {
                double sum = salt[i];
                for (int d = 0; d < 3; ++d)
                {
                    sum += edge_[d][i] + edge_[d][i - stride[d]];
                }
                diag_[i] = sum;
                inverse_[i] = 1 / sum;
            });
        }
        if (!coarse_)
            return;
        auto& next = *coarse_;
        if (uniform == 0)
        {
            std::ranges::fill(dielectric_, eps.front());
            // Rediscretize the flux on 2h with volume-weighted material
            // coefficients and (2 kh)^2. Only the preconditioner sees these maps.
            coarse_nodes(g_, next.g_, [&](int i, int j) {
                dielectric_[j] = 0.125 * restrict_node(g_, eps, i);
                screening_[j] = 0.5 * restrict_node(g_, salt, i);
            });
        }
        next.setup(uniform, dielectric_, screening_);
    }

    template <class Visit>
    void apply(const Field& u, Visit visit) const
    {
        const int r = g_.row;
        const int p = g_.plane;
        if (uniform_ != 0)
        {
            interior(g_, [&](int i) {
                visit(i, uniform_ * (6 * u[i] - (u[i - 1] + u[i + 1] + u[i - r] + u[i + r] + u[i - p] + u[i + p])),
                      1 / (6 * uniform_));
            });
            return;
        }
        interior(g_, [&](int i) { visit(i, internal::pb_flux(edge_, u, diag_[i], i, r, p), inverse_[i]); });
    }

    // Symmetric V-cycle from zero. Equal weighted-Jacobi sweeps on either
    // side and a fixed positive coarse inverse give an SPD preconditioner.
    const Field& cycle(const Field& rhs)
    {
        constexpr double omega = 0.8;
        if (uniform_ != 0)
        {
            interior(g_, [&](int i) { x_[i] = omega * rhs[i] / (6 * uniform_); });
        }
        else
        {
            interior(g_, [&](int i) { x_[i] = omega * rhs[i] * inverse_[i]; });
        }
        const auto smooth = [&] {
            apply(x_, [&](int i, double ax, double inv) { scratch_[i] = x_[i] + omega * inv * (rhs[i] - ax); });
            x_.swap(scratch_);
        };
        smooth();
        if (!coarse_)
        {
            for (int sweep = 0; sweep < 10; ++sweep)
            {
                smooth();
            }
            return x_;
        }
        auto& next = *coarse_;
        apply(x_, [&](int i, double ax, double) { scratch_[i] = rhs[i] - ax; });
        // P^T / 8 averages the residual. Multiply by four for the doubled spacing.
        coarse_nodes(g_, next.g_, [&](int i, int j) { restricted_[j] = 0.5 * restrict_node(g_, scratch_, i); });
        const Field& correction = next.cycle(restricted_);
        coarse_nodes(g_, next.g_, [&](int i, int j) {
            for (int dz = -1; dz <= 1; ++dz)
            {
                for (int dy = -1; dy <= 1; ++dy)
                {
                    const int k = i + dz * g_.plane + dy * g_.row;
                    const double value = correction[j] * (dz == 0 ? 1. : 0.5) * (dy == 0 ? 1. : 0.5);
                    x_[k - 1] += 0.5 * value;
                    x_[k] += value;
                    x_[k + 1] += 0.5 * value;
                }
            }
        });
        smooth();
        smooth();
        return x_;
    }

  private:
    Grid g_;
    double uniform_ = 0;
    Field x_, scratch_, diag_, inverse_;
    std::array<Field, 3> edge_;
    std::unique_ptr<Level> coarse_;
    Field restricted_, dielectric_, screening_;
};

struct Result
{
    double work;
    int iterations;
    double residual;
};

double norm(const Field& f)
{
    return std::accumulate(f.begin(), f.end(), 0., [](double a, double b) { return a + std::abs(b); });
}

double dot(const Field& a, const Field& b) { return std::inner_product(a.begin(), a.end(), b.begin(), 0.); }

class Workspace
{
  public:
    explicit Workspace(Grid grid)
        : level(grid), eps(grid.size), salt(grid.size), charge(grid.size), wet(grid.size), dry(grid.size), u(grid.size),
          r(grid.size), p(grid.size), ap(grid.size)
    {
    }

  private:
    friend class ATV::cpu::PbMolecular;
    Level level;
    Field eps, salt, charge, wet, dry;
    Result solve(const Field& rhs, double tolerance, int limit);
    Field u, r, p, ap;
};

Result Workspace::solve(const Field& rhs, double tolerance, int limit)
{
    const double scale = norm(rhs);
    if (scale == 0)
    {
        return {};
    }
    if (!std::isfinite(scale))
    {
        throw std::runtime_error("PbMolecular: nonfinite source");
    }
    std::ranges::fill(u, 0.);
    r = rhs;
    std::ranges::fill(p, 0.);
    double previous = 0;
    for (int step = 0; step < limit; ++step)
    {
        const Field& z = level.cycle(r);
        const double rho = dot(r, z);
        const double beta = previous == 0 ? 0 : rho / previous;
        for (std::size_t i = 0; i < p.size(); ++i)
        {
            p[i] = z[i] + beta * p[i];
        }
        level.apply(p, [&](int i, double value, double) { ap[i] = value; });
        const double alpha = rho / dot(p, ap);
        if (!(alpha > 0 && std::isfinite(alpha)))
        {
            throw std::runtime_error("PbMolecular: invalid search direction");
        }
        double error = 0;
        for (std::size_t i = 0; i < p.size(); ++i)
        {
            u[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
            error += std::abs(r[i]);
        }
        previous = rho;
        if (error <= scale * tolerance || step == limit - 1)
        {
            level.apply(u, [&](int i, double value, double) { r[i] = rhs[i] - value; });
            const double relative = norm(r) / scale;
            if (relative <= tolerance)
            {
                return {dot(charge, u), step + 1, relative};
            }
            previous = 0;
        }
    }
    throw std::runtime_error("PbMolecular: iteration limit reached before the relative L1 residual met tolerance");
}

using Point = std::array<double, 3>;

void paint(const Grid& g, const Point& center, double radius, double value, Field& field)
{
    const auto [x, y, z] = center;
    const double radius2 = radius * radius;
    const int start = static_cast<int>(std::ceil(x - radius));
    const int end = static_cast<int>(std::floor(x + radius));
    for (int k = static_cast<int>(std::ceil(z - radius)); k <= z + radius; ++k)
    {
        const double dz = k - z;
        for (int j = static_cast<int>(std::ceil(y - radius)); j <= y + radius; ++j)
        {
            const double dy = j - y;
            const double yz2 = dy * dy + dz * dz;
            const int base = k * g.plane + j * g.row;
            for (int i = start; i <= end; ++i)
            {
                const double dx = i - x;
                if (dx * dx + yz2 <= radius2)
                    field[base + i] = value;
            }
        }
    }
}

void faces(const Grid& g, const Point& center, double q, double kh, Field& wet, Field& dry)
{
    const Shape stride{1, g.row, g.plane};
    for (int d = 0; d < 3; ++d)
    {
        const int a = d == 0 ? 1 : 0;
        const int b = 3 - d - a;
        for (int face : {0, g.n[d] + 1})
        {
            const double dz = face - center[d];
            const int offset = (face == 0 ? 1 : g.n[d]) * stride[d];
            for (int j = 1; j <= g.n[b]; ++j)
            {
                const double dy = j - center[b];
                const double square = dy * dy + dz * dz;
                for (int i = 1; i <= g.n[a]; ++i)
                {
                    const double dx = i - center[a];
                    const double r = std::sqrt(square + dx * dx);
                    const int index = offset + j * stride[b] + i * stride[a];
                    dry[index] += q / r;
                    wet[index] += internal::pb_face(q, r, kh);
                }
            }
        }
    }
}
} // namespace

struct PbMolecular::State
{
  private:
    friend class PbMolecular;
    std::mutex mutex;
    std::optional<Workspace> workspace;
    int iterations = 0;
    double residual = 0;

    std::unique_lock<std::mutex> acquire()
    {
        std::unique_lock lock(mutex, std::try_to_lock);
        if (!lock)
            throw std::runtime_error("PbMolecular is already running");
        return lock;
    }

    void prepare(const Shape& shape)
    {
        if (!workspace)
            workspace.emplace(lattice(shape));
    }
};

PbMolecular::PbMolecular(const PbMolecular& other)
    : PbMolecular(other.radii_, other.shape_, other.origin_, other.h_, other.inside_, other.outside_, other.solvent_,
                  other.ion_, other.kappa_, other.boundary_, other.tolerance_, other.limit_)
{
    auto lock = other.state_->acquire();
    state_->iterations = other.state_->iterations;
    state_->residual = other.state_->residual;
}

PbMolecular& PbMolecular::operator=(const PbMolecular& other)
{
    if (this != &other)
        *this = PbMolecular(other);
    return *this;
}

PbMolecular::PbMolecular(PbMolecular&&) noexcept = default;
PbMolecular& PbMolecular::operator=(PbMolecular&&) noexcept = default;
PbMolecular::~PbMolecular() = default;

PbMolecular::PbMolecular(Field radii, Shape shape, Point origin, double spacing, double solute_dielectric,
                         double solvent_dielectric, double solvent_probe, double ion_probe, double kappa,
                         Boundary boundary, double tolerance, int max_iterations)
    : radii_(std::move(radii)), shape_(shape), origin_(origin), h_(spacing), inside_(solute_dielectric),
      outside_(solvent_dielectric), solvent_(solvent_probe), ion_(ion_probe), kappa_(kappa), boundary_(boundary),
      tolerance_(tolerance), limit_(max_iterations), state_(std::make_unique<State>())
{
    lattice(shape_);
    const auto positive = [](double v) { return v > 0 && std::isfinite(v); };
    if (!positive(h_) || !positive(inside_) || !positive(outside_) || radii_.empty() ||
        !std::ranges::all_of(radii_, positive))
    {
        throw std::invalid_argument("PbMolecular: supply finite positive radii, spacing and permittivities");
    }
    for (double c : origin_)
    {
        if (!std::isfinite(c))
        {
            throw std::invalid_argument("PbMolecular: supply a finite origin");
        }
    }
    if (!(solvent_ >= 0 && ion_ >= solvent_ && std::isfinite(ion_) && kappa_ >= 0 &&
          std::isfinite(internal::pb_screening(outside_, kappa_ * h_, true))))
    {
        throw std::invalid_argument(
            "PbMolecular: require finite ion probe >= solvent probe >= 0 and nonnegative screening");
    }
    if (boundary_ != Boundary::Grounded && boundary_ != Boundary::Screened)
    {
        throw std::invalid_argument("PbMolecular: unknown boundary");
    }
    if (!(tolerance_ > 0 && tolerance_ <= 1e-12 && limit_ > 0))
    {
        throw std::invalid_argument("PbMolecular: supply 0 < tolerance <= 1e-12 and a positive iteration limit");
    }
}

int PbMolecular::iterations() const
{
    auto lock = state_->acquire();
    return state_->iterations;
}

double PbMolecular::residual() const
{
    auto lock = state_->acquire();
    return state_->residual;
}

void PbMolecular::build(const BuildContext& ctx)
{
    if (ctx.runtime.units.dielectric != 1)
        throw std::invalid_argument("PbMolecular: set global dielectric to one");
    auto lock = state_->acquire();
    state_->prepare(shape_);
}

void PbMolecular::launch(const LaunchContext& ctx)
{
    auto lock = state_->acquire();
    const double energy = reaction(ctx.frame, ctx.runtime.units.coulomb_constant());
    ctx.frame.meta.get(kEnergy) += energy;
    ctx.frame.meta.get(kEnergyPair) += energy;
}

void PbMolecular::calc_energy(Frame& frame)
{
    auto lock = state_->acquire();
    const auto style = units::frame_profile(frame);
    const auto run =
        units::for_frame(style == "electronic" ? units::UnitSystem::electronic() : units::from_style(style), frame);
    state_->prepare(shape_);
    frame.meta.get(kEnergy) = reaction(frame, run.coulomb_constant());
}

double PbMolecular::reaction(const Frame& frame, double coulomb)
{
    if (frame.nlocal() == 0 || frame.nghost() != 0)
    {
        throw std::invalid_argument("PbMolecular: supply a complete isolated molecule without ghosts");
    }
    for (const char* column : {"type", "charge", "x", "y", "z"})
    {
        if (!frame.has("atoms", column) || frame.block("atoms").unset(column))
        {
            throw std::invalid_argument("PbMolecular: supply atom types, charges and coordinates");
        }
    }
    const auto* images =
        frame.has("atoms", "image") && !frame.block("atoms").unset("image") ? frame.span(kAtom_image).data() : nullptr;
    const auto x = frame.span(kAtom_x);
    const auto y = frame.span(kAtom_y);
    const auto z = frame.span(kAtom_z);
    const auto types = frame.span(kAtom_type);
    const auto q = frame.span(kAtom_charge);
    const Grid grid = lattice(shape_);
    const double kh = kappa_ * h_;
    if (!state_->workspace)
        throw std::logic_error("PbMolecular: grid workspace was not prepared");
    auto& work = *state_->workspace;
    auto& charge = work.charge;
    auto& wet = work.wet;
    auto& dry = work.dry;
    std::ranges::fill(work.eps, outside_);
    std::ranges::fill(work.salt, internal::pb_screening(outside_, kh, true));
    std::ranges::fill(charge, 0.);
    std::ranges::fill(wet, 0.);
    std::ranges::fill(dry, 0.);
    // Both exclusion spheres are closed. Allow for rounding the center and radius
    // into grid units and summing three squared offsets in any axis order.
    const double roundoff = 8 * std::numeric_limits<double>::epsilon() * std::ranges::max(shape_);
    for (int atom = 0; atom < frame.nlocal(); ++atom)
    {
        if (static_cast<std::size_t>(types[atom]) >= radii_.size() || !std::isfinite(q[atom]))
        {
            throw std::invalid_argument("PbMolecular: supply finite charges and a radius for each type");
        }
        const double radius = radii_[types[atom]];
        const double exclusion = (radius + ion_) / h_ + roundoff;
        Point center{x[atom], y[atom], z[atom]};
        if (images)
        {
            const auto shift = internal::image_offset(frame.box, images, atom);
            for (int d = 0; d < 3; ++d)
                center[d] += shift[d];
        }
        Shape cell{};
        for (int d = 0; d < 3; ++d)
        {
            center[d] = (center[d] - origin_[d]) / h_;
            if (!(center[d] - exclusion > 1 && center[d] + exclusion < shape_[d]))
            {
                throw std::invalid_argument(
                    "PbMolecular: supply finite positions with a solvent margin inside the grid");
            }
            cell[d] = static_cast<int>(center[d]);
        }
        paint(grid, center, (radius + solvent_) / h_ + roundoff, inside_, work.eps);
        if (kh != 0)
        {
            paint(grid, center, exclusion, 0, work.salt);
        }
        if (q[atom] == 0)
        {
            continue;
        }
        const auto weights = internal::pb_weights(center[0] - cell[0], center[1] - cell[1], center[2] - cell[2]);
        const int base = cell[0] + grid.row * cell[1] + grid.plane * cell[2];
        for (int j = 0; j < 8; ++j)
        {
            charge[base + j % 2 + (j / 2 % 2) * grid.row + (j / 4) * grid.plane] += q[atom] * weights[j];
        }
        if (boundary_ == Boundary::Screened)
        {
            faces(grid, center, q[atom], kh, wet, dry);
        }
    }
    // Solve for h times the potential. Identical deposition cancels the grid
    // self energy and direct interaction, leaving only the polar reaction.
    for (int i = 0; i < grid.size; ++i)
    {
        const double source = 4 * std::numbers::pi * charge[i];
        wet[i] += source;
        dry[i] += source;
    }
    Result solution{};
    Result reference{};
    if (inside_ != outside_ || kh != 0)
    {
        work.level.setup(0, work.eps, work.salt);
        solution = work.solve(wet, tolerance_, limit_);
        work.level.setup(inside_, {}, {});
        reference = work.solve(dry, tolerance_, limit_);
    }
    const double energy = 0.5 * coulomb * (solution.work - reference.work) / h_;
    if (!std::isfinite(energy))
    {
        throw std::runtime_error("PbMolecular: nonfinite reaction energy");
    }
    state_->iterations = std::max(solution.iterations, reference.iterations);
    state_->residual = std::max(solution.residual, reference.residual);
    return energy;
}

} // namespace ATV::cpu
