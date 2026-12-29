/// @file src/cpu/dynamics/fix_settle.cpp
/// @brief Analytic SETTLE for 3-site rigid water (Miyamoto–Kollman 1992).
///
/// The published closed form: translate the reference (constraint-satisfying)
/// triangle to the centre of mass of the unconstrained one, build the body
/// frame from the reference triangle's normal and the unconstrained oxygen,
/// and recover the three rotation angles φ, ψ, θ analytically. That is the
/// exact SHAKE answer for a three-site rigid body — not a reshaping of the
/// unconstrained triangle, which would reproduce the bond lengths while losing
/// the orientation entirely.
///
/// Ref: S. Miyamoto and P. A. Kollman, "SETTLE: An analytical version of the
/// SHAKE and RATTLE algorithm for rigid water models", J. Comput. Chem. 13,
/// 952 (1992), Appendix.

#include "atomiverse/cpu/dynamics/fix_settle.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/communication/comm.h"
#include "atomiverse/cpu/component/comm.h"
#include "atomiverse/cpu/frame/frame.h"

namespace ATV::cpu::md
{

namespace
{

/// Cross product, written out because the three components are read
/// individually everywhere below.
struct Vec3
{
    double x = 0.0, y = 0.0, z = 0.0;
};

Vec3 cross(const Vec3& a, const Vec3& b)
{
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

double dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

bool normalize(Vec3& v)
{
    const double n = std::sqrt(dot(v, v));
    if (!(n > 0.0) || !std::isfinite(n))
        return false;
    v = {v.x / n, v.y / n, v.z / n};
    return true;
}

/// `sqrt` of a quantity that is non-negative in exact arithmetic; rounding can
/// push it a few ulps below zero at the extremes (|sinφ| → 1).
double safe_sqrt(double v) { return std::sqrt(v > 0.0 ? v : 0.0); }

} // namespace

FixSettle::FixSettle(double dt, double d_oh, double d_hh) : dt_(dt), d_oh_(d_oh), d_hh_(d_hh)
{
    validate_timestep_(dt);
    if (!std::isfinite(d_oh) || !std::isfinite(d_hh) || d_oh <= 0 || d_hh <= 0)
        throw std::invalid_argument("FixSettle: distances must be finite and positive");
    if (d_hh >= 2.0 * d_oh)
        throw std::invalid_argument("FixSettle: triangle inequality violated");
}

void FixSettle::add_water(TagInt tag_O, TagInt tag_H1, TagInt tag_H2)
{
    if (!ref_.empty())
        throw std::logic_error("FixSettle: register waters before build");
    if (tag_O == tag_H1 || tag_O == tag_H2 || tag_H1 == tag_H2)
        throw std::invalid_argument("FixSettle: water tags must be distinct");
    waters_.push_back({tag_O, tag_H1, tag_H2, -1, -1, -1});
}

void FixSettle::count_constraints_by_type(const cpu::Context& /*ctx*/, const cpu::Frame& frame,
                                          std::vector<BigInt>& by_type) const
{
    std::unordered_set<TagInt> oxygens;
    oxygens.reserve(waters_.size());
    for (const Water& w : waters_)
        oxygens.insert(w.o);
    const int n_own = frame.nlocal();
    const auto tag = std::as_const(frame).span(kAtom_tag);
    const auto type = frame.span(kAtom_type);
    for (int i = 0; i < n_own; ++i)
    {
        if (oxygens.contains(tag[i]))
            cpu::tally_constraints(by_type, static_cast<int>(type[i]), 3);
    }
}

bool FixSettle::try_resolve_rows_(const Frame& f)
{
    // Tags are the identity, rows are not: the atom sort reorders owned atoms
    // at reneighbour, so a row cached at build() points at a different atom a
    // thousand steps later. Resolve through the Frame's tag index — O(1) per
    // water and refreshed by the sort itself.
    const TagIndex& tag_index = f.meta.get(kTagIndex);
    for (auto& w : waters_)
    {
        const auto io = tag_index.find(w.o);
        const auto ih1 = tag_index.find(w.h1);
        const auto ih2 = tag_index.find(w.h2);
        if (io == tag_index.end() || ih1 == tag_index.end() || ih2 == tag_index.end())
            return false;
        w.io = io->second;
        w.ih1 = ih1->second;
        w.ih2 = ih2->second;
    }
    return true;
}

void FixSettle::resolve_rows_(Frame& f)
{
    // Rows move only when the Frame's row identity does (sort, exchange,
    // borders); between those the cached rows are current.
    if (rows_frame_ == &f && rows_revision_ == f.row_revision())
        return;
    if (try_resolve_rows_(f))
    {
        rows_frame_ = &f;
        rows_revision_ = f.row_revision();
        return;
    }
    // The engine publishes and maintains the index: this component declares `requires_tag_index()`,
    // so `DomainRuntime` keeps it alive for the run and `md::notify_sorted` republishes it after every
    // spatial reorder. Reaching here means that a tag given to this fix is not on the frame.
    for (const auto& w : waters_)
    {
        const TagIndex& tag_index = f.meta.get(kTagIndex);
        if (!tag_index.contains(w.o) || !tag_index.contains(w.h1) || !tag_index.contains(w.h2))
        {
            throw std::runtime_error("FixSettle: water (" + std::to_string(static_cast<long long>(w.o)) + ", " +
                                     std::to_string(static_cast<long long>(w.h1)) + ", " +
                                     std::to_string(static_cast<long long>(w.h2)) +
                                     ") names a tag no row of this frame carries");
        }
    }
    throw std::runtime_error("FixSettle: the Frame tag index does not resolve a registered water. "
                             "Every tag is present, so the index is stale — whatever renumbered the "
                             "rows did not republish it (see md::notify_sorted).");
}

void FixSettle::build(const BuildContext& ctx)
{
    if (waters_.empty())
        throw std::runtime_error("FixSettle: no waters registered");
    // Waters are solved concurrently; an atom in two of them would be written
    // by two threads and constrained twice.
    {
        std::unordered_set<TagInt> seen;
        seen.reserve(3 * waters_.size());
        for (const auto& w : waters_)
        {
            for (const TagInt t : {w.o, w.h1, w.h2})
            {
                if (!seen.insert(t).second)
                {
                    throw std::invalid_argument("FixSettle: atom tag " + std::to_string(static_cast<long long>(t)) +
                                                " belongs to more than one water");
                }
            }
        }
    }
    rows_frame_ = nullptr;
    resolve_rows_(ctx.frame);

    // The closed form exists because the triangle is isosceles about the
    // oxygen: equal H masses are a precondition, not a convenience.
    const auto mass = ctx.frame.span(kAtom_mass);
    for (const auto& w : waters_)
    {
        const double ma = mass[w.ih1];
        const double mb = mass[w.ih2];
        if (!std::isfinite(ma) || !std::isfinite(mb) || !std::isfinite(mass[w.io]) || ma <= 0 || mb <= 0 ||
            mass[w.io] <= 0)
            throw std::runtime_error("FixSettle: water masses must be finite and positive");
        if (std::fabs(ma - mb) > 1e-12 * std::max(ma, mb))
        {
            throw std::runtime_error("FixSettle: the two hydrogens of a water must have equal mass "
                                     "— SETTLE's closed form assumes an isosceles triangle. Use "
                                     "FixRattle for an asymmetric rigid triple.");
        }
    }
    ref_.assign(waters_.size() * 6, 0.0);
}

void FixSettle::snapshot_(const Frame& f)
{
    const StorageReal* x = f.span(kAtom_x);
    const StorageReal* y = f.span(kAtom_y);
    const StorageReal* z = f.span(kAtom_z);
#pragma omp parallel for schedule(static)
    for (std::size_t k = 0; k < waters_.size(); ++k)
    {
        const Water& w = waters_[k];
        double* r = ref_.data() + 6 * k;
        // Keep the two minimum-image bonds in oxygen-relative coordinates.
        for (int h : {w.ih1, w.ih2})
        {
            r[0] = x[h] - x[w.io];
            r[1] = y[h] - y[w.io];
            r[2] = z[h] - z[w.io];
            f.box.min_image(r[0], r[1], r[2]);
            r += 3;
        }
    }
}

void FixSettle::settle_positions_(Frame& f) const
{
    // Canonical triangle in its own centre-of-mass frame (Miyamoto–Kollman
    // eq. A1): O at (0, +ra, 0), H at (∓rc, −rb, 0).
    const double rc = 0.5 * d_hh_;
    const double height = std::sqrt(d_oh_ * d_oh_ - rc * rc);

    StorageReal* x = f.span(kAtom_x);
    StorageReal* y = f.span(kAtom_y);
    StorageReal* z = f.span(kAtom_z);
    const StorageReal* mass = f.span(kAtom_mass);

    StorageReal* vx = f.span(kAtom_vx);
    StorageReal* vy = f.span(kAtom_vy);
    StorageReal* vz = f.span(kAtom_vz);
    const double inv_dt = 1.0 / dt_;

    // Waters are disjoint (checked at build), so each is solved by one
    // thread; failures are flagged and thrown after the region.
    const auto n_waters = static_cast<std::ptrdiff_t>(waters_.size());
    int no_rotation = 0;
    int degenerate = 0;
#pragma omp parallel for schedule(static) reduction(max : no_rotation, degenerate)
    for (std::ptrdiff_t k = 0; k < n_waters; ++k)
    {
        const Water& w = waters_[static_cast<std::size_t>(k)];
        const int o = w.io;
        const int a = w.ih1;
        const int b = w.ih2;
        const double m_o = mass[o];
        const double m_h = mass[a];
        const double m_total = m_o + 2.0 * m_h;
        const double ra = 2.0 * m_h * height / m_total;
        const double rb = height - ra;

        // Centre the prediction relative to oxygen. Forming a lab-frame
        // centre first loses the small displacement used for the impulse.
        Vec3 b1{x[a] - x[o], y[a] - y[o], z[a] - z[o]};
        Vec3 c1{x[b] - x[o], y[b] - y[o], z[b] - z[o]};
        f.box.min_image(b1.x, b1.y, b1.z);
        f.box.min_image(c1.x, c1.y, c1.z);
        const double scale = -m_h / m_total;
        const Vec3 a1{scale * (b1.x + c1.x), scale * (b1.y + c1.y), scale * (b1.z + c1.z)};
        b1 = {b1.x + a1.x, b1.y + a1.y, b1.z + a1.z};
        c1 = {c1.x + a1.x, c1.y + a1.y, c1.z + a1.z};

        const double* r = ref_.data() + 6 * k;
        const Vec3 b0{r[0], r[1], r[2]};
        const Vec3 c0{r[3], r[4], r[5]};

        // Body frame: z′ normal to the REFERENCE triangle, x′ ⊥ (oxygen, z′).
        Vec3 ez = cross(b0, c0);
        Vec3 ex = cross(a1, ez);
        if (!normalize(ez) || !normalize(ex))
        {
            degenerate = 1;
            continue;
        }
        const Vec3 ey = cross(ez, ex);

        // Project. By construction a1·x′ = 0 and the reference bonds have no
        // z′ component, so only the entries the algebra needs are formed.
        const double xb0d = dot(b0, ex);
        const double yb0d = dot(b0, ey);
        const double xc0d = dot(c0, ex);
        const double yc0d = dot(c0, ey);
        const double za1d = dot(a1, ez);
        const double xb1d = dot(b1, ex);
        const double yb1d = dot(b1, ey);
        const double zb1d = dot(b1, ez);
        const double xc1d = dot(c1, ex);
        const double yc1d = dot(c1, ey);
        const double zc1d = dot(c1, ez);

        // Rotations φ (about x′) and ψ (about y′) — eq. A6/A7.
        const double sinphi = za1d / ra;
        const double cosphi = safe_sqrt(1.0 - sinphi * sinphi);
        if (!(cosphi > 0.0))
        {
            no_rotation = 1;
            continue;
        }
        const double sinpsi = (zb1d - zc1d) / (2.0 * rc * cosphi);
        if (!(std::fabs(sinpsi) <= 1.0))
        {
            no_rotation = 1;
            continue;
        }
        const double cospsi = std::sqrt(1.0 - sinpsi * sinpsi);

        const double ya2d = ra * cosphi;
        const double xb2d = -rc * cospsi;
        const double t1 = -rb * cosphi;
        const double t2 = rc * sinpsi * sinphi;
        const double yb2d = t1 - t2;
        const double yc2d = t1 + t2;

        // Rotation θ about z′ — eq. A11: the one angle that is fixed by the
        // reference orientation, and the whole reason the reference matters.
        const double alpha = xb2d * (xb0d - xc0d) + yb0d * yb2d + yc0d * yc2d;
        const double beta = xb2d * (yc0d - yb0d) + xb0d * yb2d + xc0d * yc2d;
        const double gamma = xb0d * yb1d - xb1d * yb0d + xc0d * yc1d - xc1d * yc0d;
        const double al2be2 = alpha * alpha + beta * beta;
        if (!(al2be2 > 0.0))
        {
            degenerate = 1;
            continue;
        }
        const double discriminant = al2be2 - gamma * gamma;
        if (!(discriminant >= 0.0))
        {
            no_rotation = 1;
            continue;
        }
        const double sinthe = (alpha * gamma - beta * std::sqrt(discriminant)) / al2be2;
        const double costhe = safe_sqrt(1.0 - sinthe * sinthe);

        // Constrained positions in the body frame — eq. A12.
        const double xa3d = -ya2d * sinthe;
        const double ya3d = ya2d * costhe;
        const double za3d = za1d;
        const double xb3d = xb2d * costhe - yb2d * sinthe;
        const double yb3d = xb2d * sinthe + yb2d * costhe;
        const double zb3d = zb1d;
        const double xc3d = -xb2d * costhe - yc2d * sinthe;
        const double yc3d = -xb2d * sinthe + yc2d * costhe;
        const double zc3d = zc1d;

        // Work in the same unwrapped COM frame as the prediction. Adding
        // just the displacement preserves each atom's periodic image and
        // transfers the constraint impulse to its half-step velocity.
        auto place = [&](double xd, double yd, double zd, Vec3 predicted, int row) {
            const double dx = ex.x * xd + ey.x * yd + ez.x * zd - predicted.x;
            const double dy = ex.y * xd + ey.y * yd + ez.y * zd - predicted.y;
            const double dz = ex.z * xd + ey.z * yd + ez.z * zd - predicted.z;
            x[row] += static_cast<StorageReal>(dx);
            y[row] += static_cast<StorageReal>(dy);
            z[row] += static_cast<StorageReal>(dz);
            // Constraint impulses lie in the reference plane. Discard
            // cancellation noise along its normal before dividing by dt,
            // since that component would survive the velocity projection.
            const double out = dot(ez, {dx, dy, dz});
            vx[row] += static_cast<StorageReal>((dx - out * ez.x) * inv_dt);
            vy[row] += static_cast<StorageReal>((dy - out * ez.y) * inv_dt);
            vz[row] += static_cast<StorageReal>((dz - out * ez.z) * inv_dt);
        };
        place(xa3d, ya3d, za3d, a1, o);
        place(xb3d, yb3d, zb3d, b1, a);
        place(xc3d, yc3d, zc3d, c1, b);
    }
    if (no_rotation)
    {
        throw std::runtime_error("FixSettle: no rigid rotation satisfies the predicted motion. "
                                 "Reduce the timestep");
    }
    if (degenerate)
        throw std::runtime_error("FixSettle: degenerate water geometry. Check the initial triangle");
}

void FixSettle::settle_velocities_(Frame& f) const
{
    // Solve the SETTLE velocity projection in the rigid tangent space.
    // Subtracting constraint impulses from an almost pure stretch loses
    // the direction of the small remaining rotation.
    StorageReal* vx = f.span(kAtom_vx);
    StorageReal* vy = f.span(kAtom_vy);
    StorageReal* vz = f.span(kAtom_vz);
    const StorageReal* x = f.span(kAtom_x);
    const StorageReal* y = f.span(kAtom_y);
    const StorageReal* z = f.span(kAtom_z);
    const StorageReal* mass = f.span(kAtom_mass);
    const auto n_waters = static_cast<std::ptrdiff_t>(waters_.size());
    // The position stage subtracts two body-frame coordinates of order
    // d_oh and divides by dt. Allow for rounding in the two rotations
    // and the difference of the resulting site displacements.
    const double resolution = 16 * std::numeric_limits<double>::epsilon() * d_oh_ / dt_;
    int singular = 0;
    double worst = 0.0; // largest |e·Δv| / |Δv| left after the solve
#pragma omp parallel for schedule(static) reduction(max : singular, worst)
    for (std::ptrdiff_t k = 0; k < n_waters; ++k)
    {
        const Water& w = waters_[static_cast<std::size_t>(k)];
        const int atom[3] = {w.io, w.ih1, w.ih2};
        // Constraints as (plus, minus) local indices into atom[]: O–H1,
        // O–H2, H1–H2.
        const int pc[3] = {0, 0, 1};
        const int qc[3] = {1, 2, 2};
        Vec3 r[3];
        Vec3 v[3];
        double inertia = 0.0;
        Vec3 angular{};
        double length_product = 1.0;
        double mass_product = 1.0;
        for (int c = 0; c < 3; ++c)
        {
            const int i = atom[pc[c]];
            const int j = atom[qc[c]];
            r[c] = {x[i] - x[j], y[i] - y[j], z[i] - z[j]};
            f.box.min_image(r[c].x, r[c].y, r[c].z);
            v[c] = {vx[i] - vx[j], vy[i] - vy[j], vz[i] - vz[j]};
            // Pair sums give M times the inertia and angular momentum
            // about the centre of mass without subtracting lab-frame means.
            const double weight = mass[i] * mass[j];
            const Vec3 l = cross(r[c], v[c]);
            angular.x += weight * l.x;
            angular.y += weight * l.y;
            angular.z += weight * l.z;
            const double rr = dot(r[c], r[c]);
            inertia += weight * rr;
            length_product *= rr;
            mass_product *= mass[i] + mass[j];
        }
        const double total = mass[w.io] + mass[w.ih1] + mass[w.ih2];
        Vec3 normal = cross(r[0], r[1]);
        // det(J M^-1 J^T) divided by the product of its diagonal
        // entries, factored to avoid cancellation near collinearity.
        if (!(total * inertia * dot(normal, normal) > 1e-14 * mass_product * length_product) || !normalize(normal))
        {
            singular = 1;
            continue;
        }
        // Bond impulses lie in the plane. Keep the normal velocity of
        // each site and only the common rigid rotation in the plane.
        const double omega = dot(normal, angular) / inertia;
        Vec3 tangent[3];
        // Project H1–H2 directly too. For rotation about that axis the
        // two O–H projections coincide, so subtracting them would measure
        // roundoff against an almost zero relative speed.
        for (int c = 0; c < 3; ++c)
        {
            const Vec3 t = cross(normal, r[c]);
            const double vn = dot(normal, v[c]);
            tangent[c] = {omega * t.x + vn * normal.x, omega * t.y + vn * normal.y, omega * t.z + vn * normal.z};
        }
        // Reconstruct coincident velocities together. Otherwise adding
        // translation rounds each component of a vanishing difference
        // independently, destroying its direction in the stored columns.
        int edge = -1;
        int unresolved = 0;
        for (int c = 0; c < 3; ++c)
        {
            if (dot(tangent[c], tangent[c]) <= resolution * resolution)
            {
                edge = c;
                ++unresolved;
            }
        }
        if (unresolved)
        {
            const int i = atom[pc[edge]];
            const int j = atom[qc[edge]];
            const int moving = atom[3 - pc[edge] - qc[edge]];
            // The common axial velocity leaves one relative speed along
            // the plane normal. Project against the axial mass centre.
            const auto difference = [&](auto col) {
                return (mass[i] * (col[i] - col[moving]) + mass[j] * (col[j] - col[moving])) / (mass[i] + mass[j]);
            };
            const Vec3 delta{difference(vx), difference(vy), difference(vz)};
            double speed = unresolved == 1 ? dot(normal, delta) : 0.0;
            // Conserve momentum before rounding the shared velocity once.
            const auto shared = [&](auto col, double n) {
                return static_cast<StorageReal>(
                    col[i] + (mass[j] * (col[j] - col[i]) + mass[moving] * (col[moving] - col[i] + speed * n)) / total);
            };
            const Vec3 drift{shared(vx, normal.x), shared(vy, normal.y), shared(vz, normal.z)};
            if (speed != 0.0)
            {
                // Round the scalar speed once using the component most
                // exposed to drift rounding along the normal. Independent
                // rounding can tilt a slow rotation out of the tangent space.
                auto axis = &Vec3::x;
                for (auto d : {&Vec3::y, &Vec3::z})
                {
                    if (std::abs(drift.*d * (normal.*d)) > std::abs(drift.*axis * (normal.*axis)))
                        axis = d;
                }
                if (normal.*axis != 0.0)
                {
                    const auto h = static_cast<StorageReal>(drift.*axis - speed * (normal.*axis));
                    // A nearly vanishing normal component must not
                    // amplify one storage ulp into a change of motion.
                    const double rounded = (drift.*axis - h) / (normal.*axis);
                    if (std::abs(rounded - speed) <=
                        std::numeric_limits<StorageReal>::epsilon() * std::abs(drift.*axis))
                        speed = rounded;
                }
            }
            const auto store_pair = [&](auto col, double value, double n) {
                col[i] = col[j] = static_cast<StorageReal>(value);
                col[moving] = static_cast<StorageReal>(value - speed * n);
            };
            store_pair(vx, drift.x, normal.x);
            store_pair(vy, drift.y, normal.y);
            store_pair(vz, drift.z, normal.z);
        }
        else
        {
            // Recover one shared translation by conservation of momentum.
            // Add it last so a pure stretch gives three identical velocities.
            const auto store = [&](auto column, double Vec3::* axis) {
                const double oxygen = column[w.io] + (mass[w.ih1] * (tangent[0].*axis - v[0].*axis) +
                                                      mass[w.ih2] * (tangent[1].*axis - v[1].*axis)) /
                                                         total;
                column[w.io] = static_cast<StorageReal>(oxygen);
                column[w.ih1] = static_cast<StorageReal>(oxygen - tangent[0].*axis);
                column[w.ih2] = static_cast<StorageReal>(oxygen - tangent[1].*axis);
            };
            store(vx, &Vec3::x);
            store(vy, &Vec3::y);
            store(vz, &Vec3::z);
        }
        // Check the actual Frame after reconstruction and storage rounding.
        for (int c = 0; c < 3; ++c)
        {
            const int i = atom[pc[c]];
            const int j = atom[qc[c]];
            const Vec3 stored{vx[i] - vx[j], vy[i] - vy[j], vz[i] - vz[j]};
            const double along = std::fabs(dot(r[c], stored)) / std::sqrt(dot(r[c], r[c]));
            // The columns round the velocities themselves, not their difference.
            const double fastest = std::max({std::fabs(vx[i]), std::fabs(vy[i]), std::fabs(vz[i]), std::fabs(vx[j]),
                                             std::fabs(vy[j]), std::fabs(vz[j])});
            const double rounding = 4 * std::numeric_limits<StorageReal>::epsilon() * fastest;
            // A velocity that is not a number must reach the test below.
            const double excess = along <= rounding ? 0.0 : along - rounding;
            const double ratio = excess / std::sqrt(dot(stored, stored) + 1e-300);
            worst = std::max(worst, std::isfinite(ratio) ? ratio : 1e300);
        }
    }
    if (singular)
    {
        throw std::runtime_error("FixSettle: singular velocity-constraint system (collinear "
                                 "water)");
    }
    if (!(worst < 1e-8))
    {
        throw std::runtime_error("FixSettle: the velocity stage left a bond-direction velocity of " +
                                 std::to_string(worst) +
                                 " of the relative speed; a constraint that does not hold is a "
                                 "corrupted molecule, not an approximation");
    }
}

int FixSettle::pack_forward_comm(int n, const int* list, double* buf, int pbc_flag, const int* pbc)
{
    if (!frame_ || n <= 0)
        return 0;
    int m = 0;
    if (comm_mode_ == CommMode::XSHAKE)
    {
        const auto x = frame_->span(kAtom_x);
        const auto y = frame_->span(kAtom_y);
        const auto z = frame_->span(kAtom_z);
        // The image translation is the lattice combination H·pbc, which
        // has off-axis components in a tilted cell.
        double dx = 0.0;
        double dy = 0.0;
        double dz = 0.0;
        if (pbc_flag != 0)
        {
            const ATV::Vec3 shift = frame_->box.to_cartesian(
                {static_cast<double>(pbc[0]), static_cast<double>(pbc[1]), static_cast<double>(pbc[2])});
            dx = shift[0];
            dy = shift[1];
            dz = shift[2];
        }
        for (int i = 0; i < n; ++i)
        {
            const int j = list[i];
            buf[m++] = static_cast<double>(x[j]) + dx;
            buf[m++] = static_cast<double>(y[j]) + dy;
            buf[m++] = static_cast<double>(z[j]) + dz;
        }
        return m;
    }
    const auto vx = frame_->span(kAtom_vx);
    const auto vy = frame_->span(kAtom_vy);
    const auto vz = frame_->span(kAtom_vz);
    (void)pbc_flag;
    (void)pbc;
    for (int i = 0; i < n; ++i)
    {
        const int j = list[i];
        buf[m++] = static_cast<double>(vx[j]);
        buf[m++] = static_cast<double>(vy[j]);
        buf[m++] = static_cast<double>(vz[j]);
    }
    return m;
}

void FixSettle::unpack_forward_comm(int n, int first, const double* buf)
{
    if (!frame_ || n <= 0)
        return;
    int m = 0;
    const int last = first + n;
    if (comm_mode_ == CommMode::XSHAKE)
    {
        auto x = frame_->span(kAtom_x);
        auto y = frame_->span(kAtom_y);
        auto z = frame_->span(kAtom_z);
        for (int i = first; i < last; ++i)
        {
            x[i] = static_cast<StorageReal>(buf[m++]);
            y[i] = static_cast<StorageReal>(buf[m++]);
            z[i] = static_cast<StorageReal>(buf[m++]);
        }
        return;
    }
    auto vx = frame_->span(kAtom_vx);
    auto vy = frame_->span(kAtom_vy);
    auto vz = frame_->span(kAtom_vz);
    for (int i = first; i < last; ++i)
    {
        vx[i] = static_cast<StorageReal>(buf[m++]);
        vy[i] = static_cast<StorageReal>(buf[m++]);
        vz[i] = static_cast<StorageReal>(buf[m++]);
    }
}

void FixSettle::launch(const LaunchContext& ctx)
{
    auto& f = ctx.frame;
    frame_ = &f;
    if (ctx.at(ATV::md::Phase::initial_integrate))
    {
        resolve_rows_(f);
        snapshot_(f);
        return;
    }
    if (ctx.at(ATV::md::Phase::post_integrate))
    {
        comm_mode_ = CommMode::XSHAKE;
        if (cpu::Comm* comm = ctx.runtime.md.comm)
            comm->forward_comm(*this);
        settle_positions_(f);
        return;
    }
    if (ctx.at(ATV::md::Phase::final_integrate))
    {
        resolve_rows_(f);
        comm_mode_ = CommMode::VP;
        if (cpu::Comm* comm = ctx.runtime.md.comm)
            comm->forward_comm(*this);
        settle_velocities_(f);
    }
}

} // namespace ATV::cpu::md
