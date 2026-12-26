/// Standalone public Dimer client. See REFERENCE.md for the closed forms.
#include <cmath>
#include <cstdio>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/path/dimer.h"

namespace {
using namespace ATV;

bool close(double value, double expected) {
    const double tolerance = expected == 0 ? 1e-12 : 1e-9 * std::abs(expected);
    if (std::abs(value - expected) <= tolerance)
        return true;
    std::printf("FAIL: %.17g expected %.17g\n", value, expected);
    return false;
}

// H = 2I - 4uuᵀ, where u = (1,2)/sqrt(5) on the two x coordinates.
void coupled(cpu::Frame& f) {
    const auto x = f.span(kAtom_x);
    const double projection = (x[0] + 2 * x[1]) / 5;
    double e = -10 * projection * projection;
    for (int i = 0; i < 2; ++i) {
        const double y = f.span(kAtom_y)[i], z = f.span(kAtom_z)[i];
        e += x[i] * x[i] + y * y + z * z;
        f.span(kAtom_fx)[i] = -2 * x[i] + 4 * (i + 1) * projection;
        f.span(kAtom_fy)[i] = -2 * y;
        f.span(kAtom_fz)[i] = -2 * z;
    }
    f.meta.get(kEnergy) = e;
}
} // namespace

int main() {
    using namespace ATV;
    cpu::Frame f(1);
    f.span(kAtom_x)[0] = .35;
    f.span(kAtom_y)[0] = .25;
    f.span(kAtom_z)[0] = 0;
    f.span(kAtom_mass)[0] = 1;
    f.span(kAtom_type)[0] = 0;
    f.span(kAtom_tag)[0] = 1;
    f.box = cpu::Box::cubic(20);
    cpu::path::Dimer d(.01, .03, 12, 1e-3, .02, 42);
    d.use_inverted_harmonic();
    const int steps = d.run(f, 300);
    const double r =
        std::hypot(f.span(kAtom_x)[0], f.span(kAtom_y)[0], f.span(kAtom_z)[0]);
    std::printf("Planar saddle: steps=%d r=%.17g force=%.17g\n", steps, r,
                d.max_force());
    bool ok = steps == 16 && d.converged() && r < .1 && d.max_force() < d.f_tol
              && close(d.max_force(), r);

    d.rot_tol = 1e-10;
    bool first = true;
    d.set_force_fn([&](cpu::Frame& p) {
        const double x = p.span(kAtom_x)[0], y = p.span(kAtom_y)[0],
                     z = p.span(kAtom_z)[0];
        p.meta.get(kEnergy) = x * x - y * y + z * z;
        p.span(kAtom_fx)[0] = -2 * x;
        p.span(kAtom_fy)[0] = 2 * y;
        p.span(kAtom_fz)[0] = -2 * z;
        if (first) {
            first = false;
            ok &= close(p.meta.get(kEnergy), -.0175)
                  && close(p.span(kAtom_fx)[0], -.30)
                  && close(p.span(kAtom_fy)[0], .40)
                  && close(p.span(kAtom_fz)[0], 0);
        }
    });
    f.span(kAtom_x)[0] = .15;
    f.span(kAtom_y)[0] = .20;
    ok &= d.run(f, 1) == 1;
    std::printf("Signed quadratic: E=%.17g F=(%.17g,%.17g,%.17g)\n",
                f.meta.get(kEnergy), f.span(kAtom_fx)[0], f.span(kAtom_fy)[0],
                f.span(kAtom_fz)[0]);
    ok &= !d.converged() && close(f.span(kAtom_x)[0], .132)
          && close(f.span(kAtom_y)[0], .176) && close(f.span(kAtom_z)[0], 0)
          && close(f.meta.get(kEnergy), -.013552)
          && close(f.span(kAtom_fx)[0], -.264)
          && close(f.span(kAtom_fy)[0], .352) && close(f.span(kAtom_fz)[0], 0)
          && close(d.max_force(), .44);

    cpu::Frame pair(2);
    pair.span(kAtom_x)[0] = .15;
    pair.span(kAtom_x)[1] = .20;
    coupled(pair);
    ok &= close(pair.meta.get(kEnergy), -.0585)
          && close(pair.span(kAtom_fx)[0], .14)
          && close(pair.span(kAtom_fx)[1], .48);
    d.set_force_fn(coupled);
    ok &= d.run(pair, 1) == 1;
    std::printf("Coupled: E=%.17g x=(%.17g,%.17g) Fx=(%.17g,%.17g)\n",
                pair.meta.get(kEnergy), pair.span(kAtom_x)[0],
                pair.span(kAtom_x)[1], pair.span(kAtom_fx)[0],
                pair.span(kAtom_fx)[1]);
    ok &= !d.converged() && close(pair.span(kAtom_x)[0], .132)
          && close(pair.span(kAtom_x)[1], .176)
          && close(pair.meta.get(kEnergy), -.0585 * .88 * .88)
          && close(pair.span(kAtom_fx)[0], .14 * .88)
          && close(pair.span(kAtom_fx)[1], .48 * .88)
          && close(d.max_force(), .44);
    for (int i = 0; i < 2; ++i)
        ok &= close(pair.span(kAtom_y)[i], 0) && close(pair.span(kAtom_z)[i], 0)
              && close(pair.span(kAtom_fy)[i], 0)
              && close(pair.span(kAtom_fz)[i], 0);
    ok &= close(pair.span(kAtom_x)[0] - .15, -.018)
          && close(pair.span(kAtom_x)[1] - .20, -.024);
    d.f_tol = 1e-10;
    ok &= d.run(pair, 300) == 9;
    ok &= d.converged() && d.max_force() < d.f_tol
          && close(pair.meta.get(kEnergy), 0);
    for (int i = 0; i < 2; ++i)
        ok &= close(pair.span(kAtom_x)[i], 0) && close(pair.span(kAtom_y)[i], 0)
              && close(pair.span(kAtom_z)[i], 0)
              && close(pair.span(kAtom_fx)[i], 0)
              && close(pair.span(kAtom_fy)[i], 0)
              && close(pair.span(kAtom_fz)[i], 0);

    cpu::Frame minimum(1);
    d.set_force_fn([](cpu::Frame& p) {
        for (auto key : {kAtom_x, kAtom_y, kAtom_z}) {
            const double q = p.span(key)[0];
            p.meta.get(kEnergy) += q * q;
        }
        p.span(kAtom_fx)[0] = -2 * p.span(kAtom_x)[0];
        p.span(kAtom_fy)[0] = -2 * p.span(kAtom_y)[0];
        p.span(kAtom_fz)[0] = -2 * p.span(kAtom_z)[0];
    });
    ok &= d.run(minimum, 2) == 2;
    ok &= !d.converged() && close(d.max_force(), 0);
    std::puts(ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
