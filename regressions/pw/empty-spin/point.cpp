// QE 7.6 XClib, GNU Fortran module symbols. Only beta has a gradient.
#include <cmath>
#include <cstdio>
extern "C" {
void __exch_lda_MOD_slater_spin(double*, double*, double*, double*, double*);
void __corr_lda_MOD_pw_spin(double*, double*, double*, double*, double*);
void __corr_gga_MOD_pbec_spin(double*, double*, double*, int*, double*, double*,
                              double*, double*);
}
int main() {
    double n = .04, z = 1, rs = .6203504908994 / std::cbrt(n),
           sigma = .01 * .01;
    double ex, vx, wx, ec, vc, wc, h, v, w, flux;
    int pbe = 1;
    __exch_lda_MOD_slater_spin(&n, &z, &ex, &vx, &wx);
    __corr_lda_MOD_pw_spin(&rs, &z, &ec, &vc, &wc);
    std::printf("QE 7.6 local %.17g %.17g %.17g\n", n * (ex + ec), vx + vc,
                wx + wc);
    z = 1 - 1e-6;
    __corr_gga_MOD_pbec_spin(&n, &z, &sigma, &pbe, &h, &v, &w, &flux);
    std::printf("QE 7.6 endpoint %.17g %.17g %.17g %.17g\n", n * (ex + ec) + h,
                vx + vc + v, wx + wc + w, .01 * flux);
}
