// Offline polarized PBE reference. Each input row is a label, rho[2], sigma[3].
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <xc.h>
#include <xc_funcs.h>

int main(void) {
    enum { capacity = 512 };
    char name[capacity][64];
    double rho[2 * capacity], sigma[3 * capacity];
    size_t n = 0;
    while (n < capacity) {
        int fields = scanf("%63[a-zA-Z0-9_-]%lf%lf%lf%lf%lf ", name[n],
                           rho + 2 * n, rho + 2 * n + 1, sigma + 3 * n,
                           sigma + 3 * n + 1, sigma + 3 * n + 2);
        if (fields == EOF)
            break;
        if (fields != 6)
            return EXIT_FAILURE;
        ++n;
    }
    if (!n || n == capacity || ferror(stdin))
        return EXIT_FAILURE;
    const int ids[] = {XC_GGA_X_PBE, XC_GGA_C_PBE};
    for (int k = 0; k < 2; ++k) {
        xc_func_type f;
        if (xc_func_init(&f, ids[k], XC_POLARIZED))
            return EXIT_FAILURE;
        for (int adjusted = 0; adjusted <= 1; ++adjusted) {
            if (adjusted)
                xc_func_set_dens_threshold(&f, 1e-15);
            double eps[capacity], v[2 * capacity], s[3 * capacity];
            xc_gga_exc_vxc(&f, n, rho, sigma, eps, v, s);
            for (size_t i = 0; i < n; ++i) {
                const double values[] = {
                    rho[2 * i],       rho[2 * i + 1],   sigma[3 * i],
                    sigma[3 * i + 1], sigma[3 * i + 2], eps[i],
                    v[2 * i],         v[2 * i + 1],     s[3 * i],
                    s[3 * i + 1],     s[3 * i + 2]};
                printf("{\"libxc\":\"%s\",\"id\":%d,\"mode\":\"%s\","
                       "\"density\":%.17g,\"sigma\":%.17g,\"zeta\":%.17g,"
                       "\"point\":\"%s\",\"input\":[",
                       xc_version_string(), ids[k],
                       adjusted ? "adjusted" : "default", f.dens_threshold,
                       f.sigma_threshold, f.zeta_threshold, name[i]);
                for (int j = 0; j < 11; ++j) {
                    if (!isfinite(values[j]))
                        return EXIT_FAILURE;
                    printf("%s%.17g",
                           j == 0   ? ""
                           : j == 5 ? "],\"output\":["
                                    : ",",
                           values[j]);
                }
                puts("]}");
            }
        }
        xc_func_end(&f);
    }
    return ferror(stdout) ? EXIT_FAILURE : EXIT_SUCCESS;
}
