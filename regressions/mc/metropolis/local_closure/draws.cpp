// Replay the standard library used by the MC build. Select only on driver angle.
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <random>

int main() {
    std::cout << std::setprecision(17);
    const double angle = 2 * std::atan(0.125);
    for (unsigned seed = 1; seed <= 100000; ++seed) {
        std::mt19937_64 rng(seed);
        std::uniform_int_distribution<std::size_t>(0, 1)(rng);
        const double driver =
            std::uniform_real_distribution<double>(-1, 1)(rng);
        if (std::abs(driver) * std::numbers::pi >= angle)
            std::cout << seed << ' ' << angle / driver << ' '
                      << std::uniform_real_distribution<double>(0, 1)(rng)
                      << '\n';
    }
}
