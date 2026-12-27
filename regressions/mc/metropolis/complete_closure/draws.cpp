// Replay only the public RNG contract. Condition on driver sign and range.
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <random>

int main() {
    std::cout << std::setprecision(17);
    const double angle = 2 * std::atan(0.125);
    for (unsigned seed = 1; seed <= 50000; ++seed) {
        std::mt19937_64 rng(seed);
        std::uniform_int_distribution<std::size_t>(0, 1)(rng);
        double driver = std::uniform_real_distribution<double>(-1, 1)(rng);
        if (std::abs(driver) * std::numbers::pi < angle)
            continue;
        std::cout << seed << ' ' << angle / driver;
        for (std::size_t n : {2, 7, 8, 9, 10}) {
            auto copy = rng;
            std::cout << ' '
                      << std::uniform_int_distribution<std::size_t>(0,
                                                                    n - 1)(copy)
                      << ' '
                      << std::uniform_real_distribution<double>(0, 1)(copy);
        }
        std::cout << '\n';
    }
}
