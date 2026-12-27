// Same standard library as polymer_moves.cpp and Metropolis::accept_.
// Read whether the candidate is uphill before advancing the acceptance stream.
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>

int main() {
    unsigned long long seed;
    double limit;
    if (!(std::cin >> seed >> limit))
        return 1;
    std::mt19937_64 rng(seed);
    std::cout << std::setprecision(17);
    for (;;) {
        auto path = std::uniform_int_distribution<std::size_t>(0, 0)(rng);
        std::normal_distribution<double> normal;
        double x = normal(rng), y = normal(rng), z = normal(rng);
        double norm = std::sqrt(x * x + y * y + z * z);
        double theta =
            std::uniform_real_distribution<double>(-limit, limit)(rng);
        std::cout << path << ' ' << x / norm << ' ' << y / norm << ' '
                  << z / norm << ' ' << theta << std::endl;
        bool uphill;
        if (!(std::cin >> uphill))
            return std::cin.eof() ? 0 : 1;
        std::cout << (uphill ? std::uniform_real_distribution<double>()(rng)
                             : 0.0)
                  << std::endl;
    }
}
