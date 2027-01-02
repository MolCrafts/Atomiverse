#include "atomiverse/cpu/semiempirical/dftb3.h"

int main()
{
    using namespace ATV::cpu::semiempirical;
    DFTB3 molecule{DftbSkSet::ThreeOb, DftbBoundary::cluster, 300.0};
    molecule.set_third_order(DftbThirdOrder::diagonal);
    return molecule.charge() == 0 && molecule.multiplicity() == 1 ? 0 : 1;
}
