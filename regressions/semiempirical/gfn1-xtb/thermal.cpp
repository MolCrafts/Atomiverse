#include "thermal.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/semiempirical/gfn1.h"
int main() {
    return thermal<ATV::cpu::Evaluate, ATV::cpu::semiempirical::GFN1>();
}
