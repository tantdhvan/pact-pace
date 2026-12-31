#pragma once

#include "drsm/oracle.hpp"

namespace drsm {

// Kahan summation for long sequences of binary64 edge weights and costs.
struct CompensatedSum {
    Real value = 0.0;
    Real correction = 0.0;

    void add(Real term) {
        const Real adjusted = term - correction;
        const Real next = value + adjusted;
        correction = (next - value) - adjusted;
        value = next;
    }
};

}  // namespace drsm
