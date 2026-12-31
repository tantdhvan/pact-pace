#pragma once

#include "drsm/oracle.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace drsm {

struct SolveResult {
    std::string algorithm;
    std::string variant;
    Allocation allocation;
    Real benefit = 0.0;
    Real cost = 0.0;
    Real profit = 0.0;
    QueryCounts queries;
    std::uint64_t seed = 0;
};

// RBA literature baselines. Both use implicit unit-copy symmetry and fixed
// coordinate-order tie breaking (smaller coordinate index wins).
SolveResult distorted_greedy(ValueOracle& oracle, const std::vector<Real>& costs);
SolveResult cost_scaled_greedy(ValueOracle& oracle, const std::vector<Real>& costs);

// RRM matched unit-step counterpart of PACT. It returns the best-profit member
// of {0, x^(1), x^(2)} and uses a shared coordinate-cap vector.
SolveResult unit_step_simultaneous_greedy(ValueOracle& oracle,
                                         const std::vector<Real>& costs);

// Lu--Yang--Gao's piecewise cardinality algorithm on labeled unit copies.
// Returns nullopt when K<2, as the source theorem/algorithm is not applicable.
std::optional<SolveResult> lu_yang_gao(ValueOracle& oracle,
                                      const std::vector<Real>& costs,
                                      Real delta, std::uint64_t seed);

}  // namespace drsm
