#pragma once

#include "drsm/proposed.hpp"
#include <cstddef>
#include <tuple>
#include <vector>

namespace drsm::detail {

// The production entry points pass nullptr. Only the validation tests collect
// the decision sequence, never a list of probes, heap operations or skips.
using Decision = std::tuple<int, QueryStage, int, std::size_t, int, Real, Real>;
struct Trace {
    std::vector<Decision> events;
    int phase = 0;

    void calibration(Real weight, Real gain, std::size_t coordinate, int length) {
        events.emplace_back(++phase, QueryStage::Calibration, 0, coordinate, length, weight, gain);
    }
    void batch(QueryStage stage, int candidate, std::size_t e, int count, Real threshold) {
        if (count > 0) events.emplace_back(phase, stage, candidate, e, count, threshold, 0.0);
    }
};

// Validation can isolate the effect of grouping without changing the public solver.
ProposedRunResult pace_impl(ValueOracle&, const std::vector<Real>&, Real, Trace*,
                            bool group_first = true);
ProposedRunResult pact_impl(ValueOracle&, const std::vector<Real>&, Real, Trace*);

}  // namespace drsm::detail
