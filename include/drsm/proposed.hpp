#pragma once

#include "drsm/baselines.hpp"

#include <cstdint>
#include <string>

namespace drsm {

struct ProposedDiagnostics {
    // Full batch lists are collected only during decision tracing.
    std::vector<int> accepted_batches;
    std::uint64_t batch_count = 0;
    std::uint64_t priority_calibrations = 0;
    std::uint64_t tightened_block_skips = 0;
    std::uint64_t prefix_bound_skips = 0;
    std::uint64_t older_prefix_skips = 0;
    std::uint64_t prefix_exact_hits = 0;
    std::uint64_t skipped_ranges = 0;
    std::uint64_t stale_cache_misses = 0;
    std::uint64_t first_unit_probes = 0;
    std::uint64_t rejected_first_units = 0;
    std::uint64_t doubling_probes = 0;
    std::uint64_t bisection_probes = 0;
    std::uint64_t high_split_truncations = 0;
    // Observational counts only. All decisions use the original binary64 scores.
    std::uint64_t near_tie_comparisons = 0;
    std::uint64_t near_tie_exact = 0;
    std::uint64_t near_tie_close = 0;
    std::uint64_t near_tie_search = 0;
    std::uint64_t near_tie_calibration = 0;
    std::uint64_t near_tie_bounds = 0;
    std::uint64_t near_tie_prefix = 0;
    std::uint64_t near_tie_selection = 0;
    std::uint64_t bound_visit_skips = 0;
    std::uint64_t empty_sweep_skips = 0;
    std::uint64_t calibration_pruned_blocks = 0;
    std::uint64_t certified_stops = 0;
    // PACE calibration only. These counts do not enter the query totals.
    std::uint64_t history_block_skips = 0;
    std::uint64_t doubling_block_stops = 0;
    std::uint64_t bisection_block_stops = 0;
    std::uint64_t group_queries = 0;
    std::uint64_t group_block_skips = 0;
};

struct ProposedRunResult {
    SolveResult result;
    ProposedDiagnostics diagnostics;
};

// Float64 implementations of the two deterministic algorithms.
// All benefit requests are routed through ValueOracle and its stage counters.
ProposedRunResult pace(ValueOracle& oracle, const std::vector<Real>& costs,
                        Real epsilon);
ProposedRunResult pact(ValueOracle& oracle, const std::vector<Real>& costs,
                       Real epsilon);

}  // namespace drsm
