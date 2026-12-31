// Check PACE and PACT decisions, pruning bounds, and feasible outputs.
#include "proposed_cases.hpp"
#include "decision_trace.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace drsm::test {
namespace {

void require(bool pass, const std::string& message) {
    if (!pass) throw std::runtime_error(message);
}

constexpr Real objective_tolerance = 5e-8;

struct Coverage {
    bool priority = false, tightened = false, reused = false, rejected = false;
    bool ranges = false, invalidation = false;
    unsigned checks = 0;
};

struct PaceBlock {
    std::size_t coordinate = 0;
    int units = 0;
    Real gain = 0.0;
};

// Independent of LastUnit, its caches and the solver's query counters.
// Increasing e and q with strict improvement selects the first coordinate
// and the shortest maximizing prefix. Only enumerate small PACE cases.
PaceBlock best_block(BenefitBackend& backend, const Allocation& x,
                     const std::vector<int>& caps, const std::vector<Real>& costs,
                     int length, Real weight) {
    const Real base = backend.evaluate(x);
    Allocation y = x;
    PaceBlock best;
    for (std::size_t e = 0; e < caps.size(); ++e) {
        const int limit = std::min(length, caps[e] - x[e]);
        for (int q = 1; q <= limit; ++q) {
            y[e] = x[e] + q;
            const Real value = weight * (backend.evaluate(y) - base) - q * costs[e];
            if (value > best.gain) best = {e, q, value};
        }
        y[e] = x[e];
    }
    return best;
}

void check_calibration(const std::string& label, BenefitBackend& backend,
                       const Allocation& x, const std::vector<int>& caps,
                       const std::vector<Real>& costs, int length, Real weight,
                       std::size_t coordinate, int units, Real gain) {
    const auto best = best_block(backend, x, caps, costs, length, weight);
    const Real base = backend.evaluate(x);
    auto y = x;
    y[coordinate] += units;
    const Real chosen = weight * (backend.evaluate(y) - base) - units * costs[coordinate];
    require(std::abs(chosen - gain) <= objective_tolerance &&
            std::abs(chosen - best.gain) <= objective_tolerance, label + " calibration gain");
}

// Only the targeted dyadic fixtures use exact decision checks. Derive the
// schedule and trajectory from the input, consuming the trace solely to
// compare results. Visit all thresholds, even those skipped by marginal bounds.
void replay_pace(const std::string& label, BenefitBackend& backend,
                 const std::vector<int>& caps, int k, const std::vector<Real>& costs,
                 Real epsilon, const SolveResult& result, const detail::Trace& trace) {
    const Real eta = epsilon / 4.0;
    const int m = static_cast<int>(std::min<Real>(k, std::ceil(1.0 / eta)));
    const auto profit = [&](const Allocation& y) {
        return backend.evaluate(y) - std::inner_product(y.begin(), y.end(), costs.begin(), 0.0);
    };
    Allocation x(caps.size()), incumbent = x;
    std::size_t next = 0;
    for (int j = 0; j < m; ++j) {
        const std::string context = label + " phase=" + std::to_string(j + 1);
        if (next == trace.events.size()) {
            // Omitting the remaining phases requires no profitable next
            // unit even at weight one. A zero gain at this weight suffices.
            require(best_block(backend, x, caps, costs, 1, 1.0).gain == 0.0,
                    context + " premature PACE stop");
            break;
        }
        const int start = j * (k / m) + std::min(j, k % m);
        const int length = k / m + (j < k % m ? 1 : 0);
        const int exponent = k - start - 1;
        const Real weight = exponent == 0 ? 1.0 :
            std::pow(static_cast<Real>(k - 1) / k, exponent);
        const auto best = best_block(backend, x, caps, costs, length, weight);
        require(trace.events[next] == detail::Decision{j + 1, QueryStage::Calibration, 0,
                    best.coordinate, best.units, weight, best.gain},
                context + " phase weight, calibration maximum or tie order");
        ++next;
        if (best.units == 0) continue;

        Allocation candidate = x;
        candidate[best.coordinate] += best.units;
        if (profit(candidate) > profit(incumbent)) incumbent = candidate;

        int slots = length;
        const auto sweep = [&](QueryStage stage, Real threshold) {
            for (std::size_t e = 0; e < caps.size() && slots > 0; ++e) {
                const int before = x[e];
                Real value = backend.evaluate(x);
                while (slots > 0 && x[e] < caps[e]) {
                    ++x[e];
                    const Real end = backend.evaluate(x);
                    if (weight * (end - value) - costs[e] < threshold) {
                        --x[e];
                        break;
                    }
                    value = end;
                    --slots;
                }
                const int q = x[e] - before;
                if (q == 0) continue;  // Only positive batches are traced.
                require(next < trace.events.size() &&
                        trace.events[next] == detail::Decision{j + 1, stage, 1, e, q, threshold, 0.0},
                        context + " wrong sweep or nonmaximal prefix at coordinate " + std::to_string(e));
                ++next;
            }
        };
        const Real high = static_cast<Real>(caps.size()) * best.gain / (eta * length);
        const Real cutoff = eta * best.gain / k;
        sweep(QueryStage::High, high);
        Real level = high;
        while (slots > 0 && level > cutoff) {
            const Real lower = std::max(cutoff, (1.0 - eta) * level);
            require(lower < level, context + " nondecreasing threshold");
            sweep(QueryStage::Ordinary, lower);
            level = lower;
        }
    }
    require(next == trace.events.size(), label + " unexpected trailing PACE decisions");
    // The final trajectory wins an exact profit tie with the incumbent.
    require(result.allocation == (profit(x) >= profit(incumbent) ? x : incumbent),
            label + " incorrect PACE output or tie order");
}

void validate(const std::string& label, bool paired, BenefitBackend& backend,
              const std::vector<int>& caps, int budget, const std::vector<Real>& costs,
              Real epsilon, const ProposedRunResult& answer, const detail::Trace& trace,
              bool small_case) {
    const auto& result = answer.result;
    const auto& counts = result.queries;
    counts.validate();
    require(counts.maintenance_evaluations == 0 && counts.algorithm == 0,
            label + " unexpected probe outside the recorded stages");
    require(result.allocation.size() == caps.size() && costs.size() == caps.size(),
            label + " vector dimension");
    const int k = static_cast<int>(std::min<long long>(
        budget, std::accumulate(caps.begin(), caps.end(), 0LL)));
    long long units = 0;
    for (std::size_t e = 0; e < caps.size(); ++e) {
        require(result.allocation[e] >= 0 && result.allocation[e] <= caps[e], label + " capacity");
        units += result.allocation[e];
    }
    require(units <= k, label + " budget");
    const auto cost = [&](const Allocation& x) {
        return std::inner_product(x.begin(), x.end(), costs.begin(), 0.0);
    };
    const Real f = backend.evaluate(result.allocation);
    const Real c = cost(result.allocation);
    require(std::abs(f - result.benefit) <= objective_tolerance, label + " benefit");
    require(std::abs(c - result.cost) <= objective_tolerance, label + " cost");
    require(std::abs((f - c) - result.profit) <= objective_tolerance, label + " profit");

    // Replay this run's batches. Calibration produces an output candidate
    // without consuming any units on either trajectory.
    Allocation paths[2] = {Allocation(caps.size()), Allocation(caps.size())};
    int used[2] = {};
    bool returned_candidate = result.allocation == paths[0];
    Real best_profit = 0.0;
    const auto consider = [&](const Allocation& x) {
        if (x == result.allocation) returned_candidate = true;
        best_profit = std::max(best_profit, backend.evaluate(x) - cost(x));
    };
    const int phases = paired ? (k > 0 ? 1 : 0) :
        static_cast<int>(std::min<Real>(k, std::ceil(1.0 / (epsilon / 4.0))));
    int current = 0, remaining = 0;
    std::size_t batches = 0;
    Real previous = 0.0;
    bool ordinary = false;
    std::pair<std::size_t, std::size_t> last_visit{};
    for (const auto& [phase, stage, path, e, q, parameter, gain] : trace.events) {
        require(e < caps.size() && std::isfinite(parameter) && parameter > 0.0,
                label + " invalid coordinate or weight/threshold");
        if (stage == QueryStage::Calibration) {
            require(phase == current + 1 && phase <= phases && path == 0,
                    label + " calibration phase");
            current = phase;
            remaining = k / phases + (phase <= k % phases ? 1 : 0);
            previous = 0.0;
            ordinary = false;
            require(parameter <= 1.0 && std::isfinite(gain) && q >= 0 && q <= remaining &&
                    q <= caps[e] - paths[0][e] && used[0] + q <= k &&
                    (q == 0 ? gain == 0.0 : gain > 0.0), label + " calibration block");
            if (small_case && !paired)
                check_calibration(label + " phase=" + std::to_string(phase), backend,
                                  paths[0], caps, costs, remaining, parameter, e, q, gain);
            if (q > 0) {
                auto candidate = paths[0];
                candidate[e] += q;
                consider(candidate);
            }
            continue;
        }
        require(current > 0 && phase == current && q > 0 && (path == 1 || (paired && path == 2)),
                label + " batch identity");
        require((stage == QueryStage::High && !ordinary) || stage == QueryStage::Ordinary,
                label + " sweep order");
        require(previous == 0.0 || parameter <= previous, label + " increasing sweep threshold");
        // High sweeps visit both candidates by coordinate. Ordinary sweeps
        // visit all coordinates of the first candidate before the second.
        const auto candidate = static_cast<std::size_t>(path);
        const auto visit = stage == QueryStage::High ? std::make_pair(e, candidate)
                                                    : std::make_pair(candidate, e);
        if (parameter == previous && ordinary == (stage == QueryStage::Ordinary))
            require(last_visit < visit, label + " coordinate order within sweep");
        last_visit = visit;
        previous = parameter;
        ordinary = stage == QueryStage::Ordinary;
        const auto i = path - 1;
        require(q <= k - used[i] && q <= caps[e] - paths[0][e] - paths[1][e],
                label + " trajectory budget or shared capacity");
        if (!paired) {
            require(q <= remaining, label + " phase budget");
            remaining -= q;
        }
        used[i] += q;
        paths[i][e] += q;
        ++batches;
    }
    require(batches == answer.diagnostics.batch_count, label + " batch accounting");
    consider(paths[0]);
    if (paired) consider(paths[1]);
    require(returned_candidate && std::abs(result.profit - best_profit) <= objective_tolerance,
            label + " output candidate selection");
    if (small_case && !paired &&
        (label.rfind("pace-bound-", 0) == 0 || label.rfind("pace-search-", 0) == 0 ||
         label.rfind("pace-group-", 0) == 0))
        replay_pace(label, backend, caps, k, costs, epsilon, result, trace);
}

void check_case(const std::string& name, bool paired, BenefitBackend& backend,
                const std::vector<int>& caps, int budget, const std::vector<Real>& costs,
                Real epsilon, std::size_t cache, Coverage& covered,
                bool small_case = false) {
    // Each oracle releases its state IDs before the next one is constructed.
    const auto solve = [&](auto method, detail::Trace& trace, auto... options) {
        ValueOracle oracle(caps, budget, backend, cache);
        return method(oracle, costs, epsilon, &trace, options...);
    };
    detail::Trace trace;
    const auto answer = paired ? solve(detail::pact_impl, trace)
                             : solve(detail::pace_impl, trace, true);
    const auto& d = answer.diagnostics;
    const auto label = name + " cache=" + std::to_string(cache);
    validate(label, paired, backend, caps, budget, costs, epsilon, answer, trace, small_case);
    ++covered.checks;
    if (!paired) {
        // First-phase group screening must preserve the chosen batches.
        detail::Trace individual_trace;
        const auto individual = solve(detail::pace_impl, individual_trace, false);
        const auto& baseline = individual.result;
        baseline.queries.validate();
        require(individual.diagnostics.group_queries == 0 &&
                individual.diagnostics.group_block_skips == 0, label + " individual mode");
        require(trace.events == individual_trace.events,
                label + " grouping changed calibration, tie order, threshold or accepted batch");
        require(answer.result.allocation == baseline.allocation &&
                answer.result.benefit == baseline.benefit && answer.result.cost == baseline.cost &&
                answer.result.profit == baseline.profit, label + " grouping changed the result");
        const auto& queries = answer.result.queries;
        require(d.group_queries <= caps.size() / 2 && d.group_queries <= queries.calibration,
                label + " group query accounting");
        if (name == "pace-group-saturation" || name == "pace-group-budget") {
            const unsigned removed = name == "pace-group-saturation" ? 8 : 16;
            require(d.group_queries == 2 && d.group_block_skips == removed &&
                    queries.calibration + removed == baseline.queries.calibration + 2 &&
                    queries.evaluations < baseline.queries.evaluations,
                    label + " expected two paid group probes and fewer evaluations");
        }
        if (name == "pace-group-late")
            require(d.group_queries == 0 && trace.events.size() >= 2 &&
                    std::get<4>(trace.events.front()) == 0, label + " late screening");
        if (name == "pace-group-multi")
            require(d.group_queries == 0 && std::get<4>(trace.events.at(0)) == 2,
                    label + " unexpected screening after a multi-unit winner");
        if (name == "pace-group-tie" || name == "pace-group-close")
            require(d.group_queries == 1 && d.group_block_skips == 0 &&
                    std::get<3>(trace.events.at(0)) == (name == "pace-group-tie" ? 0u : 8u),
                    label + " strict tie guard or unproductive group fallback");
        if (name == "pace-group-left" || name == "pace-group-right") {
            const bool left = name == "pace-group-left";
            require(d.group_queries == 1 && d.group_block_skips == (left ? 0u : 3u) &&
                    std::get<3>(trace.events.at(0)) == 0 &&
                    std::get<4>(trace.events.at(0)) == (left ? 8 : 9),
                    label + " integer breakpoint or partial pruning");
        }
        if (name == "FilmTrust")
            require(d.group_queries > 0, label + " first calibration did not exercise grouping");
    }
    if (name.find("calibration-tie") != std::string::npos) {
        require(!trace.events.empty() && std::get<3>(trace.events.front()) == 0 &&
                std::get<4>(trace.events.front()) == 5, label + " first maximizer");
    }
    if (name == "pact-one-ulp")
        require(!trace.events.empty() && std::get<3>(trace.events.front()) == 1,
                label + " distinct adjacent gains collapsed to a tie");
    if (name == "pact-high-split")
        require(d.high_split_truncations > 0, label + " missing shared-capacity split");
    if (name == "pact-cross-state")
        require(d.older_prefix_skips > 0, label + " missing cross-state DR rejection");
    if (name == "pace-stale-bound")
        require(d.tightened_block_skips > 0, label + " missing tightened gain rejection");
    if (paired)
        require(d.group_queries == 0 && d.group_block_skips == 0 &&
                d.history_block_skips == 0 && d.doubling_block_stops == 0 &&
                d.bisection_block_stops == 0, label + " PACE pruning used by PACT");
    if (name == "pace-bound-history" || name == "pace-bound-pending")
        require(d.history_block_skips > 0, label + " missing history rejection");
    if (name == "pace-bound-history")
        require(d.doubling_block_stops > 0, label + " missing doubling stop");
    if (name == "pace-search-bisection")
        require(d.bisection_block_stops > 0, label + " missing bisection stop");
    if (name == "pace-search-close")
        require(d.doubling_block_stops == 0 && !trace.events.empty() &&
                std::get<3>(trace.events.front()) == 1, label + " near-tie pruning or ordering");
    const auto check_second = [&](std::size_t coordinate, int units) {
        const auto second = std::find_if(trace.events.begin(), trace.events.end(),
            [](const auto& event) {
                return std::get<0>(event) == 2 && std::get<1>(event) == QueryStage::Calibration;
            });
        require(second != trace.events.end() && std::get<3>(*second) == coordinate &&
                std::get<4>(*second) == units, label + " second-phase winner");
    };
    if (name == "pace-bound-tie") check_second(2, 4);
    if (name == "pace-bound-reweight") check_second(3, 5);
    if (name == "pace-bound-evicted-prune") {
        require(d.history_block_skips == 1, label + " pending bound lost after eviction");
        check_second(2, 128);
    }
    if (name == "pace-bound-evicted-keep") {
        require(d.history_block_skips == 0, label + " pending bound applied too soon");
        check_second(1, 31);
    }
    covered.priority |= d.priority_calibrations > 0;
    covered.tightened |= d.tightened_block_skips > 0;
    covered.reused |= d.prefix_exact_hits > 0;
    covered.rejected |= d.prefix_bound_skips > 0;
    covered.ranges |= d.skipped_ranges > 0;
    covered.invalidation |= d.stale_cache_misses > 0;
}

void small_cases() {
    Coverage covered;
    proposed_cases([&](const std::string& name, bool paired, BenefitBackend& backend,
                   const std::vector<int>& caps, int budget,
                   const std::vector<Real>& costs, Real eps) {
        for (std::size_t cache : {0, 1, 256})
            check_case(name, paired, backend, caps, budget, costs, eps, cache, covered, true);
    });
    require(covered.priority, "priority block was never selected");
    require(covered.tightened, "tightened bound was never used");
    require(covered.reused && covered.rejected, "exact reuse or DR rejection was never used");
    require(covered.ranges, "range skip was never used");
    require(covered.invalidation, "cache epoch was never changed on a revisit");
    std::cout << "PACE and PACT validation passed on " << covered.checks << " cases\n";
}

void graph_cases(const std::string& root) {
    Coverage covered;
    for (const std::string ds : {"FilmTrust", "NIPS"}) {
        auto data = ds == "FilmTrust"
            ? load_filmtrust_rba(root + "/raw/filmtrust-ratings.txt", 30, 1.0, 0.2)
            : load_nips_rba(root + "/processed/out.bag-nips", 30, 1.0, 0.2);
        RbaBackend backend(data.source_ids.size(), data.target_ids.size(), data.probability_edges);
        const int budget = (30 * static_cast<int>(data.capacities.size()) + 2) / 4;
        check_case(ds, false, backend, data.capacities, budget, data.costs, 0.4, 256, covered);
    }
    for (const std::string ds : {"Facebook", "AstroPh"}) {
        const auto file = ds == "Facebook" ? "facebook_combined.txt" : "ca-AstroPh.txt";
        auto data = load_snap_rrm(root + "/processed/" + file, ds, 10, 10, 1.0, 0.2);
        RrmBackend backend(data.physical_levels, data.activation_probabilities, data.arcs);
        const int budget = (10 * static_cast<int>(data.capacities.size()) + 2) / 4;
        check_case(ds, true, backend, data.capacities, budget, data.costs, 0.1, 256, covered);
    }
    std::cout << "PACE and PACT validation passed on all four reference graphs at 25%\n";
}

}  // namespace
}  // namespace drsm::test

int main(int argc, char** argv) {
    try {
        if (argc == 1) drsm::test::small_cases();
        else if (argc == 2) drsm::test::graph_cases(argv[1]);
        else throw std::invalid_argument("usage: verify_proposed [data-root]");
        return EXIT_SUCCESS;
    } catch (const std::exception& e) {
        std::cerr << "PACE and PACT validation failed: " << e.what() << '\n';
        return EXIT_FAILURE;
    }
}
