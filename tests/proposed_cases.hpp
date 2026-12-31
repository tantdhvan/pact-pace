#pragma once

#include "drsm/applications.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <string>
#include <vector>

namespace drsm::test {

template<class Check>
void proposed_cases(Check&& check) {
    // The disabled source has the largest singleton. The last two active
    // sources differ by less than 1e-12, while sources 1 and 2 tie exactly.
    RbaBackend ties(4, 4, {{0, 0, 1.0}, {1, 1, 0.5}, {2, 2, 0.5},
                           {3, 3, 0.5 + 0x1p-43}});
    const std::vector<int> caps{0, 1, 4, 2};
    for (int budget : {0, 1, 4, 7, 9}) {
        const auto id = std::to_string(budget);
        check("pace-boundary-" + id, false, ties, caps, budget, {0, 0, 0, 0}, 0.4);
        check("pact-boundary-" + id, true, ties, caps, budget, {0, 0, 0, 0}, 0.1);
    }
    check("pace-idle-phases", false, ties, caps, 7, {0, 0.375, 0.375, 0.375}, 0.4);
    check("pact-no-positive-score", true, ties, caps, 7, {0, 0.25, 0.25, 0.5}, 0.1);

    // The second block has the larger initial bound, but each block gains
    // exactly 20 before weighting. Calibration must keep the first maximizer.
    FunctionBackend equal_gain([](const Allocation& x) {
        return 4.0 * (x[0] + x[1] + std::min(1, x[1]));
    });
    check("pace-calibration-tie", false, equal_gain, {40, 4}, 40, {0, 0}, 0.5);
    check("pact-calibration-tie", true, equal_gain, {5, 4}, 9, {0, 0}, 0.125);

    // The guard for extra pruning must never become a tie tolerance.
    FunctionBackend adjacent([](const Allocation& x) {
        return x[0] + std::nextafter(1.0, 2.0) * x[1];
    });
    check("pact-one-ulp", true, adjacent, {1, 1}, 1, {0, 0}, 0.125);

    // A block bound and its gain round differently in these two examples.
    // Each solution must be valid even if visiting the priority block first
    // changes the calibration winner, the allocation and the final profit.
    FunctionBackend cancellation([](const Allocation& x) {
        return 1.5 * x[0] + 1.75 * x[1];
    });
    constexpr Real d = 0x1p-52;
    constexpr Real s0 = 7.0 / 256 + 9 * d;
    constexpr Real s1 = 3.0 / 256 + 4 * d;
    const Real w = std::pow(63.0 / 64, 6);
    check("pace-rounding", false, cancellation, {3, 61}, 64,
          {1.5 * w - s0, 1.75 * w - s1}, 15.0 / 32);
    check("pact-rounding", true, cancellation, {3, 7}, 7,
          {(1.5 - s0) / 2, (1.75 - s1) / 2}, 0.125);

    // Five units at coordinate 2 fill phase one and saturate the shared
    // benefit. The stale first-unit bounds (10, 9) then drop to (4, 1).
    // Refreshing coordinate 1 rules out its entire five-unit block.
    FunctionBackend overlap([](const Allocation& x) {
        return 4.0 * x[0] + x[1] + std::min(60, 6 * x[0] + 8 * x[1] + 12 * x[2]);
    });
    check("pace-stale-bound", false, overlap, {35, 20, 5}, 40, {0, 0, 0}, 0.5);

    // Eight phases of five slots. Coordinates 0 and 1 fill the first phase
    // before either later coordinate moves. Gains below omit the common W.
    const std::vector<int> phase_caps{3, 2, 40, 5};
    const std::vector<Real> zero_prices(4, 0.0);
    // Coordinate 2 gains 33. At coordinate 3, unit two drops the upper
    // bound from 40 to 12 during doubling. Next phase the same sample
    // rules out the block before the first probe, with no pending pair.
    FunctionBackend history([](const Allocation& x) {
        return 10.0 * (x[0] + x[1]) + 6 * x[2] + 3 * std::min(1, x[2])
             + x[3] + 7 * std::min(1, x[3]);
    });
    check("pace-bound-history", false, history, phase_caps, 40, zero_prices, 0.5);

    // A failed second unit leaves both a pending pair and a sample at
    // the same base. The first unit still contributes eight to the bound.
    FunctionBackend pending([](const Allocation& x) {
        return 10.0 * (x[0] + x[1]) + 6 * x[2] + 3 * std::min(1, x[2])
             + 8 * std::min(1, x[3]);
    });
    check("pace-bound-pending", false, pending, phase_caps, 40, zero_prices, 0.5);

    // Phase one finds zero marginal gain at unit 65 of coordinate 1, then commits
    // 95 units at coordinate 0. Probes 2, 4, 8, 16, 32 and 33 at the new
    // state evict all six samples before the remaining 33 slots are filled.
    // Only the pending base 64 now tightens 101 * 9 to (64 - 33) * 9 = 279.
    const auto eviction = [&](const std::string& name, Real tail) {
        FunctionBackend benefit([tail](const Allocation& x) {
            return 10.0 * x[0] + 9 * std::min(64, x[1])
                 + tail * x[2] + (8.5 - tail) * std::min(1, x[2]);
        });
        check(name, false, benefit, {95, 134, 1024}, 1024, {0, 0, 0}, 0.5);
    };
    // Phase two gains 286.3125 or 278.375 at coordinate 2 before weighting.
    // The correct cut at 31 profitable units rules out coordinate 1 only
    // in the first case. Shifting by either one unit changes that decision.
    eviction("pace-bound-evicted-prune", 2.1875);
    eviction("pace-bound-evicted-keep", 2.125);

    // Coordinate 3 is visited first. Coordinate 2 ties it at 34 with four
    // units. Its pending failure applies only to unit five, even next phase.
    FunctionBackend boundary([](const Allocation& x) {
        return 10.0 * (x[0] + x[1]) + 8.5 * std::min(4, x[2])
             + 6 * x[3] + 4 * std::min(1, x[3]);
    });
    check("pace-bound-tie", false, boundary, phase_caps, 40, zero_prices, 0.5);

    // A marginal of five has negative score in phase one and positive
    // score in phase two. Repricing the sample lets coordinate 3 win then.
    FunctionBackend reweight([](const Allocation& x) {
        return 10.0 * (x[0] + x[1]) + 9 * std::min(1, x[2])
             + 5 * x[3] + 8 * std::min(1, x[3]);
    });
    check("pace-bound-reweight", false, reweight, phase_caps, 40, {0, 0, 0, 2}, 0.5);

    // The second block can gain 50 until unit four fails. Its remaining
    // upper bound is then 30, below 35, before probing unit three.
    FunctionBackend bracket([](const Allocation& x) {
        return 5.0 * x[0] + 10 * std::min(1, x[0]) + 10 * std::min(3, x[1]);
    });
    check("pace-search-bisection", false, bracket, {40, 5}, 40, {0, 0}, 0.5);

    // The prefix bound after two units equals the incumbent (17 + 3 * 6 = 35).
    // Complete the search so that the earlier coordinate wins the tie.
    FunctionBackend prefix_tie([](const Allocation& x) {
        return 6.0 * x[0] + 5 * std::min(1, x[0]) + 5 * x[1] + 10 * std::min(1, x[1]);
    });
    check("pace-search-calibration-tie", false, prefix_tie, {5, 40}, 40, {0, 0}, 0.5);

    // Inside the guard, finish probing but keep the genuine gain difference.
    // The first phase leaves only one unit at coordinate 0 and four at 1.
    FunctionBackend close([](const Allocation& x) {
        return 6.0 * x[0] + (5.0 - 0x1p-43) * std::min(1, x[0])
             + 5 * x[1] + 10 * std::min(1, x[1]);
    });
    check("pace-search-close", false, close, {5, 5, 30}, 40, {0, 0, 0}, 0.5);

    // Phase one has 16 slots. Eight small singletons fit into two groups
    // of four. Their individual 16-unit bounds all exceed the incumbent.
    const std::vector<int> group_caps(9, 16);
    const std::vector<Real> group_free(9, 0.0);
    // Exercise the actual RBA full-vector and incremental oracle paths.
    std::vector<WeightedArc> targets;
    for (std::size_t t = 0; t < 32; ++t)
        targets.push_back({t < 16 ? t / 2 : 8, t, 1.0});
    RbaBackend saturated(9, 32, targets);
    check("pace-group-saturation", false, saturated, group_caps, 128, group_free, 0.5);
    check("pact-group-disabled", true, saturated, group_caps, 128, group_free, 0.125);
    // The first phase is idle. The origin in phase two must not trigger grouping.
    std::vector<Real> late_prices(9, 0.75);
    late_prices.back() = 6.0;
    check("pace-group-late", false, saturated, group_caps, 128, late_prices, 0.5);
    // A priority batch of length two bypasses the screen even though the
    // other singletons could form two groups under the packing rule.
    FunctionBackend multi_unit([](const Allocation& x) {
        Real value = 8 * std::min(2, x.back());
        for (std::size_t e = 0; e + 1 < x.size(); ++e) value += 2 * std::min(1, x[e]);
        return value;
    });
    check("pace-group-multi", false, multi_unit, group_caps, 128, group_free, 0.5);

    // At a tie the earlier coordinate wins. A slightly better priority
    // singleton still requires the exact search inside the roundoff guard.
    const auto overlap_group = [&](const std::string& name, Real priority) {
        FunctionBackend shared([priority](const Allocation& x) {
            int units = 0;
            for (std::size_t e = 0; e + 1 < x.size(); ++e) units += x[e];
            return 2 * std::min(8, units) + priority * std::min(1, x.back());
        });
        check(name, false, shared, group_caps, 128, group_free, 0.5);
    };
    overlap_group("pace-group-tie", 16.0);
    overlap_group("pace-group-close", 16.0 + 0x1p-43);

    // The price determines which side of the integer breakpoint wins.
    // At 17/2 the ninth unit of coordinate zero beats the incumbent, but
    // the other three coordinates in the very same group can be excluded.
    FunctionBackend mixed_group([](const Allocation& x) {
        return std::min(17, 2 * (x[0] + x[1] + x[2] + x[3])) + 16.5 * std::min(1, x[5]);
    });
    check("pace-group-right", false, mixed_group, {16, 14, 15, 16, 0, 128}, 128,
          {0, 0.25, 0.25, 0.25, 0, 0}, 0.5);
    // At 16.25/2 the eighth unit wins, whereas nine units lose.
    FunctionBackend left_group([](const Allocation& x) {
        return std::min(16.25, 2.0 * (x[0] + x[1])) + 13.25 * std::min(1, x[2]);
    });
    check("pace-group-left", false, left_group, {16, 16, 128}, 128, {0.125, 0.125, 0}, 0.5);

    // The singleton rule would pack sixteen members. Only eight full
    // prefixes fit in the budget, and the last singleton must be left alone.
    FunctionBackend capped_group([](const Allocation& x) {
        Real value = 32 * std::min(1, x.back());
        for (std::size_t e = 0; e + 1 < x.size(); ++e) value += std::min(1, x[e]);
        return value;
    });
    check("pace-group-budget", false, capped_group, std::vector<int>(18, 64), 512,
          std::vector<Real>(18), 0.5);

    // Calibration probes past the first slope change. In the subsequent
    // sweep, the measured marginal at index 32 bounds all later units.
    FunctionBackend stairs([](const Allocation& x) {
        return 20.0 * std::min(21, x[0]) + 10.0 * std::min(37, x[0])
             + 2.0 * x[0] + 6.0 * x[1];
    });
    check("pace-long-prefix", false, stairs, {512, 512}, 512, {4, 0}, 0.5);
    check("pact-long-prefix", true, stairs, {512, 512}, 512, {2, 1}, 0.125);

    // After candidate one commits coordinate zero, the old probe at unit
    // six of coordinate one can still rule out the probe at unit eight.
    FunctionBackend cross([](const Allocation& x) {
        return 2.0 * x[0] + std::min(5, x[1]);
    });
    check("pact-cross-state", true, cross, {1, 63}, 64, {0, 0}, 0.125);

    // Both high-sweep prefixes have length three, sharing five slots.
    FunctionBackend split([](const Allocation& x) {
        return 2.0 * std::min(3, x[0]);
    });
    check("pact-high-split", true, split, {5, 64}, 64, {0, 0}, 0.125);

    // Alternate high and low ranges of width 32, plus a one-element tail.
    // Low coordinates remain eligible, so only some ranges can be skipped.
    constexpr std::size_t width = 161;
    std::vector<WeightedArc> independent;
    for (std::size_t e = 0; e < width; ++e) {
        const bool strong = e == 0 || e == 31 || e == 64 || e == 95 || e == 160;
        independent.push_back({e, e, strong ? 0.25 : 1.0 / 256});
    }
    RbaBackend ranges(width, width, independent);
    const std::vector<int> range_caps(width, 7);
    const std::vector<Real> free_units(width, 0.0);
    check("pace-ranges", false, ranges, range_caps, 17, free_units, 0.4);
    check("pact-ranges", true, ranges, range_caps, 17, free_units, 0.125);

    // A directed cycle prevents isolated nodes. Extra arcs give overlapping
    // audiences for RBA and interactions between source and target for RRM.
    for (unsigned seed = 1; seed <= 12; ++seed) {
        std::mt19937 rng(seed);
        const std::size_t n = 4 + seed % 6;
        std::vector<int> levels(n), limits(n);
        std::vector<Real> activation(n), prices(n);
        std::vector<WeightedArc> arcs;
        int total = 0;
        for (std::size_t e = 0; e < n; ++e) {
            levels[e] = 2 + static_cast<int>(rng() % 6);
            limits[e] = levels[e] - static_cast<int>(rng() % 2);
            total += limits[e];
            activation[e] = (1 + rng() % 7) / 16.0;
            prices[e] = (rng() % 5) / 64.0;
            for (std::size_t v = 0; v < n; ++v) {
                if (v != e && (v == (e + 1) % n || rng() % 3 == 0)) {
                    arcs.push_back({e, v, (1 + rng() % 7) / 16.0});
                }
            }
        }
        const int budget = 1 + static_cast<int>(rng() % total);
        const auto id = std::to_string(seed);
        RbaBackend rba(n, n, arcs);
        RrmBackend rrm(levels, activation, arcs);
        check("pace-rba-" + id, false, rba, limits, budget, prices, 0.125 + 0.125 * (seed % 4));
        check("pact-rrm-" + id, true, rrm, limits, budget, prices, 0.05 + 0.05 * (seed % 4));
    }
}

}  // namespace drsm::test
