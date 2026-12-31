#include "drsm/proposed.hpp"
#include "summation.hpp"
#include "decision_trace.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace drsm {
namespace {

using Endpoint = std::pair<int, Real>;

struct AllocationValue {
    Allocation allocation;
    Real benefit = 0.0;
    Real cost = 0.0;

    Real profit() const noexcept { return benefit - cost; }
};

struct Calibration {
    Real gain = 0.0;
    AllocationValue block;
};

// Tracking near ties never changes the ordering or the threshold tests.
void record_near_tie(Real left, Real right, ProposedDiagnostics& diagnostics,
                     std::uint64_t& category_count) {
    const Real scale = std::max(1.0, std::max(std::abs(left), std::abs(right)));
    if (std::abs(left - right) <= 1e-12 * scale) {
        ++diagnostics.near_tie_comparisons;
        ++category_count;
        if (left == right) ++diagnostics.near_tie_exact;
        else ++diagnostics.near_tie_close;
    }
}

class Trajectory;

struct Run {
    ValueOracle& oracle;
    const std::vector<Real>& costs;
    ProposedDiagnostics diagnostics;
    std::vector<std::optional<Real>> singletons;
    AllocationValue zero;
    detail::Trace* trace = nullptr;

    Run(ValueOracle& value_oracle, const std::vector<Real>& prices)
        : oracle(value_oracle), costs(prices),
          singletons(value_oracle.capacities().size()),
          zero{Allocation(value_oracle.capacities().size(), 0), 0.0, 0.0} {
        if (costs.size() != oracle.capacities().size()) {
            throw std::invalid_argument("provide one unit cost per coordinate");
        }
        for (Real price : costs) {
            if (!std::isfinite(price) || price < 0.0) {
                throw std::invalid_argument("unit costs must be finite and nonnegative");
            }
        }
    }

    int compare(Real left, Real right, std::uint64_t& category_count) {
        record_near_tie(left, right, diagnostics, category_count);
        return (left > right) - (left < right);
    }

    void initialize(Trajectory& trajectory);
    SolveResult finish(const std::string& name,
                       const std::vector<AllocationValue>& candidates) {
        if (candidates.empty()) {
            throw std::logic_error("a proposed solver must have an output candidate");
        }
        std::size_t best = 0;
        for (std::size_t i = 1; i < candidates.size(); ++i) {
            if (compare(candidates[i].profit(), candidates[best].profit(),
                        diagnostics.near_tie_selection) > 0) {
                best = i;
            }
        }
        const AllocationValue& winner = candidates[best];
        return SolveResult{name, "optimized", winner.allocation,
                           winner.benefit, winner.cost, winner.profit(), oracle.counts(), 0};
    }
};

// Every positive commit increases size. The size is therefore a unique
// epoch within a trajectory, including when a PACE phase ends with idle slots.
struct EndpointCache {
    int epoch = -1;
    int count = 0;
    int next = 0;
    std::array<Endpoint, 4> entries{};

    std::optional<Real> find(int version, int offset) const {
        if (epoch == version)
            for (int i = 0; i < count; ++i)
                if (entries[i].first == offset) return entries[i].second;
        return std::nullopt;
    }

    void put(int version, int offset, Real value) {
        if (epoch != version) {
            epoch = version;
            next = count = 0;
        }
        entries[next] = {offset, value};
        next = (next + 1) % static_cast<int>(entries.size());
        count = std::min(count + 1, static_cast<int>(entries.size()));
    }
};

// Keep a bounded number of measured prefix marginals per coordinate. The
// absolute unit ordinal identifies the base x[e]+k-1 of the marginal.
// A measurement from an older state can only rule out a later unit by DR.
struct Sample {
    int epoch = -1;
    int ordinal = 0;
    Real marginal = 0.0;
    Real endpoint = 0.0;
    Real scale = 0.0;
};

struct History {
    static constexpr std::size_t capacity = 6;
    std::array<Sample, capacity> samples{};
    std::size_t next = 0;

    void put(const Sample& sample) {
        samples[next] = sample;
        next = (next + 1) % samples.size();
    }
};

// A close comparison must reach the ordinary binary64 probe. Use the
// uncancelled endpoint and cost magnitudes, including the batch multiplier.
// This is a conservative roundoff guard, not a change to the acceptance test.
bool separated_below(Real bound, Real target, Real scale) {
    constexpr Real guard = 128.0 * std::numeric_limits<Real>::epsilon();
    return target - bound > guard * std::max({1.0, scale, std::abs(target), std::abs(bound)});
}

constexpr std::size_t range_width = 32;

class Trajectory {
public:
    explicit Trajectory(Run& owner)
        : run(owner), x(owner.oracle.capacities().size(), 0),
          endpoints(x.size()), history(x.size()), active(x.size(), 0.0), pending(x.size()),
          ranges((x.size() + range_width - 1) / range_width),
          oracle_state(owner.oracle.create_state(x, 0.0)) {}

    Real value(std::size_t e, int q, QueryStage stage) {
        if (q < 0) throw std::invalid_argument("negative endpoint offset");
        if (q == 0) return base_value;
        if (size == 0 && q == 1 && run.singletons[e]) return *run.singletons[e];
        const auto& cache = endpoints[e];
        if (auto hit = cache.find(size, q)) return *hit;
        if (cache.epoch >= 0 && cache.epoch != size)
            ++run.diagnostics.stale_cache_misses;
        const Real result = run.oracle.probe(oracle_state, e, q, stage);
        if (size == 0 && q == 1) run.singletons[e] = result;
        else endpoints[e].put(size, q, result);
        return result;
    }

    struct Measurement {
        Real marginal;
        Real endpoint;
    };

    Measurement measure_unit(std::size_t e, int k, QueryStage stage) {
        if (k <= 0) throw std::invalid_argument("marginal index must be positive");
        if (k > 1) {
            for (const auto& s : history[e].samples) {
                if (s.epoch == size && s.ordinal == x[e] + k) {
                    ++run.diagnostics.prefix_exact_hits;
                    return {s.marginal, s.endpoint};
                }
            }
        }
        const Real end = value(e, k, stage);
        const Real before = value(e, k - 1, stage);
        const Real delta = end - before;
        if (k > 1) history[e].put({size, x[e] + k, delta, end, std::max(before, end)});
        return {delta, end};
    }

    Real marginal(std::size_t e, int k, QueryStage stage) {
        return measure_unit(e, k, stage).marginal;
    }

    // The committed endpoint must be known. Charge a missing endpoint to the
    // sweep that needs it, including the shorter side of a PACT prefix split.
    Real endpoint(std::size_t e, int q, QueryStage stage) {
        if (q > 1) {
            for (const auto& s : history[e].samples)
                if (s.epoch == size && s.ordinal == x[e] + q) return s.endpoint;
        }
        return value(e, q, stage);
    }

    // A strict gap and an earlier absolute unit certify failure at k
    // and k-1. This cannot replace the first failing marginal at the boundary.
    bool rejects_later(std::size_t e, int low, int k, Real weight, int penalty, Real threshold) const {
        if (k <= 2) return false;
        const Real price = static_cast<Real>(penalty) * run.costs[e];
        for (const auto& s : history[e].samples) {
            if (s.epoch < 0 || s.ordinal <= x[e] + low || s.ordinal >= x[e] + k) continue;
            const Real bound = weight * s.marginal - price;
            const Real scale = weight * std::max(base_value, s.scale) + price;
            if (separated_below(bound, threshold, scale)) {
                if (s.epoch != size) ++run.diagnostics.older_prefix_skips;
                return true;
            }
        }
        return false;
    }

    Real upper_score(std::size_t e, Real weight, int penalty) const {
        return weight * active[e] - static_cast<Real>(penalty) * run.costs[e];
    }

    // Along one PACE trajectory, a marginal measured at absolute base b
    // bounds every unit whose base is at least b. Sort the few changes of
    // bound, then sum the positive scores of the resulting constant pieces.
    bool history_rules_out(std::size_t e, int limit, Real weight, Real incumbent) const {
        struct Cut { int offset; Real marginal; };
        std::array<Cut, History::capacity + 1> cuts;
        std::size_t count = 0;
        const auto add = [&](int base, Real cap) {
            const int offset = std::max(0, base - x[e]);
            if (offset >= limit || cap >= active[e]) return;
            std::size_t i = count++;
            while (i > 0 && cuts[i - 1].offset > offset) {
                cuts[i] = cuts[i - 1];
                --i;
            }
            cuts[i] = {offset, cap};
        };
        for (const auto& s : history[e].samples)
            if (s.epoch >= 0) add(s.ordinal - 1, s.marginal);
        // The pending pair already stores the base of the first failure.
        if (pending[e]) add(pending[e]->first, pending[e]->second);
        if (count == 0) return false;

        const Real price = run.costs[e];
        Real cap = active[e], bound = 0.0;
        int start = 0;
        const auto score = [&] { return std::max(0.0, weight * cap - price); };
        for (std::size_t i = 0; i < count; ++i) {
            bound += (cuts[i].offset - start) * score();
            start = cuts[i].offset;
            cap = std::min(cap, cuts[i].marginal);
        }
        bound += (limit - start) * score();
        // Even an evicted pending measurement has both endpoints bounded
        // by f(x + limit e) <= f(x) + limit * active[e] under monotone DR.
        const Real scale = limit * (weight * (base_value + limit * std::abs(active[e])) + price);
        return std::isfinite(scale) && separated_below(bound, incumbent, scale);
    }

    void initialize_bounds() {
        for (std::size_t e = 0; e < x.size(); ++e) {
            active[e] = run.singletons[e].value_or(0.0);
            pending[e].reset();
        }
    }

    void commit(std::size_t e, int q, QueryStage stage) {
        if (q == 0) return;
        const Real extension_value = endpoint(e, q, stage);
        run.oracle.commit(oracle_state, e, q, extension_value);
        ++run.diagnostics.batch_count;
        if (run.trace) run.diagnostics.accepted_batches.push_back(q);
        base_value = extension_value;
        x[e] += q;
        size += q;
        current_cost.add(static_cast<Real>(q) * run.costs[e]);
        // The updated size invalidates all earlier endpoints in O(1).
        if (pending[e].has_value() &&
            x[e] >= pending[e]->first) {
            active[e] = std::min(active[e], pending[e]->second);
            pending[e].reset();
        }
    }

    AllocationValue output() {
        return AllocationValue{x, value(0, 0, QueryStage::Output), current_cost.value};
    }

    Run& run;
    Allocation x;
    int size = 0;
    CompensatedSum current_cost;
    Real base_value = 0.0;
    std::vector<EndpointCache> endpoints;
    std::vector<History> history;
    std::vector<Real> active;
    std::vector<std::optional<Endpoint>> pending;
    std::vector<Real> ranges;
    OracleStateId oracle_state;
};

void Run::initialize(Trajectory& trajectory) {
    if (oracle.budget() == 0) return;
    for (std::size_t e = 0; e < oracle.capacities().size(); ++e) {
        if (oracle.capacities()[e] > 0) {
            (void)trajectory.value(e, 1, QueryStage::Initialization);
        }
    }
    trajectory.initialize_bounds();
}

// An engaged result is the qualifying prefix length, including zero.
// Only calibration can discard a dominated block without finding its length.
[[nodiscard]] std::optional<int> search_prefix(Trajectory& trajectory, std::size_t e,
                                               int limit, Real weight, int penalty,
                                               Real threshold, QueryStage stage,
                                               bool strict, Real incumbent) {
    Run& run = trajectory.run;
    if (limit <= 0) return 0;
    // Calibration requires a strictly positive score. Sweeps include ties.
    const auto passes = [&](Real marginal) {
        const Real score = weight * marginal - static_cast<Real>(penalty) * run.costs[e];
        const int order = run.compare(score, threshold, run.diagnostics.near_tie_search);
        return strict ? order > 0 : order >= 0;
    };
    if (!passes(trajectory.active[e])) {
        ++run.diagnostics.bound_visit_skips;
        return 0;
    }

    auto accepted = trajectory.measure_unit(e, 1, stage);
    const Real first = accepted.marginal;
    ++run.diagnostics.first_unit_probes;
    trajectory.active[e] = std::min(trajectory.active[e], first);
    if (!passes(first)) {
        ++run.diagnostics.rejected_first_units;
        return 0;
    }
    // Once the first unit is refreshed, DR caps the score of every
    // remaining unit. This shortcut is specific to maximizing the calibration
    // gain. It must never truncate a threshold sweep or discard a possible tie.
    if (stage == QueryStage::Calibration && limit > 1 && incumbent > 0.0) {
        const Real price = static_cast<Real>(penalty) * run.costs[e];
        const Real bound = limit * std::max(0.0, weight * first - price);
        const Real scale = limit * (weight * (trajectory.base_value + std::abs(first)) + price);
        if (separated_below(bound, incumbent, scale)) {
            ++run.diagnostics.tightened_block_skips;
            return std::nullopt;
        }
    }
    int low = 1;
    int high = limit;
    std::optional<Real> failed;
    // Keep the measured endpoint of low even if later probes evict it.
    // All units through low have positive score. By DR, each additional
    // unit contributes at most the last accepted score. Once high fails,
    // the shortest maximizing prefix can have at most high - 1 units.
    const bool pace_calibration = stage == QueryStage::Calibration && penalty == 1 &&
                                  strict && threshold == 0.0 && incumbent > 0.0;
    const auto cannot_win = [&](int max_length) {
        const Real price = run.costs[e];
        const Real gain = weight * (accepted.endpoint - trajectory.base_value) - low * price;
        const Real tail = std::max(0.0, weight * accepted.marginal - price);
        const Real bound = gain + (max_length - low) * tail;
        const Real scale = max_length * (weight * (trajectory.base_value +
                                                   std::abs(accepted.endpoint)) + price);
        return std::isfinite(scale) && separated_below(bound, incumbent, scale);
    };
    // Follow the same doubling and bisection indices. An inferred rejection
    // never supplies the measured value stored in the pending boundary.
    const auto probe = [&](int k, std::uint64_t& probes) {
        if (k - low > 1 && trajectory.rejects_later(e, low, k, weight, penalty, threshold)) {
            ++run.diagnostics.prefix_bound_skips;
            failed.reset();
            return false;
        }
        ++probes;
        const auto measured = trajectory.measure_unit(e, k, stage);
        if (passes(measured.marginal)) {
            accepted = measured;
            return true;
        }
        failed = measured.marginal;
        return false;
    };
    while (low < limit) {
        high = low + std::min(low, limit - low);
        if (!probe(high, run.diagnostics.doubling_probes)) break;
        low = high;
        if (pace_calibration && low < limit && cannot_win(limit)) {
            ++run.diagnostics.doubling_block_stops;
            return std::nullopt;
        }
    }
    if (low == limit) return limit;

    while (high - low > 1) {
        if (pace_calibration && cannot_win(high - 1)) {
            ++run.diagnostics.bisection_block_stops;
            return std::nullopt;
        }
        const int middle = low + (high - low) / 2;
        if (probe(middle, run.diagnostics.bisection_probes)) low = middle;
        else high = middle;
    }
    if (!failed) {
        // A strictly earlier failing ordinal normally ensures a measured
        // boundary. Fail closed if the oracle contradicts that DR bound.
        failed = trajectory.marginal(e, high, stage);
        if (passes(*failed)) throw std::domain_error("inconsistent DR bound at prefix boundary");
    }
    trajectory.pending[e] = Endpoint{trajectory.x[e] + low, *failed};
    return low;
}

// Sweeps supply no positive incumbent and always require an actual length.
int last_unit(Trajectory& trajectory, std::size_t e, int limit, Real weight,
              int penalty, Real threshold, QueryStage stage) {
    return search_prefix(trajectory, e, limit, weight, penalty, threshold, stage,
                         false, 0.0).value();
}

// At the origin, DR gives f(q e) <= q v for singleton value v. Monotonicity
// also gives f(q e) <= joint when the group vector covers all q <= limit.
// The resulting piecewise-linear gain bound peaks at one of the two integer
// neighbors of joint/v (the initial slope is positive for screened blocks).
bool group_rules_out(Real v, int limit, Real weight, Real price, Real joint,
                     Real incumbent) {
    if (joint < v || joint >= limit * v) return false;
    const Real crossing = joint / v;
    if (!(crossing >= 1.0 && crossing < limit)) return false;
    const int left = static_cast<int>(crossing);
    const auto bound = [&](int q) {
        return weight * std::min(q * v, joint) - q * price;
    };
    const Real upper = std::max(bound(left), bound(left + 1));
    const Real scale = limit * (weight * v + price) + weight * joint;
    return std::isfinite(scale) && separated_below(upper, incumbent, scale);
}

// Each group costs one calibration query. The packing heuristic only
// chooses what to query. Only the measured joint bound can discard a block.
std::vector<unsigned char> screen_initial_groups(Run& run, int length, Real weight,
                                                 std::size_t priority, Real incumbent) {
    const auto& caps = run.oracle.capacities();
    const int budget = run.oracle.budget();
    std::vector<unsigned char> skip(caps.size(), 0);
    Allocation probe(caps.size(), 0);
    std::vector<std::size_t> members;
    int units = 0;
    Real total = 0.0, max_rate = 0.0;
    const auto flush = [&]() {
        bool worthwhile = true;
        if (members.size() >= 2) {
            const Real joint = run.oracle.value(probe, QueryStage::Calibration);
            ++run.diagnostics.group_queries;
            std::size_t removed = 0;
            for (const auto e : members) {
                if (group_rules_out(*run.singletons[e], probe[e], weight,
                                    run.costs[e], joint, incumbent)) {
                    skip[e] = 1;
                    ++removed;
                }
            }
            run.diagnostics.group_block_skips += removed;
            // Stop spending joint queries if one saves at most one search.
            worthwhile = removed > 1;
        }
        for (const auto e : members) probe[e] = 0;
        members.clear();
        units = 0;
        total = max_rate = 0.0;
        return worthwhile;
    };
    for (std::size_t e = 0; e < caps.size(); ++e) {
        const int limit = std::min(caps[e], length);
        if (e == priority || limit <= 1) continue;
        const Real v = *run.singletons[e];
        const Real score = weight * v - run.costs[e];
        // Leave room for at least two equally promising members per group.
        if (score <= 0.0 || limit * score <= incumbent || score > incumbent / 4) continue;
        // Reserve half the incumbent for gains beyond the first units.
        // Use the largest score/value ratio to allow nonuniform prices.
        const Real rate = score / v;
        if (limit > budget - units ||
            (total + v) * std::max(max_rate, rate) > incumbent / 2) {
            if (!flush()) return skip;
        }
        probe[e] = limit;
        members.push_back(e);
        units += limit;
        total += v;
        max_rate = std::max(max_rate, rate);
    }
    flush();
    return skip;
}

std::optional<Calibration> calibrate(Trajectory& trajectory, int length,
                                     Real weight, int penalty, bool group_first = false) {
    Run& run = trajectory.run;
    Real best_gain = 0.0;
    std::size_t best_coordinate = 0;
    int best_length = 0;
    Real best_benefit = 0.0;
    const auto& capacities = run.oracle.capacities();
    const auto limit_for = [&](std::size_t e) {
        return std::min(capacities[e] - trajectory.x[e], length);
    };
    const auto upper_for = [&](std::size_t e) {
        return limit_for(e) * std::max(0.0, trajectory.upper_score(e, weight, penalty));
    };
    // Start with one promising block in O(n), then retain natural order.
    // A block with an earlier original index still wins an exact positive tie.
    std::size_t priority = capacities.size();
    Real largest = 0.0;
    for (std::size_t e = 0; e < capacities.size(); ++e) {
        const Real upper = upper_for(e);
        if (upper > largest) {
            largest = upper;
            priority = e;
        }
    }
    const auto consider = [&](std::size_t e) {
        const int limit = limit_for(e);
        if (limit <= 0) return;
        const Real upper = upper_for(e);
        if (upper <= best_gain) {
            // An earlier index was not compared to the priority winner in
            // the original order. Probe close cases instead of pruning them.
            const Real scale = limit * (weight * (trajectory.base_value +
                               std::abs(trajectory.active[e])) + penalty * run.costs[e]);
            if (upper == 0.0 || e >= best_coordinate || separated_below(upper, best_gain, scale)) {
                ++run.diagnostics.calibration_pruned_blocks;
                return;
            }
        }
        // Only PACE uses penalty one. Reprice the stored marginal bounds
        // at this phase's weight without changing the block order.
        if (penalty == 1 && best_gain > 0.0 &&
            trajectory.history_rules_out(e, limit, weight, best_gain)) {
            ++run.diagnostics.history_block_skips;
            return;
        }
        const auto prefix = search_prefix(trajectory, e, limit, weight, penalty, 0.0,
                                          QueryStage::Calibration, true, best_gain);
        if (!prefix || *prefix == 0) return;
        const int q = *prefix;
        const Real benefit = trajectory.endpoint(e, q, QueryStage::Calibration);
        const Real cost_increment = static_cast<Real>(q) * run.costs[e];
        const Real gain = weight * (benefit - trajectory.base_value) -
                          static_cast<Real>(penalty) * cost_increment;
        const int order = run.compare(gain, best_gain, run.diagnostics.near_tie_calibration);
        if (order > 0 || (order == 0 && gain > 0.0 && e < best_coordinate)) {
            if (!std::isfinite(gain))
                throw std::domain_error("invalid winning calibration gain");
            best_gain = gain;
            best_coordinate = e;
            best_length = q;
            best_benefit = benefit;
        }
    };
    if (priority < capacities.size()) {
        if (priority != 0) ++run.diagnostics.priority_calibrations;
        consider(priority);
        // Screen only when the priority block stops after one unit in
        // PACE's first phase. A block with score <= best_gain / 4 needs
        // at least five slots to pass the existing individual bound.
        std::vector<unsigned char> skip;
        if (group_first && penalty == 1 && trajectory.size == 0 && length > 4 &&
            best_length == 1 && limit_for(priority) > 1) {
            skip = screen_initial_groups(run, length, weight, priority, best_gain);
        }
        for (std::size_t e = 0; e < capacities.size(); ++e)
            if (e != priority && (skip.empty() || !skip[e])) consider(e);
    }
    if (trajectory.run.trace)
        trajectory.run.trace->calibration(weight, best_gain, best_coordinate, best_length);
    if (best_length == 0) return std::nullopt;
    Allocation allocation = trajectory.x;
    allocation[best_coordinate] += best_length;
    auto cost = trajectory.current_cost;
    cost.add(best_length * run.costs[best_coordinate]);
    return Calibration{best_gain, {std::move(allocation), best_benefit, cost.value}};
}

Real pace_bound(const Trajectory& trajectory, Real weight) {
    Real highest = 0.0;
    const auto& capacities = trajectory.run.oracle.capacities();
    for (std::size_t e = 0; e < capacities.size(); ++e) {
        if (trajectory.x[e] < capacities[e]) {
            highest = std::max(highest, trajectory.upper_score(e, weight, 1));
        }
    }
    return highest;
}

// Store maxima over consecutive ranges, in the original scan order.
// During a sweep, a visit can change a marginal bound or exhaust shared
// capacity only in its own range. Refresh both candidates there together.
// Budget exhaustion masks the entire trajectory without rewriting its ranges.
std::size_t range_end(const Trajectory& path, std::size_t block) {
    return std::min(path.x.size(), (block + 1) * range_width);
}

Real range_upper(const Trajectory& path, std::size_t block) {
    return path.size < path.run.oracle.budget() ? path.ranges[block] : 0.0;
}

void refresh_range(Trajectory& path, std::size_t block, Real weight, Trajectory* partner) {
    const auto& caps = path.run.oracle.capacities();
    const auto end = range_end(path, block);
    Real a = 0.0, b = 0.0;
    for (std::size_t e = block * range_width; e < end; ++e) {
        if (path.x[e] + (partner ? partner->x[e] : 0) >= caps[e]) continue;
        a = std::max(a, path.upper_score(e, weight, partner ? 2 : 1));
        if (partner) b = std::max(b, partner->upper_score(e, weight, 2));
    }
    path.ranges[block] = a;
    if (partner) partner->ranges[block] = b;
}

void build_ranges(Trajectory& path, Real weight, Trajectory* partner = nullptr) {
    for (std::size_t i = 0; i < path.ranges.size(); ++i) refresh_range(path, i, weight, partner);
}

Real max_bound(const Trajectory& path) {
    if (path.size >= path.run.oracle.budget() || path.ranges.empty()) return 0.0;
    return *std::max_element(path.ranges.begin(), path.ranges.end());
}

int pace_sweep(Trajectory& trajectory, int t, int end, Real weight,
               Real threshold, QueryStage stage) {
    const auto& capacities = trajectory.run.oracle.capacities();
    for (std::size_t b = 0; b < trajectory.ranges.size() && t < end; ++b) {
        if (range_upper(trajectory, b) < threshold) {
            ++trajectory.run.diagnostics.skipped_ranges;
            continue;
        }
        const auto stop = range_end(trajectory, b);
        for (std::size_t e = b * range_width; e < stop && t < end; ++e) {
            const int limit = std::min(capacities[e] - trajectory.x[e], end - t);
            const int q = last_unit(trajectory, e, limit, weight, 1, threshold, stage);
            if (trajectory.run.trace) trajectory.run.trace->batch(stage, 1, e, q, threshold);
            trajectory.commit(e, q, stage);
            t += q;
        }
        refresh_range(trajectory, b, weight, nullptr);
    }
    return t;
}

void validate_thresholds(Real high, Real cutoff) {
    if (!(cutoff > 0.0 && high >= cutoff && std::isfinite(high))) {
        throw std::domain_error("invalid sweep thresholds");
    }
}

template <typename F>
void ordinary_levels(Real high, Real cutoff, Real rho, F&& callback) {
    if (!(rho > 0.0 && rho < 1.0))
        throw std::invalid_argument("epsilon does not give a decreasing binary64 threshold");
    Real threshold = std::max(cutoff, rho * high);
    if (high > cutoff && threshold >= high)
        throw std::domain_error("initial threshold failed to decrease in binary64");
    while (true) {
        if (!callback(threshold)) return;
        if (threshold <= cutoff) return;
        Real next = std::max(cutoff, rho * threshold);
        if (!(next < threshold))
            throw std::domain_error("threshold failed to decrease in binary64");
        threshold = next;
    }
}

std::pair<int, int> top_prefixes(Trajectory& first, Trajectory& second,
                                std::size_t e, int b1, int b2, int length) {
    if (length == b1 + b2) return {b1, b2};
    int low = std::max(0, length - b2);
    int high = std::min(b1, length);
    while (low < high) {
        const int k = low + (high - low + 1) / 2;
        const int other = length - k + 1;
        bool first_wins = false;
        if (k == 0 || other > b2) {
            first_wins = true;
        } else {
            const Real first_marginal = first.marginal(e, k, QueryStage::High);
            const Real second_marginal = second.marginal(e, other, QueryStage::High);
            first_wins = first.run.compare(first_marginal, second_marginal,
                                           first.run.diagnostics.near_tie_prefix) >= 0;
        }
        if (first_wins) low = k;
        else high = k - 1;
    }
    return {low, length - low};
}

void pact_high(Trajectory& first, Trajectory& second, Real threshold) {
    Run& run = first.run;
    const auto& capacities = run.oracle.capacities();
    for (std::size_t b = 0; b < first.ranges.size(); ++b) {
        if (std::max(range_upper(first, b), range_upper(second, b)) < threshold) {
            ++run.diagnostics.skipped_ranges;
            continue;
        }
        const auto stop = range_end(first, b);
        for (std::size_t e = b * range_width; e < stop; ++e) {
            const int remaining = capacities[e] - first.x[e] - second.x[e];
            const int limit1 = std::min(remaining, run.oracle.budget() - first.size);
            const int limit2 = std::min(remaining, run.oracle.budget() - second.size);
            const int b1 = last_unit(first, e, limit1, 1.0, 2, threshold,
                                    QueryStage::High);
            const int b2 = last_unit(second, e, limit2, 1.0, 2, threshold,
                                    QueryStage::High);
            const int length = std::min(remaining, b1 + b2);
            const auto split = top_prefixes(first, second, e, b1, b2, length);
            if (split.first < b1 || split.second < b2) {
                ++run.diagnostics.high_split_truncations;
            }
            if (run.trace) {
                run.trace->batch(QueryStage::High, 1, e, split.first, threshold);
                run.trace->batch(QueryStage::High, 2, e, split.second, threshold);
            }
            first.commit(e, split.first, QueryStage::High);
            second.commit(e, split.second, QueryStage::High);
            if (split.first < b1 || split.second < b2) {
                first.pending[e].reset();
                second.pending[e].reset();
            }
        }
        refresh_range(first, b, 1.0, &second);
    }
}

void pact_ordinary(Trajectory& first, Trajectory& second, Real threshold) {
    Run& run = first.run;
    const auto& capacities = run.oracle.capacities();
    Trajectory* trajectories[2] = {&first, &second};
    for (Trajectory* trajectory : trajectories) {
        for (std::size_t b = 0; b < trajectory->ranges.size(); ++b) {
            if (trajectory->size >= run.oracle.budget()) break;
            if (range_upper(*trajectory, b) < threshold) {
                ++run.diagnostics.skipped_ranges;
                continue;
            }
            const auto stop = range_end(*trajectory, b);
            for (std::size_t e = b * range_width; e < stop; ++e) {
                if (trajectory->size == run.oracle.budget()) break;
                const int remaining = capacities[e] - first.x[e] - second.x[e];
                const int limit = std::min(remaining,
                                           run.oracle.budget() - trajectory->size);
                const int q = last_unit(*trajectory, e, limit, 1.0, 2, threshold,
                                        QueryStage::Ordinary);
                if (run.trace)
                    run.trace->batch(QueryStage::Ordinary, trajectory == &first ? 1 : 2, e, q, threshold);
                trajectory->commit(e, q, QueryStage::Ordinary);
            }
            refresh_range(first, b, 1.0, &second);
        }
    }
}

AllocationValue zero_candidate(const Run& run) { return run.zero; }

}  // namespace

ProposedRunResult detail::pace_impl(ValueOracle& oracle, const std::vector<Real>& costs,
                                     Real epsilon, detail::Trace* trace, bool group_first) {
    if (!std::isfinite(epsilon) || epsilon <= 0.0 ||
        epsilon >= 1.0 - std::exp(-1.0)) {
        throw std::invalid_argument("PACE requires 0 < epsilon < 1 - 1/e");
    }
    Run run(oracle, costs);
    run.trace = trace;
    const int budget = oracle.budget();
    if (budget == 0) {
        const SolveResult result = run.finish("PACE", {run.zero});
        return ProposedRunResult{result, run.diagnostics};
    }

    Trajectory trajectory(run);
    run.initialize(trajectory);
    AllocationValue incumbent = run.zero;
    const Real eta = epsilon / 4.0;
    const Real phase_count_real = std::ceil(1.0 / eta);
    const int phases = phase_count_real >= static_cast<Real>(budget)
        ? budget : static_cast<int>(phase_count_real);
    const int short_length = budget / phases;
    const int extra = budget % phases;
    int t = 0;

    for (int j = 0; j < phases; ++j) {
        const int length = short_length + (j < extra ? 1 : 0);
        const int end = t + length;
        const Real bound = pace_bound(trajectory, 1.0);
        if (run.compare(bound, 0.0, run.diagnostics.near_tie_bounds) <= 0) {
            ++run.diagnostics.certified_stops;
            break;
        }
        const int exponent = budget - t - 1;
        const Real weight = exponent == 0 ? 1.0 :
            std::pow(static_cast<Real>(budget - 1) / budget, exponent);
        const auto calibration = calibrate(trajectory, length, weight, 1, group_first && j == 0);
        if (calibration) {
            if (run.compare(calibration->block.profit(), incumbent.profit(),
                            run.diagnostics.near_tie_selection) > 0) {
                incumbent = calibration->block;
            }
            const Real high = static_cast<Real>(run.oracle.capacities().size()) *
                              calibration->gain / (eta * length);
            const Real cutoff = eta * calibration->gain / budget;
            validate_thresholds(high, cutoff);
            // Reweight every stored marginal when the phase changes.
            build_ranges(trajectory, weight);
            t = pace_sweep(trajectory, t, end, weight, high, QueryStage::High);
            ordinary_levels(high, cutoff, 1.0 - eta,
                [&](Real threshold) {
                    if (t == end) return false;
                    const Real upper = max_bound(trajectory);
                    if (run.compare(upper, cutoff, run.diagnostics.near_tie_bounds) < 0) {
                        ++run.diagnostics.certified_stops;
                        return false;
                    }
                    if (run.compare(upper, threshold, run.diagnostics.near_tie_bounds) < 0) {
                        ++run.diagnostics.empty_sweep_skips;
                        return true;
                    }
                    t = pace_sweep(trajectory, t, end, weight, threshold,
                                   QueryStage::Ordinary);
                    return true;
                });
        }
        t = end;
    }

    AllocationValue path = trajectory.output();
    const SolveResult result = run.finish("PACE", {path, incumbent});
    return ProposedRunResult{result, run.diagnostics};
}

ProposedRunResult detail::pact_impl(ValueOracle& oracle, const std::vector<Real>& costs,
                               Real epsilon, detail::Trace* trace) {
    if (!std::isfinite(epsilon) || epsilon <= 0.0 || epsilon >= 0.25) {
        throw std::invalid_argument("PACT requires 0 < epsilon < 1/4");
    }
    Run run(oracle, costs);
    run.trace = trace;
    const int budget = oracle.budget();
    if (budget == 0) {
        const SolveResult result = run.finish("PACT", {run.zero});
        return ProposedRunResult{result, run.diagnostics};
    }

    Trajectory calibration_trajectory(run);
    run.initialize(calibration_trajectory);
    const auto calibration = calibrate(calibration_trajectory, budget, 1.0, 2);
    if (!calibration) {
        const SolveResult result = run.finish("PACT", {run.zero});
        return ProposedRunResult{result, run.diagnostics};
    }

    Trajectory first(run);
    Trajectory second(run);
    // Each candidate has its own bounds and starts without pending entries.
    first.active = calibration_trajectory.active;
    second.active = calibration_trajectory.active;
    // The three states coincide only at the origin. The two copies evolve
    // independently after this point, including their pending boundaries.
    first.history = calibration_trajectory.history;
    second.history = calibration_trajectory.history;
    build_ranges(first, 1.0, &second);
    const Real eta = epsilon;
    const Real high = 4.0 * static_cast<Real>(oracle.capacities().size()) *
                      calibration->gain / budget;
    const Real cutoff = eta * calibration->gain / budget;
    validate_thresholds(high, cutoff);
    pact_high(first, second, high);
    ordinary_levels(high, cutoff, 1.0 - eta,
        [&](Real threshold) {
            const Real upper = std::max(max_bound(first), max_bound(second));
            if (run.compare(upper, cutoff, run.diagnostics.near_tie_bounds) < 0) {
                ++run.diagnostics.certified_stops;
                return false;
            }
            if (run.compare(upper, threshold, run.diagnostics.near_tie_bounds) < 0) {
                ++run.diagnostics.empty_sweep_skips;
                return true;
            }
            pact_ordinary(first, second, threshold);
            return true;
        });

    const AllocationValue first_result = first.output();
    const AllocationValue second_result = second.output();
    const SolveResult result = run.finish(
        "PACT", {zero_candidate(run), calibration->block, first_result, second_result});
    return ProposedRunResult{result, run.diagnostics};
}

ProposedRunResult pace(ValueOracle& oracle, const std::vector<Real>& costs, Real epsilon) {
    return detail::pace_impl(oracle, costs, epsilon, nullptr);
}

ProposedRunResult pact(ValueOracle& oracle, const std::vector<Real>& costs, Real epsilon) {
    return detail::pact_impl(oracle, costs, epsilon, nullptr);
}

}  // namespace drsm
