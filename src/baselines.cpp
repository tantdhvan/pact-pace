#include "drsm/baselines.hpp"
#include "summation.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace drsm {
namespace {

constexpr std::uint64_t kUnknownVersion = std::numeric_limits<std::uint64_t>::max();

void validate_costs(const ValueOracle& oracle, const std::vector<Real>& costs) {
    if (costs.size() != oracle.capacities().size()) {
        throw std::invalid_argument("provide one unit cost per coordinate");
    }
    for (Real cost : costs) {
        if (!std::isfinite(cost) || cost < 0.0) {
            throw std::invalid_argument("unit costs must be finite and nonnegative");
        }
    }
}

Real allocation_cost(const Allocation& x, const std::vector<Real>& costs) {
    CompensatedSum total;
    for (std::size_t e = 0; e < x.size(); ++e) {
        if (x[e]) total.add(static_cast<Real>(x[e]) * costs[e]);
    }
    return total.value;
}

SolveResult make_result(const std::string& algorithm, const std::string& variant,
                        const Allocation& x, Real benefit,
                        const std::vector<Real>& costs, ValueOracle& oracle,
                        std::uint64_t seed = 0) {
    const Real cost = allocation_cost(x, costs);
    return SolveResult{algorithm, variant, x, benefit, cost, benefit - cost,
                       oracle.counts(), seed};
}

Real distorted_weight(int k, int iteration) {
    if (k <= 1) {
        return 1.0;  // Explicit convention for the source's 0^0 endpoint.
    }
    return std::pow(1.0 - 1.0 / static_cast<Real>(k), k - iteration - 1);
}

// Full scans prefer the smaller coordinate on equal scores.
struct ScoredUnit {
    Real score;
    std::size_t coordinate;
};

struct ScoreOrder {
    bool operator()(const ScoredUnit& a, const ScoredUnit& b) const {
        return a.score < b.score || (a.score == b.score && a.coordinate > b.coordinate);
    }
};

Real next_marginal(ValueOracle& oracle, OracleStateId state, const Allocation& x,
                   Real current_value, std::size_t e, QueryStage stage,
                   Real* extension_value = nullptr) {
    (void)x;  // The oracle trajectory is authoritative for the sparse probe.
    const Real value = oracle.probe(state, e, 1, stage);
    if (extension_value != nullptr) {
        *extension_value = value;
    }
    return value - current_value;
}

template <typename Item, typename TieKey>
void rank_copies(std::vector<Item>& items, TieKey tie_key) {
    std::sort(items.begin(), items.end(), [&](const Item& left, const Item& right) {
        if (left.score != right.score) return left.score > right.score;
        return tie_key(left) < tie_key(right);
    });
}

struct Trajectory {
    OracleStateId oracle_state = 0;
    Allocation x;
    Real value = 0.0;
    int size = 0;
    std::uint64_t version = 0;
    std::vector<Real> extension_value;
    std::vector<std::uint64_t> exact_version;

    explicit Trajectory(std::size_t n)
        : x(n, 0), extension_value(n, 0.0),
          exact_version(n, kUnknownVersion) {}
};

struct CurrentTop {
    std::size_t coordinate;
    Real score;
    Real extension_value;
};

struct CopyItem {
    std::size_t label;
    std::size_t coordinate;
    Real score;
};

struct CoordinateScore {
    std::size_t coordinate;
    std::size_t first_label;
    Real score;
};

std::vector<std::size_t> copy_offsets(const std::vector<int>& caps) {
    std::vector<std::size_t> offsets(caps.size(), 0);
    for (std::size_t e = 1; e < caps.size(); ++e) {
        offsets[e] = offsets[e - 1] + static_cast<std::size_t>(caps[e - 1]);
    }
    return offsets;
}

template <typename URBG>
void uniform_sample_indices(std::size_t population, std::size_t sample_size,
                            URBG& random, std::vector<std::size_t>& sample,
                            std::unordered_set<std::size_t>& selected) {
    if (sample_size > population) {
        throw std::invalid_argument("sample size exceeds the population");
    }
    sample.clear();
    selected.clear();
    selected.reserve(sample_size * 2 + 1);
    const std::size_t first = population - sample_size;
    for (std::size_t j = first; j < population; ++j) {
        std::uniform_int_distribution<std::size_t> draw(0, j);
        const std::size_t candidate = draw(random);
        if (selected.insert(candidate).second) {
            sample.push_back(candidate);
        } else {
            const bool inserted = selected.insert(j).second;
            if (!inserted) {
                throw std::logic_error("Floyd sampling produced a duplicate label");
            }
            sample.push_back(j);
        }
    }
}

}  // namespace

SolveResult distorted_greedy(ValueOracle& oracle,
                             const std::vector<Real>& costs) {
    validate_costs(oracle, costs);
    const auto& caps = oracle.capacities();
    const int k = oracle.budget();
    Allocation x(caps.size(), 0);
    if (k == 0) {
        return make_result("DG", "full-scan", x, 0.0, costs, oracle);
    }

    std::vector<Real> marginal(caps.size(), 0.0);
    std::vector<Real> extension(caps.size(), 0.0);
    std::vector<std::uint64_t> exact_version(caps.size(), kUnknownVersion);
    Real current_value = 0.0;
    std::uint64_t version = 0;
    const OracleStateId state = oracle.create_state(x, current_value);
    for (std::size_t e = 0; e < caps.size(); ++e) {
        if (caps[e] == 0) {
            continue;
        }
        marginal[e] = next_marginal(oracle, state, x, current_value, e,
                                    QueryStage::Initialization, &extension[e]);
        exact_version[e] = version;
    }

    for (int i = 0; i < k; ++i) {
        const Real weight = distorted_weight(k, i);
        std::optional<ScoredUnit> best;
        for (std::size_t e = 0; e < caps.size(); ++e) {
            if (x[e] >= caps[e]) {
                continue;
            }
            if (exact_version[e] != version) {
                marginal[e] = next_marginal(oracle, state, x, current_value, e,
                                            QueryStage::Algorithm, &extension[e]);
                exact_version[e] = version;
            }
            const ScoredUnit item{weight * marginal[e] - costs[e], e};
            if (!best || ScoreOrder{}(*best, item)) best = item;
        }
        if (best && best->score > 0.0) {
            const std::size_t e = best->coordinate;
            oracle.commit(state, e, 1, extension[e]);
            ++x[e];
            current_value = extension[e];
            ++version;
        }
    }
    return make_result("DG", "full-scan", x, current_value, costs, oracle);
}
SolveResult cost_scaled_greedy(ValueOracle& oracle,
                               const std::vector<Real>& costs) {
    validate_costs(oracle, costs);
    const auto& caps = oracle.capacities();
    const int k = oracle.budget();
    Allocation x(caps.size(), 0);
    if (k == 0) {
        return make_result("CSG", "full-scan", x, 0.0, costs, oracle);
    }

    Real current_value = 0.0;
    const OracleStateId state = oracle.create_state(x, current_value);
    for (int iteration = 0; iteration < k; ++iteration) {
        std::optional<ScoredUnit> best;
        Real best_extension = 0.0;
        for (std::size_t e = 0; e < caps.size(); ++e) {
            if (x[e] >= caps[e]) {
                continue;
            }
            Real extension = 0.0;
            const Real marginal = next_marginal(oracle, state, x, current_value, e,
                                                QueryStage::Algorithm, &extension);
            const ScoredUnit item{marginal - 2.0 * costs[e], e};
            if (!best || ScoreOrder{}(*best, item)) {
                best = item;
                best_extension = extension;
            }
        }
        if (!best || best->score <= 0.0) {
            break;
        }
        const std::size_t e = best->coordinate;
        oracle.commit(state, e, 1, best_extension);
        ++x[e];
        current_value = best_extension;
    }
    return make_result("CSG", "full-scan", x, current_value,
                       costs, oracle);
}

SolveResult unit_step_simultaneous_greedy(ValueOracle& oracle,
                                          const std::vector<Real>& costs) {
    validate_costs(oracle, costs);
    const auto& caps = oracle.capacities();
    const int k = oracle.budget();
    const std::size_t n = caps.size();
    if (k == 0) {
        return make_result("USG", "two-trajectory-full-scan", Allocation(n, 0),
                           0.0, costs, oracle);
    }

    Trajectory first(n), second(n);
    first.oracle_state = oracle.create_state(first.x, first.value);
    second.oracle_state = oracle.create_state(second.x, second.value);
    std::vector<int> shared_used(n, 0);
    for (std::size_t e = 0; e < n; ++e) {
        if (caps[e] == 0) {
            continue;
        }
        const Real singleton = oracle.probe(first.oracle_state, e, 1,
                                            QueryStage::Initialization);
        for (Trajectory* trajectory : {&first, &second}) {
            trajectory->extension_value[e] = singleton;
            trajectory->exact_version[e] = 0;
        }
    }

    const auto best_current = [&](Trajectory& trajectory)
        -> std::optional<CurrentTop> {
        if (trajectory.size >= k) {
            return std::nullopt;
        }
        std::optional<CurrentTop> best;
        for (std::size_t e = 0; e < n; ++e) {
            if (shared_used[e] >= caps[e]) {
                continue;
            }
            if (trajectory.exact_version[e] != trajectory.version) {
                next_marginal(oracle, trajectory.oracle_state, trajectory.x,
                              trajectory.value, e, QueryStage::Algorithm,
                              &trajectory.extension_value[e]);
                trajectory.exact_version[e] = trajectory.version;
            }
            const Real score = trajectory.extension_value[e] - trajectory.value -
                               2.0 * costs[e];
            const CurrentTop candidate{e, score, trajectory.extension_value[e]};
            if (!best || best->score < candidate.score ||
                (best->score == candidate.score && best->coordinate > e)) {
                best = candidate;
            }
        }
        return best;
    };

    while (true) {
        const auto top1 = best_current(first);
        const auto top2 = best_current(second);
        if (!top1 && !top2) {
            break;
        }

        // Candidate 1 wins an exact tie across trajectories.
        const bool choose_first = !top2 || (top1 && top1->score >= top2->score);
        Trajectory& chosen = choose_first ? first : second;
        const CurrentTop top = choose_first ? *top1 : *top2;
        if (top.score <= 0.0) {
            break;
        }

        const std::size_t e = top.coordinate;
        oracle.commit(chosen.oracle_state, e, 1, top.extension_value);
        ++chosen.x[e];
        ++chosen.size;
        ++shared_used[e];
        chosen.value = top.extension_value;
        ++chosen.version;
    }

    Allocation best(n, 0);
    Real best_value = 0.0;
    Real best_profit = 0.0;
    const Real first_profit = first.value - allocation_cost(first.x, costs);
    if (first_profit > best_profit) {
        best = first.x;
        best_value = first.value;
        best_profit = first_profit;
    }
    const Real second_profit = second.value - allocation_cost(second.x, costs);
    if (second_profit > best_profit) {
        best = second.x;
        best_value = second.value;
    }
    return make_result("USG", "two-trajectory-full-scan", best, best_value,
                       costs, oracle);
}

std::optional<SolveResult> lu_yang_gao(ValueOracle& oracle,
                                      const std::vector<Real>& costs,
                                      Real delta, std::uint64_t seed) {
    validate_costs(oracle, costs);
    if (!std::isfinite(delta) || delta <= 0.0 ||
        delta >= 1.0 / std::exp(1.0)) {
        throw std::invalid_argument("Lu-Yang-Gao requires 0 < delta < 1/e");
    }
    const auto& caps = oracle.capacities();
    const int k = oracle.budget();
    const std::size_t n = caps.size();
    if (k < 2) {
        return std::nullopt;
    }

    std::size_t copy_count = 0;
    for (int cap : caps) {
        copy_count += static_cast<std::size_t>(cap);
    }
    if (copy_count < static_cast<std::size_t>(k)) {
        throw std::logic_error("effective cardinality exceeds lifted ground-set size");
    }
    const Real scaled_queries =
        8.0 * std::log(2.0 / delta) / (delta * delta);
    const bool use_distorted_random_greedy = scaled_queries >= static_cast<Real>(k);
    std::mt19937_64 random(seed);

    Allocation x(n, 0);
    Real current_value = 0.0;
    std::uint64_t version = 0;
    std::vector<Real> marginal(n, 0.0);
    std::vector<Real> extension(n, 0.0);
    std::vector<std::uint64_t> exact_version(n, kUnknownVersion);
    const auto offsets = copy_offsets(caps);
    const OracleStateId oracle_state = oracle.create_state(x, current_value);

    if (use_distorted_random_greedy) {
        for (int iteration = 0; iteration < k; ++iteration) {
            const Real weight = distorted_weight(k, iteration);
            std::vector<CoordinateScore> ranked_coordinates;
            ranked_coordinates.reserve(n);
            for (std::size_t e = 0; e < n; ++e) {
                if (x[e] >= caps[e]) {
                    continue;
                }
                if (exact_version[e] != version) {
                    marginal[e] = next_marginal(oracle, oracle_state, x,
                                                current_value, e,
                                                QueryStage::Algorithm, &extension[e]);
                    exact_version[e] = version;
                }
                const Real score = weight * marginal[e] - costs[e];
                if (score > 0.0) {
                    ranked_coordinates.push_back(CoordinateScore{
                        e, offsets[e] + static_cast<std::size_t>(x[e]), score});
                }
            }
            rank_copies(ranked_coordinates,
                        [](const CoordinateScore& item) { return item.first_label; });

            std::vector<CopyItem> top_k;
            top_k.reserve(static_cast<std::size_t>(k));
            for (const CoordinateScore& coordinate : ranked_coordinates) {
                const std::size_t remaining = static_cast<std::size_t>(
                    caps[coordinate.coordinate] - x[coordinate.coordinate]);
                const std::size_t take = std::min(
                    remaining, static_cast<std::size_t>(k) - top_k.size());
                for (std::size_t j = 0; j < take; ++j) {
                    top_k.push_back(CopyItem{
                        coordinate.first_label + j, coordinate.coordinate,
                        coordinate.score});
                }
                if (top_k.size() == static_cast<std::size_t>(k)) {
                    break;
                }
            }

            if (top_k.empty()) {
                continue;
            }
            std::uniform_int_distribution<int> draw(0, k - 1);
            const int selected_rank = draw(random);
            if (selected_rank < static_cast<int>(top_k.size())) {
                const CopyItem chosen = top_k[static_cast<std::size_t>(selected_rank)];
                oracle.commit(oracle_state, chosen.coordinate, 1,
                              extension[chosen.coordinate]);
                ++x[chosen.coordinate];
                ++version;
                current_value = extension[chosen.coordinate];
            }
        }
        return make_result("Lu-Yang-Gao", "distorted-random-greedy",
                           x, current_value, costs, oracle, seed);
    }

    const Real p = scaled_queries / static_cast<Real>(k);
    if (!(p > 0.0 && p < 1.0)) {
        throw std::domain_error("sampling branch parameter p is outside (0,1)");
    }
    const Real raw_sample_size = p * static_cast<Real>(copy_count);
    std::size_t sample_size = static_cast<std::size_t>(std::ceil(raw_sample_size));
    sample_size = std::min(sample_size, copy_count);
    if (sample_size == 0) {
        throw std::logic_error("sampling branch produced an empty sample");
    }
    const Real s = static_cast<Real>(k) * static_cast<Real>(sample_size) /
                   static_cast<Real>(copy_count);

    std::vector<std::size_t> copy_to_coordinate;
    copy_to_coordinate.reserve(copy_count);
    for (std::size_t e = 0; e < n; ++e) {
        for (int copy = 0; copy < caps[e]; ++copy) {
            copy_to_coordinate.push_back(e);
        }
    }
    std::vector<unsigned char> selected(copy_count, 0);
    std::vector<std::size_t> sample;
    sample.reserve(sample_size);
    std::unordered_set<std::size_t> sampled_labels;
    sampled_labels.reserve(sample_size * 2 + 1);
    struct SampleScore {
        std::size_t label;
        std::size_t coordinate;
        Real score;
    };
    std::vector<SampleScore> scored_sample;
    scored_sample.reserve(sample_size);

    for (int iteration = 0; iteration < k; ++iteration) {
        scored_sample.clear();
        uniform_sample_indices(copy_count, sample_size, random, sample,
                               sampled_labels);
        const Real weight = distorted_weight(k, iteration);
        for (std::size_t label : sample) {
            const std::size_t e = copy_to_coordinate[label];
            Real score = -costs[e];
            if (selected[label] == 0) {
                if (exact_version[e] != version) {
                    marginal[e] = next_marginal(oracle, oracle_state, x,
                                                current_value, e,
                                                QueryStage::Algorithm, &extension[e]);
                    exact_version[e] = version;
                }
                score = weight * marginal[e] - costs[e];
            }
            scored_sample.push_back(SampleScore{label, e, score});
        }
        rank_copies(scored_sample, [](const SampleScore& item) { return item.label; });

        std::uniform_real_distribution<Real> draw(
            std::numeric_limits<Real>::min(), s);
        const Real d = draw(random);
        std::size_t rank = static_cast<std::size_t>(std::ceil(d));
        rank = std::max<std::size_t>(1, std::min(rank, scored_sample.size()));
        const SampleScore chosen = scored_sample[rank - 1];
        if (chosen.score > 0.0 && selected[chosen.label] == 0 &&
            x[chosen.coordinate] < caps[chosen.coordinate]) {
            oracle.commit(oracle_state, chosen.coordinate, 1,
                          extension[chosen.coordinate]);
            selected[chosen.label] = 1;
            ++x[chosen.coordinate];
            ++version;
            current_value = extension[chosen.coordinate];
        }
    }
    return make_result("Lu-Yang-Gao", "distorted-random-sampling-greedy",
                       x, current_value, costs, oracle, seed);
}

}  // namespace drsm
