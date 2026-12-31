#include "drsm/oracle.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace drsm {

void QueryCounts::validate() const {
    if (requests != initialization + calibration + high + ordinary + algorithm + output ||
        requests != cache_hits + evaluations) {
        throw std::logic_error("value-oracle query accounting discrepancy");
    }
}

Real BenefitBackend::probe(const Allocation& base, std::size_t coordinate, int offset) {
    Allocation extension = base;
    extension.at(coordinate) += offset;
    return evaluate(extension);
}

void BenefitBackend::initialize_state(OracleStateId, const Allocation&, Real) {}

Real BenefitBackend::probe_state(OracleStateId, const Allocation& base,
                                 std::size_t coordinate, int offset) {
    return probe(base, coordinate, offset);
}

bool BenefitBackend::probe_state_current(OracleStateId, std::size_t, int,
                                         Real&) {
    return false;
}

void BenefitBackend::commit_state(OracleStateId, const Allocation&,
                                  std::size_t, int, Real) {}

bool BenefitBackend::commit_state_current(OracleStateId, std::size_t, int, Real) {
    return false;
}

void BenefitBackend::destroy_state(OracleStateId) noexcept {}

FunctionBackend::FunctionBackend(Function function) : function_(std::move(function)) {
    if (!function_) {
        throw std::invalid_argument("benefit callback must be callable");
    }
}

Real FunctionBackend::evaluate(const Allocation& x) { return function_(x); }

std::size_t ValueOracle::VectorHash::operator()(const Allocation& x) const noexcept {
    std::size_t hash = static_cast<std::size_t>(1469598103934665603ULL);
    for (int value : x) {
        const std::size_t item = std::hash<int>{}(value);
        hash ^= item + static_cast<std::size_t>(0x9e3779b97f4a7c15ULL) +
                (hash << 6U) + (hash >> 2U);
    }
    return hash;
}

std::size_t ValueOracle::ProbeKeyHash::operator()(const ProbeKey& key) const noexcept {
    std::size_t hash = std::hash<std::size_t>{}(key.coordinate);
    hash ^= std::hash<int>{}(key.offset) + static_cast<std::size_t>(0x9e3779b97f4a7c15ULL) +
            (hash << 6U) + (hash >> 2U);
    return hash;
}

ValueOracle::ValueOracle(std::vector<int> capacities, int budget,
                         BenefitBackend& backend, std::size_t cache_capacity)
    : budget_(budget), backend_(backend), cache_capacity_(cache_capacity) {
    if (budget < 0) {
        throw std::invalid_argument("budget must be nonnegative");
    }
    capacities_.reserve(capacities.size());
    long long total = 0;
    for (int capacity : capacities) {
        if (capacity < 0) {
            throw std::invalid_argument("capacities must be nonnegative");
        }
        const int effective = std::min(capacity, budget);
        capacities_.push_back(effective);
        total += effective;
    }
    budget_ = static_cast<int>(std::min<long long>(budget_, total));
}

ValueOracle::~ValueOracle() noexcept {
    for (const auto& state : states_) {
        backend_.destroy_state(state.first);
    }
}

void ValueOracle::validate_feasible(const Allocation& x) const {
    if (x.size() != capacities_.size()) {
        throw std::invalid_argument("allocation dimension does not match the oracle");
    }
    long long units = 0;
    for (std::size_t e = 0; e < x.size(); ++e) {
        if (x[e] < 0 || x[e] > capacities_[e]) {
            throw std::invalid_argument("allocation violates a coordinate capacity");
        }
        units += x[e];
    }
    if (units > budget_) {
        throw std::invalid_argument("allocation violates the total-unit budget");
    }
}

void ValueOracle::record_request(QueryStage stage) {
    ++counts_.requests;
    switch (stage) {
        case QueryStage::Initialization:
            ++counts_.initialization;
            break;
        case QueryStage::Calibration:
            ++counts_.calibration;
            break;
        case QueryStage::High:
            ++counts_.high;
            break;
        case QueryStage::Ordinary:
            ++counts_.ordinary;
            break;
        case QueryStage::Algorithm:
            ++counts_.algorithm;
            break;
        case QueryStage::Output:
            ++counts_.output;
            break;
    }
}

Real ValueOracle::cached_request(const Allocation& key, QueryStage stage,
                                 const std::function<Real()>& evaluate) {
    record_request(stage);
    const auto found = cache_.find(key);
    if (found != cache_.end()) {
        ++counts_.cache_hits;
        lru_.splice(lru_.begin(), lru_, found->second.lru_position);
        return found->second.value;
    }

    const Real result = evaluate();
    if (!std::isfinite(result) || result < 0.0) {
        throw std::domain_error("benefit backend returned a nonfinite or negative value");
    }
    ++counts_.evaluations;
    if (cache_capacity_ != 0) {
        lru_.push_front(key);
        cache_.emplace(key, CacheEntry{result, lru_.begin()});
        if (cache_.size() > cache_capacity_) {
            cache_.erase(lru_.back());
            lru_.pop_back();
        }
    }
    return result;
}

Real ValueOracle::value(const Allocation& x, QueryStage stage) {
    const auto start = std::chrono::steady_clock::now();
    validate_feasible(x);
    const Real result = cached_request(x, stage, [&] { return backend_.evaluate(x); });
    counts_.oracle_seconds += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start).count();
    return result;
}

Real ValueOracle::probe(const Allocation& base, std::size_t coordinate, int offset,
                        QueryStage stage) {
    const auto start = std::chrono::steady_clock::now();
    validate_feasible(base);
    if (coordinate >= capacities_.size() || offset < 0 ||
        offset > std::numeric_limits<int>::max() - base[coordinate]) {
        throw std::invalid_argument("invalid coordinate probe");
    }
    Allocation extension = base;
    extension[coordinate] += offset;
    validate_feasible(extension);
    const Real result = cached_request(extension, stage,
                                       [&] { return backend_.probe(base, coordinate, offset); });
    counts_.oracle_seconds += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start).count();
    return result;
}

OracleStateId ValueOracle::create_state(const Allocation& initial, Real known_value) {
    const auto start = std::chrono::steady_clock::now();
    validate_feasible(initial);
    if (!std::isfinite(known_value) || known_value < 0.0) {
        throw std::invalid_argument("initial state value must be finite and nonnegative");
    }
    if (next_state_id_ == 0) {
        throw std::overflow_error("oracle state identifier space exhausted");
    }
    const OracleStateId id = next_state_id_++;
    try {
        backend_.initialize_state(id, initial, known_value);
        StateRecord record;
        record.allocation = initial;
        record.value = known_value;
        record.used_units = std::accumulate(initial.begin(), initial.end(), 0LL);
        states_.emplace(id, std::move(record));
    } catch (...) {
        backend_.destroy_state(id);
        throw;
    }
    counts_.oracle_seconds += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start).count();
    return id;
}

Real ValueOracle::probe(OracleStateId state, std::size_t coordinate, int offset,
                        QueryStage stage) {
    const auto start = std::chrono::steady_clock::now();
    const auto found = states_.find(state);
    if (found == states_.end()) {
        throw std::invalid_argument("unknown oracle trajectory state");
    }
    StateRecord& current = found->second;
    if (coordinate >= capacities_.size() || offset < 0 ||
        offset > std::numeric_limits<int>::max() - current.allocation[coordinate] ||
        current.allocation[coordinate] + offset > capacities_[coordinate] ||
        current.used_units + offset > budget_) {
        throw std::invalid_argument("invalid current-state coordinate probe");
    }
    record_request(stage);
    if (offset == 0) {
        ++counts_.cache_hits;
        counts_.oracle_seconds += std::chrono::duration<double>(
            std::chrono::steady_clock::now() - start).count();
        return current.value;
    }

    const ProbeKey key{coordinate, offset};
    const auto cached = current.probe_cache.find(key);
    if (cached != current.probe_cache.end()) {
        ++counts_.cache_hits;
        current.probe_lru.splice(current.probe_lru.begin(), current.probe_lru,
                                 cached->second.lru_position);
        counts_.oracle_seconds += std::chrono::duration<double>(
            std::chrono::steady_clock::now() - start).count();
        return cached->second.value;
    }

    Real result = 0.0;
    if (!backend_.probe_state_current(state, coordinate, offset, result)) {
        result = backend_.probe_state(state, current.allocation, coordinate, offset);
    }
    if (!std::isfinite(result) || result < 0.0) {
        throw std::domain_error("benefit backend returned an invalid current-state probe");
    }
    ++counts_.evaluations;
    if (cache_capacity_ > 0) {
        current.probe_lru.push_front(key);
        current.probe_cache.emplace(
            key, StateProbeCacheEntry{result, current.probe_lru.begin()});
        if (current.probe_cache.size() > cache_capacity_) {
            const ProbeKey& oldest = current.probe_lru.back();
            current.probe_cache.erase(oldest);
            current.probe_lru.pop_back();
        }
    }
    counts_.oracle_seconds += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start).count();
    return result;
}

Real ValueOracle::probe(OracleStateId state, const Allocation& base,
                        std::size_t coordinate, int offset, QueryStage stage) {
    const auto found = states_.find(state);
    if (found == states_.end() || found->second.allocation != base) {
        throw std::invalid_argument("probe base does not match the oracle trajectory state");
    }
    return probe(state, coordinate, offset, stage);
}

void ValueOracle::commit(OracleStateId state, std::size_t coordinate, int offset,
                         std::optional<Real> new_value) {
    const auto start = std::chrono::steady_clock::now();
    const auto found = states_.find(state);
    if (found == states_.end()) {
        throw std::invalid_argument("unknown oracle trajectory state");
    }
    StateRecord& current = found->second;
    if (coordinate >= capacities_.size() || offset <= 0 ||
        offset > std::numeric_limits<int>::max() - current.allocation[coordinate] ||
        current.allocation[coordinate] + offset > capacities_[coordinate] ||
        current.used_units + offset > budget_ ||
        (new_value && (!std::isfinite(*new_value) || *new_value < 0.0))) {
        throw std::invalid_argument("invalid current-state committed update");
    }
    const Allocation& base = current.allocation;
    Real committed_value = 0.0;
    if (new_value.has_value()) {
        committed_value = *new_value;
    } else {
        if (!backend_.probe_state_current(state, coordinate, offset,
                                          committed_value)) {
            committed_value = backend_.probe_state(state, base, coordinate, offset);
        }
        ++counts_.maintenance_evaluations;
    }
    if (!std::isfinite(committed_value) || committed_value < 0.0) {
        throw std::domain_error("backend produced an invalid committed value");
    }
    if (!backend_.commit_state_current(state, coordinate, offset,
                                       committed_value)) {
        backend_.commit_state(state, base, coordinate, offset, committed_value);
    }
    current.allocation[coordinate] += offset;
    current.used_units += offset;
    current.value = committed_value;
    current.probe_cache.clear();
    current.probe_lru.clear();
    counts_.oracle_seconds += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start).count();
}

void ValueOracle::commit(OracleStateId state, const Allocation& base,
                         std::size_t coordinate, int offset,
                         std::optional<Real> new_value) {
    const auto found = states_.find(state);
    if (found == states_.end() || found->second.allocation != base) {
        throw std::invalid_argument("commit base does not match the oracle trajectory state");
    }
    commit(state, coordinate, offset, new_value);
}

QueryCounts ValueOracle::counts() const {
    counts_.validate();
    return counts_;
}

}  // namespace drsm
