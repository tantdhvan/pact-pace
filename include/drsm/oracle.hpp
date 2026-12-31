#pragma once

#include <cfloat>
#include <cstddef>
#include <cstdint>
#include <chrono>
#include <functional>
#include <limits>
#include <list>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace drsm {

using Real = double;
static_assert(std::numeric_limits<Real>::is_iec559 &&
              std::numeric_limits<Real>::digits == 53 &&
              std::numeric_limits<Real>::max_exponent == 1024 &&
              sizeof(Real) == 8 && FLT_EVAL_METHOD == 0,
              "Build for IEEE 754 binary64 without excess precision.");
using Allocation = std::vector<int>;
using OracleStateId = std::uint64_t;

enum class QueryStage {
    Initialization,
    Calibration,
    High,
    Ordinary,
    Algorithm,
    Output
};

struct QueryCounts {
    std::uint64_t requests = 0;
    std::uint64_t initialization = 0;
    std::uint64_t calibration = 0;
    std::uint64_t high = 0;
    std::uint64_t ordinary = 0;
    std::uint64_t algorithm = 0;
    std::uint64_t output = 0;
    std::uint64_t cache_hits = 0;
    std::uint64_t evaluations = 0;
    std::uint64_t maintenance_evaluations = 0;
    double oracle_seconds = 0.0;

    void validate() const;
};

// Application backends may override the state hooks to maintain independent
// incremental state for each trajectory. The default implementation uses a
// full-vector evaluation and no-op commit hooks.
class BenefitBackend {
public:
    virtual ~BenefitBackend() = default;
    virtual Real evaluate(const Allocation& x) = 0;
    virtual Real probe(const Allocation& base, std::size_t coordinate, int offset);
    virtual void initialize_state(OracleStateId state, const Allocation& x, Real value);
    virtual Real probe_state(OracleStateId state, const Allocation& base,
                             std::size_t coordinate, int offset);
    virtual bool probe_state_current(OracleStateId state,
                                     std::size_t coordinate, int offset,
                                     Real& result);
    virtual void commit_state(OracleStateId state, const Allocation& base,
                              std::size_t coordinate, int offset, Real new_value);
    virtual bool commit_state_current(OracleStateId state,
                                      std::size_t coordinate, int offset,
                                      Real new_value);
    virtual void destroy_state(OracleStateId state) noexcept;
};

class FunctionBackend final : public BenefitBackend {
public:
    using Function = std::function<Real(const Allocation&)>;

    explicit FunctionBackend(Function function);
    Real evaluate(const Allocation& x) override;

private:
    Function function_;
};

// One instance is used for one solver execution. All algorithms submit value
// requests through this interface, so cache hits remain logical requests.
class ValueOracle {
public:
    ValueOracle(std::vector<int> capacities, int budget, BenefitBackend& backend,
                std::size_t cache_capacity = 256);
    ~ValueOracle() noexcept;
    ValueOracle(const ValueOracle&) = delete;
    ValueOracle& operator=(const ValueOracle&) = delete;
    ValueOracle(ValueOracle&&) = delete;
    ValueOracle& operator=(ValueOracle&&) = delete;

    const std::vector<int>& capacities() const noexcept { return capacities_; }
    int budget() const noexcept { return budget_; }

    Real value(const Allocation& x, QueryStage stage = QueryStage::Algorithm);
    Real probe(const Allocation& base, std::size_t coordinate, int offset,
               QueryStage stage = QueryStage::Algorithm);
    OracleStateId create_state(const Allocation& initial, Real known_value);
    Real probe(OracleStateId state, std::size_t coordinate, int offset,
               QueryStage stage = QueryStage::Algorithm);
    Real probe(OracleStateId state, const Allocation& base, std::size_t coordinate,
               int offset, QueryStage stage = QueryStage::Algorithm);
    void commit(OracleStateId state, std::size_t coordinate, int offset,
                std::optional<Real> new_value = std::nullopt);
    void commit(OracleStateId state, const Allocation& base, std::size_t coordinate,
                int offset, std::optional<Real> new_value = std::nullopt);

    QueryCounts counts() const;

private:
    struct VectorHash {
        std::size_t operator()(const Allocation& x) const noexcept;
    };

    struct CacheEntry {
        Real value;
        std::list<Allocation>::iterator lru_position;
    };

    struct ProbeKey {
        std::size_t coordinate;
        int offset;
        bool operator==(const ProbeKey& other) const noexcept {
            return coordinate == other.coordinate && offset == other.offset;
        }
    };

    struct ProbeKeyHash {
        std::size_t operator()(const ProbeKey& key) const noexcept;
    };

    struct StateProbeCacheEntry {
        Real value;
        std::list<ProbeKey>::iterator lru_position;
    };

    struct StateRecord {
        Allocation allocation;
        Real value;
        long long used_units = 0;
        std::list<ProbeKey> probe_lru;
        std::unordered_map<ProbeKey, StateProbeCacheEntry, ProbeKeyHash> probe_cache;
    };

    void validate_feasible(const Allocation& x) const;
    void record_request(QueryStage stage);
    Real cached_request(const Allocation& key, QueryStage stage,
                        const std::function<Real()>& evaluate);

    std::vector<int> capacities_;
    int budget_;
    BenefitBackend& backend_;
    std::size_t cache_capacity_;
    std::list<Allocation> lru_;
    std::unordered_map<Allocation, CacheEntry, VectorHash> cache_;
    std::unordered_map<OracleStateId, StateRecord> states_;
    OracleStateId next_state_id_ = 1;
    QueryCounts counts_;
};

}  // namespace drsm
