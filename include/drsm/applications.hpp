#pragma once

#include "drsm/oracle.hpp"

#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

namespace drsm {

struct WeightedArc {
    std::size_t from;
    std::size_t to;
    Real weight;
};

struct RbaInstance {
    std::string name;
    std::vector<std::string> source_ids;
    std::vector<std::string> target_ids;
    std::vector<WeightedArc> probability_edges;
    std::vector<int> capacities;
    std::vector<Real> costs;
    Real gamma = 1.0;
    Real lambda = 0.2;
    std::size_t raw_records = 0;
    std::size_t duplicate_pairs = 0;
};

struct RrmInstance {
    std::string name;
    std::vector<std::string> node_ids;
    std::vector<WeightedArc> arcs;
    std::vector<int> physical_levels;
    std::vector<int> capacities;
    std::vector<Real> activation_probabilities;
    std::vector<Real> costs;
    Real kappa = 1.0;
    Real lambda = 0.2;
    std::size_t raw_records = 0;
    std::size_t self_loops_removed = 0;
    std::size_t duplicate_or_reverse_records_removed = 0;
    std::size_t unique_undirected_edges = 0;
};

RbaInstance load_filmtrust_rba(const std::string& ratings_path, int capacity,
                               Real gamma, Real lambda);
RbaInstance load_nips_rba(const std::string& konect_path, int capacity,
                          Real gamma, Real lambda);
RrmInstance load_snap_rrm(const std::string& edge_path, std::string name,
                          int physical_level, int feasible_capacity,
                          Real kappa, Real lambda);

class RbaBackend final : public BenefitBackend {
public:
    RbaBackend(std::size_t source_count, std::size_t target_count,
               const std::vector<WeightedArc>& probability_edges);

    Real evaluate(const Allocation& x) override;
    void initialize_state(OracleStateId state, const Allocation& x,
                          Real value) override;
    Real probe_state(OracleStateId state, const Allocation& base,
                     std::size_t coordinate, int offset) override;
    bool probe_state_current(OracleStateId state, std::size_t coordinate,
                             int offset, Real& result) override;
    void commit_state(OracleStateId state, const Allocation& base,
                      std::size_t coordinate, int offset, Real new_value) override;
    bool commit_state_current(OracleStateId state, std::size_t coordinate,
                              int offset, Real new_value) override;
    void destroy_state(OracleStateId state) noexcept override;

private:
    struct Edge {
        std::size_t target;
        Real probability;
    };
    struct State {
        Allocation allocation;
        std::vector<Real> residual;
        Real value;
    };

    static Real failure_power(Real probability, int exponent);
    std::size_t source_count_;
    std::size_t target_count_;
    std::vector<std::vector<Edge>> outgoing_;
    std::unordered_map<OracleStateId, State> states_;
};

class RrmBackend final : public BenefitBackend {
public:
    RrmBackend(std::vector<int> physical_levels,
               std::vector<Real> activation_probabilities,
               const std::vector<WeightedArc>& arcs);

    Real evaluate(const Allocation& x) override;
    void initialize_state(OracleStateId state, const Allocation& x,
                          Real value) override;
    Real probe_state(OracleStateId state, const Allocation& base,
                     std::size_t coordinate, int offset) override;
    bool probe_state_current(OracleStateId state, std::size_t coordinate,
                             int offset, Real& result) override;
    void commit_state(OracleStateId state, const Allocation& base,
                      std::size_t coordinate, int offset, Real new_value) override;
    bool commit_state_current(OracleStateId state, std::size_t coordinate,
                              int offset, Real new_value) override;
    void destroy_state(OracleStateId state) noexcept override;

private:
    struct Arc {
        std::size_t node;
        Real weight;
    };
    struct State {
        Allocation allocation;
        std::vector<Real> activation;
        std::vector<Real> availability;
        std::vector<Real> incoming_activation;
        std::vector<Real> outgoing_availability;
        Real value;
        Real correction = 0.0;
    };

    struct Update {
        Real delta_activation;
        Real delta_availability;
        Real value;
        Real correction;
    };

    Update project(const State& current, std::size_t coordinate, int offset) const;
    Real activation_at(std::size_t coordinate, int level) const;
    void validate_vector(const Allocation& x) const;

    std::vector<int> physical_levels_;
    std::vector<Real> activation_probabilities_;
    std::vector<std::vector<Arc>> outgoing_;
    std::vector<std::vector<Arc>> incoming_;
    std::unordered_map<OracleStateId, State> states_;
};

}  // namespace drsm
