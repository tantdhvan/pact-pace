#include "drsm/applications.hpp"
#include "summation.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace drsm {
namespace {

using Id = long long;

void validate_instance_parameters(int capacity, Real scale, Real lambda,
                                  const char* scale_name) {
    if (capacity < 0 || !std::isfinite(scale) || scale < 0.0 ||
        !std::isfinite(lambda) || lambda < 0.0) {
        throw std::invalid_argument(std::string("invalid capacity, ") + scale_name +
                                    ", or cost scale");
    }
}

std::vector<std::string> string_ids(const std::set<Id>& ids) {
    std::vector<std::string> result;
    result.reserve(ids.size());
    for (Id id : ids) {
        result.push_back(std::to_string(id));
    }
    return result;
}

std::map<Id, std::size_t> indexed_ids(const std::set<Id>& ids) {
    std::map<Id, std::size_t> result;
    std::size_t index = 0;
    for (Id id : ids) {
        result.emplace(id, index++);
    }
    return result;
}

Real exponential_activation(Real probability, int level) {
    if (level == 0 || probability == 0.0) {
        return 0.0;
    }
    if (level == 1 || probability == 1.0) {
        return probability;
    }
    return -std::expm1(static_cast<Real>(level) * std::log1p(-probability));
}

}  // namespace

RbaInstance load_filmtrust_rba(const std::string& ratings_path, int capacity,
                               Real gamma, Real lambda) {
    validate_instance_parameters(capacity, gamma, lambda, "probability scale");
    if (gamma > 1.0) {
        throw std::invalid_argument("FilmTrust gamma must lie in [0,1]");
    }
    std::ifstream input(ratings_path);
    if (!input) {
        throw std::runtime_error("cannot open FilmTrust ratings file: " + ratings_path);
    }

    std::map<std::pair<Id, Id>, Real> ratings;
    std::set<Id> users;
    std::set<Id> films;
    std::size_t raw_records = 0;
    Id user = 0;
    Id film = 0;
    Real rating = 0.0;
    while (input >> user >> film >> rating) {
        if (!std::isfinite(rating) || rating < 0.0) {
            throw std::runtime_error("FilmTrust contains an invalid rating");
        }
        ++raw_records;
        users.insert(user);
        films.insert(film);
        const auto key = std::make_pair(user, film);
        const auto found = ratings.find(key);
        if (found == ratings.end()) {
            ratings.emplace(key, rating);
        } else {
            found->second = std::max(found->second, rating);
        }
    }
    if (!input.eof()) {
        throw std::runtime_error("malformed record in FilmTrust ratings file");
    }
    if (ratings.empty()) {
        throw std::runtime_error("FilmTrust ratings file has no valid records");
    }
    Real max_rating = 0.0;
    for (const auto& item : ratings) {
        max_rating = std::max(max_rating, item.second);
    }
    if (max_rating <= 0.0) {
        throw std::runtime_error("FilmTrust maximum rating must be positive");
    }

    const auto user_index = indexed_ids(users);
    const auto film_index = indexed_ids(films);
    RbaInstance instance;
    instance.name = "FilmTrust";
    instance.source_ids = string_ids(users);
    instance.target_ids = string_ids(films);
    instance.capacities.assign(users.size(), capacity);
    instance.costs.assign(users.size(), 0.0);
    instance.gamma = gamma;
    instance.lambda = lambda;
    instance.raw_records = raw_records;
    instance.duplicate_pairs = raw_records - ratings.size();
    instance.probability_edges.reserve(ratings.size());
    for (const auto& item : ratings) {
        const std::size_t source = user_index.at(item.first.first);
        const std::size_t target = film_index.at(item.first.second);
        const Real probability = gamma * item.second / max_rating;
        instance.probability_edges.push_back(WeightedArc{source, target, probability});
        instance.costs[source] += lambda * probability;
    }
    return instance;
}

RbaInstance load_nips_rba(const std::string& konect_path, int capacity,
                          Real gamma, Real lambda) {
    validate_instance_parameters(capacity, gamma, lambda, "probability scale");
    if (gamma > 1.0) {
        throw std::invalid_argument("NIPS gamma must lie in [0,1]");
    }
    std::ifstream input(konect_path);
    if (!input) {
        throw std::runtime_error("cannot open KONECT NIPS file: " + konect_path);
    }

    std::map<std::pair<Id, Id>, long long> multiplicities;
    std::set<Id> documents;
    std::set<Id> words;
    std::size_t raw_records = 0;
    std::string line;
    while (std::getline(input, line)) {
        if (line.empty() || line[0] == '%') {
            continue;
        }
        std::istringstream row(line);
        Id document = 0;
        Id word = 0;
        long long count = 1;
        if (!(row >> document >> word)) {
            throw std::runtime_error("malformed KONECT NIPS edge record");
        }
        if (row >> count) {
            if (count <= 0) {
                throw std::runtime_error("NIPS word multiplicities must be positive");
            }
        }
        ++raw_records;
        documents.insert(document);
        words.insert(word);
        multiplicities[std::make_pair(document, word)] += count;
    }
    if (!input.eof()) {
        throw std::runtime_error("error reading KONECT NIPS file");
    }
    if (documents.empty() || words.empty()) {
        throw std::runtime_error("KONECT NIPS file has no bipartite edges");
    }

    const auto document_index = indexed_ids(documents);
    const auto word_index = indexed_ids(words);
    std::vector<long long> document_totals(documents.size(), 0);
    for (const auto& item : multiplicities) {
        document_totals[document_index.at(item.first.first)] += item.second;
    }

    RbaInstance instance;
    instance.name = "NIPS";
    instance.source_ids = string_ids(documents);
    instance.target_ids = string_ids(words);
    instance.capacities.assign(documents.size(), capacity);
    instance.costs.assign(documents.size(), 0.0);
    instance.gamma = gamma;
    instance.lambda = lambda;
    instance.raw_records = raw_records;
    instance.duplicate_pairs = raw_records - multiplicities.size();
    instance.probability_edges.reserve(multiplicities.size());
    for (const auto& item : multiplicities) {
        const std::size_t source = document_index.at(item.first.first);
        const std::size_t target = word_index.at(item.first.second);
        const long long total = document_totals[source];
        const Real probability = total == 0
                                     ? 0.0
                                     : gamma * static_cast<Real>(item.second) /
                                           static_cast<Real>(total);
        instance.probability_edges.push_back(WeightedArc{source, target, probability});
        instance.costs[source] += lambda * probability;
    }
    return instance;
}

RrmInstance load_snap_rrm(const std::string& edge_path, std::string name,
                          int physical_level, int feasible_capacity,
                          Real kappa, Real lambda) {
    validate_instance_parameters(feasible_capacity, kappa, lambda, "activation scale");
    if (physical_level <= 0 || feasible_capacity > physical_level) {
        throw std::invalid_argument("RRM requires 0 <= cap <= positive physical level");
    }
    std::ifstream input(edge_path);
    if (!input) {
        throw std::runtime_error("cannot open SNAP edge file: " + edge_path);
    }

    std::set<Id> nodes;
    std::set<std::pair<Id, Id>> undirected_edges;
    std::size_t raw_records = 0;
    std::size_t self_loops = 0;
    std::string line;
    while (std::getline(input, line)) {
        const auto first = line.find_first_not_of(" \t\r\n");
        if (first == std::string::npos || line[first] == '#' || line[first] == '%') {
            continue;
        }
        std::istringstream row(line.substr(first));
        Id left = 0;
        Id right = 0;
        if (!(row >> left >> right)) {
            throw std::runtime_error("malformed SNAP graph edge record");
        }
        ++raw_records;
        nodes.insert(left);
        nodes.insert(right);
        if (left == right) {
            ++self_loops;
            continue;
        }
        if (right < left) {
            std::swap(left, right);
        }
        undirected_edges.emplace(left, right);
    }
    if (!input.eof()) {
        throw std::runtime_error("error reading SNAP graph file");
    }
    if (nodes.empty()) {
        throw std::runtime_error("SNAP graph file has no nodes");
    }

    const auto node_index = indexed_ids(nodes);
    RrmInstance instance;
    instance.name = std::move(name);
    instance.node_ids = string_ids(nodes);
    instance.physical_levels.assign(nodes.size(), physical_level);
    instance.capacities.assign(nodes.size(), feasible_capacity);
    instance.activation_probabilities.assign(nodes.size(),
                                              -std::expm1(-kappa / physical_level));
    instance.costs.assign(nodes.size(), 0.0);
    instance.kappa = kappa;
    instance.lambda = lambda;
    instance.raw_records = raw_records;
    instance.self_loops_removed = self_loops;
    instance.unique_undirected_edges = undirected_edges.size();
    instance.duplicate_or_reverse_records_removed =
        raw_records - self_loops - undirected_edges.size();
    instance.arcs.reserve(2 * undirected_edges.size());
    for (const auto& edge : undirected_edges) {
        const std::size_t left = node_index.at(edge.first);
        const std::size_t right = node_index.at(edge.second);
        instance.arcs.push_back(WeightedArc{left, right, 1.0});
        instance.arcs.push_back(WeightedArc{right, left, 1.0});
        instance.costs[left] += lambda * instance.activation_probabilities[left];
        instance.costs[right] += lambda * instance.activation_probabilities[right];
    }
    return instance;
}

RbaBackend::RbaBackend(std::size_t source_count, std::size_t target_count,
                       const std::vector<WeightedArc>& probability_edges)
    : source_count_(source_count), target_count_(target_count),
      outgoing_(source_count) {
    for (const WeightedArc& edge : probability_edges) {
        if (edge.from >= source_count_ || edge.to >= target_count_ ||
            !std::isfinite(edge.weight) || edge.weight < 0.0 || edge.weight > 1.0) {
            throw std::invalid_argument("invalid RBA probability edge");
        }
        outgoing_[edge.from].push_back(Edge{edge.to, edge.weight});
    }
}

Real RbaBackend::failure_power(Real probability, int exponent) {
    if (exponent == 0 || probability == 0.0) {
        return 1.0;
    }
    if (exponent == 1 || probability == 1.0) {
        return 1.0 - probability;
    }
    return std::exp(static_cast<Real>(exponent) * std::log1p(-probability));
}

Real RbaBackend::evaluate(const Allocation& x) {
    if (x.size() != source_count_ ||
        std::any_of(x.begin(), x.end(), [](int value) { return value < 0; })) {
        throw std::invalid_argument("invalid RBA allocation passed to full evaluator");
    }
    // Accumulate reach directly to avoid subtracting a near-one product.
    std::vector<Real> reached(target_count_, 0.0);
    for (std::size_t source = 0; source < source_count_; ++source) {
        if (x[source] == 0) {
            continue;
        }
        for (const Edge& edge : outgoing_[source]) {
            Real& probability = reached[edge.target];
            probability += (1.0 - probability) *
                           exponential_activation(edge.probability, x[source]);
        }
    }
    CompensatedSum total;
    for (Real probability : reached) {
        total.add(probability);
    }
    return total.value;
}

void RbaBackend::initialize_state(OracleStateId state, const Allocation& x, Real value) {
    if (x.size() != source_count_ ||
        std::any_of(x.begin(), x.end(), [](int level) { return level < 0; })) {
        throw std::invalid_argument("invalid initial RBA state");
    }
    State initial{x, std::vector<Real>(target_count_, 1.0), value};
    for (std::size_t source = 0; source < source_count_; ++source) {
        for (const Edge& edge : outgoing_[source]) {
            initial.residual[edge.target] *= failure_power(edge.probability, x[source]);
        }
    }
    states_.emplace(state, std::move(initial));
}

Real RbaBackend::probe_state(OracleStateId state, const Allocation& base,
                             std::size_t coordinate, int offset) {
    const auto found = states_.find(state);
    if (found == states_.end() || found->second.allocation != base ||
        coordinate >= source_count_) {
        throw std::invalid_argument("invalid RBA trajectory probe");
    }
    Real result = 0.0;
    if (!probe_state_current(state, coordinate, offset, result)) {
        throw std::invalid_argument("invalid RBA trajectory probe");
    }
    return result;
}

bool RbaBackend::probe_state_current(OracleStateId state,
                                     std::size_t coordinate, int offset,
                                     Real& result) {
    const auto found = states_.find(state);
    if (found == states_.end() || coordinate >= source_count_ || offset < 0 ||
        offset > std::numeric_limits<int>::max() -
                     found->second.allocation[coordinate]) {
        throw std::invalid_argument("invalid RBA current-state probe");
    }
    result = found->second.value;
    if (offset == 0) {
        return true;
    }
    CompensatedSum gain;
    for (const Edge& edge : outgoing_[coordinate]) {
        gain.add(found->second.residual[edge.target] *
                 exponential_activation(edge.probability, offset));
    }
    result += gain.value;
    return true;
}

void RbaBackend::commit_state(OracleStateId state, const Allocation& base,
                              std::size_t coordinate, int offset, Real new_value) {
    const auto found = states_.find(state);
    if (found == states_.end() || found->second.allocation != base ||
        coordinate >= source_count_ || offset <= 0) {
        throw std::invalid_argument("invalid RBA trajectory commit");
    }
    if (!commit_state_current(state, coordinate, offset, new_value)) {
        throw std::invalid_argument("invalid RBA trajectory commit");
    }
}

bool RbaBackend::commit_state_current(OracleStateId state,
                                      std::size_t coordinate, int offset,
                                      Real new_value) {
    const auto found = states_.find(state);
    if (found == states_.end() || coordinate >= source_count_ || offset <= 0 ||
        offset > std::numeric_limits<int>::max() -
                     found->second.allocation[coordinate]) {
        throw std::invalid_argument("invalid RBA current-state commit");
    }
    State& current = found->second;
    for (const Edge& edge : outgoing_[coordinate]) {
        current.residual[edge.target] *= failure_power(edge.probability, offset);
    }
    current.allocation[coordinate] += offset;
    current.value = new_value;
    return true;
}

void RbaBackend::destroy_state(OracleStateId state) noexcept { states_.erase(state); }

RrmBackend::RrmBackend(std::vector<int> physical_levels,
                       std::vector<Real> activation_probabilities,
                       const std::vector<WeightedArc>& arcs)
    : physical_levels_(std::move(physical_levels)),
      activation_probabilities_(std::move(activation_probabilities)),
      outgoing_(physical_levels_.size()), incoming_(physical_levels_.size()) {
    if (activation_probabilities_.size() != physical_levels_.size()) {
        throw std::invalid_argument("RRM levels and activation probabilities differ in size");
    }
    for (std::size_t e = 0; e < physical_levels_.size(); ++e) {
        if (physical_levels_[e] <= 0 || !std::isfinite(activation_probabilities_[e]) ||
            activation_probabilities_[e] < 0.0 || activation_probabilities_[e] > 1.0) {
            throw std::invalid_argument("invalid RRM physical level or activation probability");
        }
    }
    for (const WeightedArc& arc : arcs) {
        if (arc.from >= physical_levels_.size() || arc.to >= physical_levels_.size() ||
            arc.from == arc.to || !std::isfinite(arc.weight) || arc.weight < 0.0) {
            throw std::invalid_argument("invalid RRM arc or self-loop");
        }
        outgoing_[arc.from].push_back(Arc{arc.to, arc.weight});
        incoming_[arc.to].push_back(Arc{arc.from, arc.weight});
    }
}

Real RrmBackend::activation_at(std::size_t coordinate, int level) const {
    return exponential_activation(activation_probabilities_.at(coordinate), level);
}

void RrmBackend::validate_vector(const Allocation& x) const {
    if (x.size() != physical_levels_.size()) {
        throw std::invalid_argument("RRM allocation dimension mismatch");
    }
    for (std::size_t e = 0; e < x.size(); ++e) {
        if (x[e] < 0 || x[e] > physical_levels_[e]) {
            throw std::invalid_argument("RRM allocation exceeds a physical level");
        }
    }
}

Real RrmBackend::evaluate(const Allocation& x) {
    validate_vector(x);
    CompensatedSum total;
    for (std::size_t e = 0; e < outgoing_.size(); ++e) {
        const Real activation = activation_at(e, x[e]);
        for (const Arc& arc : outgoing_[e]) {
            const Real availability = 1.0 -
                static_cast<Real>(x[arc.node]) / physical_levels_[arc.node];
            total.add(arc.weight * activation * availability);
        }
    }
    if (!std::isfinite(total.value)) {
        throw std::overflow_error("nonfinite RRM benefit");
    }
    return total.value;
}

void RrmBackend::initialize_state(OracleStateId state, const Allocation& x, Real value) {
    validate_vector(x);
    State initial;
    initial.allocation = x;
    initial.activation.resize(x.size());
    initial.availability.resize(x.size());
    initial.incoming_activation.assign(x.size(), 0.0);
    initial.outgoing_availability.assign(x.size(), 0.0);
    initial.value = value;
    for (std::size_t e = 0; e < x.size(); ++e) {
        initial.activation[e] = activation_at(e, x[e]);
        initial.availability[e] = 1.0 -
            static_cast<Real>(x[e]) / physical_levels_[e];
    }
    for (std::size_t e = 0; e < x.size(); ++e) {
        for (const Arc& arc : outgoing_[e]) {
            initial.outgoing_availability[e] +=
                arc.weight * initial.availability[arc.node];
            initial.incoming_activation[arc.node] +=
                arc.weight * initial.activation[e];
        }
    }
    states_.emplace(state, std::move(initial));
}

Real RrmBackend::probe_state(OracleStateId state, const Allocation& base,
                             std::size_t coordinate, int offset) {
    const auto found = states_.find(state);
    if (found == states_.end() || found->second.allocation != base ||
        coordinate >= physical_levels_.size()) {
        throw std::invalid_argument("invalid RRM trajectory probe");
    }
    Real result = 0.0;
    if (!probe_state_current(state, coordinate, offset, result)) {
        throw std::invalid_argument("invalid RRM trajectory probe");
    }
    return result;
}

// Probe and commit must use the same addition order. Carry the rounding
// correction across accepted steps, never across speculative probes.
RrmBackend::Update RrmBackend::project(const State& current,
                                       std::size_t coordinate, int offset) const {
    const int next_level = current.allocation[coordinate] + offset;
    const Real delta_activation =
        activation_at(coordinate, next_level) - current.activation[coordinate];
    const Real delta_availability =
        -static_cast<Real>(offset) / physical_levels_[coordinate];
    const Real gain = delta_activation * current.outgoing_availability[coordinate] +
                      delta_availability * current.incoming_activation[coordinate];
    CompensatedSum total{current.value, current.correction};
    if (gain != 0.0) {
        total.add(gain);
    }
    return {delta_activation, delta_availability, total.value, total.correction};
}

bool RrmBackend::probe_state_current(OracleStateId state,
                                     std::size_t coordinate, int offset,
                                     Real& result) {
    const auto found = states_.find(state);
    if (found == states_.end() || coordinate >= physical_levels_.size() ||
        offset < 0 ||
        offset > physical_levels_[coordinate] -
                     found->second.allocation[coordinate]) {
        throw std::invalid_argument("invalid RRM current-state probe");
    }
    if (offset == 0) {
        result = found->second.value;
        return true;
    }
    const State& current = found->second;
    result = project(current, coordinate, offset).value;
    // At saturation a nonnegative value can round below zero after many
    // incremental updates. Re-evaluate this same allocation in binary64.
    if (result < 0.0 && std::isfinite(result)) {
        result = BenefitBackend::probe(current.allocation, coordinate, offset);
    }
    return true;
}

void RrmBackend::commit_state(OracleStateId state, const Allocation& base,
                              std::size_t coordinate, int offset, Real new_value) {
    const auto found = states_.find(state);
    if (found == states_.end() || found->second.allocation != base ||
        coordinate >= physical_levels_.size() || offset <= 0 ||
        base[coordinate] + offset > physical_levels_[coordinate]) {
        throw std::invalid_argument("invalid RRM trajectory commit");
    }
    if (!commit_state_current(state, coordinate, offset, new_value)) {
        throw std::invalid_argument("invalid RRM trajectory commit");
    }
}

bool RrmBackend::commit_state_current(OracleStateId state,
                                      std::size_t coordinate, int offset,
                                      Real new_value) {
    const auto found = states_.find(state);
    if (found == states_.end() || coordinate >= physical_levels_.size() ||
        offset <= 0 ||
        offset > physical_levels_[coordinate] -
                     found->second.allocation[coordinate]) {
        throw std::invalid_argument("invalid RRM current-state commit");
    }
    State& current = found->second;
    const Update update = project(current, coordinate, offset);
    // Accept the rounding correction only for the projected value. The caller
    // may instead have supplied an independently computed value on commit.
    current.correction = (new_value == update.value) ? update.correction : 0.0;
    for (const Arc& arc : outgoing_[coordinate]) {
        current.incoming_activation[arc.node] += arc.weight * update.delta_activation;
    }
    for (const Arc& arc : incoming_[coordinate]) {
        current.outgoing_availability[arc.node] += arc.weight * update.delta_availability;
    }
    current.activation[coordinate] += update.delta_activation;
    current.availability[coordinate] += update.delta_availability;
    current.allocation[coordinate] += offset;
    current.value = new_value;
    return true;
}

void RrmBackend::destroy_state(OracleStateId state) noexcept { states_.erase(state); }

}  // namespace drsm
