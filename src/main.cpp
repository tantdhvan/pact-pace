#include "drsm/applications.hpp"
#include "drsm/baselines.hpp"
#include "drsm/proposed.hpp"
#include "summation.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using namespace drsm;
namespace fs = std::filesystem;

namespace {
const char* usage =
    "pact_pace --dataset FilmTrust|NIPS|Facebook|AstroPh --algorithm PACE|PACT|DG|CSG|USG|LYG "
    "--budget B [--data-root data] [--capacity N] [--epsilon E] [--price R] "
    "[--ranking binary64] [--seed S] [--delta D]";

struct Options {
    std::map<std::string, std::string> values;
    Options(int argc, char** argv) {
        const std::set<std::string> valid{"--data-root", "--dataset", "--budget", "--capacity",
            "--algorithm", "--epsilon", "--price", "--delta", "--seed", "--ranking"};
        if (argc % 2 != 1) throw std::invalid_argument(usage);
        for (int i = 1; i < argc; i += 2) {
            if (!valid.count(argv[i]) || !values.emplace(argv[i], argv[i+1]).second)
                throw std::invalid_argument("unknown or repeated option: " + std::string(argv[i]));
        }
    }
    std::string get(const std::string& key, const std::string& fallback) const {
        auto p = values.find(key);
        return p == values.end() ? fallback : p->second;
    }
    int integer(const std::string& key, int fallback) const {
        const auto s = get(key, std::to_string(fallback));
        std::size_t end;
        const int value = std::stoi(s, &end);
        if (end != s.size() || value < 0) throw std::invalid_argument("invalid " + key);
        return value;
    }
    double real(const std::string& key, double fallback) const {
        if (!values.count(key)) return fallback;
        const auto& s = values.at(key);
        std::size_t end;
        const double value = std::stod(s, &end);
        if (end != s.size() || !std::isfinite(value) || value <= 0)
            throw std::invalid_argument("expected a positive finite number for " + key);
        return value;
    }
};

void execute(const Options& opt) {
    const fs::path root(opt.get("--data-root", "data"));
    const auto dataset = opt.get("--dataset", "");
    const auto method = opt.get("--algorithm", "");
    const auto ranking = opt.get("--ranking", "binary64");
    const auto budget = opt.integer("--budget", -1);
    const bool rba = dataset == "FilmTrust" || dataset == "NIPS";
    const bool rrm = dataset == "Facebook" || dataset == "AstroPh";
    const int u = opt.integer("--capacity", rba ? 30 : 10);
    if (u > std::numeric_limits<int>::max() / (rba ? 1508 : 18772))
        throw std::invalid_argument("total capacity exceeds the integer index range");
    const double price = opt.real("--price", 0.2);
    const double epsilon = opt.real("--epsilon", rba ? 0.4 : 0.1);
    const double delta = opt.real("--delta", 2.0 / 9);
    const auto seed = opt.integer("--seed", 1);
    const bool greedy = method == "DG" || method == "CSG";
    if ((!rba && !rrm) || !u || (!rba && u > 10) ||
        (rba && !greedy && method != "PACE") ||
        (rrm && method != "PACT" && method != "USG" && method != "LYG"))
        throw std::invalid_argument(usage);
    if (ranking != "binary64")
        throw std::invalid_argument("only --ranking binary64 is supported");

    std::unique_ptr<BenefitBackend> backend;
    std::vector<int> caps;
    std::vector<Real> costs;
    if (rba) {
        auto data = dataset == "FilmTrust"
            ? load_filmtrust_rba((root/"raw"/"filmtrust-ratings.txt").string(), u, 1.0, price)
            : load_nips_rba((root/"processed"/"out.bag-nips").string(), u, 1.0, price);
        caps = data.capacities;
        costs = data.costs;
        backend = std::make_unique<RbaBackend>(data.source_ids.size(), data.target_ids.size(),
                                               data.probability_edges);
    } else {
        const auto path = root/"processed"/(dataset == "Facebook" ? "facebook_combined.txt"
                                                                   : "ca-AstroPh.txt");
        auto data = load_snap_rrm(path.string(), dataset, 10, u, 1.0, price);
        caps = data.capacities;
        costs = data.costs;
        backend = std::make_unique<RrmBackend>(data.physical_levels, data.activation_probabilities,
                                               data.arcs);
    }

    ValueOracle oracle(caps, budget, *backend, 256);
    const auto start = std::chrono::steady_clock::now();
    SolveResult result;
    if (method == "PACE") result = pace(oracle, costs, epsilon).result;
    else if (method == "PACT") result = pact(oracle, costs, epsilon).result;
    else if (method == "DG") result = distorted_greedy(oracle, costs);
    else if (method == "CSG") result = cost_scaled_greedy(oracle, costs);
    else if (method == "USG") result = unit_step_simultaneous_greedy(oracle, costs);
    else {
        const auto answer = lu_yang_gao(oracle, costs, delta, seed);
        if (!answer) throw std::invalid_argument("LYG requires K >= 2");
        result = *answer;
    }
    const double elapsed = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start).count();

    // Re-evaluation is deliberately outside the solve timer and oracle counters.
    const auto& x = result.allocation;
    const auto& q = result.queries;
    q.validate();
    if (x.size() != caps.size()) throw std::runtime_error("wrong allocation dimension");
    long long used = 0;
    CompensatedSum total_cost;
    for (std::size_t e = 0; e < x.size(); ++e) {
        if (x[e] < 0 || x[e] > caps[e]) throw std::runtime_error("infeasible coordinate");
        used += x[e];
        if (x[e]) total_cost.add(costs.at(e) * x[e]);
    }
    if (used > budget) throw std::runtime_error("allocation exceeds budget");
    const Real cost = total_cost.value;
    const Real benefit = backend->evaluate(x);
    const Real profit = benefit - cost;
    // Tolerance only for the audit of accumulated roundoff, never for ranking.
    const auto check = [](Real actual, Real recomputed, const char* field) {
        if (!std::isfinite(actual) || !std::isfinite(recomputed) ||
            std::abs(actual - recomputed) > 5e-8)
            throw std::runtime_error(std::string("binary64 verification failed for ") + field);
    };
    check(result.benefit, benefit, "benefit");
    check(result.cost, cost, "cost");
    check(result.profit, profit, "profit");
    std::cout << "dataset,algorithm,ranking,budget,capacity,price,epsilon,delta,seed,benefit,cost,profit,"
                 "benefit_check,cost_check,profit_check,used_units,Q_req,Q_init,Q_cal,Q_high,"
                 "Q_ord,Q_algorithm,Q_out,Q_hit,Q_eval,solve_seconds,oracle_seconds,allocation\n"
              << std::setprecision(std::numeric_limits<Real>::max_digits10)
              << dataset << ',' << method << ',' << ranking << ',' << budget << ','
              << u << ',' << price << ',';
    if (method == "PACE" || method == "PACT") std::cout << epsilon;
    std::cout << ',';
    if (method == "LYG") std::cout << delta;
    std::cout << ',';
    if (method == "LYG") std::cout << seed;
    std::cout << ',' << result.benefit << ',' << result.cost << ','
              << result.profit << ',' << benefit << ',' << cost << ',' << profit << ',' << used
              << ',' << q.requests << ',' << q.initialization << ',' << q.calibration << ','
              << q.high << ',' << q.ordinary << ',' << q.algorithm << ',' << q.output << ','
              << q.cache_hits << ',' << q.evaluations << ',' << elapsed << ',' << q.oracle_seconds
              << ',';
    for (std::size_t i = 0; i < x.size(); ++i) std::cout << (i ? ";" : "") << x[i];
    std::cout << '\n';
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--help") {
        std::cout << usage << '\n';
        return 0;
    }
    try {
        execute(Options(argc, argv));
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
