#include "drsm/applications.hpp"
#include "drsm/baselines.hpp"
#include "drsm/proposed.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using drsm::Allocation;
using drsm::Real;
using drsm::RrmInstance;

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void near(Real left, Real right, const std::string& label) {
    const Real scale = std::max<Real>(1.0, std::max(std::abs(left), std::abs(right)));
    if (!std::isfinite(left) || !std::isfinite(right) || std::abs(left - right) > 1e-12 * scale) {
        throw std::runtime_error(label + " mismatch: " + std::to_string(left) +
                                 " vs " + std::to_string(right));
    }
}

int total_units(const Allocation& x) {
    int total = 0;
    for (int value : x) {
        total += value;
    }
    return total;
}

void verify_rba_backend_and_greedy() {
    const std::vector<drsm::WeightedArc> edges{
        {0, 0, 0.5}, {0, 1, 0.25}, {1, 0, 0.5}, {2, 1, 1.0}};
    drsm::RbaBackend backend(3, 2, edges);
    drsm::ValueOracle oracle({2, 2, 2}, 3, backend, 32);
    const std::vector<int> caps{2, 2, 2};

    for (int x0 = 0; x0 <= 2; ++x0) {
        for (int x1 = 0; x1 <= 2; ++x1) {
            for (int x2 = 0; x2 <= 2; ++x2) {
                Allocation x{x0, x1, x2};
                if (total_units(x) > 3) {
                    continue;
                }
                const Real base_value = backend.evaluate(x);
                const auto state = oracle.create_state(x, base_value);
                for (std::size_t e = 0; e < x.size(); ++e) {
                    const int max_offset = std::min(caps[e] - x[e], 3 - total_units(x));
                    for (int q = 0; q <= max_offset; ++q) {
                        Allocation extended = x;
                        extended[e] += q;
                        near(oracle.probe(state, x, e, q), backend.evaluate(extended),
                             "RBA coordinate probe");
                    }
                }
            }
        }
    }

    const Real unit_costs[] = {0.08, 0.12, 0.05};
    const std::vector<Real> costs(unit_costs, unit_costs + 3);
    // Both full scans select channel 2 first, then two units on channel 0.
    for (auto solver : {drsm::distorted_greedy, drsm::cost_scaled_greedy}) {
        drsm::RbaBackend model(3, 2, edges);
        drsm::ValueOracle scan({2, 2, 2}, 3, model, 32);
        const auto answer = solver(scan, costs);
        require(answer.allocation == Allocation{2, 0, 1}, "RBA unit selections");
        near(answer.benefit, 1.75, "RBA benefit");
        near(answer.profit, 1.54, "RBA profit");
        require(answer.queries.evaluations == 9, "Expected three scans of three channels");
        answer.queries.validate();
    }
}

void verify_rrm_backend_and_model_properties() {
    const std::vector<int> levels{2, 2, 3};
    const std::vector<Real> probabilities{0.5, 0.25, 0.5};
    const std::vector<drsm::WeightedArc> arcs{
        {0, 1, 1.0}, {1, 0, 2.0}, {1, 2, 1.0}, {2, 1, 1.0}, {0, 2, 0.5}};
    drsm::RrmBackend backend(levels, probabilities, arcs);
    drsm::ValueOracle oracle({2, 2, 3}, 4, backend, 64);

    for (int x0 = 0; x0 <= levels[0]; ++x0) {
        for (int x1 = 0; x1 <= levels[1]; ++x1) {
            for (int x2 = 0; x2 <= levels[2]; ++x2) {
                Allocation x{x0, x1, x2};
                const Real value = backend.evaluate(x);
                require(value >= -1e-12, "RRM benefit became negative on its box");
                if (total_units(x) > 4) {
                    continue;
                }
                const auto state = oracle.create_state(x, value);
                for (std::size_t e = 0; e < x.size(); ++e) {
                    const int max_offset = std::min(levels[e] - x[e], 4 - total_units(x));
                    for (int q = 0; q <= max_offset; ++q) {
                        Allocation extended = x;
                        extended[e] += q;
                        near(oracle.probe(state, x, e, q), backend.evaluate(extended),
                             "RRM coordinate probe");
                    }
                }
            }
        }
    }

    for (int x0 = 0; x0 <= levels[0]; ++x0) {
        for (int x1 = 0; x1 <= levels[1]; ++x1) {
            for (int x2 = 0; x2 <= levels[2]; ++x2) {
                const Allocation x{x0, x1, x2};
                const Real fx = backend.evaluate(x);
                for (std::size_t e = 0; e < x.size(); ++e) {
                    if (x[e] >= levels[e]) {
                        continue;
                    }
                    Allocation x_plus = x;
                    ++x_plus[e];
                    const Real marginal_x = backend.evaluate(x_plus) - fx;
                    for (int y0 = x0; y0 <= levels[0]; ++y0) {
                        for (int y1 = x1; y1 <= levels[1]; ++y1) {
                            for (int y2 = x2; y2 <= levels[2]; ++y2) {
                                const Allocation y{y0, y1, y2};
                                if (y[e] >= levels[e]) {
                                    continue;
                                }
                                Allocation y_plus = y;
                                ++y_plus[e];
                                const Real marginal_y = backend.evaluate(y_plus) -
                                                        backend.evaluate(y);
                                require(marginal_x + 1e-12 >= marginal_y,
                                        "RRM DR inequality failed on the finite box");
                            }
                        }
                    }
                }
            }
        }
    }

    const std::vector<Real> costs{0.04, 0.08, 0.03};
    drsm::RrmBackend usg_backend(levels, probabilities, arcs);
    drsm::ValueOracle usg_oracle({2, 2, 3}, 4, usg_backend, 64);
    const auto usg = drsm::unit_step_simultaneous_greedy(usg_oracle, costs);
    require(total_units(usg.allocation) <= 4, "USG returned an over-budget allocation");
    for (std::size_t e = 0; e < levels.size(); ++e) {
        require(usg.allocation[e] <= levels[e], "USG exceeded a coordinate cap");
    }
    near(usg.benefit, usg_backend.evaluate(usg.allocation), "USG returned benefit");
    usg.queries.validate();

    require(usg.variant == "two-trajectory-full-scan", "USG selection rule");
}

void verify_baseline_ranking_keys() {
    // Adjacent tiers below 1e-12 are still distinct. The two highest
    // coordinates in the four-coordinate fixture tie exactly.
    const auto edges = [](std::size_t n, Real step) {
        std::vector<drsm::WeightedArc> result;
        for (std::size_t e = 0; e < n; ++e) {
            result.push_back({e, 2 * e, 1.0});
            const auto tier = std::min<std::size_t>(e % 4, 2);
            if (tier != 0) result.push_back({e, 2 * e + 1, step * tier});
        }
        return result;
    };
    const Real tiny = 0x1p-41;
    for (auto solver : {drsm::distorted_greedy, drsm::cost_scaled_greedy}) {
        for (const Allocation& expected : {Allocation{0, 1}, Allocation{0, 0, 1, 0}}) {
            const auto n = expected.size();
            drsm::RbaBackend backend(n, 2 * n, edges(n, tiny));
            drsm::ValueOracle oracle(std::vector<int>(n, 1), 1, backend, 32);
            const auto solved = solver(oracle, std::vector<Real>(n, 0.0));
            require(solved.allocation == expected,
                    "greedy must select the larger binary64 score, then the lower tied coordinate");
        }
    }
    // Unit capacities keep the order of available copies constant. Increasing
    // the spacing gives an independent ranking control with the same seed.
    for (int budget : {2, 120}) {
        const std::size_t n = 128;
        const auto solve = [&](Real step) {
            drsm::RbaBackend backend(n, 2 * n, edges(n, step));
            drsm::ValueOracle oracle(std::vector<int>(n, 1), budget, backend, 32);
            return drsm::lu_yang_gao(oracle, std::vector<Real>(n, 0.0), 0.36, 17).value();
        };
        const auto close = solve(tiny);
        const auto spaced = solve(0.03125);
        require(close.allocation == spaced.allocation,
                "Lu-Yang-Gao ranks distinct close keys or equal copy labels incorrectly");
    }
}

void verify_binary64_values_and_commits() {
    const std::vector<drsm::WeightedArc> rba_edges{
        {0, 0, 0.5}, {0, 1, 0.25}, {1, 0, 0.5}, {2, 1, 1.0}};
    drsm::RbaBackend rba(3, 2, rba_edges);
    near(rba.evaluate({1, 2, 0}), 1.125, "RBA full value");
    const std::vector<int> levels{2, 2, 3};
    const std::vector<Real> probabilities{0.5, 0.25, 0.5};
    const std::vector<drsm::WeightedArc> rrm_arcs{
        {0, 1, 1.0}, {1, 0, 2.0}, {1, 2, 1.0}, {2, 1, 1.0}, {0, 2, 0.5}};
    drsm::RrmBackend rrm(levels, probabilities, rrm_arcs);
    near(rrm.evaluate({1, 1, 2}), 25.0 / 24.0, "RRM full value");
    for (drsm::BenefitBackend* model : std::vector<drsm::BenefitBackend*>{&rba, &rrm}) {
        drsm::ValueOracle oracle({2, 2, 2}, 4, *model, 32);
        Allocation x(3, 0);
        const auto state = oracle.create_state(x, 0.0);
        for (std::size_t e : {0, 2, 1, 2}) {
            const Real value = oracle.probe(state, x, e, 1);
            near(oracle.probe(state, x, e, 1), value, "same-state repeated probe");
            oracle.commit(state, x, e, 1, value);
            ++x[e];
            near(value, model->evaluate(x), "incremental vs full after commit");
        }
        const auto counts = oracle.counts();
        counts.validate();
        require(counts.requests == 8 && counts.cache_hits == 4, "probe accounting after commits");
    }
}

void verify_lu_yang_gao_branches() {
    const std::vector<int> small_caps{2, 2, 2};
    const std::vector<Real> costs{0.05, 0.02, 0.04};
    drsm::FunctionBackend small_backend([](const Allocation& x) {
        const Real weights[] = {1.0, 0.75, 0.5};
        Real value = 0.0;
        for (std::size_t e = 0; e < x.size(); ++e) {
            value += weights[e] * (1.0 - std::pow(0.5, x[e]));
        }
        return value;
    });
    drsm::ValueOracle small_oracle(small_caps, 2, small_backend, 32);
    const auto drg = drsm::lu_yang_gao(small_oracle, costs, 0.3, 19);
    require(drg.has_value() && drg->variant == "distorted-random-greedy",
            "Lu-Yang-Gao did not choose its low-query branch");
    require(total_units(drg->allocation) <= 2, "Lu-Yang-Gao DRG exceeded its budget");
    drg->queries.validate();

    const std::vector<int> larger_caps{60, 60, 60};
    drsm::FunctionBackend sampling_backend([](const Allocation& x) {
        const Real weights[] = {1.0, 0.75, 0.5};
        Real value = 0.0;
        for (std::size_t e = 0; e < x.size(); ++e) {
            value += weights[e] * (1.0 - std::pow(0.5, x[e]));
        }
        return value;
    });
    drsm::ValueOracle sampling_oracle(larger_caps, 120, sampling_backend, 64);
    const auto sampled = drsm::lu_yang_gao(sampling_oracle, costs, 0.36, 23);
    require(sampled.has_value() &&
                sampled->variant == "distorted-random-sampling-greedy",
            "Lu-Yang-Gao did not choose its sampling branch");
    require(total_units(sampled->allocation) <= 120,
            "Lu-Yang-Gao sampling exceeded its budget");
    sampled->queries.validate();
    drsm::FunctionBackend sampling_repeat_backend([](const Allocation& x) {
        const Real weights[] = {1.0, 0.75, 0.5};
        Real value = 0.0;
        for (std::size_t e = 0; e < x.size(); ++e) {
            value += weights[e] * (1.0 - std::pow(0.5, x[e]));
        }
        return value;
    });
    drsm::ValueOracle sampling_repeat_oracle(larger_caps, 120,
                                             sampling_repeat_backend, 64);
    const auto sampled_repeat =
        drsm::lu_yang_gao(sampling_repeat_oracle, costs, 0.36, 23);
    require(sampled_repeat.has_value() &&
                sampled_repeat->allocation == sampled->allocation &&
                sampled_repeat->queries.requests == sampled->queries.requests,
            "Lu-Yang-Gao Floyd sampler is not reproducible for a fixed seed");
    sampled_repeat->queries.validate();

    {
        drsm::RrmBackend symmetric({2, 2}, {0.5, 0.5}, {{0, 1, 1.0}, {1, 0, 1.0}});
        drsm::ValueOracle control({2, 2}, 3, symmetric);
        const auto answer = drsm::lu_yang_gao(control, {0.05, 0.05}, 2.0/9, 23);
        require(answer && total_units(answer->allocation) <= 3, "LYG symmetric fixture");
        answer->queries.validate();
    }

    drsm::FunctionBackend small_domain_backend([](const Allocation&) { return 0.0; });
    drsm::ValueOracle small_domain_oracle({1, 1}, 1, small_domain_backend, 4);
    require(!drsm::lu_yang_gao(small_domain_oracle, {0.0, 0.0}, 0.3, 1).has_value(),
            "Lu-Yang-Gao must report K<2 as not applicable");
}

void verify_proposed_methods() {
    const std::vector<int> capacities{2, 2, 2};
    const std::vector<Real> costs{0.125, 0.0625, 0.09375};

    const auto monotone = [](const Allocation& x) {
        const Real weights[]{1.0, 0.75, 0.5};
        Real value = 0.0;
        for (std::size_t e = 0; e < x.size(); ++e) {
            value += weights[e] * (1.0 - std::pow(0.5, x[e]));
        }
        return value;
    };
    {
        drsm::FunctionBackend backend(monotone);
        drsm::ValueOracle oracle(capacities, 3, backend, 64);
        const auto solved = drsm::pace(oracle, costs, 0.125);
        require(total_units(solved.result.allocation) <= 3,
                "PACE exceeded the total-unit budget");
        near(solved.result.benefit, monotone(solved.result.allocation),
             "PACE returned benefit");
        solved.result.queries.validate();
        require(solved.result.queries.requests ==
                    solved.result.queries.initialization +
                    solved.result.queries.calibration + solved.result.queries.high +
                    solved.result.queries.ordinary + solved.result.queries.output,
                "PACE stage counters do not reconcile");
        require(solved.result.queries.initialization == 3 &&
                    solved.result.queries.maintenance_evaluations == 0,
                "PACE initialization or commit accounting");
        require(solved.result.allocation == Allocation{1, 1, 1},
                "PACE differs from the exact-rational small-instance reference");
    }

    const auto nonmonotone = [](const Allocation& x) {
        const Real b[3][3] = {{0.25, 0.125, 0.0625},
                              {0.125, 0.25, 0.125},
                              {0.0625, 0.125, 0.25}};
        Real value = 0.0;
        for (std::size_t i = 0; i < x.size(); ++i) {
            for (std::size_t j = 0; j < x.size(); ++j) {
                value += b[i][j] * x[i] * (2 - x[j]);
            }
        }
        return value;
    };
    {
        drsm::FunctionBackend backend(nonmonotone);
        drsm::ValueOracle oracle(capacities, 3, backend, 64);
        const auto solved = drsm::pact(oracle, costs, 0.125);
        require(total_units(solved.result.allocation) <= 3,
                "PACT exceeded the total-unit budget");
        near(solved.result.benefit, nonmonotone(solved.result.allocation),
             "PACT returned benefit");
        solved.result.queries.validate();
        require(solved.result.queries.requests ==
                    solved.result.queries.initialization +
                    solved.result.queries.calibration + solved.result.queries.high +
                    solved.result.queries.ordinary + solved.result.queries.output,
                "PACT stage counters do not reconcile");
        require(solved.result.queries.initialization == 3 &&
                    solved.result.queries.maintenance_evaluations == 0,
                "PACT initialization or commit accounting");
        require(solved.result.allocation == Allocation{0, 1, 1},
                "PACT differs from the exact-rational small-instance reference");
    }

    const std::vector<int> split_caps{1, 12};
    drsm::FunctionBackend split_backend([](const Allocation& x) {
        return static_cast<Real>(x[0]);
    });
    drsm::ValueOracle split_oracle(split_caps, 12, split_backend, 32);
    const auto split = drsm::pact(split_oracle, {0.0, 0.0}, 0.125);
    require(split.result.allocation == Allocation{1, 0} &&
                split.diagnostics.high_split_truncations == 1,
            "PACT did not retain the shared-cap TopPrefixes split");
    split.result.queries.validate();

    drsm::FunctionBackend zero_backend([](const Allocation&) { return 0.0; });
    drsm::ValueOracle zero_oracle({1, 1}, 0, zero_backend, 8);
    const auto zero_cf = drsm::pace(zero_oracle, {0.0, 0.0}, 0.125);
    require(zero_cf.result.allocation == Allocation{0, 0} &&
                zero_cf.result.queries.requests == 0,
            "PACE must return before singleton initialization at K=0");
    drsm::FunctionBackend zero_cs_backend([](const Allocation&) { return 0.0; });
    drsm::ValueOracle zero_cs_oracle({1, 1}, 0, zero_cs_backend, 8);
    const auto zero_cs = drsm::pact(zero_cs_oracle, {0.0, 0.0}, 0.125);
    require(zero_cs.result.allocation == Allocation{0, 0} &&
                zero_cs.result.queries.requests == 0,
            "PACT must return before singleton initialization at K=0");
}

void verify_binary64_ties() {
    const auto check = [](auto solve, drsm::BenefitBackend& backend) {
        const auto run = [&] {
            drsm::ValueOracle oracle({2, 2}, 2, backend, 32);
            const auto answer = solve(oracle, {0.0, 0.0}, 0.125).result;
            answer.queries.validate();
            near(answer.profit, backend.evaluate(answer.allocation), "zero-cost profit");
            require(total_units(answer.allocation) <= 2, "symmetric budget");
            return answer;
        };
        const auto first = run();
        const auto second = run();
        require(first.allocation == second.allocation &&
                first.queries.requests == second.queries.requests,
                "ties must resolve deterministically");
    };
    drsm::RbaBackend rba(2, 1, {{0, 0, 0.5}, {1, 0, 0.5}});
    drsm::RrmBackend rrm({2, 2}, {0.5, 0.5}, {{0, 1, 1.0}, {1, 0, 1.0}});
    check(drsm::pace, rba);
    check(drsm::pact, rrm);

    // Saturation at the first exposure makes every later marginal zero.
    drsm::RbaBackend saturated(1, 1, {{0, 0, 1.0}});
    drsm::ValueOracle oracle({100}, 100, saturated);
    const auto answer = drsm::pace(oracle, {0.0}, 0.4).result;
    require(answer.allocation == Allocation{1}, "calibration admitted a zero marginal");
    answer.queries.validate();
}

void verify_dataset_preprocessing(const std::string& data_root) {
    const std::string raw = data_root + "/raw/";
    const std::string processed = data_root + "/processed/";
    const auto filmtrust = drsm::load_filmtrust_rba(
        raw + "filmtrust-ratings.txt", 30, 1.0, 0.2);
    require(filmtrust.source_ids.size() == 1508 && filmtrust.target_ids.size() == 2071,
            "FilmTrust node counts changed");
    require(filmtrust.raw_records == 35497 && filmtrust.probability_edges.size() == 35494 &&
                filmtrust.duplicate_pairs == 3,
            "FilmTrust duplicate-pair preprocessing mismatch");

    const auto nips = drsm::load_nips_rba(processed + "out.bag-nips", 30, 1.0, 0.2);
    require(nips.source_ids.size() == 1500 && nips.target_ids.size() == 12375,
            "NIPS bipartition sizes changed");
    require(nips.raw_records == 746316 && nips.probability_edges.size() == 746316,
            "NIPS edge preprocessing mismatch");
    std::vector<Real> row_sums(nips.source_ids.size(), 0.0);
    for (const auto& edge : nips.probability_edges) {
        require(edge.weight >= 0.0 && edge.weight <= 1.0,
                "NIPS probability is outside [0,1]");
        row_sums[edge.from] += edge.weight;
    }
    for (Real sum : row_sums) {
        near(sum, 1.0, "NIPS normalized document row");
    }

    const auto facebook = drsm::load_snap_rrm(
        processed + "facebook_combined.txt", "Facebook", 10, 10, 1.0, 0.2);
    require(facebook.node_ids.size() == 4039 && facebook.unique_undirected_edges == 88234 &&
                facebook.arcs.size() == 176468,
            "Facebook graph preprocessing mismatch");
    const auto astroph = drsm::load_snap_rrm(
        processed + "ca-AstroPh.txt", "AstroPh", 10, 10, 1.0, 0.2);
    require(astroph.node_ids.size() == 18772 && astroph.raw_records == 396160 &&
                astroph.self_loops_removed == 60 &&
                astroph.unique_undirected_edges == 198050 &&
                astroph.arcs.size() == 396100,
            "AstroPh loop/deduplication preprocessing mismatch");

    for (const RrmInstance* instance : {&facebook, &astroph}) {
        std::vector<std::size_t> degree(instance->node_ids.size(), 0);
        for (const auto& arc : instance->arcs) {
            require(arc.weight == 1.0 && arc.from != arc.to,
                    "RRM graph must use two unit arcs and no self-loops");
            ++degree[arc.from];
        }
        for (std::size_t i = 0; i < degree.size(); ++i) {
            near(instance->costs[i], 0.2 * instance->activation_probabilities[i] *
                                     static_cast<Real>(degree[i]),
                 "RRM singleton-linked price");
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc > 2) {
            throw std::invalid_argument("usage: verify_experiments [data-root]");
        }
        verify_rba_backend_and_greedy();
        verify_baseline_ranking_keys();
        verify_rrm_backend_and_model_properties();
        verify_binary64_values_and_commits();
        verify_lu_yang_gao_branches();
        verify_proposed_methods();
        verify_binary64_ties();
        if (argc == 2) verify_dataset_preprocessing(argv[1]);
        std::cout << "verification passed: sparse formulas, DR property, baselines, "
                     "binary64 probes and ties, query accounting\n";
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "verification failed: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
