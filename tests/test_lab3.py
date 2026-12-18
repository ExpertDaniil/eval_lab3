"""Проверки модели, отбора и воспроизводимости опубликованных данных."""

import csv
from dataclasses import replace
from itertools import product
import json
from math import sqrt
from pathlib import Path
from random import Random
import unittest
from unittest.mock import patch

import numpy as np

from src.experiments import statistics
from src.pareto import crowding, dominates, first_front, sort_fronts
from src.problem import decode, evaluate, feasible, load_catalog, repair
from src.search import Config, METHODS, offspring, run, weight_grid, weighted_survivors

ROOT = Path(__file__).resolve().parents[1]
CATALOG = load_catalog(ROOT / "data/components.csv")
CFG = Config(**json.loads((ROOT / "config.json").read_text(encoding="utf-8")))
SHORT = replace(CFG, population_size=12, generations=5)


def read_csv(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


class ModelTests(unittest.TestCase):
    def test_budget_build(self):
        cost, energy, loss = evaluate(CATALOG, (0, 0, 0, 0, 0))
        self.assertEqual(cost, 40000)
        self.assertAlmostEqual(energy, 169 / 0.85)
        self.assertAlmostEqual(loss, -sqrt(62 * 40) * 0.84 * 0.93)

    def test_repair(self):
        overloaded = (5, 6, 3, 3, 0)
        with self.assertRaises(ValueError):
            evaluate(CATALOG, overloaded)
        good = repair(CATALOG, overloaded)
        self.assertEqual(good, (5, 6, 3, 3, 1))
        self.assertEqual(repair(CATALOG, good), good)
        self.assertEqual(repair(CATALOG, (5, 6, 3, 3, 2))[-1], 2)

    def test_invalid_index(self):
        with self.assertRaises(ValueError):
            decode(CATALOG, (0, 0, 0, 0, -1))

    def test_all_combinations(self):
        total = allowed = 0
        for key in product(*(range(len(g)) for g in CATALOG)):
            total += 1
            allowed += feasible(decode(CATALOG, key))
            self.assertTrue(feasible(decode(CATALOG, repair(CATALOG, key))))
        self.assertEqual((total, allowed), (2016, 1904))


class ParetoTests(unittest.TestCase):
    def test_strict_improvement(self):
        self.assertTrue(dominates((2, 1, -6), (2, 1, -5)))
        self.assertFalse(dominates((1, 1, -5), (1, 1, -5)))
        self.assertFalse(dominates((1, 1, -5), (2, 2, -6)))

    def test_sort_and_duplicates(self):
        values = [(1, 2, 0), (2, 1, 0), (2, 2, 0), (3, 3, 0), (1, 2, 0)]
        self.assertEqual([list(level) for level in sort_fronts(values)], [[0, 1, 4], [2], [3]])
        self.assertEqual(set(first_front(dict(enumerate(values)))), {0, 1, 4})

    def test_crowding_skips_constant_axis(self):
        dist = crowding([(0, 5, 2), (1, 5, 1), (2, 5, 0)])
        np.testing.assert_array_equal(dist, [np.inf, 2, np.inf])
        np.testing.assert_array_equal(crowding([(2, 2, 2)] * 4), np.zeros(4))

    def test_weighted_selection(self):
        weights = weight_grid(3)
        self.assertEqual(weights.shape, (10, 3))
        np.testing.assert_allclose(weights.sum(axis=1), 1)
        self.assertEqual(weighted_survivors(np.array([[0, 9], [1, 4], [2, 0]]), 3),
                         [0, 2, 1])


class SearchTests(unittest.TestCase):
    def test_budget_and_reproducibility(self):
        starts = []
        for method in METHODS:
            with patch("src.search.evaluate", wraps=evaluate) as calls:
                result = run(CATALOG, SHORT, 13, method)
            self.assertEqual(calls.call_count, SHORT.budget)
            self.assertEqual(result.evaluations, SHORT.budget)
            self.assertEqual(result, run(CATALOG, SHORT, 13, method))
            starts.append(result.initial)
            for x in result.front.values():
                self.assertFalse(any(dominates(y, x) for y in result.front.values()))
        self.assertEqual(starts[0], starts[1])

    def test_mutation_and_limits(self):
        cfg = replace(SHORT, mutation_probability=1.0, crossover_probability=0.0)
        a = (0, 0, 0, 0, 0)
        rng = Random(23)
        for _ in range(100):
            child = offspring(a, a, CATALOG, cfg, rng)
            self.assertTrue(all(i != 0 for i in child))
            self.assertTrue(feasible(decode(CATALOG, child)))

    def test_invalid_parameters_and_single_run(self):
        for params in ({"population_size": 1}, {"mutation_probability": 2}, {"runs": -1}):
            with self.assertRaises(ValueError):
                replace(SHORT, **params)
        self.assertEqual(statistics([8]), [8, 8, 8, None, 8])


class PublishedDataTests(unittest.TestCase):
    def test_exact_front_by_independent_pairwise_check(self):
        rows = read_csv("results/catalog.csv")
        self.assertEqual(len(rows), 1904)
        matrix = np.array([(float(r["price_rub"]), float(r["energy_kwh"]),
                            -float(r["performance"])) for r in rows])
        # Сравниваем каждую сборку со всеми остальными без сортировки.
        exact = {r["id"] for r, v in zip(rows, matrix)
                 if not np.any(np.all(matrix <= v, axis=1) & np.any(matrix < v, axis=1))}
        self.assertEqual(len(exact), 319)
        self.assertEqual(exact, {r["id"] for r in read_csv("results/pareto.csv")})
        self.assertEqual(exact, {r["id"] for r in rows if r["exact_pareto"] == "1"})

    def test_examples_from_original_components(self):
        parts = {r["model"]: r for r in read_csv("data/components.csv")}
        examples = read_csv("results/choices.csv")
        exact = {r["id"] for r in read_csv("results/pareto.csv")}
        self.assertEqual(len({r["id"] for r in examples}), 4)
        for r in examples:
            self.assertIn(r["id"], exact)
            items = [parts[r[g]] for g in ("cpu", "gpu", "ram", "ssd", "psu")]
            watts = 40 + sum(int(p["watts"]) for p in items[:4])
            a, b, ram, ssd, efficiency = [float(p["coefficient"]) for p in items]
            self.assertLessEqual(watts, 0.8 * int(items[4]["watts"]))
            self.assertEqual(int(r["price_rub"]), 12000 + sum(int(p["price_rub"]) for p in items))
            self.assertAlmostEqual(float(r["energy_kwh"]), watts / efficiency)
            self.assertAlmostEqual(float(r["performance"]), (a * b)**0.5 * ram * ssd)

    def test_coverage_from_ids(self):
        exact = {r["id"] for r in read_csv("results/pareto.csv")}
        runs = read_csv("results/runs.csv")
        self.assertEqual(len(runs), CFG.runs * len(METHODS))
        for r in runs:
            front = set(r["front_ids"].split())
            hits = len(front & exact)
            self.assertEqual(len(front), int(r["front_size"]))
            self.assertEqual(hits, int(r["hits"]))
            self.assertAlmostEqual(100 * hits / len(exact), float(r["coverage_pct"]))
            self.assertAlmostEqual(100 * hits / len(front), float(r["precision_pct"]))
            self.assertEqual(int(r["evaluations"]), CFG.budget)


if __name__ == "__main__":
    unittest.main()
