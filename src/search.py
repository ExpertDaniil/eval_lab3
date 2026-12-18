"""Два способа отбора с одними и теми же операторами и бюджетом."""

from dataclasses import dataclass
from random import Random

import numpy as np

from .pareto import first_front, ranks_and_distances
from .problem import evaluate, repair

METHODS = {"nsga2": "NSGA-II", "weighted": "Взвешенные суммы"}
# Фиксированные масштабы известны до поиска и не зависят от эталонного фронта.
SCALES = (200000, 700, 200)


@dataclass(frozen=True)
class Config:
    population_size: int
    generations: int
    crossover_probability: float
    mutation_probability: float
    first_seed: int
    runs: int
    weight_divisions: int

    def __post_init__(self):
        for value in (self.population_size, self.generations, self.runs, self.weight_divisions):
            if type(value) is not int or value < 1:
                raise ValueError("Размеры серий и разбиение весов должны быть положительными целыми")
        if self.population_size < 2 or type(self.first_seed) is not int or self.first_seed < 0:
            raise ValueError("Нужны хотя бы две особи и целый неотрицательный seed")
        if not 0 <= self.crossover_probability <= 1 or not 0 <= self.mutation_probability <= 1:
            raise ValueError("Вероятность вне диапазона [0, 1]")

    @property
    def budget(self):
        return self.population_size * self.generations


def weight_grid(k):
    return np.array([(i, j, k - i - j) for i in range(k + 1)
                     for j in range(k - i + 1)], dtype=float) / k


def weighted_scores(values, weights):
    return (np.asarray(values) / SCALES) @ weights.T


def weighted_survivors(scores, size):
    """По очереди даём каждому набору весов выбрать лучшую свободную особь."""
    preferences = np.argsort(scores, axis=0, kind="stable").T
    positions = [0] * len(preferences)
    chosen = set()
    indices = []
    while len(indices) < size:
        k = len(indices) % len(preferences)
        while preferences[k, positions[k]] in chosen:
            positions[k] += 1
        i = preferences[k, positions[k]]
        chosen.add(i)
        indices.append(i)
    return indices


def offspring(a, b, catalog, cfg, rng):
    genes = list(a)
    if rng.random() < cfg.crossover_probability:
        genes = [x if rng.random() < 0.5 else y for x, y in zip(a, b)]
    for j, group in enumerate(catalog):
        if rng.random() < cfg.mutation_probability:
            # Равновероятно выбираем любой другой компонент этой группы.
            draw = rng.randrange(len(group) - 1)
            genes[j] = draw + int(draw >= genes[j])
    return repair(catalog, tuple(genes))


@dataclass
class Result:
    front: dict
    visited: int
    evaluations: int
    initial: tuple


def run(catalog, cfg, seed, method):
    if method not in METHODS:
        raise ValueError("Неизвестный метод")
    rng = Random(seed)
    n = cfg.population_size
    weights = weight_grid(cfg.weight_divisions)
    pop = [repair(catalog, tuple(rng.randrange(len(g)) for g in catalog)) for _ in range(n)]
    initial = tuple(pop)
    seen = {}
    evaluations = 0

    def record(batch):
        nonlocal evaluations
        for genes in batch:
            seen[genes] = evaluate(catalog, genes)
            evaluations += 1

    record(pop)
    for _ in range(1, cfg.generations):
        values = [seen[g] for g in pop]
        if method == "nsga2":
            rank, distance = ranks_and_distances(values)
        else:
            scores = weighted_scores(values, weights)

        def tournament(k):
            a, b = rng.sample(range(n), 2)
            if method == "nsga2":
                take_a = (rank[a], -distance[a]) <= (rank[b], -distance[b])
            else:
                take_a = scores[a, k] <= scores[b, k]
            return pop[a if take_a else b]

        # Циклический сдвиг меняет приоритет направлений между поколениями.
        offset = rng.randrange(len(weights))
        children = []
        for i in range(n):
            k = (offset + i) % len(weights)
            children.append(offspring(tournament(k), tournament(k), catalog, cfg, rng))
        record(children)
        # Сначала оставляем по одной копии каждой сборки. Если уникальных
        # вариантов меньше n, дополняем их копиями уже оценённых особей.
        pool = list(dict.fromkeys(pop + children))
        rng.shuffle(pool)
        values = [seen[g] for g in pool]
        if method == "nsga2":
            rank, distance = ranks_and_distances(values)
            keep = np.lexsort((-distance, rank))[:n]
        else:
            shifted = np.roll(weights, -offset, axis=0)
            keep = weighted_survivors(weighted_scores(values, shifted), min(n, len(pool)))
        pop = [pool[i] for i in keep]
        while len(pop) < n:
            pop.append(rng.choice(pool))

    # У обоих методов одинаковый способ выдачи всех найденных компромиссов.
    return Result(first_front(seen), len(seen), evaluations, initial)
