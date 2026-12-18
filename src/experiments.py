"""Оценка найденных фронтов по результатам полного перебора."""

import csv
from dataclasses import asdict
import json
from statistics import mean, median, stdev

import numpy as np

from .pareto import first_front
from .problem import GROUPS, decode, enumerate_feasible, load_watts
from .search import METHODS, run, weight_grid, weighted_scores

PROFILES = ("Бюджетная", "Экономичная", "Сбалансированная", "Производительная")


def run_series(catalog, cfg):
    seeds = range(cfg.first_seed, cfg.first_seed + cfg.runs)
    return {method: {s: run(catalog, cfg, s, method) for s in seeds} for method in METHODS}


def metrics(result, reference):
    hits = len(result.front.keys() & reference.keys())
    return (result.evaluations, result.visited, len(result.front), hits,
            100 * hits / len(reference), 100 * hits / len(result.front))


def statistics(values):
    return [min(values), mean(values), median(values),
            stdev(values) if len(values) > 1 else None, max(values)]


def representatives(found, reference):
    # Выбор среди действительно полученных и подтверждённых полным перебором сборок.
    keys = sorted(found.keys() & reference.keys())
    if not keys:
        return {}
    values = np.asarray([reference[k] for k in keys])
    ref = np.asarray(list(reference.values()))
    span = np.ptp(ref, axis=0)
    normalized = (values - ref.min(axis=0)) / np.where(span == 0, 1, span)
    distance = np.linalg.norm(normalized, axis=1)
    indices = [min(range(len(keys)), key=lambda i: (values[i, j], distance[i]))
               for j in (0, 1, 2)]
    indices.insert(2, int(distance.argmin()))
    return dict(zip(PROFILES, (keys[i] for i in indices)))


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        w = csv.writer(file, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def analyze(catalog, cfg, results, out):
    out.mkdir(parents=True, exist_ok=True)
    (out / "parameters.json").write_text(json.dumps(asdict(cfg), indent=2) + "\n",
                                         encoding="utf-8")
    feasible = dict(enumerate_feasible(catalog))
    reference = first_front(feasible)
    ids = {key: i for i, key in enumerate(feasible, 1)}
    union = {m: first_front({k: v for r in series.values() for k, v in r.front.items()})
             for m, series in results.items()}
    row_header = ["id", *GROUPS, "load_w", "price_rub", "energy_kwh", "performance"]

    def row(key):
        parts = decode(catalog, key)
        price, energy, loss = feasible[key]
        return [ids[key], *(p.model for p in parts), load_watts(parts), price, energy, -loss]

    write_csv(out / "catalog.csv", [*row_header, "exact_pareto"],
              ([*row(key), int(key in reference)] for key in feasible))
    write_csv(out / "pareto.csv", [*row_header, *METHODS],
              ([*row(key), *(int(key in union[m]) for m in METHODS)] for key in reference))
    run_rows, summary = [], []
    for m, series in results.items():
        stats = []
        for seed, r in series.items():
            items = metrics(r, reference)
            stats.append(items)
            front_ids = " ".join(str(ids[k]) for k in r.front)
            run_rows.append([m, seed, *items, front_ids])
        for metric, samples in zip(("evaluations", "unique", "front_size", "hits",
                                    "coverage_pct", "precision_pct"), zip(*stats)):
            summary.append([m, metric, *statistics(samples)])
    write_csv(out / "runs.csv", ["method", "seed", "evaluations", "unique", "front_size",
                                 "hits", "coverage_pct", "precision_pct", "front_ids"], run_rows)
    write_csv(out / "summary.csv", ["method", "metric", "min", "mean", "median",
                                    "sample_std", "max"], summary)
    selected = representatives(union["nsga2"], reference)
    write_csv(out / "choices.csv", ["profile", *row_header, "nsga2_seeds"],
              ([label, *row(key), " ".join(str(s) for s, r in results["nsga2"].items()
                                            if key in r.front)] for label, key in selected.items()))
    # Дополнительная проверка скаляризации на полном каталоге, вне бюджета ГА.
    weights = weight_grid(cfg.weight_divisions)
    scores = weighted_scores(list(feasible.values()), weights)
    keys = list(feasible)
    winners = []
    for j, w in enumerate(weights):
        # При нулевых весах возможны ничьи. Выбираем Парето-оптимальный вариант.
        candidates = np.flatnonzero(scores[:, j] == scores[:, j].min())
        key = min((keys[i] for i in candidates), key=lambda k: feasible[k])
        winners.append([*w, *row(key)])
    write_csv(out / "weights.csv", ["price_weight", "energy_weight", "speed_weight",
                                    *row_header], winners)
    print(f"Допустимых сборок — {len(feasible)}, точный фронт — {len(reference)}.")
    for m, series in results.items():
        coverage = [metrics(r, reference)[4] for r in series.values()]
        total = len(union[m].keys() & reference.keys())
        print(f"{METHODS[m]} | среднее покрытие {mean(coverage):.2f}% | "
              f"за все запуски {total} из {len(reference)}")
    for label, key in selected.items():
        i, *_, price, energy, speed = row(key)
        print(f"{label} (№ {i}) | {price} руб. | {energy:.2f} кВт·ч | {speed:.2f} балла")
    return feasible, reference, selected
