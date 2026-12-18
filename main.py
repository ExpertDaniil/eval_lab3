"""Лабораторная № 3. Сравнение NSGA-II и отбора по взвешенным суммам."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

from src.experiments import analyze, run_series
from src.problem import load_catalog
from src.search import Config
from src.visualization import plot_front, plot_runs

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Путь к JSON с параметрами")
    parser.add_argument("--data", type=Path, help="Каталог компонентов CSV")
    parser.add_argument("--seed", type=int, help="Первый seed серии")
    parser.add_argument("--runs", type=int, help="Запусков на метод")
    parser.add_argument("--out", type=Path, help="Папка для таблиц и рисунков")
    args = parser.parse_args()
    cfg_path = args.config or ROOT / "config.json"
    cfg = Config(**json.loads(cfg_path.read_text(encoding="utf-8")))
    if args.seed is not None:
        cfg = replace(cfg, first_seed=args.seed)
    if args.runs is not None:
        cfg = replace(cfg, runs=args.runs)
    catalog = load_catalog(args.data or ROOT / "data/components.csv")
    custom = any(x is not None for x in (args.data, args.config, args.seed, args.runs))
    out = args.out or Path("scratch" if custom else "results")
    print(f"На метод — {cfg.runs} запусков, в каждом — {cfg.budget} оценок.")
    results = run_series(catalog, cfg)
    feasible, reference, selected = analyze(catalog, cfg, results, out)
    plot_front(feasible, reference, selected, results, out)
    plot_runs(results, reference, out)
    print(f"Результаты записаны в {out.resolve()}")


if __name__ == "__main__":
    main()
