"""Дискретная модель сборки. Цены и характеристики условные."""

import csv
from dataclasses import dataclass
from itertools import product
from math import isfinite, sqrt

GROUPS = ("cpu", "gpu", "ram", "ssd", "psu")
BASE_PRICE = 12000
BASE_WATTS = 40
HOURS = 1000


@dataclass(frozen=True)
class Part:
    model: str
    price: int
    watts: int
    coefficient: float


def load_catalog(path):
    groups = {name: [] for name in GROUPS}
    names = set()
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            name = row["group"]
            part = Part(row["model"], int(row["price_rub"]), int(row["watts"]),
                        float(row["coefficient"]))
            if not part.model or part.model in names or name not in groups:
                raise ValueError("Проверьте группу и уникальность названия компонента")
            if min(part.price, part.watts, part.coefficient) <= 0 or not isfinite(part.coefficient):
                raise ValueError("Характеристики компонентов должны быть положительными")
            if name == "psu" and part.coefficient > 1:
                raise ValueError("КПД источника питания превышает единицу")
            names.add(part.model)
            groups[name].append(part)
    if any(len(group) < 2 for group in groups.values()):
        raise ValueError("В каждой группе нужны хотя бы два варианта")
    groups["psu"].sort(key=lambda p: p.watts)
    catalog = tuple(tuple(groups[name]) for name in GROUPS)
    max_load = BASE_WATTS + sum(max(p.watts for p in group) for group in catalog[:-1])
    if max_load * 5 > 4 * catalog[-1][-1].watts:
        raise ValueError("Для части сборок не хватает мощности даже старшего БП")
    return catalog


def decode(catalog, genes):
    if len(genes) != len(GROUPS) or any(
        not 0 <= i < len(group) for group, i in zip(catalog, genes)
    ):
        raise ValueError("Некорректный индекс компонента")
    return tuple(group[i] for group, i in zip(catalog, genes))


def load_watts(parts):
    return BASE_WATTS + sum(p.watts for p in parts[:-1])


def feasible(parts):
    # Нагрузка не превышает 80 % номинала БП.
    return load_watts(parts) * 5 <= 4 * parts[-1].watts


def repair(catalog, genes):
    parts = decode(catalog, genes)
    if feasible(parts):
        return genes
    required = 5 * load_watts(parts)
    index = next(i for i, psu in enumerate(catalog[-1]) if 4 * psu.watts >= required)
    return genes[:-1] + (index,)


def evaluate(catalog, genes):
    """Все три координаты минимизируются. Знак баллов меняется только здесь."""
    parts = decode(catalog, genes)
    if not feasible(parts):
        raise ValueError("Превышена допустимая нагрузка на БП")
    cpu, gpu, ram, ssd, psu = parts
    price = BASE_PRICE + sum(p.price for p in parts)
    energy = load_watts(parts) * HOURS / (1000 * psu.coefficient)
    score = sqrt(cpu.coefficient * gpu.coefficient) * ram.coefficient * ssd.coefficient
    return price, energy, -score


def enumerate_feasible(catalog):
    """Эталон для проверки. Поисковые алгоритмы его не используют."""
    for genes in product(*(range(len(group)) for group in catalog)):
        if feasible(decode(catalog, genes)):
            yield genes, evaluate(catalog, genes)
