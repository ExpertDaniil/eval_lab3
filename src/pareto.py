"""Собственная недоминируемая сортировка и расстояние скученности NSGA-II."""

import numpy as np


def dominates(a, b):
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))


def first_front(points):
    """Отобрать недоминируемые сборки из словаря {генотип: критерии}."""
    # Лексикографически более поздняя строка не может доминировать раннюю.
    front = {}
    for genes, obj in sorted(points.items(), key=lambda item: item[1]):
        if not any(a <= obj[0] and b <= obj[1] and c <= obj[2] and
                   (a, b, c) != obj for a, b, c in front.values()):
            front[genes] = obj
    return front


def sort_fronts(values):
    """Строка i матрицы содержит отметки всех особей, доминируемых i."""
    values = np.asarray(values, dtype=float)
    a, b = values[:, None, :], values[None, :, :]
    matrix = np.all(a <= b, axis=2) & np.any(a < b, axis=2)
    incoming = matrix.sum(axis=0)
    levels = []
    level = np.flatnonzero(incoming == 0)
    while len(level):
        levels.append(level)
        incoming[level] = -1
        incoming -= matrix[level].sum(axis=0)
        level = np.flatnonzero(incoming == 0)
    return levels


def crowding(values):
    """Расстояния внутри одного фронта. Большая величина предпочтительна."""
    values = np.asarray(values, dtype=float)
    distance = np.zeros(len(values))
    if len(values) <= 2:
        return np.full(len(values), np.inf)
    for column in values.T:
        order = np.argsort(column, kind="stable")
        span = column[order[-1]] - column[order[0]]
        if span == 0:
            continue
        distance[order[[0, -1]]] = np.inf
        distance[order[1:-1]] += (column[order[2:]] - column[order[:-2]]) / span
    return distance


def ranks_and_distances(values):
    values = np.asarray(values, dtype=float)
    ranks = np.empty(len(values), dtype=int)
    distances = np.empty(len(values))
    for rank, level in enumerate(sort_fronts(values)):
        ranks[level] = rank
        distances[level] = crowding(values[level])
    return ranks, distances
