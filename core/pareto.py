"""Dominancia de Pareto, técnicas de NSGA-II e indicadores de calidad.

Todos los objetivos se minimizan. Un punto es una tupla (distancia, riesgo, recargas).
"""
from __future__ import annotations

import bisect
import itertools
import math
from typing import Callable, Sequence, TypeVar

T = TypeVar("T")
# Tolerancia para comparar números reales.
EPS = 1e-9


def dominates(a: Sequence[float], b: Sequence[float]) -> bool:
    """a domina a b: no es peor en ningún objetivo y es mejor en al menos uno."""
    return all(x <= y + EPS for x, y in zip(a, b)) and any(x < y - EPS for x, y in zip(a, b))


def pareto_filter(items: list[T], key: Callable[[T], Sequence[float]] = lambda item: item) -> list[T]:
    """Elementos no dominados (sin duplicados). Tras ordenar lexicográficamente,
    quien domina a un elemento siempre aparece antes que él: basta una pasada."""
    kept: list[tuple[Sequence[float], T]] = []
    for item in sorted(items, key=key):
        vector = key(item)
        if not any(all(x <= y + EPS for x, y in zip(other, vector)) for other, _ in kept):
            kept.append((vector, item))
    return [item for _, item in kept]


def fast_non_dominated_sort(points: Sequence[Sequence[float]]) -> list[list[int]]:
    """Ordenación rápida por frentes de NSGA-II (Deb et al., 2002). O(M·n²)."""
    n = len(points)
    # dominated_by[i]: puntos a los que domina i; counter[i]: cuántos puntos dominan a i.
    dominated_by: list[list[int]] = [[] for _ in range(n)]
    counter = [0] * n
    for i, j in itertools.combinations(range(n), 2):
        if dominates(points[i], points[j]):
            dominated_by[i].append(j)
            counter[j] += 1
        elif dominates(points[j], points[i]):
            dominated_by[j].append(i)
            counter[i] += 1
    # Primer frente: los que nadie domina. Al retirarlo, los que se quedan sin dominadores
    # forman el siguiente, y así sucesivamente.
    fronts = [[i for i in range(n) if counter[i] == 0]]
    while fronts[-1]:
        following = []
        for i in fronts[-1]:
            for j in dominated_by[i]:
                counter[j] -= 1
                if counter[j] == 0:
                    following.append(j)
        fronts.append(following)
    return fronts[:-1]


def crowding_distance(points: Sequence[Sequence[float]]) -> list[float]:
    """Distancia de apiñamiento de NSGA-II: mayor valor = zona menos poblada del frente."""
    n = len(points)
    distance = [0.0] * n
    if n <= 2:
        return [math.inf] * n
    # Por cada objetivo: los extremos valen infinito y cada punto intermedio suma la
    # separación (normalizada) entre sus dos vecinos.
    for m in range(len(points[0])):
        order = sorted(range(n), key=lambda i: points[i][m])
        span = points[order[-1]][m] - points[order[0]][m]
        distance[order[0]] = distance[order[-1]] = math.inf
        if span > EPS:
            for k in range(1, n - 1):
                distance[order[k]] += (points[order[k + 1]][m] - points[order[k - 1]][m]) / span
    return distance


def nsga2_select(points: Sequence[Sequence[float]], size: int) -> list[int]:
    """Selección ambiental de NSGA-II: primero por frente, después por apiñamiento."""
    chosen: list[int] = []
    for front in fast_non_dominated_sort(points):
        # Los frentes entran enteros mientras quepan; el último se recorta por apiñamiento.
        if len(chosen) + len(front) <= size:
            chosen += front
            continue
        crowd = crowding_distance([points[i] for i in front])
        ranked = sorted(range(len(front)), key=lambda k: -crowd[k])
        chosen += [front[k] for k in ranked[:size - len(chosen)]]
        break
    return chosen


class Staircase:
    """Frente 3D indexado por recargas para preguntar en O(log n) si un punto está dominado."""

    # Empieza vacío; las escaleras por nivel de recargas se calculan bajo demanda.
    def __init__(self) -> None:
        self.points: list[tuple[float, float, int]] = []
        self._steps: dict[int, tuple[list[float], list[float]]] = {}

    # Intenta añadir un punto al frente; devuelve False si ya estaba dominado o repetido.
    def add(self, point: tuple[float, float, int]) -> bool:
        if self.covers(*point):
            return False
        # El punto nuevo expulsa a los que domina; las escaleras se recalculan cuando hagan falta.
        self.points = [p for p in self.points if not dominates(point, p)] + [point]
        self._steps.clear()
        return True

    def _level(self, q: int) -> tuple[list[float], list[float]]:
        """Escalera (distancia creciente, riesgo decreciente) de los puntos con recargas <= q."""
        if q not in self._steps:
            xs: list[float] = []
            ys: list[float] = []
            for d, r, _ in sorted(p for p in self.points if p[2] <= q):
                if not ys or r < ys[-1] - EPS:
                    xs.append(d)
                    ys.append(r)
            self._steps[q] = (xs, ys)
        return self._steps[q]

    def covers(self, d: float, r: float, q: int) -> bool:
        """¿Existe un punto del frente tan bueno o mejor que (d, r, q) en los tres objetivos?"""
        xs, ys = self._level(q)
        # El último peldaño con distancia <= d es el de menor riesgo entre los que no superan d.
        k = bisect.bisect_right(xs, d + EPS)
        return k > 0 and ys[k - 1] <= r + EPS


def normalise(points: Sequence[Sequence[float]], ideal: Sequence[float], reference: Sequence[float]) -> list[tuple[float, ...]]:
    """Escala cada objetivo a [0, 1] entre el punto ideal y el de referencia."""
    return [tuple((p[m] - ideal[m]) / (reference[m] - ideal[m]) for m in range(len(ideal))) for p in points]


def hypervolume_2d(points: Sequence[Sequence[float]]) -> float:
    """Área dominada dentro del cuadrado unidad (minimización, referencia (1, 1))."""
    area, best_y = 0.0, 1.0
    # Barrido por x creciente: cada punto que baja el riesgo añade un rectángulo de área.
    for x, y in sorted((p[0], p[1]) for p in points if p[0] < 1 and p[1] < 1):
        if y < best_y:
            area += (1.0 - x) * (best_y - y)
            best_y = y
    return area


def hypervolume_3d(points: Sequence[Sequence[float]]) -> float:
    """Volumen dominado en el cubo unidad: se integra por cortes en el tercer objetivo."""
    # Entre dos niveles consecutivos del tercer objetivo, el corte es un hipervolumen 2D constante.
    levels = sorted({p[2] for p in points if p[2] < 1}) + [1.0]
    return sum(
        hypervolume_2d([p for p in points if p[2] <= low + EPS]) * (high - low)
        for low, high in zip(levels, levels[1:])
    )


def mean_pairwise_distance(points: Sequence[Sequence[float]]) -> float:
    """Diversidad del frente: distancia euclídea media entre todos los pares de soluciones."""
    pairs = list(itertools.combinations(points, 2))
    return sum(math.dist(a, b) for a, b in pairs) / len(pairs) if pairs else 0.0


def igd(front: Sequence[Sequence[float]], reference_front: Sequence[Sequence[float]]) -> float:
    """Distancia generacional invertida: lejanía media del frente de referencia al obtenido."""
    return sum(min(math.dist(r, p) for p in front) for r in reference_front) / len(reference_front)
