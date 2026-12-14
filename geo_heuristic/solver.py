"""Heurística geométrica: envolvente convexa + inserción más barata + descruce.

Idea: en un recorrido euclídeo óptimo los puntos de la envolvente convexa aparecen en su
mismo orden, y un recorrido óptimo no se cruza a sí mismo. Se parte de la envolvente
(barrido de Andrew), se insertan los destinos interiores donde menos encarecen y se
eliminan los cruces con el test de intersección de segmentos. Se repite con varios pesos
distancia/riesgo para obtener un frente y no una única ruta.
"""
from __future__ import annotations

from core.geometry import convex_hull, segments_cross
from core.model import Solution
from core.pareto import pareto_filter
from core.routing import Network

LAMBDAS = (1.0, 0.75, 0.5, 0.25, 0.0)      # peso de la distancia frente al riesgo


def cost_matrix(network: Network, lam: float) -> list[list[float]]:
    """Coste ponderado y normalizado del mejor movimiento entre cada par de paradas."""
    sd, sr = network.scale
    size = len(network.stops)
    return [[
        min((lam * m.distance / sd + (1 - lam) * m.risk / sr for m in network.moves[i][j]), default=0.0)
        for j in range(size)] for i in range(size)]


# Construye un orden de visita: envolvente convexa de las paradas más inserción más barata.
def hull_insertion(network: Network, cost: list[list[float]]) -> list[int]:
    points = [network.instance.vertices[s].point for s in network.stops]
    tour = convex_hull(points)
    if 0 not in tour:                                  # el hub puede ser interior
        tour = cheapest_insert(tour, 0, cost)
    pending = set(range(len(points))) - set(tour)
    while pending:
        # Inserción más barata: el par (punto, hueco) que menos alarga el circuito.
        best = min(
            ((cost[tour[k - 1]][p] + cost[p][tour[k]] - cost[tour[k - 1]][tour[k]], p, k)
             for p in pending for k in range(len(tour))),
        )
        tour.insert(best[2], best[1])
        pending.remove(best[1])
    # Se gira el circuito para que empiece en el hub y se devuelve solo el orden de los destinos.
    start = tour.index(0)
    return tour[start + 1:] + tour[:start]


# Inserta la parada p en el hueco del circuito donde menos lo encarece.
def cheapest_insert(tour: list[int], p: int, cost: list[list[float]]) -> list[int]:
    k = min(range(len(tour)), key=lambda k: cost[tour[k - 1]][p] + cost[p][tour[k]] - cost[tour[k - 1]][tour[k]])
    return tour[:k] + [p] + tour[k:]


def uncross(network: Network, order: list[int]) -> tuple[list[int], int]:
    """Deshace los cruces del circuito invirtiendo el tramo intermedio (movimiento 2-opt)."""
    points = [network.instance.vertices[s].point for s in network.stops]
    tour, fixed = [0, *order], 0
    improved = True
    # Se repite hasta que no queden cruces (con un tope de seguridad de inversiones).
    while improved and fixed < 10 * len(tour):
        improved = False
        for i in range(len(tour) - 1):
            for j in range(i + 2, len(tour)):
                a, b = points[tour[i]], points[tour[i + 1]]
                c, d = points[tour[j]], points[tour[(j + 1) % len(tour)]]
                # Las aristas (i, i+1) y (j, j+1) se cortan: invertir el tramo intermedio las descruza.
                if tour[i] != tour[(j + 1) % len(tour)] and segments_cross(a, b, c, d):
                    tour[i + 1:j + 1] = reversed(tour[i + 1:j + 1])
                    fixed, improved = fixed + 1, True
    return tour[1:], fixed


# Un orden candidato por cada peso distancia/riesgo, en los dos sentidos de recorrido.
def candidate_orders(network: Network) -> tuple[list[list[int]], int]:
    orders, crossings = [], 0
    for lam in LAMBDAS:
        order, fixed = uncross(network, hull_insertion(network, cost_matrix(network, lam)))
        crossings += fixed
        for candidate in (order, order[::-1]):          # el grafo es dirigido: ambos sentidos
            if candidate not in orders:
                orders.append(candidate)
    return orders, crossings


# Función principal de la heurística: genera los órdenes candidatos, evalúa cada uno de
# forma exacta y devuelve la unión no dominada de sus frentes junto con unas estadísticas.
def solve(network: Network, seed: int = 0) -> tuple[list[Solution], dict]:
    orders, crossings = candidate_orders(network)
    # Cada orden se evalúa de forma exacta (por dónde pasar y dónde recargar) y se unen los frentes.
    labels = [label for order in orders for label in network.front_for_order(order)]
    front = pareto_filter(labels, key=lambda label: label[:3])
    meta = {"orders_evaluated": len(orders), "crossings_removed": crossings}
    return [network.build_solution("geo_heuristic", label) for label in front], meta
