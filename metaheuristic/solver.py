"""Metaheurística: recocido simulado multiobjetivo con archivo al estilo NSGA-II.

Se lanza un recocido (simulated annealing) por cada vector de pesos de una fórmula
ponderada wd·D + wr·R + wq·Q. Todos los órdenes aceptados compiten por entrar en una
élite de tamaño fijo que se mantiene con la selección de NSGA-II (ordenación por frentes
y distancia de apiñamiento). Al final, cada orden de la élite se expande a su frente
exacto con programación dinámica.
"""
from __future__ import annotations

import math
import random

from core.model import Solution
from core.pareto import nsga2_select, pareto_filter
from core.routing import Network
from geo_heuristic.solver import candidate_orders

# (peso distancia, peso riesgo, peso recargas) antes de normalizar. Los tres últimos
# vectores penalizan tanto las recargas que equivalen a minimizarlas primero (orden
# lexicográfico): sin ellos se pierde a menudo la parte del frente con menos paradas.
WEIGHTS = ((1.0, 0.0, 0.05), (0.8, 0.2, 0.05), (0.5, 0.5, 0.05), (0.2, 0.8, 0.05), (0.0, 1.0, 0.05),
           (0.4, 0.4, 5.0), (1.0, 0.0, 5.0), (0.0, 1.0, 5.0))
# Parámetros del recocido: tamaño de la élite, factor de enfriamiento e iteraciones por destino.
ELITE_SIZE = 16
COOLING = 0.97
ITERATIONS_PER_DELIVERY = 200
START_WORSENING = 0.02      # empeoramiento relativo que al principio se acepta con probabilidad 1/2


def neighbour(order: list[int], rng: random.Random) -> list[int]:
    """Vecino aleatorio: intercambio, inversión de un tramo (2-opt) o traslado de un bloque (or-opt)."""
    n = len(order)
    # Dos posiciones distintas del orden, i < j.
    i, j = sorted(rng.sample(range(n), 2))
    kind = rng.random()
    # 25 % intercambio, 40 % inversión de tramo, 35 % traslado de un bloque de 1 a 3 destinos.
    if kind < 0.25:
        new = order[:]
        new[i], new[j] = new[j], new[i]
    elif kind < 0.65:
        new = order[:i] + order[i:j + 1][::-1] + order[j + 1:]
    else:
        length = min(rng.randint(1, 3), n - 1)
        start = rng.randrange(n - length + 1)
        block, rest = order[start:start + length], order[:start] + order[start + length:]
        position = rng.randrange(len(rest) + 1)
        new = rest[:position] + block + rest[position:]
    return new


# Función principal de la metaheurística: lanza un recocido simulado por cada vector de
# pesos, guarda los mejores órdenes en una élite y devuelve el frente que resulta de
# expandirlos. La semilla fija el generador aleatorio, así que el resultado es reproducible.
def solve(network: Network, seed: int = 0, iterations: int | None = None) -> tuple[list[Solution], dict]:
    rng = random.Random(seed)
    n = network.n
    iterations = iterations or ITERATIONS_PER_DELIVERY * n                      # por vector de pesos
    sd, sr = network.scale
    # Puntos de partida: los órdenes de la heurística geométrica.
    starts, _ = candidate_orders(network)
    elite: dict[tuple, tuple] = {}                          # orden -> (D, R, Q)
    evaluations = accepted = 0

    # Guarda un orden en la élite; cuando crece demasiado se reduce con la selección de NSGA-II.
    def remember(order: list[int], point: tuple) -> None:
        elite[tuple(order)] = point
        if len(elite) > 2 * ELITE_SIZE:                     # poda perezosa con NSGA-II
            keys = list(elite)
            keep = nsga2_select([(elite[k][0] / sd, elite[k][1] / sr, elite[k][2]) for k in keys], ELITE_SIZE)
            kept = {keys[k]: elite[keys[k]] for k in keep}
            elite.clear()
            elite.update(kept)

    # Un recocido independiente por cada vector de pesos (fórmula ponderada).
    for wd, wr, wq in WEIGHTS:
        weights = (wd / sd, wr / sr, wq)
        # Se parte del orden inicial que mejor puntúa con estos pesos.
        scored = [(network.order_cost(order, weights), order) for order in starts]
        value, current = min(((s, o) for s, o in scored if s is not None), key=lambda item: item[0][0])
        best_value, best = value, current
        remember(current, value[1:])
        # Temperatura inicial: un empeoramiento del 2 % se acepta con probabilidad 1/2
        # (e^(-delta/T) = 1/2  =>  T = delta / ln 2). Se enfría en 150 escalones.
        temperature = START_WORSENING * value[0] / math.log(2)
        step = max(1, iterations // 150)
        for it in range(iterations):
            candidate = neighbour(current, rng)
            result = network.order_cost(candidate, weights)
            evaluations += 1
            # Orden infactible (la batería no alcanza en algún paso): se descarta.
            if result is None:
                continue
            delta = result[0] - value[0]
            # Criterio de Metropolis: siempre se acepta si mejora; si empeora, con prob. e^(-delta/T).
            if delta <= 0 or rng.random() < math.exp(-delta / temperature):
                current, value = candidate, result
                accepted += 1
                if value[0] < best_value[0] - 1e-12:
                    best_value, best = value, current
                    remember(current, value[1:])
            if (it + 1) % step == 0:
                temperature *= COOLING
        remember(best, best_value[1:])

    # Selección final de la élite y expansión de cada orden a su frente exacto.
    keys = list(elite)
    keep = nsga2_select([(elite[k][0] / sd, elite[k][1] / sr, elite[k][2]) for k in keys], min(ELITE_SIZE, len(keys)))
    orders = [list(keys[k]) for k in keep]
    labels = [label for order in orders for label in network.front_for_order(order)]
    front = pareto_filter(labels, key=lambda label: label[:3])
    meta = {"evaluations": evaluations, "accepted": accepted, "elite_orders": len(orders), "iterations_per_weight": iterations}
    return [network.build_solution("metaheuristic", label) for label in front], meta
