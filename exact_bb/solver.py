"""Método exacto: ramificación y poda multiobjetivo (backtracking en profundidad).

Cada nodo del árbol es una ruta parcial: (parada actual, destinos visitados, D, R, Q, batería).
Ramificar es elegir el siguiente destino y la forma de llegar a él (directo o con recarga).
Un nodo se descarta por tres motivos:
  1. factibilidad: la batería no alcanza para ningún movimiento;
  2. cota: ninguna forma de completar la ruta puede mejorar el frente ya encontrado;
  3. dominancia: otra ruta parcial llegó al mismo estado (parada, visitados) con valores
     iguales o mejores en distancia, riesgo, recargas y batería.
Si la búsqueda termina sin agotar el límite de nodos, el frente devuelto es el frente de
Pareto exacto de la instancia.
"""
from __future__ import annotations

import bisect
import math
import time

import numpy as np

from core.model import Solution
from core.pareto import EPS, Staircase
from core.routing import Network
from geo_heuristic.solver import solve as geo_solve

BOUND_WEIGHTS = (0.8, 0.5, 0.2)     # cotas ponderadas además de las de D y R
# A partir de este N la tabla de Held-Karp se guarda en float32 (mitad de memoria).
COMPACT_FROM = 15
HELD_KARP_LIMIT = 20                              # hasta este N las cotas se calculan con Held-Karp
NODE_LIMIT = 40_000                               # solo cuando no hay cota de Held-Karp (N > 20)


def held_karp(matrix: list[list[float]], n: int):
    """h[mask][i]: coste mínimo de salir de i, visitar los destinos de mask y volver al hub.

    Recurrencia de Bellman-Held-Karp:  h(S, i) = min_{j en S} m[i][j] + h(S - {j}, j),
    con h(vacío, i) = m[i][0].  Coste O(2^N · N²) en tiempo y O(2^N · N) en memoria.
    Los subconjuntos se procesan por tamaño creciente y cada capa se calcula de forma
    vectorizada. A partir de N = 16 se guarda en precisión simple para ahorrar memoria y
    se rebaja una millonésima para que el redondeo nunca sobrestime la cota.
    """
    compact = n > COMPACT_FROM
    costs = np.array(matrix, dtype=np.float64)
    table = np.full((1 << n, n + 1), np.inf, dtype=np.float32 if compact else np.float64)
    # Caso base: sin destinos pendientes solo queda volver al hub (columna 0).
    table[0] = costs[:, 0]
    # Cada subconjunto de destinos es una máscara de bits; sizes[mask] = cuántos contiene.
    masks = np.arange(1 << n, dtype=np.int64)
    sizes = np.zeros(1 << n, dtype=np.int8)
    for j in range(n):
        sizes += ((masks >> j) & 1).astype(np.int8)
    # Capas por tamaño creciente: al calcular una capa, la anterior ya está completa.
    for size in range(1, n + 1):
        layer = masks[sizes == size]
        for j in range(n):
            # Subconjuntos de la capa que contienen j: se prueba j como siguiente destino,
            # para todas las paradas de origen a la vez (una fila de la tabla por máscara).
            chosen = layer[(layer >> j) & 1 == 1]
            candidate = table[chosen ^ (1 << j), j + 1][:, None] + costs[:, j + 1][None, :]
            table[chosen] = np.minimum(table[chosen], candidate)
    # Con float32 se rebaja la tabla una millonésima: una cota inferior nunca debe pasarse.
    if compact:
        table *= np.float32(1 - 1e-6)
        return table
    return table.tolist()


class SimpleBound:
    """Cota barata para instancias grandes: cada parada pendiente paga su arista de salida mínima.

    Se usa como tabla[mask][i], igual que la de Held-Karp, pero cuesta O(N) y no O(2^N).
    """

    # Precalcula la arista de salida más barata de cada parada.
    def __init__(self, matrix: list[list[float]], n: int):
        # Arista de salida más barata de cada parada.
        self.cheapest = [min(value for j, value in enumerate(row) if j != i) for i, row in enumerate(matrix)]
        self.n = n
        self.cache: dict[int, list[float]] = {}

    # Fila de cotas para un conjunto de pendientes (se calcula una vez y se guarda).
    def __getitem__(self, mask: int) -> list[float]:
        row = self.cache.get(mask)
        if row is None:
            pending = sum(self.cheapest[j] for j in range(1, self.n + 1) if mask >> (j - 1) & 1)
            row = self.cache[mask] = [pending + value for value in self.cheapest]
        return row


# Función principal del método exacto. Prepara las tablas de cotas, arranca con el frente
# de la heurística geométrica y recorre en profundidad el árbol de rutas parciales podando
# por batería, cota y dominancia. Devuelve las soluciones del frente y las estadísticas de
# la búsqueda ('complete' indica si terminó y, por tanto, si el frente es el exacto).
def solve(network: Network, seed: int = 0, node_limit: int | None = None, time_limit: float = 900.0,
          warm_start: bool = True) -> tuple[list[Solution], dict]:
    n, capacity, moves = network.n, network.capacity, network.moves
    # Con Held-Karp la búsqueda termina sola; sin ella (N > 20) se limita el número de nodos.
    if node_limit is None:
        node_limit = 10 ** 9 if n <= HELD_KARP_LIMIT else NODE_LIMIT
    sd, sr = network.scale
    size = n + 1
    # Matrices escalares entre paradas: para cada par, el mejor movimiento según la distancia,
    # el riesgo y tres combinaciones ponderadas de ambos. Cada una da una cota inferior válida.
    min_d = [[min((m.distance for m in moves[i][j]), default=0.0) for j in range(size)] for i in range(size)]
    min_r = [[min((m.risk for m in moves[i][j]), default=0.0) for j in range(size)] for i in range(size)]
    combos = [(lam / sd, (1 - lam) / sr) for lam in BOUND_WEIGHTS]
    weighted = [[[min((a * m.distance + b * m.risk for m in moves[i][j]), default=0.0) for j in range(size)]
                 for i in range(size)] for a, b in combos]
    # Una tabla de cotas por matriz: h_d (distancia), h_r (riesgo), h_c (consumo de batería)
    # y h_w (ponderadas). tabla[pendientes][parada] = coste mínimo de terminar el circuito.
    make = (lambda matrix: held_karp(matrix, n)) if n <= HELD_KARP_LIMIT else (lambda matrix: SimpleBound(matrix, n))
    h_d, h_r, h_c = make(min_d), make(min_r), make(network.lb_battery)
    h_w = [make(matrix) for matrix in weighted]
    guide = h_w[len(h_w) // 2]

    # Frente provisional (cota superior) y, para cada punto, la información para reconstruir su ruta.
    archive = Staircase()
    payload: dict[tuple, tuple] = {}
    stats = {"nodes": 0, "pruned_bound": 0, "pruned_dominance": 0, "pruned_battery": 0, "leaves": 0, "improvements": 0}
    if warm_start:                                     # cota superior inicial: heurística geométrica
        for solution in geo_solve(network)[0]:
            archive.add(solution.objectives)
            payload[solution.objectives] = solution
    stats["warm_start_points"] = len(archive.points)

    def hopeless(lb_d: float, lb_r: float, lb_q: int, lb_w: list[float]) -> bool:
        """Cierto si toda la región alcanzable {D>=lb_d, R>=lb_r, a·D+b·R>=lb_w} está ya dominada.

        La parte no dominada del plano son los cuadrantes abiertos bajo las esquinas
        interiores de la escalera; basta comprobar si alguna esquina cae dentro de la región.
        """
        # Solo pueden dominar al nodo las soluciones con, como mucho, las recargas que él necesitará.
        xs, ys = archive._level(lb_q)
        if not xs:
            return False
        # Si la región asoma por la izquierda o por debajo de la escalera, hay sitio para un punto nuevo.
        if lb_d < xs[0] - EPS or lb_r < ys[-1] - EPS:
            return False
        k = bisect.bisect_right(xs, lb_d + EPS)        # esquinas (xs[i], ys[i-1]) con xs[i] > lb_d
        for i in range(k, len(xs)):
            corner_r = ys[i - 1]
            if corner_r <= lb_r + EPS:
                break
            corner_d = xs[i]
            if all(a * corner_d + b * corner_r > low + EPS for (a, b), low in zip(combos, lb_w)):
                return False
        return True

    # Poda por dominancia: mejores etiquetas (D, R, Q, -batería) vistas en cada estado (parada, pendientes).
    seen: dict[tuple[int, int], list[tuple[float, float, int, float]]] = {}
    started = time.perf_counter()
    complete = True

    def expand(current: int, mask: int, label: tuple) -> None:
        """label = (D, R, Q, -batería, etiqueta anterior, movimiento)."""
        nonlocal complete
        if not complete:
            return
        stats["nodes"] += 1
        # Corte por límite de nodos o de tiempo: el resultado deja de estar certificado.
        if stats["nodes"] >= node_limit or (stats["nodes"] % 4096 == 0 and time.perf_counter() - started > time_limit):
            complete = False
            return
        dist, risk, q, battery = label[0], label[1], label[2], -label[3]
        if mask == 0:                                   # solo queda volver al hub
            for move in moves[current][0]:
                if move.need <= battery + EPS:
                    point = (dist + move.distance, risk + move.risk, q + move.q)
                    stats["leaves"] += 1
                    if archive.add(point):
                        stats["improvements"] += 1
                        payload[point] = (*point, 0.0, label, move)
            return
        # Ramificación: un hijo por cada destino pendiente y cada movimiento factible hacia él.
        children = []
        for j in range(1, n + 1):
            bit = 1 << (j - 1)
            if not mask & bit:
                continue
            rest = mask ^ bit
            for move in moves[current][j]:
                if move.need > battery + EPS:
                    stats["pruned_battery"] += 1
                    continue
                new_d, new_r, new_q = dist + move.distance, risk + move.risk, q + move.q
                # Batería al llegar: la que deja la recarga, o la que se traía menos lo gastado.
                left = move.out if move.q else battery - move.need
                # Cota de recargas: lo que falta por consumir no cabe en la batería actual.
                lb_q = new_q + max(0, math.ceil((h_c[rest][j] - left) / capacity - 1e-9))
                # Cotas inferiores de lo que valdrá cualquier circuito que complete este hijo.
                lb_d, lb_r = new_d + h_d[rest][j], new_r + h_r[rest][j]
                lb_w = [a * new_d + b * new_r + table[rest][j] for (a, b), table in zip(combos, h_w)]
                if hopeless(lb_d, lb_r, lb_q, lb_w):
                    stats["pruned_bound"] += 1
                    continue
                children.append((lb_w[len(lb_w) // 2] + 0.3 * lb_q, j, rest, (new_d, new_r, new_q, -left, label, move), (lb_d, lb_r, lb_q, lb_w)))
        children.sort(key=lambda child: child[0])       # primero la rama más prometedora
        for _, j, rest, child, bound in children:
            if hopeless(*bound):                        # el frente puede haber mejorado entretanto
                stats["pruned_bound"] += 1
                continue
            # Dominancia entre rutas parciales que llegan al mismo estado: si otra es igual o mejor
            # en todo, esta rama no puede aportar nada; si esta es mejor, sustituye a las que supera.
            bucket = seen.setdefault((j, rest), [])
            d, r, qq, nb = child[:4]
            if any(od <= d + EPS and orr <= r + EPS and oq <= qq and ob <= nb + EPS for od, orr, oq, ob in bucket):
                stats["pruned_dominance"] += 1
                continue
            bucket[:] = [o for o in bucket if not (d <= o[0] + EPS and r <= o[1] + EPS and qq <= o[2] and nb <= o[3] + EPS)]
            bucket.append((d, r, qq, nb))
            expand(j, rest, child)

    # Raíz: en el hub, con todos los destinos pendientes y la batería llena.
    expand(0, (1 << n) - 1, (0.0, 0.0, 0, -capacity, None, None))
    solutions = []
    for point in sorted(archive.points):
        # Un punto procede del arranque en caliente (ya es una Solution) o de la búsqueda (etiqueta).
        item = payload[point]
        solutions.append(item if isinstance(item, Solution) else network.build_solution("exact_bb", item))
    for solution in solutions:
        solution.algorithm = "exact_bb"
    meta = {**stats, "complete": complete, "bound": "held-karp" if n <= HELD_KARP_LIMIT else "min-out"}
    return solutions, meta
