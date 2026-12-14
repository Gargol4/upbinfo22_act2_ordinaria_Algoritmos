"""Red de vuelo compartida por los tres algoritmos.

A partir de la instancia construye, una sola vez:
  1. el grafo de visibilidad (aristas que no tocan ninguna zona no-fly);
  2. los tramos Pareto-óptimos entre paradas (hub, destinos y estaciones);
  3. los movimientos posibles entre dos destinos consecutivos, con o sin recarga;
  4. cotas inferiores de distancia, riesgo y consumo entre paradas.
También evalúa un orden de visita fijo y valida soluciones de forma independiente.
"""
from __future__ import annotations

import bisect
import heapq
import math
from typing import NamedTuple

from .geometry import segment_hits_polygon
from .model import Instance, Solution
from .pareto import EPS, pareto_filter


class Leg(NamedTuple):
    """Camino entre dos paradas que solo atraviesa waypoints."""
    distance: float
    risk: float
    battery: float
    path: tuple[str, ...]


class Move(NamedTuple):
    """Paso entre dos destinos consecutivos: directo (q = 0) o con una recarga (q = 1)."""
    distance: float
    risk: float
    q: int
    need: float          # batería necesaria al salir
    out: float           # batería al llegar si q = 1 (si q = 0 es b - need)
    legs: tuple[Leg, ...]


def filter_labels(labels: list[tuple]) -> list[tuple]:
    """Etiquetas (D, R, Q, -batería, ...) no dominadas, en O(n log n) en lugar de O(n²).

    Se recorren por distancia creciente. Para cada nivel de recargas q se mantiene la
    escalera (riesgo creciente, batería creciente) de las etiquetas ya aceptadas con
    Q <= q: una etiqueta nueva está dominada si en su nivel hay alguna con menos riesgo
    y al menos la misma batería, lo que se consulta con una búsqueda binaria.
    """
    if not labels:
        return []
    # Orden por (D, R, Q, -batería): quien domina a una etiqueta aparece siempre antes.
    labels.sort(key=lambda item: item[:4])
    levels = [([], []) for _ in range(max(item[2] for item in labels) + 1)]
    kept = []
    for item in labels:
        risk, q, battery = item[1], item[2], -item[3]
        risks, batteries = levels[q]
        # ¿Hay una etiqueta aceptada con riesgo <= y batería >=? (La distancia ya es <= por el orden.)
        k = bisect.bisect_right(risks, risk + EPS)
        if k and batteries[k - 1] >= battery - EPS:
            continue
        kept.append(item)
        # La etiqueta aceptada entra en la escalera de su nivel y en las de más recargas,
        # eliminando los peldaños que deja obsoletos.
        for risks, batteries in levels[q:]:
            k = bisect.bisect_left(risks, risk)
            if k and batteries[k - 1] >= battery:
                continue
            end = k
            while end < len(risks) and batteries[end] <= battery:
                end += 1
            risks[k:end] = [risk]
            batteries[k:end] = [battery]
    return kept


# Todo el preprocesamiento se hace en el constructor; los algoritmos solo consultan sus tablas.
class Network:
    # Construye la red a partir de la instancia: visibilidad, tramos, movimientos, cotas y escalas.
    def __init__(self, instance: Instance):
        self.instance = instance
        self.capacity = instance.battery_capacity
        self.stops = [instance.hub, *instance.deliveries]      # índice 0 = hub, 1..N = destinos
        self.n = instance.n
        self.segment_tests = 0
        self.edges = self._visible_edges()
        self.legs = self._pareto_legs()
        self.moves = self._moves()
        self.lb_distance, self.lb_risk, self.lb_battery = self._closure_bounds()
        self.scale = self._scales()
        self._scalar_moves: dict[tuple, list] = {}

    # ------------------------------------------------------------ 1. visibilidad
    def _visible_edges(self) -> dict[str, list[tuple[str, tuple[float, float, float]]]]:
        """Descarta las aristas cuyo segmento toca un polígono no-fly."""
        vertices, polygons = self.instance.vertices, self.instance.no_fly
        # El test geométrico es simétrico: se hace una vez por par y sirve para los dos sentidos.
        clear: dict[frozenset, bool] = {}
        adjacency: dict[str, list] = {v: [] for v in vertices}
        for (u, v), weights in self.instance.edges.items():
            key = frozenset((u, v))
            if key not in clear:
                self.segment_tests += 1
                a, b = vertices[u].point, vertices[v].point
                clear[key] = not any(segment_hits_polygon(a, b, polygon) for polygon in polygons)
            if clear[key]:
                adjacency[u].append((v, weights))
        self.visible_pairs = sum(clear.values())
        self.blocked_pairs = len(clear) - self.visible_pairs
        return adjacency

    # ------------------------------------------------------------ 2. tramos Pareto
    def _pareto_legs(self) -> dict[tuple[str, str], list[Leg]]:
        """Caminos mínimos multiobjetivo (etiquetas de Pareto) de cada parada a las demás.

        Las paradas intermedias no se atraviesan: un tramo solo pasa por waypoints.
        """
        kinds = {v.id: v.kind for v in self.instance.vertices.values()}
        terminals = [v for v, kind in kinds.items() if kind != "waypoint"]
        legs: dict[tuple[str, str], list[Leg]] = {}
        for source in terminals:
            labels: dict[str, list[tuple[float, float, float]]] = {v: [] for v in kinds}
            found: dict[str, list[Leg]] = {t: [] for t in terminals}
            # Dijkstra multiobjetivo: la cola guarda etiquetas (d, r, c, camino) en orden lexicográfico.
            heap: list[tuple[float, float, float, tuple[str, ...]]] = [(0.0, 0.0, 0.0, (source,))]
            while heap:
                d, r, c, path = heapq.heappop(heap)
                node = path[-1]
                # Una etiqueta dominada por otra ya fijada en el mismo vértice no puede dar tramos nuevos.
                if any(ld <= d + EPS and lr <= r + EPS and lc <= c + EPS for ld, lr, lc in labels[node]):
                    continue
                labels[node].append((d, r, c))
                # Al llegar a otra parada el tramo termina: no se sigue expandiendo a través de ella.
                if node != source and kinds[node] != "waypoint":
                    found[node].append(Leg(d, r, c, path))
                    continue
                for target, (wd, wr, wc) in self.edges[node]:
                    # Sin ciclos y sin superar la batería: un tramo se vuela con una sola carga.
                    if target not in path and c + wc <= self.capacity + EPS:
                        heapq.heappush(heap, (d + wd, r + wr, c + wc, path + (target,)))
            for target in terminals:
                if target != source:
                    legs[(source, target)] = found[target]
        return legs

    # ------------------------------------------------------------ 3. movimientos
    def _moves(self) -> list[list[list[Move]]]:
        """moves[i][j]: formas no dominadas de ir de la parada i a la j (índices de `stops`)."""
        stations = self.instance.stations
        table: list[list[list[Move]]] = [[[] for _ in self.stops] for _ in self.stops]
        for i, u in enumerate(self.stops):
            for j, v in enumerate(self.stops):
                if i == j:
                    continue
                # Directo: un único tramo. Con recarga: tramo hasta una estación más tramo desde ella;
                # se necesita batería para el primero y se llega con la capacidad menos el segundo.
                direct = [Move(l.distance, l.risk, 0, l.battery, 0.0, (l,)) for l in self.legs[(u, v)]]
                recharge = [
                    Move(a.distance + b.distance, a.risk + b.risk, 1, a.battery, self.capacity - b.battery, (a, b))
                    for s in stations for a in self.legs[(u, s)] for b in self.legs[(s, v)]
                ]
                recharge = pareto_filter(recharge, key=lambda m: (m.distance, m.risk, m.need, -m.out))
                table[i][j] = sorted(direct) + sorted(recharge)
        return table

    # ------------------------------------------------------------ 4. cotas
    def _closure_bounds(self) -> tuple[list[list[float]], ...]:
        """Floyd-Warshall por objetivo sobre todo el grafo visible.

        Permite pasar por cualquier vértice, así que es una cota inferior válida del coste
        de ir de una parada a otra, se haga como se haga.
        """
        ids = list(self.instance.vertices)
        position = {v: k for k, v in enumerate(ids)}
        result = []
        for objective in range(3):
            dist = [[math.inf] * len(ids) for _ in ids]
            for u in ids:
                dist[position[u]][position[u]] = 0.0
                for v, weights in self.edges[u]:
                    dist[position[u]][position[v]] = weights[objective]
            # Triple bucle de Floyd-Warshall, O(|V|³): se relaja cada par pasando por el vértice k.
            for k in range(len(ids)):
                row_k = dist[k]
                for row in dist:
                    through = row[k]
                    if through < math.inf:
                        for j, value in enumerate(row_k):
                            if through + value < row[j]:
                                row[j] = through + value
            stops = [position[s] for s in self.stops]
            result.append([[dist[a][b] for b in stops] for a in stops])
        return tuple(result)

    def _scales(self) -> tuple[float, float]:
        """Escalas típicas de distancia y riesgo para combinar objetivos en las heurísticas."""
        best = [min(self.moves[i][j]) for i in range(len(self.stops)) for j in range(len(self.stops)) if self.moves[i][j]]
        return (sum(m.distance for m in best) / len(best), sum(m.risk for m in best) / len(best))

    # ------------------------------------------------------------ evaluación de órdenes
    def front_for_order(self, order: list[int]) -> list[tuple]:
        """Frente de Pareto exacto de un orden de visita fijo (programación dinámica).

        Propaga etiquetas (D, R, Q, -batería) y devuelve las no dominadas en (D, R, Q).
        Cada etiqueta guarda su predecesora y el movimiento usado para reconstruir la ruta.
        """
        labels = [(0.0, 0.0, 0, -self.capacity, None, None)]
        previous = 0
        # Una etapa por parada del orden, más la vuelta final al hub (índice 0).
        for stop in [*order, 0]:
            extended = []
            for label in labels:
                battery = -label[3]
                for move in self.moves[previous][stop]:
                    if move.need <= battery + EPS:
                        left = move.out if move.q else battery - move.need
                        extended.append((label[0] + move.distance, label[1] + move.risk, label[2] + move.q, -left, label, move))
            labels = filter_labels(extended)
            previous = stop
        return pareto_filter(labels, key=lambda item: item[:3])

    def scalar_moves(self, weights: tuple[float, float, float]) -> list[list[list[tuple]]]:
        """Movimientos reducidos a (coste ponderado, batería necesaria, batería final)."""
        if weights not in self._scalar_moves:
            wd, wr, wq = weights
            table = [[[] for _ in self.stops] for _ in self.stops]
            for i in range(len(self.stops)):
                for j in range(len(self.stops)):
                    options = [(wd * m.distance + wr * m.risk + wq * m.q, m.need, -m.out, m) for m in self.moves[i][j]]
                    # Directos y con recarga se filtran por separado: no son comparables entre sí,
                    # porque la batería que deja un directo depende de la que se traía.
                    direct = pareto_filter([o for o in options if not o[3].q], key=lambda o: o[:2])
                    recharge = pareto_filter([o for o in options if o[3].q], key=lambda o: o[:3])
                    table[i][j] = [(cost, need, m.q, m.out, m.distance, m.risk) for cost, need, _, m in direct + recharge]
            self._scalar_moves[weights] = table
        return self._scalar_moves[weights]

    def order_cost(self, order: list[int], weights: tuple[float, float, float]) -> tuple[float, float, float, int] | None:
        """Mejor valor de wd·D + wr·R + wq·Q para un orden fijo; None si no es factible.

        Las etiquetas (coste, batería) forman una escalera: se conserva una etiqueta solo
        si deja más batería que todas las más baratas.
        """
        table = self.scalar_moves(weights)
        labels = [(0.0, -self.capacity, 0.0, 0.0, 0)]            # (coste, -batería, D, R, Q)
        previous = 0
        for stop in [*order, 0]:
            extended = []
            options = table[previous][stop]
            for cost, negative, dist, risk, q in labels:
                for m_cost, need, m_q, out, m_dist, m_risk in options:
                    if need + negative <= EPS:
                        extended.append((cost + m_cost, -out if m_q else negative + need, dist + m_dist, risk + m_risk, q + m_q))
            if not extended:
                return None
            extended.sort()
            # Escalera coste/batería: tras ordenar por coste, solo se guarda quien deja más batería
            # que todas las anteriores (la batería se almacena con signo negativo).
            labels, most = [], 1.0
            for item in extended:
                if item[1] < most - EPS:
                    labels.append(item)
                    most = item[1]
            previous = stop
        cost, _, dist, risk, q = labels[0]
        return (cost, dist, risk, q)

    # ------------------------------------------------------------ soluciones
    def build_solution(self, algorithm: str, label: tuple, meta: dict | None = None) -> Solution:
        """Reconstruye la ruta completa siguiendo la cadena de etiquetas hasta el origen."""
        moves: list[Move] = []
        node = label
        # Se recorren las etiquetas hacia atrás recogiendo el movimiento usado en cada paso.
        while node[5] is not None:
            moves.append(node[5])
            node = node[4]
        route, recharges_at, order = [self.instance.hub], [], []
        for move in reversed(moves):
            for k, leg in enumerate(move.legs):
                route += leg.path[1:]
                # El final de un tramo que no es el último del movimiento es una estación donde se recarga.
                if k < len(move.legs) - 1:
                    recharges_at.append(len(route) - 1)
            if route[-1] != self.instance.hub:
                order.append(route[-1])
        return Solution(algorithm, order, route, recharges_at, label[0], label[1], label[2], meta or {})

    def validate(self, solution: Solution) -> None:
        """Comprueba una solución desde cero, sin usar nada de lo precalculado.

        Verificar es polinómico (O(longitud de la ruta · lados de polígono)), como
        corresponde a un problema de la clase NP.
        """
        instance, route = self.instance, solution.route
        if route[0] != instance.hub or route[-1] != instance.hub or instance.hub in route[1:-1]:
            raise ValueError("La ruta debe empezar y terminar en el hub sin pasar por él")
        # Circuito hamiltoniano sobre los destinos: todos, una sola vez y en el orden declarado.
        visited = [v for v in route if instance.vertices[v].kind == "delivery"]
        if sorted(visited) != sorted(instance.deliveries) or visited != solution.order:
            raise ValueError("Cada destino debe visitarse exactamente una vez")
        battery, distance, risk = instance.battery_capacity, 0.0, 0.0
        # Se vuela la ruta arista a arista: existencia, zonas no-fly, batería y recargas.
        for k, (u, v) in enumerate(zip(route, route[1:])):
            if (u, v) not in instance.edges:
                raise ValueError(f"No existe la arista {u} -> {v}")
            a, b = instance.vertices[u].point, instance.vertices[v].point
            if any(segment_hits_polygon(a, b, polygon) for polygon in instance.no_fly):
                raise ValueError(f"El tramo {u} -> {v} invade una zona no-fly")
            wd, wr, wc = instance.edges[(u, v)]
            distance, risk, battery = distance + wd, risk + wr, battery - wc
            if battery < -1e-6:
                raise ValueError(f"Batería agotada al llegar a {v}")
            if k + 1 in solution.recharges_at:
                if instance.vertices[v].kind != "station":
                    raise ValueError(f"Solo se puede recargar en estaciones, no en {v}")
                battery = instance.battery_capacity
        if len(solution.recharges_at) != solution.recharges:
            raise ValueError("El número de recargas no coincide con la ruta")
        if abs(distance - solution.distance) > 1e-6 or abs(risk - solution.risk) > 1e-6:
            raise ValueError("Los objetivos declarados no coinciden con la ruta")
