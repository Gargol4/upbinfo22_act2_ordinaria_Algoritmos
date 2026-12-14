"""Pruebas unitarias. Se lanzan con `python3 main.py test`."""
from __future__ import annotations

import itertools
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import main
from core import geometry as geo
from core import pareto
from core.model import Instance
from core.routing import Network, filter_labels
from exact_bb.solver import held_karp, solve as solve_exact
from geo_heuristic.solver import solve as solve_geometric, uncross
from metaheuristic.solver import solve as solve_metaheuristic

L_SHAPE = [(0, 0), (4, 0), (4, 2), (2, 2), (2, 4), (0, 4)]


# Instancia pequeña generada al vuelo para poder compararla con la fuerza bruta.
def small_network(n: int, seed: int = 7) -> Network:
    """Instancia pequeña creada al vuelo con el mismo generador que las oficiales."""
    data = main.build_instance(f"test{n}", n, main.delivery_points(n, seed), seed)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "t.json"
        main.write_instance(data, path)
        return Network(Instance.from_json(path))


# Frente de referencia: se evalúan los N! órdenes de visita uno a uno.
def brute_force(network: Network) -> list[tuple]:
    """Frente exacto por enumeración de los N! órdenes de visita."""
    points = []
    for order in itertools.permutations(range(1, network.n + 1)):
        points += [label[:3] for label in network.front_for_order(list(order))]
    return sorted((round(d, 6), round(r, 6), q) for d, r, q in pareto.pareto_filter(points))


# Objetivos de una lista de soluciones, redondeados y ordenados, para poder compararlos.
def rounded(solutions) -> list[tuple]:
    return sorted((round(s.distance, 6), round(s.risk, 6), s.recharges) for s in solutions)


# Pruebas de las primitivas geométricas.
class GeometryTest(unittest.TestCase):
    # Intersección de segmentos: cruce, contacto, solape colineal y casos sin contacto.
    def test_segment_intersection(self):
        self.assertTrue(geo.segments_intersect((0, 0), (2, 2), (0, 2), (2, 0)))      # cruce propio
        self.assertTrue(geo.segments_intersect((0, 0), (2, 0), (1, 0), (1, 3)))      # contacto en T
        self.assertTrue(geo.segments_intersect((0, 0), (2, 0), (1, 0), (3, 0)))      # solape colineal
        self.assertFalse(geo.segments_intersect((0, 0), (1, 0), (2, 0), (3, 0)))     # colineales separados
        self.assertFalse(geo.segments_intersect((0, 0), (1, 1), (2, 0), (3, 1)))     # paralelos
        self.assertFalse(geo.segments_cross((0, 0), (2, 0), (1, 0), (1, 3)))         # tocar no es cruzar

    # Punto dentro, fuera y sobre el borde de un polígono cóncavo (en L).
    def test_point_in_concave_polygon(self):
        self.assertTrue(geo.point_in_polygon((1, 1), L_SHAPE))
        self.assertTrue(geo.point_in_polygon((1, 3), L_SHAPE))
        self.assertFalse(geo.point_in_polygon((3, 3), L_SHAPE))                      # hueco de la L
        self.assertTrue(geo.point_in_polygon((4, 1), L_SHAPE))                       # el borde cuenta

    # Un segmento toca un polígono si lo corta, lo roza o queda dentro.
    def test_segment_against_polygon(self):
        self.assertTrue(geo.segment_hits_polygon((-1, 1), (5, 1), L_SHAPE))          # lo atraviesa
        self.assertTrue(geo.segment_hits_polygon((0.5, 0.5), (1.5, 1.5), L_SHAPE))   # totalmente dentro
        self.assertTrue(geo.segment_hits_polygon((4, -1), (4, 5), L_SHAPE))          # roza un lado
        self.assertFalse(geo.segment_hits_polygon((2.5, 4), (4, 2.5), L_SHAPE))      # pasa por el hueco
        self.assertFalse(geo.segment_hits_polygon((5, 0), (5, 4), L_SHAPE))

    # Área con signo, envolvente convexa y longitud de cuerda dentro de un círculo.
    def test_area_hull_and_chord(self):
        self.assertAlmostEqual(geo.polygon_area(L_SHAPE), 12.0)
        self.assertAlmostEqual(geo.polygon_area(L_SHAPE[::-1]), -12.0)
        points = [(0, 0), (4, 0), (4, 4), (0, 4), (2, 2), (1, 3)]
        self.assertEqual(sorted(geo.convex_hull(points)), [0, 1, 2, 3])
        self.assertAlmostEqual(geo.chord_in_circle((-5, 0), (5, 0), (0, 0), 2), 4.0)
        self.assertAlmostEqual(geo.chord_in_circle((0, 0), (5, 0), (0, 0), 2), 2.0)
        self.assertAlmostEqual(geo.chord_in_circle((-5, 3), (5, 3), (0, 0), 2), 0.0)


# Pruebas de dominancia, NSGA-II e indicadores de calidad.
class ParetoTest(unittest.TestCase):
    # Relación de dominancia y filtrado de puntos no dominados.
    def test_dominance_and_filter(self):
        self.assertTrue(pareto.dominates((1, 1, 0), (1, 2, 0)))
        self.assertFalse(pareto.dominates((1, 1, 0), (1, 1, 0)))
        self.assertFalse(pareto.dominates((1, 3, 0), (2, 2, 0)))
        points = [(1, 5, 1), (2, 4, 1), (3, 4, 1), (2, 6, 0), (1, 5, 1)]
        self.assertEqual(pareto.pareto_filter(points), [(1, 5, 1), (2, 4, 1), (2, 6, 0)])

    # Ordenación por frentes, distancia de apiñamiento y selección de NSGA-II.
    def test_nsga2(self):
        points = [(1, 4), (2, 3), (4, 1), (3, 3), (5, 5)]
        self.assertEqual(pareto.fast_non_dominated_sort(points), [[0, 1, 2], [3], [4]])
        crowd = pareto.crowding_distance([(1, 4), (2, 3), (4, 1)])
        self.assertEqual(crowd[0], float("inf"))
        self.assertAlmostEqual(crowd[1], 2.0)
        self.assertEqual(sorted(pareto.nsga2_select(points, 4)), [0, 1, 2, 3])

    # Hipervolumen 2D y 3D y diversidad en casos calculables a mano.
    def test_hypervolume(self):
        self.assertAlmostEqual(pareto.hypervolume_2d([(0.5, 0.5)]), 0.25)
        self.assertAlmostEqual(pareto.hypervolume_2d([(0.2, 0.6), (0.6, 0.2)]), 0.48)
        self.assertAlmostEqual(pareto.hypervolume_3d([(0.5, 0.5, 0.5)]), 0.125)
        self.assertAlmostEqual(pareto.mean_pairwise_distance([(0, 0), (3, 4)]), 5.0)

    # El frente indexado acepta puntos nuevos y rechaza los dominados.
    def test_staircase(self):
        stairs = pareto.Staircase()
        self.assertTrue(stairs.add((10, 5, 1)))
        self.assertTrue(stairs.add((8, 7, 2)))
        self.assertFalse(stairs.add((11, 5, 1)))
        self.assertTrue(stairs.covers(12, 6, 1))
        self.assertFalse(stairs.covers(12, 6, 0))          # con menos recargas nadie lo cubre
        self.assertFalse(stairs.covers(9, 6, 2))

    # El filtro rápido de etiquetas da lo mismo que aplicar la definición de dominancia.
    def test_fast_label_filter_matches_definition(self):
        rng = random.Random(3)
        labels = [(rng.randint(0, 9), rng.randint(0, 9), rng.randint(0, 2), -rng.randint(0, 9)) for _ in range(300)]
        self.assertEqual(sorted(filter_labels(list(labels))), sorted(pareto.pareto_filter(labels)))


# Pruebas de las instancias .json y de su lectura.
class InstanceTest(unittest.TestCase):
    # Las instancias entregadas existen, son digrafos completos y tienen al menos 3 polígonos.
    def test_official_instances(self):
        paths = sorted((ROOT / "instances").glob("n*.json"))
        self.assertTrue({"n10.json", "n15.json", "n20.json", "n25.json"} <= {p.name for p in paths})
        for path in paths:
            instance = Instance.from_json(path)
            total = len(instance.vertices)
            self.assertEqual(len(instance.edges), total * (total - 1))        # digrafo completo
            self.assertGreaterEqual(len(instance.no_fly), 3)
            self.assertEqual(instance.n, int(path.stem[1:3]))

    # El grafo es dirigido: el consumo de ida y el de vuelta no coinciden.
    def test_weights_are_directed(self):
        instance = Instance.from_json(ROOT / "instances" / "n10.json")
        forward, backward = instance.edges[("HUB", "D01")], instance.edges[("D01", "HUB")]
        self.assertEqual(forward[:2], backward[:2])
        self.assertNotEqual(forward[2], backward[2])                           # el viento rompe la simetría

    # Las instancias mal formadas se rechazan con un error.
    def test_rejects_malformed_instances(self):
        raw = json.loads((ROOT / "instances" / "n06.json").read_text(encoding="utf-8"))
        broken = [
            {**raw, "hub": "D01"},
            {**raw, "no_fly": [[[0, 0], [1, 1]]]},
            {**raw, "edges": raw["edges"] + [{"u": "HUB", "v": "NADIE", "w": [1, 1, 1]}]},
            {**raw, "edges": [{"u": "HUB", "v": "D01", "w": [1, -1, 1]}]},
        ]
        with tempfile.TemporaryDirectory() as folder:
            for data in broken:
                path = Path(folder) / "bad.json"
                path.write_text(json.dumps(data), encoding="utf-8")
                with self.assertRaises(ValueError):
                    Instance.from_json(path)


# Pruebas de la red de vuelo y de los tres algoritmos sobre una instancia de 5 destinos.
class SolverTest(unittest.TestCase):
    # Se construye una sola vez la red de prueba y su frente por fuerza bruta.
    @classmethod
    def setUpClass(cls):
        cls.network = small_network(5)
        cls.reference = brute_force(cls.network)

    # Ningún tramo de la red atraviesa una zona no-fly.
    def test_no_leg_enters_a_no_fly_zone(self):
        instance = self.network.instance
        self.assertGreater(self.network.blocked_pairs, 0)
        for legs in self.network.legs.values():
            for leg in legs:
                for u, v in zip(leg.path, leg.path[1:]):
                    a, b = instance.vertices[u].point, instance.vertices[v].point
                    self.assertFalse(any(geo.segment_hits_polygon(a, b, polygon) for polygon in instance.no_fly))

    # La prueba clave: el método exacto debe dar el mismo frente que la enumeración completa,
    # con y sin arranque en caliente.
    def test_branch_and_bound_equals_brute_force(self):
        for warm_start in (True, False):
            solutions, meta = solve_exact(self.network, warm_start=warm_start)
            self.assertTrue(meta["complete"])
            self.assertEqual(rounded(solutions), self.reference)
            self.assertGreater(meta["pruned_bound"], 0)

    # Si la búsqueda se corta, el resultado no puede presentarse como exacto.
    def test_truncated_search_is_reported(self):
        _, meta = solve_exact(self.network, node_limit=3, warm_start=False)
        self.assertFalse(meta["complete"])

    # Las heurísticas dan soluciones válidas y ninguna mejora al frente exacto.
    def test_heuristics_are_valid_and_never_beat_the_exact_front(self):
        for solver in (solve_geometric, solve_metaheuristic):
            solutions, _ = solver(self.network, 1)
            self.assertTrue(solutions)
            for solution in solutions:
                self.network.validate(solution)
                point = (round(solution.distance, 6), round(solution.risk, 6), solution.recharges)
                self.assertTrue(any(all(r <= p + 1e-6 for r, p in zip(ref, point)) for ref in self.reference))

    # Con la misma semilla, el recocido devuelve exactamente el mismo frente.
    def test_metaheuristic_is_reproducible(self):
        first = rounded(solve_metaheuristic(self.network, 5, iterations=300)[0])
        second = rounded(solve_metaheuristic(self.network, 5, iterations=300)[0])
        self.assertEqual(first, second)

    # El validador rechaza rutas incompletas, objetivos o recargas falseados y rutas directas que incumplen las restricciones.
    def test_validator_detects_broken_solutions(self):
        solution = solve_geometric(self.network)[0][0]
        self.network.validate(solution)
        cases = []
        missing = [v for v in solution.route if v != solution.order[0]]
        cases.append({"route": missing})                                       # falta un destino
        cases.append({"distance": solution.distance - 1})                      # objetivo falseado
        cases.append({"recharges": solution.recharges + 1})
        cases.append({"route": ["HUB", *solution.order, "HUB"], "recharges_at": [], "recharges": 0})   # en línea recta
        for change in cases:
            fields = {**solution.__dict__, **change}
            with self.assertRaises(ValueError):
                self.network.validate(type(solution)(**fields))

    # Tras el descruce, el circuito no tiene aristas que se corten.
    def test_uncross_removes_crossings(self):
        points = [self.network.instance.vertices[s].point for s in self.network.stops]
        order, _ = uncross(self.network, [3, 1, 5, 2, 4])
        tour = [0, *order]
        edges = [(points[tour[k]], points[tour[(k + 1) % len(tour)]]) for k in range(len(tour))]
        for (a, b), (c, d) in itertools.combinations(edges, 2):
            self.assertFalse(geo.segments_cross(a, b, c, d))

    # La tabla de Held-Karp coincide con el mejor circuito hallado por permutaciones.
    def test_held_karp_bound(self):
        rng = random.Random(1)
        n = 5
        matrix = [[0 if i == j else rng.randint(1, 20) for j in range(n + 1)] for i in range(n + 1)]
        table = held_karp(matrix, n)
        best = min(sum(matrix[a][b] for a, b in zip((0, *perm), (*perm, 0))) for perm in itertools.permutations(range(1, n + 1)))
        self.assertEqual(table[(1 << n) - 1][0], best)


if __name__ == "__main__":
    unittest.main()
