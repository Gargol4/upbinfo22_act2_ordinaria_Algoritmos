#!/usr/bin/env python3
"""Planificación de rutas de drones urbanos: punto de entrada único.

    python3 main.py                 # todo: pruebas, instancias, experimentos, tablas y figuras
    python3 main.py run --instance instances/n10.json --algorithm exact_bb
    python3 main.py --help          # resto de subcomandos
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import statistics
import sys
import time
import tracemalloc
import unittest
from pathlib import Path

from core.geometry import chord_in_circle, point_in_polygon, point_segment_distance, polygon_area
from core.model import Instance
from core.pareto import pareto_filter
from core.routing import Network
from exact_bb.solver import solve as solve_exact
from geo_heuristic.solver import solve as solve_geometric
from metaheuristic.solver import solve as solve_metaheuristic

# Rutas del proyecto y parámetros del protocolo experimental.
ROOT = Path(__file__).resolve().parent
INSTANCES = ROOT / "instances"
RESULTS = ROOT / "results"
ALGORITHMS = {"exact_bb": solve_exact, "geo_heuristic": solve_geometric, "metaheuristic": solve_metaheuristic}
REPLICAS = 5
BASE_SEED = 20261213
# Familia principal (los cuatro tamaños del enunciado), tamaños extra para estudiar la
# escalabilidad del método exacto y dos mapas adicionales de destinos para N = 10 y 15.
MAIN_SIZES = (10, 15, 20, 25)
EXTRA_SIZES = (6, 8, 12)
VARIANTS = {"b": 1, "c": 2}
VARIANT_SIZES = (10, 15)

# ------------------------------------------------------------------ generador de instancias
# Mapa fijo de 100 x 100 compartido por todas las instancias; solo cambian los destinos.
SIZE = 100.0
HUB = (50.0, 46.0)
NO_FLY = [
    [(18, 62), (34, 62), (34, 80), (18, 80)],                       # rectángulo
    [(60, 60), (80, 66), (74, 84), (58, 78)],                       # cuadrilátero
    [(22, 16), (40, 14), (44, 30), (30, 36), (20, 28)],             # pentágono
    [(62, 14), (84, 14), (84, 24), (72, 24), (72, 40), (62, 40)],   # en L (cóncavo)
]
# Zonas concurridas: sobrevolarlas suma riesgo proporcional a su densidad y a lo recorrido dentro.
RISK_ZONES = [
    {"name": "hospital", "center": (47.0, 62.0), "radius": 12.0, "density": 1.0},
    {"name": "colegio", "center": (52.0, 25.0), "radius": 9.0, "density": 0.8},
    {"name": "plaza", "center": (88.0, 50.0), "radius": 10.0, "density": 0.6},
    {"name": "mercado", "center": (10.0, 36.0), "radius": 10.0, "density": 0.7},
    {"name": "parque", "center": (84.0, 90.0), "radius": 9.0, "density": 0.5},
]
# Estaciones de recarga, riesgo base por unidad de distancia, viento (dirección e intensidad),
# margen de seguridad alrededor de los polígonos, capacidad de la batería y número de
# puntos de paso alrededor de cada zona de riesgo.
STATIONS = [(12.0, 46.0), (52.0, 92.0), (92.0, 30.0)]
BASE_RISK = 0.01
WIND = (0.9, 0.436)
WIND_FACTOR = 0.18
MARGIN = 2.0
BATTERY = 150.0
ZONE_SIDES = 8


def offset_vertices(polygon: list, margin: float = MARGIN) -> list:
    """Vértices del polígono desplazados hacia fuera: puntos de paso para rodearlo."""
    # El signo del área indica el sentido de giro y, con él, hacia dónde queda el exterior.
    sign = 1.0 if polygon_area(polygon) > 0 else -1.0
    out = []
    n = len(polygon)
    for i in range(n):
        p_prev, p, p_next = polygon[i - 1], polygon[i], polygon[(i + 1) % n]
        normals = []
        for a, b in ((p_prev, p), (p, p_next)):
            ex, ey = b[0] - a[0], b[1] - a[1]
            length = math.hypot(ex, ey)
            normals.append((sign * ey / length, -sign * ex / length))
        # Cada vértice se desplaza por la bisectriz de las normales exteriores de sus dos lados.
        bx, by = normals[0][0] + normals[1][0], normals[0][1] + normals[1][1]
        scale = margin / max(0.35, (1 + normals[0][0] * normals[1][0] + normals[0][1] * normals[1][1]) / 2) ** 0.5
        norm = math.hypot(bx, by)
        out.append((round(p[0] + bx / norm * scale, 3), round(p[1] + by / norm * scale, 3)))
    return out


# Cierto si p está fuera de todos los polígonos y a más de `margin` de sus lados.
def clear_of_no_fly(p: tuple, margin: float) -> bool:
    for polygon in NO_FLY:
        if point_in_polygon(p, polygon):
            return False
        if min(point_segment_distance(p, polygon[i], polygon[(i + 1) % len(polygon)]) for i in range(len(polygon))) < margin:
            return False
    return True


def delivery_points(count: int, seed: int) -> list[tuple[float, float]]:
    """Destinos aleatorios fuera de las zonas no-fly y separados entre sí."""
    rng = random.Random(seed)
    points = []
    fixed = [HUB, *STATIONS]
    # Muestreo por rechazo: se repite hasta tener `count` puntos válidos.
    while len(points) < count:
        p = (round(rng.uniform(4, 96), 3), round(rng.uniform(4, 96), 3))
        if clear_of_no_fly(p, MARGIN + 1.5) and all(math.dist(p, q) > 7 for q in fixed + points):
            points.append(p)
    return points


def build_instance(name: str, n: int, points: list, seed: int) -> dict:
    """Grafo dirigido completo con pesos <distancia, riesgo, consumo>.

    Incluye también las aristas que atraviesan zonas no-fly: descartarlas es trabajo del
    solver (tests de intersección de segmentos), no del generador.
    """
    vertices = [{"id": "HUB", "kind": "hub", "x": HUB[0], "y": HUB[1]}]
    vertices += [{"id": f"D{i:02d}", "kind": "delivery", "x": x, "y": y} for i, (x, y) in enumerate(points[:n], 1)]
    vertices += [{"id": f"S{i}", "kind": "station", "x": x, "y": y} for i, (x, y) in enumerate(STATIONS, 1)]
    # Puntos de paso: esquinas desplazadas de los polígonos (para rodearlos)...
    for k, polygon in enumerate(NO_FLY, 1):
        for i, (x, y) in enumerate(offset_vertices(polygon), 1):
            if clear_of_no_fly((x, y), MARGIN * 0.5):
                vertices.append({"id": f"P{k}_{i}", "kind": "waypoint", "x": x, "y": y})
    # ... y un anillo alrededor de cada zona de riesgo (para bordearla sin entrar).
    for k, zone in enumerate(RISK_ZONES, 1):
        ring = zone["radius"] * 1.03 / math.cos(math.pi / ZONE_SIDES)
        for i in range(ZONE_SIDES):
            angle = 2 * math.pi * i / ZONE_SIDES
            p = (round(zone["center"][0] + ring * math.cos(angle), 3), round(zone["center"][1] + ring * math.sin(angle), 3))
            if clear_of_no_fly(p, MARGIN * 0.5) and 0 <= p[0] <= SIZE and 0 <= p[1] <= SIZE:
                vertices.append({"id": f"Z{k}_{i + 1}", "kind": "waypoint", "x": p[0], "y": p[1]})
    # El viento se modela como un potencial lineal: el consumo extra de un trayecto cerrado
    # es nulo, de modo que no hay ciclos que 'regalen' batería.
    wind_norm = math.hypot(*WIND)
    potential = {v["id"]: round(WIND_FACTOR * (v["x"] * WIND[0] + v["y"] * WIND[1]) / wind_norm, 3) for v in vertices}
    edges = []
    for a in vertices:
        for b in vertices:
            if a["id"] == b["id"]:
                continue
            pa, pb = (a["x"], a["y"]), (b["x"], b["y"])
            distance = round(math.dist(pa, pb), 3)
            # Riesgo: parte proporcional a la distancia más lo recorrido dentro de cada zona.
            risk = BASE_RISK * distance + sum(z["density"] * chord_in_circle(pa, pb, z["center"], z["radius"]) for z in RISK_ZONES)
            # Viento: volar a favor (potencial creciente) cuesta menos batería que en contra.
            battery = distance - (potential[b["id"]] - potential[a["id"]])
            edges.append({"u": a["id"], "v": b["id"], "w": [distance, round(risk, 3), round(battery, 3)]})
    return {
        "name": name, "seed": seed, "hub": "HUB", "battery_capacity": BATTERY,
        "vertices": vertices, "edges": edges,
        "no_fly": [[list(p) for p in polygon] for polygon in NO_FLY],
        "risk_zones": [{"name": z["name"], "center": list(z["center"]), "radius": z["radius"], "density": z["density"]} for z in RISK_ZONES],
        "meta": {"wind": list(WIND), "wind_factor": WIND_FACTOR, "base_risk": BASE_RISK, "safety_margin": MARGIN},
    }


def write_instance(data: dict, path: Path) -> None:
    """JSON legible: una línea por vértice y por arista."""
    lines = ["{"]
    for key in ("name", "seed", "hub", "battery_capacity", "meta", "no_fly", "risk_zones"):
        lines.append(f'  {json.dumps(key)}: {json.dumps(data[key], ensure_ascii=False)},')
    lines.append('  "vertices": [')
    lines += [f"    {json.dumps(v)}{',' if i < len(data['vertices']) - 1 else ''}" for i, v in enumerate(data["vertices"])]
    lines.append("  ],")
    lines.append('  "edges": [')
    lines += [f"    {json.dumps(e)}{',' if i < len(data['edges']) - 1 else ''}" for i, e in enumerate(data["edges"])]
    lines.append("  ]")
    lines.append("}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_instances() -> list[Path]:
    """Crea las instancias. Dentro de una familia son anidadas: n15 contiene los destinos de n10."""
    INSTANCES.mkdir(exist_ok=True)
    paths = []
    # Familia principal (sin letra) y familias alternativas b y c con otra semilla.
    families = [("", BASE_SEED, sorted(MAIN_SIZES + EXTRA_SIZES))]
    families += [(letter, BASE_SEED + offset, VARIANT_SIZES) for letter, offset in VARIANTS.items()]
    for letter, seed, sizes in families:
        points = delivery_points(max(sizes), seed)
        for n in sizes:
            name = f"n{n:02d}{letter}"
            write_instance(build_instance(name, n, points, seed), INSTANCES / f"{name}.json")
            paths.append(INSTANCES / f"{name}.json")
    return paths


# ------------------------------------------------------------------ ejecución
# Ejecuta un algoritmo, mide el tiempo de reloj y valida todas las soluciones devueltas.
def run_algorithm(network: Network, algorithm: str, seed: int) -> tuple[list, dict, float]:
    gc.collect()
    started = time.perf_counter()
    solutions, meta = ALGORITHMS[algorithm](network, seed)
    elapsed = time.perf_counter() - started
    for solution in solutions:                       # nada se da por bueno sin validarlo
        network.validate(solution)
    return solutions, meta, elapsed


def peak_memory_kb(network: Network, algorithm: str, seed: int) -> float:
    """Memoria pico en una ejecución aparte: tracemalloc ralentiza unas diez veces y falsearía los tiempos.

    El recocido se mide con una décima parte de las iteraciones: su memoria no depende de
    cuánto dure (la élite está acotada), solo de las tablas y de la expansión final.
    """
    gc.collect()
    tracemalloc.start()
    if algorithm == "metaheuristic":
        solve_metaheuristic(network, seed, iterations=20 * network.n)
    else:
        ALGORITHMS[algorithm](network, seed)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return peak / 1024


# Protocolo para una instancia: construir la red y lanzar cada algoritmo `replicas` veces.
def experiment(path: Path, replicas: int = REPLICAS, log=print) -> dict:
    instance = Instance.from_json(path)
    started = time.perf_counter()
    network = Network(instance)
    record = {
        "instance": instance.name, "n": instance.n, "file": path.name,
        "vertices": len(instance.vertices), "edges": len(instance.edges), "no_fly": len(instance.no_fly),
        "segment_tests": network.segment_tests, "blocked_pairs": network.blocked_pairs,
        "visible_pairs": network.visible_pairs, "preprocess_s": time.perf_counter() - started,
        "algorithms": {},
    }
    for algorithm in ALGORITHMS:
        times, fronts, metas, best = [], [], [], []
        # Cada réplica usa una semilla distinta (solo afecta al recocido).
        for replica in range(replicas):
            solutions, meta, elapsed = run_algorithm(network, algorithm, BASE_SEED + replica)
            times.append(elapsed)
            fronts.append([list(s.objectives) for s in solutions])
            metas.append(meta)
            best += solutions
        # Soluciones no dominadas reunidas de todas las réplicas (para las figuras).
        union = pareto_filter(best, key=lambda s: s.objectives)
        record["algorithms"][algorithm] = {
            "times_s": times, "peak_kb": peak_memory_kb(network, algorithm, BASE_SEED),
            "fronts": fronts, "meta": metas[0],
            "complete": all(m.get("complete", False) for m in metas) if algorithm == "exact_bb" else None,
            "solutions": [s.to_dict() for s in union],
        }
        log(f"  {instance.name:5s} {algorithm:14s} {statistics.mean(times):8.3f} s  "
            f"{len(fronts[0]):3d} soluciones" + ("  (frente exacto)" if record["algorithms"][algorithm]["complete"] else ""))
    return record


# Lanza el protocolo sobre todas las instancias y guarda los datos brutos en results/raw.json.
def run_experiments(replicas: int = REPLICAS) -> Path:
    paths = sorted(INSTANCES.glob("n*.json"))
    if not paths:
        paths = sorted(generate_instances())
    RESULTS.mkdir(exist_ok=True)
    print(f"Experimentos: {len(paths)} instancias x {len(ALGORITHMS)} algoritmos x {replicas} réplicas")
    records = [experiment(path, replicas) for path in paths]
    output = RESULTS / "raw.json"
    output.write_text(json.dumps({"replicas": replicas, "python": sys.version.split()[0], "records": records}, ensure_ascii=False), encoding="utf-8")
    return output


# ------------------------------------------------------------------ línea de órdenes
# Subcomando `run`: resuelve una instancia con uno o con los tres algoritmos.
def command_run(args: argparse.Namespace) -> None:
    instance = Instance.from_json(args.instance)
    network = Network(instance)
    names = list(ALGORITHMS) if args.algorithm == "all" else [args.algorithm]
    output = {}
    for name in names:
        solutions, meta, elapsed = run_algorithm(network, name, args.seed)
        print(f"\n{name}: {len(solutions)} soluciones no dominadas en {elapsed:.3f} s  {meta}")
        print(f"  {'distancia':>10s} {'riesgo':>8s} {'recargas':>8s}   orden de visita")
        for s in solutions[:args.show]:
            print(f"  {s.distance:10.2f} {s.risk:8.2f} {s.recharges:8d}   {' '.join(s.order)}")
        if len(solutions) > args.show:
            print(f"  ... y {len(solutions) - args.show} más (use --show o --output)")
        output[name] = {"time_s": elapsed, "meta": meta, "solutions": [s.to_dict() for s in solutions]}
    if args.output:
        Path(args.output).write_text(json.dumps(output, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\nSoluciones completas guardadas en {args.output}")


# Subcomando `info`: tamaño de la instancia y de su red de vuelo.
def command_info(args: argparse.Namespace) -> None:
    instance = Instance.from_json(args.instance)
    network = Network(instance)
    legs = [len(v) for v in network.legs.values()]
    print(f"{instance.name}: {instance.n} destinos, {len(instance.stations)} estaciones, "
          f"{len(instance.vertices)} vértices, {len(instance.edges)} aristas dirigidas")
    print(f"zonas no-fly: {len(instance.no_fly)}  batería: {instance.battery_capacity}")
    print(f"tests segmento-polígono: {network.segment_tests}  pares bloqueados: {network.blocked_pairs}  visibles: {network.visible_pairs}")
    print(f"tramos Pareto entre paradas: media {statistics.mean(legs):.2f}, máximo {max(legs)}")


# Descubre y ejecuta las pruebas de la carpeta tests/.
def run_tests() -> bool:
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    return unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful()


# Interpreta la línea de órdenes y lanza el subcomando pedido; sin argumentos ejecuta
# todo el flujo: pruebas, instancias, experimentos y análisis. Devuelve el código de salida.
def main() -> int:
    # Definición de los subcomandos.
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command")
    run = sub.add_parser("run", help="resuelve una instancia .json con un algoritmo")
    run.add_argument("--instance", required=True)
    run.add_argument("--algorithm", choices=[*ALGORITHMS, "all"], default="all")
    run.add_argument("--seed", type=int, default=BASE_SEED)
    run.add_argument("--show", type=int, default=8, help="soluciones que se imprimen")
    run.add_argument("--output", help="fichero .json donde guardar las rutas completas")
    info = sub.add_parser("info", help="resumen de una instancia")
    info.add_argument("--instance", required=True)
    sub.add_parser("test", help="pruebas unitarias")
    sub.add_parser("instances", help="regenera las instancias")
    experiments = sub.add_parser("experiments", help="protocolo experimental completo")
    experiments.add_argument("--replicas", type=int, default=REPLICAS)
    sub.add_parser("analyze", help="tablas y figuras a partir de results/raw.json")
    args = parser.parse_args()

    if args.command == "run":
        command_run(args)
    elif args.command == "info":
        command_info(args)
    elif args.command == "test":
        return 0 if run_tests() else 1
    elif args.command == "instances":
        for path in generate_instances():
            print(path.relative_to(ROOT))
    elif args.command == "experiments":
        print(run_experiments(args.replicas).relative_to(ROOT))
    elif args.command == "analyze":
        import analysis
        analysis.build(RESULTS)
    else:                                            # sin argumentos: reproducir todo
        started = time.perf_counter()
        print("[1/4] Pruebas unitarias")
        if not run_tests():
            return 1
        print("[2/4] Instancias")
        print(f"  {len(generate_instances())} ficheros en instances/")
        print("[3/4] Experimentos")
        run_experiments()
        print("[4/4] Tablas y figuras")
        import analysis
        analysis.build(RESULTS)
        print(f"Terminado en {time.perf_counter() - started:.0f} s. Resultados en results/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
