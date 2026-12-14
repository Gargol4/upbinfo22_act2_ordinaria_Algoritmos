"""Análisis de resultados: tablas CSV y figuras a partir de results/raw.json.

Se ejecuta con `python3 main.py analyze` (o directamente `python3 analysis.py`).
"""
from __future__ import annotations

import csv
import json
import math
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon

from core.pareto import hypervolume_2d, hypervolume_3d, igd, mean_pairwise_distance, normalise, pareto_filter

# Nombre, color y marcador de cada algoritmo en tablas y figuras.
LABELS = {"exact_bb": "Ramificación y poda", "geo_heuristic": "Heurística geométrica", "metaheuristic": "Recocido simulado"}
COLORS = {"exact_bb": "#1b4f72", "geo_heuristic": "#d68910", "metaheuristic": "#1e8449"}
MARKERS = {"exact_bb": "o", "geo_heuristic": "s", "metaheuristic": "^"}
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 170, "savefig.bbox": "tight"})


def metrics(record: dict) -> dict:
    """Indicadores por algoritmo, normalizados con el frente de referencia de la instancia.

    El frente de referencia es el conjunto no dominado de todo lo encontrado por los tres
    algoritmos; cuando la ramificación y poda termina, coincide con el frente exacto.
    """
    everything = [tuple(p) for a in record["algorithms"].values() for front in a["fronts"] for p in front]
    reference = pareto_filter(everything)
    # Normalización: mejor y peor valor observados de cada objetivo; el punto de referencia
    # del hipervolumen se sitúa un 10 % más allá del peor.
    ideal = [min(p[m] for p in everything) for m in range(3)]
    worst = [max(p[m] for p in everything) for m in range(3)]
    spans = [max(worst[m] - ideal[m], 1.0 if m == 2 else 1e-9) for m in range(3)]
    ref_point = [ideal[m] + 1.1 * spans[m] for m in range(3)]
    norm = lambda points: normalise(points, ideal, ref_point)
    ref_norm = norm(reference)
    ref_hv = hypervolume_3d(ref_norm)
    out = {}
    for name, data in record["algorithms"].items():
        rows = []
        # Indicadores de cada réplica por separado; después se promedian.
        for front in data["fronts"]:
            points = norm([tuple(p) for p in front])
            rows.append({
                "size": len(front), "hv3d": hypervolume_3d(points), "hv2d": hypervolume_2d(points),
                "diversity": mean_pairwise_distance(points), "igd": igd(points, ref_norm),
                "found": sum(1 for p in front if tuple(p) in set(reference)),
            })
        mean = lambda key: statistics.mean(row[key] for row in rows)
        out[name] = {
            "time_mean": statistics.mean(data["times_s"]), "time_std": statistics.pstdev(data["times_s"]),
            "peak_kb": data["peak_kb"], "size": mean("size"), "hv3d": mean("hv3d"),
            "hv3d_std": statistics.pstdev(row["hv3d"] for row in rows), "hv2d": mean("hv2d"),
            "diversity": mean("diversity"), "igd": mean("igd"), "hv_ratio": mean("hv3d") / ref_hv if ref_hv else 1.0,
            "hv_ratio_min": min(row["hv3d"] for row in rows) / ref_hv if ref_hv else 1.0,
            "found": mean("found"), "reference_size": len(reference), "complete": data["complete"],
            "best_distance": min(p[0] for f in data["fronts"] for p in f),
            "best_risk": min(p[1] for f in data["fronts"] for p in f),
            "min_recharges": min(p[2] for f in data["fronts"] for p in f),
        }
    return out


# Escribe summary.csv, fronts.csv e instances.csv.
def write_tables(records: list[dict], table: dict, out: Path) -> None:
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["instancia", "N", "algoritmo", "tiempo_medio_s", "tiempo_desv_s", "memoria_pico_kB",
                         "tam_frente", "hipervolumen_3d", "hv_desv", "hipervolumen_2d", "diversidad", "igd",
                         "hv_relativo", "puntos_del_frente_ref", "tam_frente_ref", "frente_exacto",
                         "mejor_distancia", "mejor_riesgo", "min_recargas"])
        for record in records:
            for name, m in table[record["instance"]].items():
                writer.writerow([record["instance"], record["n"], name, f"{m['time_mean']:.4f}", f"{m['time_std']:.4f}",
                                 f"{m['peak_kb']:.0f}", f"{m['size']:.1f}", f"{m['hv3d']:.4f}", f"{m['hv3d_std']:.4f}",
                                 f"{m['hv2d']:.4f}", f"{m['diversity']:.4f}", f"{m['igd']:.4f}", f"{m['hv_ratio']:.4f}",
                                 f"{m['found']:.1f}", m["reference_size"],
                                 {True: "si", False: "no", None: ""}[m["complete"]],
                                 f"{m['best_distance']:.2f}", f"{m['best_risk']:.2f}", m["min_recharges"]])
    with open(out / "fronts.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["instancia", "algoritmo", "distancia", "riesgo", "recargas", "orden"])
        for record in records:
            for name, data in record["algorithms"].items():
                for s in data["solutions"]:
                    o = s["objectives"]
                    writer.writerow([record["instance"], name, o["distance"], o["risk"], o["recharges"], " ".join(s["order"])])
    with open(out / "instances.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["instancia", "N", "vertices", "aristas", "poligonos_no_fly", "tests_interseccion",
                         "pares_bloqueados", "pares_visibles", "preproceso_s", "nodos_bb", "podas_cota",
                         "podas_dominancia", "podas_bateria", "tipo_cota"])
        for record in records:
            meta = record["algorithms"]["exact_bb"]["meta"]
            writer.writerow([record["instance"], record["n"], record["vertices"], record["edges"], record["no_fly"],
                             record["segment_tests"], record["blocked_pairs"], record["visible_pairs"],
                             f"{record['preprocess_s']:.3f}", meta["nodes"], meta["pruned_bound"],
                             meta["pruned_dominance"], meta["pruned_battery"], meta["bound"]])


# Instancias de la familia principal (nombre sin letra), ordenadas por tamaño.
def main_family(records: list[dict]) -> list[dict]:
    return sorted((r for r in records if r["instance"][-1].isdigit()), key=lambda r: r["n"])


# Tiempo medio frente a N en escala logarítmica.
def figure_time(records: list[dict], table: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.7, 3.3))
    family = main_family(records)
    for name in LABELS:
        xs = [r["n"] for r in family]
        ys = [table[r["instance"]][name]["time_mean"] for r in family]
        ax.plot(xs, ys, color=COLORS[name], marker=MARKERS[name], label=LABELS[name], lw=1.6, ms=6)
        if name == "exact_bb":
            cut = [(r["n"], table[r["instance"]][name]["time_mean"]) for r in family if not table[r["instance"]][name]["complete"]]
            if cut:
                ax.plot(*zip(*cut), ls="", marker="o", ms=11, mfc="none", mec="#c0392b", mew=1.5, label="Truncada (sin certificado)")
    ax.set_yscale("log")
    ax.set_xlabel("Número de destinos N")
    ax.set_ylabel("Tiempo medio (s, escala log)")
    ax.set_xticks([r["n"] for r in family])
    ax.legend(fontsize=8.5, frameon=False)
    fig.savefig(out / "fig_time.png")
    plt.close(fig)


# Diagrama de barras de un indicador por tamaño de instancia y algoritmo.
def bars(records: list[dict], table: dict, key: str, ylabel: str, path: Path, error: str | None = None) -> None:
    fig, ax = plt.subplots(figsize=(4.7, 3.3))
    family = [r for r in main_family(records) if r["n"] in (10, 15, 20, 25)]
    width = 0.26
    for k, name in enumerate(LABELS):
        values = [table[r["instance"]][name][key] for r in family]
        errors = [table[r["instance"]][name][error] for r in family] if error else None
        ax.bar([i + (k - 1) * width for i in range(len(family))], values, width, yerr=errors, capsize=2,
               color=COLORS[name], label=LABELS[name])
    ax.set_xticks(range(len(family)), [f"N = {r['n']}" for r in family])
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=8.5, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.savefig(path)
    plt.close(fig)


# Fronteras de Pareto proyectadas sobre el plano distancia-riesgo.
def figure_fronts(records: list[dict], out: Path) -> None:
    family = [r for r in main_family(records) if r["n"] in (10, 15, 20, 25)]
    fig, axes = plt.subplots(1, len(family), figsize=(2.65 * len(family), 2.9))
    for ax, record in zip(axes, family):
        for name in ("geo_heuristic", "metaheuristic", "exact_bb"):
            points = [s["objectives"] for s in record["algorithms"][name]["solutions"]]
            exact = name == "exact_bb"
            ax.scatter([p["distance"] for p in points], [p["risk"] for p in points], s=30 if exact else 14,
                       marker=MARKERS[name], facecolors="none" if exact else COLORS[name],
                       edgecolors=COLORS[name], linewidths=0.9, label=LABELS[name], zorder=2 if exact else 3)
        levels = sorted({s["objectives"]["recharges"] for a in record["algorithms"].values() for s in a["solutions"]})
        ax.set_title(f"N = {record['n']}  (Q: {levels[0]}–{levels[-1]})" if len(levels) > 1 else f"N = {record['n']}  (Q: {levels[0]})", fontsize=10)
        ax.set_xlabel("Distancia")
    axes[0].set_ylabel("Riesgo")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9, frameon=False, bbox_to_anchor=(0.5, -0.16))
    fig.savefig(out / "fig_fronts.png")
    plt.close(fig)


# Mapa con las rutas de distancia mínima y de riesgo mínimo.
def figure_routes(record: dict, instance_path: Path, out: Path) -> None:
    data = json.loads(instance_path.read_text(encoding="utf-8"))
    position = {v["id"]: (v["x"], v["y"]) for v in data["vertices"]}
    name = "exact_bb" if record["algorithms"]["exact_bb"]["complete"] else "metaheuristic"
    solutions = record["algorithms"][name]["solutions"]
    picks = [("Distancia mínima", min(solutions, key=lambda s: (s["objectives"]["distance"], s["objectives"]["risk"]))),
             ("Riesgo mínimo", min(solutions, key=lambda s: (s["objectives"]["risk"], s["objectives"]["distance"])))]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.3))
    for ax, (title, solution) in zip(axes, picks):
        for polygon in data["no_fly"]:
            ax.add_patch(Polygon(polygon, facecolor="#c0392b", alpha=0.35, edgecolor="#922b21"))
        for zone in data["risk_zones"]:
            ax.add_patch(Circle(zone["center"], zone["radius"], facecolor="#f5b041", alpha=0.3, edgecolor="#b9770e"))
        xs, ys = zip(*(position[v] for v in solution["route"]))
        ax.plot(xs, ys, color="#1b4f72", lw=1.3, zorder=3)
        for v in data["vertices"]:
            style = {"hub": ("*", "#111111", 150), "delivery": ("o", "#1b4f72", 22), "station": ("P", "#1e8449", 70)}.get(v["kind"])
            if style:
                ax.scatter(v["x"], v["y"], marker=style[0], color=style[1], s=style[2], zorder=4)
        for k in solution["recharges_at"]:
            ax.scatter(*position[solution["route"][k]], s=190, facecolors="none", edgecolors="#1e8449", linewidths=1.6, zorder=5)
        o = solution["objectives"]
        ax.set_title(f"{title}: D = {o['distance']:.0f}, R = {o['risk']:.1f}, Q = {o['recharges']}".replace(".", ","), fontsize=10)
        ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.set_aspect("equal"); ax.grid(False)
        ax.set_xticks([]); ax.set_yticks([])
    handles = [
        plt.Line2D([], [], ls="", marker="*", color="#111111", ms=11, label="Hub"),
        plt.Line2D([], [], ls="", marker="o", color="#1b4f72", ms=5, label="Entrega"),
        plt.Line2D([], [], ls="", marker="P", color="#1e8449", ms=8, label="Estación (con círculo: recarga)"),
        plt.Rectangle((0, 0), 1, 1, facecolor="#c0392b", alpha=0.35, label="Zona no-fly"),
        plt.Rectangle((0, 0), 1, 1, facecolor="#f5b041", alpha=0.3, label="Zona de riesgo"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.savefig(out / "fig_routes.png")
    plt.close(fig)


# Nodos explorados por la ramificación y poda frente al tamaño del espacio de búsqueda.
def figure_exact(records: list[dict], table: dict, out: Path) -> None:
    """Escalabilidad del método exacto frente a la enumeración de los N! órdenes."""
    done = [r for r in main_family(records) if table[r["instance"]]["exact_bb"]["complete"]]
    if not done:
        return
    fig, ax = plt.subplots(figsize=(4.7, 3.3))
    xs = [r["n"] for r in done]
    ax.plot(xs, [math.factorial(n) for n in xs], color="#7f8c8d", ls="--", marker="x", label="Órdenes posibles (N!)")
    ax.plot(xs, [2 ** n * n * n for n in xs], color="#af7ac5", ls=":", marker="d", ms=4, label="Tabla de la cota (2^N · N²)")
    ax.plot(xs, [r["algorithms"]["exact_bb"]["meta"]["nodes"] for r in done], color=COLORS["exact_bb"], marker="o", label="Nodos explorados")
    ax.set_yscale("log")
    ax.set_xlabel("Número de destinos N")
    ax.set_ylabel("Cantidad (escala log)")
    ax.set_xticks(xs)
    ax.legend(fontsize=8.5, frameon=False)
    fig.savefig(out / "fig_exact.png")
    plt.close(fig)


# Punto de entrada: lee results/raw.json y genera todas las tablas y figuras.
def build(results: Path) -> None:
    raw = json.loads((results / "raw.json").read_text(encoding="utf-8"))
    records = sorted(raw["records"], key=lambda r: (r["n"], r["instance"]))
    table = {record["instance"]: metrics(record) for record in records}
    write_tables(records, table, results)
    figure_time(records, table, results)
    bars(records, table, "hv3d", "Hipervolumen normalizado", results / "fig_hypervolume.png", error="hv3d_std")
    bars(records, table, "diversity", "Distancia media entre soluciones", results / "fig_diversity.png")
    figure_fronts(records, results)
    figure_exact(records, table, results)
    by_name = {r["instance"]: r for r in records}
    for candidate in ("n15", "n10"):
        if candidate in by_name:
            figure_routes(by_name[candidate], results.parent / "instances" / by_name[candidate]["file"], results)
            break
    print(f"  {'instancia':9s} {'algoritmo':14s} {'t medio':>9s} {'mem kB':>8s} {'|frente|':>8s} {'HV':>6s} {'HV rel':>7s} {'divers.':>7s}")
    for record in records:
        for name, m in table[record["instance"]].items():
            print(f"  {record['instance']:9s} {name:14s} {m['time_mean']:9.3f} {m['peak_kb']:8.0f} {m['size']:8.1f} "
                  f"{m['hv3d']:6.3f} {m['hv_ratio']:7.3f} {m['diversity']:7.3f}" + ("  exacto" if m["complete"] else ""))


if __name__ == "__main__":
    build(Path(__file__).resolve().parent / "results")
