"""Modelo de datos: instancia del problema (JSON) y solución."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path

from .geometry import Point

# Tipos de vértice admitidos en el JSON.
KINDS = ("hub", "delivery", "station", "waypoint")


# Vértice del grafo con su posición en el mapa.
@dataclass(frozen=True)
class Vertex:
    id: str
    kind: str          # hub | delivery | station | waypoint
    x: float
    y: float

    # Coordenadas del vértice como par (x, y).
    @property
    def point(self) -> Point:
        return (self.x, self.y)


@dataclass
class Instance:
    """Grafo dirigido con pesos w = <distancia, riesgo, consumo> y polígonos no-fly."""
    name: str
    seed: int
    hub: str
    battery_capacity: float
    vertices: dict[str, Vertex]
    edges: dict[tuple[str, str], tuple[float, float, float]]
    no_fly: list[list[Point]]
    risk_zones: list[dict] = field(default_factory=list)   # solo informativo (figuras)

    # Identificadores de los destinos de entrega.
    @property
    def deliveries(self) -> list[str]:
        return [v.id for v in self.vertices.values() if v.kind == "delivery"]

    # Identificadores de las estaciones de recarga.
    @property
    def stations(self) -> list[str]:
        return [v.id for v in self.vertices.values() if v.kind == "station"]

    # Número de destinos (el N del problema).
    @property
    def n(self) -> int:
        return len(self.deliveries)

    # Lee y valida una instancia; cualquier dato incoherente se rechaza con un mensaje claro.
    @classmethod
    def from_json(cls, path: str | Path) -> "Instance":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        vertices = {v["id"]: Vertex(v["id"], v["kind"], float(v["x"]), float(v["y"])) for v in raw["vertices"]}
        if len(vertices) != len(raw["vertices"]):
            raise ValueError("Hay identificadores de vértice repetidos")
        if any(v.kind not in KINDS for v in vertices.values()):
            raise ValueError(f"Tipo de vértice desconocido; válidos: {KINDS}")
        if vertices.get(raw["hub"], Vertex("", "", 0, 0)).kind != "hub":
            raise ValueError("El campo 'hub' debe apuntar a un vértice de tipo hub")
        # Aristas dirigidas: (u, v) y (v, u) son entradas distintas, con pesos que pueden diferir.
        edges: dict[tuple[str, str], tuple[float, float, float]] = {}
        for edge in raw["edges"]:
            u, v, w = edge["u"], edge["v"], edge["w"]
            if u not in vertices or v not in vertices or u == v:
                raise ValueError(f"Arista inválida: {u} -> {v}")
            if len(w) != 3 or min(w) < 0:
                raise ValueError(f"La arista {u} -> {v} necesita tres pesos no negativos")
            edges[(u, v)] = (float(w[0]), float(w[1]), float(w[2]))
        no_fly = [[(float(x), float(y)) for x, y in polygon] for polygon in raw["no_fly"]]
        if any(len(polygon) < 3 for polygon in no_fly):
            raise ValueError("Cada zona no-fly debe ser un polígono de al menos tres vértices")
        instance = cls(
            raw["name"], int(raw.get("seed", 0)), raw["hub"], float(raw["battery_capacity"]),
            vertices, edges, no_fly, raw.get("risk_zones", []),
        )
        if instance.n == 0 or instance.battery_capacity <= 0:
            raise ValueError("La instancia necesita destinos y una batería positiva")
        return instance


@dataclass
class Solution:
    """Circuito completo: hub -> ... -> hub, con sus tres objetivos."""
    algorithm: str
    order: list[str]            # destinos en orden de visita
    route: list[str]            # todos los vértices recorridos, incluidos waypoints y estaciones
    recharges_at: list[int]     # posiciones de `route` donde se recarga
    distance: float
    risk: float
    recharges: int
    meta: dict = field(default_factory=dict)

    # Vector de objetivos (distancia, riesgo, recargas).
    @property
    def objectives(self) -> tuple[float, float, int]:
        return (self.distance, self.risk, self.recharges)

    # Convierte la solución en un diccionario listo para guardar en JSON.
    def to_dict(self) -> dict:
        return {
            "algorithm": self.algorithm, "order": self.order, "route": self.route,
            "recharges_at": self.recharges_at,
            "objectives": {"distance": round(self.distance, 4), "risk": round(self.risk, 4), "recharges": self.recharges},
            "meta": self.meta,
        }
