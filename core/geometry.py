"""Primitivas de geometría computacional.

Todo el tratamiento de las zonas no-fly descansa en dos tests clásicos:
el giro de tres puntos (producto vectorial) y la intersección de segmentos.
"""
from __future__ import annotations

import math

Point = tuple[float, float]
# Tolerancia numérica para tratar como colineales los casos casi degenerados.
EPS = 1e-9


def cross(o: Point, a: Point, b: Point) -> float:
    """Producto vectorial (a-o) x (b-o): >0 giro antihorario, <0 horario, 0 colineales."""
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def turn(o: Point, a: Point, b: Point) -> int:
    """Signo del giro o -> a -> b con tolerancia numérica."""
    value = cross(o, a, b)
    return 0 if abs(value) <= EPS else (1 if value > 0 else -1)


def on_segment(a: Point, b: Point, p: Point) -> bool:
    """p está dentro de la caja de [a, b]; se usa solo cuando a, b y p son colineales."""
    return (min(a[0], b[0]) - EPS <= p[0] <= max(a[0], b[0]) + EPS
            and min(a[1], b[1]) - EPS <= p[1] <= max(a[1], b[1]) + EPS)


def segments_intersect(a: Point, b: Point, c: Point, d: Point) -> bool:
    """¿Se tocan los segmentos [a, b] y [c, d]? Incluye contactos y solapes colineales."""
    t1, t2 = turn(a, b, c), turn(a, b, d)
    t3, t4 = turn(c, d, a), turn(c, d, b)
    if t1 != t2 and t3 != t4:            # cada segmento separa los extremos del otro
        return True
    # Casos degenerados: un extremo colineal con el otro segmento y situado sobre él.
    return ((t1 == 0 and on_segment(a, b, c)) or (t2 == 0 and on_segment(a, b, d))
            or (t3 == 0 and on_segment(c, d, a)) or (t4 == 0 and on_segment(c, d, b)))


def segments_cross(a: Point, b: Point, c: Point, d: Point) -> bool:
    """Cruce propio: los segmentos se cortan en un punto interior a ambos."""
    return turn(a, b, c) * turn(a, b, d) < 0 and turn(c, d, a) * turn(c, d, b) < 0


def point_in_polygon(p: Point, polygon: list[Point]) -> bool:
    """Ray casting; un punto sobre el borde se considera dentro (prohibido)."""
    inside = False
    for i in range(len(polygon)):
        a, b = polygon[i], polygon[(i + 1) % len(polygon)]
        # El punto está sobre este lado del polígono.
        if turn(a, b, p) == 0 and on_segment(a, b, p):
            return True
        # El lado cruza la horizontal de p: se cuenta si el corte queda a su derecha.
        # Un número impar de cortes significa que p está dentro.
        if (a[1] > p[1]) != (b[1] > p[1]):
            x = a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
            if x > p[0]:
                inside = not inside
    return inside


def segment_hits_polygon(a: Point, b: Point, polygon: list[Point]) -> bool:
    """El segmento [a, b] toca el polígono: corta algún lado o tiene un extremo dentro."""
    for i in range(len(polygon)):
        if segments_intersect(a, b, polygon[i], polygon[(i + 1) % len(polygon)]):
            return True
    # Sin cortes con el borde, el segmento solo puede tocar el polígono si está entero dentro.
    return point_in_polygon(a, polygon) or point_in_polygon(b, polygon)


def polygon_area(polygon: list[Point]) -> float:
    """Área con signo (fórmula de los cordones): positiva si el giro es antihorario."""
    return 0.5 * sum(
        polygon[i][0] * polygon[(i + 1) % len(polygon)][1]
        - polygon[(i + 1) % len(polygon)][0] * polygon[i][1]
        for i in range(len(polygon))
    )


def point_segment_distance(p: Point, a: Point, b: Point) -> float:
    """Distancia de p al segmento [a, b] mediante la proyección paramétrica."""
    vx, vy = b[0] - a[0], b[1] - a[1]
    length2 = vx * vx + vy * vy
    # t es la posición de la proyección de p sobre la recta, recortada al segmento [0, 1].
    t = 0.0 if length2 == 0 else max(0.0, min(1.0, ((p[0] - a[0]) * vx + (p[1] - a[1]) * vy) / length2))
    return math.hypot(p[0] - a[0] - t * vx, p[1] - a[1] - t * vy)


def chord_in_circle(a: Point, b: Point, center: Point, radius: float) -> float:
    """Longitud del tramo de [a, b] que queda dentro de un círculo."""
    vx, vy = b[0] - a[0], b[1] - a[1]
    fx, fy = a[0] - center[0], a[1] - center[1]
    qa = vx * vx + vy * vy
    if qa == 0:
        return 0.0
    # Ecuación de segundo grado |a + t·v - centro|² = radio²: sus raíces son la entrada y la salida.
    qb = 2 * (fx * vx + fy * vy)
    disc = qb * qb - 4 * qa * (fx * fx + fy * fy - radius * radius)
    if disc <= 0:
        return 0.0
    root = math.sqrt(disc)
    t0, t1 = max(0.0, (-qb - root) / (2 * qa)), min(1.0, (-qb + root) / (2 * qa))
    return max(0.0, t1 - t0) * math.sqrt(qa)


def convex_hull(points: list[Point]) -> list[int]:
    """Envolvente convexa (cadena monótona de Andrew). Devuelve índices en sentido antihorario."""
    order = sorted(range(len(points)), key=lambda i: points[i])
    if len(order) < 3:
        return order

    # Media envolvente: se descarta el último punto mientras no haya giro a la izquierda.
    def half(indices: list[int]) -> list[int]:
        chain: list[int] = []
        for i in indices:
            while len(chain) >= 2 and turn(points[chain[-2]], points[chain[-1]], points[i]) <= 0:
                chain.pop()
            chain.append(i)
        return chain[:-1]

    # Cadena inferior (de izquierda a derecha) más cadena superior (de derecha a izquierda).
    return half(order) + half(order[::-1])
