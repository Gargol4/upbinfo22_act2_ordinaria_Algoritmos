# Planificación de rutas de drones urbanos

Actividad 2 de Diseño Avanzado de Algoritmos (convocatoria ordinaria).
Autor: Luis Alberto Levano Quiroga.

Un dron sale de un hub, visita una vez cada punto de entrega y vuelve al hub. El mapa es un
grafo dirigido cuyas aristas llevan tres pesos ⟨distancia, riesgo, consumo de batería⟩ y hay
polígonos que no se pueden sobrevolar. Se buscan las rutas no dominadas respecto a tres
objetivos a minimizar: distancia total, riesgo total y número de recargas.

## Ejecución

Requiere Python 3.10 o posterior.

```bash
python3 -m pip install -r requirements.txt     # matplotlib y numpy
python3 main.py                                 # reproduce todo
```

`python3 main.py` sin argumentos lanza, en este orden, las pruebas unitarias, la generación
de instancias, el protocolo experimental y las tablas y figuras de `results/`. Tarda entre
veinte y veinticinco minutos y necesita alrededor de 1 GB de memoria libre (lo consume la cota del método
exacto con N = 20).

Para resolver una instancia concreta:

```bash
python3 main.py run --instance instances/n10.json --algorithm exact_bb
python3 main.py run --instance instances/n25.json --algorithm metaheuristic --output rutas.json
python3 main.py run --instance instances/n15.json            # los tres algoritmos
```

| Orden | Qué hace |
|---|---|
| `python3 main.py` | Todo: pruebas, instancias, experimentos, tablas y figuras |
| `python3 main.py run --instance F [--algorithm A] [--seed S] [--output O]` | Resuelve una instancia `.json`; `A` es `exact_bb`, `geo_heuristic`, `metaheuristic` o `all` |
| `python3 main.py info --instance F` | Resumen de una instancia |
| `python3 main.py test` | Pruebas unitarias |
| `python3 main.py instances` | Regenera las instancias |
| `python3 main.py experiments [--replicas R]` | Solo el protocolo experimental (`results/raw.json`) |
| `python3 main.py analyze` | Solo tablas y figuras a partir de `results/raw.json` |

## Estructura

```
main.py               punto de entrada: generador de instancias, ejecución, experimentos
analysis.py           tablas CSV y figuras
core/
  geometry.py         giro, intersección de segmentos, punto en polígono, envolvente convexa
  model.py            instancia (lectura y validación del JSON) y solución
  pareto.py           dominancia, ordenación y apiñamiento de NSGA-II, hipervolumen, diversidad
  routing.py          red de vuelo común: visibilidad, tramos, evaluación y validación de rutas
exact_bb/solver.py    ramificación y poda multiobjetivo (backtracking con cotas de Held-Karp)
geo_heuristic/solver.py   envolvente convexa + inserción más barata + descruce de segmentos
metaheuristic/solver.py   recocido simulado multiobjetivo con élite de NSGA-II
tests/test_core.py    pruebas unitarias
instances/            instancias .json
results/              resultados del protocolo (datos brutos, CSV y figuras)
```

## Cómo se resuelve

Los tres algoritmos comparten `core/routing.py`, que prepara el problema una sola vez:

1. **Zonas no-fly.** Cada arista se comprueba contra cada polígono con el test de
   intersección de segmentos; las que tocan un polígono se descartan.
2. **Tramos.** Entre cada par de paradas (hub, entregas, estaciones) se calculan todos los
   caminos no dominados en ⟨distancia, riesgo, consumo⟩ que rodean los polígonos y,
   si compensa, las zonas de riesgo.
3. **Movimientos.** De una entrega a la siguiente se va directo o parando en una estación.
4. **Orden fijo.** Dado un orden de visita, una programación dinámica obtiene su frente de
   Pareto exacto (qué tramo usar y dónde recargar).

Lo que distingue a los algoritmos es cómo buscan el orden de visita:

- **`exact_bb`** recorre en profundidad el árbol de rutas parciales y poda por batería, por
  cota y por dominancia entre rutas que llegan al mismo estado. La cota se obtiene con la
  recurrencia de Held-Karp sobre cada objetivo y sobre tres combinaciones ponderadas. Si la
  búsqueda termina, el frente es el exacto; el resultado indica `complete: True`. Hasta N = 20
  termina siempre. Con N = 25 la tabla de la cota no cabe en memoria: se usa una cota más
  débil, la búsqueda se corta a los 40 000 nodos y se informa `complete: False`.
- **`geo_heuristic`** parte de la envolvente convexa de los puntos, inserta los interiores
  donde menos encarecen y deshace los cruces del circuito.
- **`metaheuristic`** lanza un recocido simulado por cada vector de pesos de una fórmula
  ponderada y mantiene una élite con la selección de NSGA-II.

Toda solución devuelta se valida desde cero (`Network.validate`): circuito completo, aristas
existentes, ningún tramo sobre zona no-fly, batería nunca negativa y objetivos correctos.

## Formato de las instancias

```json
{
  "name": "n10", "seed": 20261213, "hub": "HUB", "battery_capacity": 150.0,
  "no_fly": [[[18, 62], [34, 62], [34, 80], [18, 80]], "..."],
  "risk_zones": [{"name": "hospital", "center": [47, 62], "radius": 12, "density": 1.0}],
  "vertices": [{"id": "HUB", "kind": "hub", "x": 50.0, "y": 46.0}, "..."],
  "edges": [{"u": "HUB", "v": "D01", "w": [41.2, 0.41, 36.9]}, "..."]
}
```

- `kind` es `hub`, `delivery`, `station` (se puede recargar) o `waypoint` (punto de paso).
- `w` es ⟨distancia, riesgo, consumo de batería⟩ de la arista dirigida `u → v`.
- `risk_zones` es informativo (solo se usa para dibujar); el riesgo que cuenta es el de `w`.
- El grafo es completo e incluye aristas que cruzan zonas no-fly: detectarlas es tarea del solver.

Las instancias incluidas comparten mapa (cuatro polígonos, uno de ellos cóncavo, cinco zonas
de riesgo y tres estaciones). El riesgo de una arista es proporcional a su longitud más lo
que recorre dentro de cada zona de riesgo. El consumo incluye el viento: ir a favor gasta
menos que volver, por eso el grafo es dirigido.

| Ficheros | Uso |
|---|---|
| `n10`, `n15`, `n20`, `n25` | Tamaños pedidos en el enunciado |
| `n06`, `n08`, `n12` | Escalabilidad del método exacto |
| `n10b`, `n10c`, `n15b`, `n15c` | Otros dos repartos de destinos, para no depender de un solo mapa |

## Resultados

`results/summary.csv` recoge, por instancia y algoritmo: tiempo medio y desviación en cinco
réplicas, memoria pico, tamaño del frente, hipervolumen, diversidad (distancia media entre
soluciones), distancia generacional invertida e hipervolumen relativo al frente de referencia.
`results/fronts.csv` contiene las fronteras de Pareto, `results/instances.csv` los datos de
cada instancia y de la búsqueda exacta, y `results/raw.json` los datos brutos con las rutas.

| N | Algoritmo | Tiempo medio (s) | Memoria pico (MB) | Frente | Hipervolumen | HV relativo | Diversidad |
|---|---|---|---|---|---|---|---|
| 10 | Ramificación y poda (exacto) | 0,21 | 4,3 | 70 | 0,507 | 1,000 | 0,694 |
| 10 | Heurística geométrica | 0,03 | 1,8 | 28 | 0,068 | 0,133 | 0,344 |
| 10 | Recocido simulado | 4,01 | 2,0 | 70 | 0,507 | 1,000 | 0,694 |
| 15 | Ramificación y poda (exacto) | 1,34 | 115,9 | 115 | 0,664 | 1,000 | 0,717 |
| 15 | Heurística geométrica | 0,18 | 7,9 | 70 | 0,070 | 0,105 | 0,481 |
| 15 | Recocido simulado | 9,37 | 6,3 | 115 | 0,664 | 1,000 | 0,719 |
| 20 | Ramificación y poda (exacto) | 19,38 | 552,2 | 63 | 0,863 | 1,000 | 0,432 |
| 20 | Heurística geométrica | 0,24 | 12,1 | 77 | 0,792 | 0,918 | 0,654 |
| 20 | Recocido simulado | 12,38 | 12,2 | 64 | 0,852 | 0,987 | 0,441 |
| 25 | Ramificación y poda | 10,58 | 13,5 | 174 | 0,738 | 0,908 | 0,519 |
| 25 | Heurística geométrica | 0,92 | 12,3 | 174 | 0,738 | 0,908 | 0,519 |
| 25 | Recocido simulado | 32,26 | 11,9 | 140 | 0,785 | 0,967 | 0,538 |

Medias de cinco réplicas en un Intel Xeon a 2,9 GHz. En N = 25 el método exacto no cabe en memoria con su cota fuerte: la búsqueda se trunca y el resultado no lleva certificado de optimalidad.

Figuras: `fig_time.png` (tiempo frente a N, escala logarítmica), `fig_hypervolume.png`,
`fig_diversity.png`, `fig_fronts.png` (fronteras distancia–riesgo), `fig_routes.png` (rutas
de distancia mínima y de riesgo mínimo sobre el mapa) y `fig_exact.png` (nodos explorados
por el método exacto frente a N!).

Los tiempos no incluyen la preparación común de la red (menos de un segundo). La memoria se
mide con `tracemalloc` en una ejecución aparte para no alterar los tiempos.
