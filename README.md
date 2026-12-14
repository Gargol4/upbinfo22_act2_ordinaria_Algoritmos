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

por el método exacto frente a N!).

Los tiempos no incluyen la preparación común de la red (menos de un segundo). La memoria se
mide con `tracemalloc` en una ejecución aparte para no alterar los tiempos.
