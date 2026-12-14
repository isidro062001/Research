# -*- coding: utf-8 -*-
"""
Particiones candidatas de una variable, con o sin fusión de categorías hermanas.

Ejemplo con tipoPlazo = [12M, 24M, 36M]:
  - completa:   [12M, 24M, 36M]
  - "contiguas": además [12M, (24M, 36M)] y [(12M, 24M), 36M]
  - "todas":     además [(12M, 36M), 24M]
Un grupo fusionado se representa con una tupla. La partición en un único grupo no se considera
(no segmenta nada).
"""

import config as cfg


def _todas_las_particiones(xs):
    """Genera todas las particiones del conjunto xs (lista), como listas de listas."""
    if not xs:
        yield []
        return
    primero, resto = xs[0], xs[1:]
    for part in _todas_las_particiones(resto):
        yield [[primero]] + part
        for i in range(len(part)):
            yield part[:i] + [[primero] + part[i]] + part[i + 1:]


def _es_contiguo(grupo, vals):
    """True si los valores del grupo son consecutivos en vals."""
    posiciones = [vals.index(v) for v in grupo]
    inicio = vals.index(grupo[0])
    return posiciones == list(range(inicio, inicio + len(grupo)))


def agrupaciones(var, fusiones):
    """Lista de particiones candidatas de var. La primera es siempre la completa (todos los valores
    sueltos). Cada partición es una lista de grupos: un valor suelto o una tupla de valores."""
    vals = cfg.VARS_LIBRES[var]
    completa = list(vals)
    if fusiones == "ninguna" or len(vals) < 3:
        return [completa]

    candidatas = []
    for part in _todas_las_particiones(vals):
        if len(part) < 2 or len(part) == len(vals):
            continue  # un solo grupo no segmenta; todos sueltos = la completa
        if fusiones == "contiguas" and not all(_es_contiguo(g, vals) for g in part):
            continue
        grupos = [g[0] if len(g) == 1 else tuple(g) for g in part]
        grupos.sort(key=lambda g: vals.index(g[0] if isinstance(g, tuple) else g))
        candidatas.append(grupos)
    return [completa] + candidatas
