# -*- coding: utf-8 -*-
"""
Frentes de Pareto.

Un PUNTO es una tupla (Z, HHI, P, árbol). En las tres métricas, menos es mejor.
Un FRENTE es la lista de puntos que no están dominados por ningún otro.

Como Z, HHI y P son SUMAS por hoja, el frente de un nodo partido se obtiene combinando los frentes
de sus hijos: se suman todas las parejas de puntos (suma de Minkowski) y se quitan los dominados.
"""

import numpy as np

import config as cfg

TOL = 1e-9  # tolerancia numérica al comparar Z y HHI


def domina_debil(a, b):
    """True si a es <= que b en Z, HHI y P (a, b = tuplas que empiezan por Z, HHI, P)."""
    return a[0] <= b[0] + TOL and a[1] <= b[1] + TOL and a[2] <= b[2]


def filtro_pareto(puntos, p_max):
    """Quita los puntos inadmisibles y los dominados. Devuelve el frente ordenado por Z creciente.

    Inadmisibles (poda exacta, porque las métricas solo crecen al sumar hijos):
      HHI > HHI_MAX, o P > p_max (si p_max no es None).
    Si varios puntos empatan en las tres métricas, se queda uno."""
    puntos = sorted((p for p in puntos if p[1] <= cfg.HHI_MAX + TOL and (p_max is None or p[2] <= p_max)),
                    key=lambda p: (p[0], p[1], p[2]))
    # Recorriendo por Z creciente, un punto está dominado si algún punto ya aceptado con P' <= P tiene
    # HHI' <= HHI. min_hhi[k] = menor HHI aceptado con P = k.
    frente, min_hhi = [], {}
    for p in puntos:
        if any(h <= p[1] + TOL for k, h in min_hhi.items() if k <= p[2]):
            continue
        frente.append(p)
        min_hhi[p[2]] = min(min_hhi.get(p[2], np.inf), p[1])
    return frente


def suma_frentes(frente_a, frente_b, unir, p_max):
    """Suma de Minkowski de dos frentes + filtro. unir(árbol_a, árbol_b) construye el árbol combinado."""
    return filtro_pareto([(za + zb, ha + hb, pa + pb, unir(ta, tb))
                          for za, ha, pa, ta in frente_a
                          for zb, hb, pb, tb in frente_b], p_max)
