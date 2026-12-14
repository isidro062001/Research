# -*- coding: utf-8 -*-
"""
Poda de candidatos dominados antes del MILP.

El candidato t sobra si otro s cumple, en TODAS las cajas, L(s, c) <= L(t, c) y P(s, c) <= P(t, c)
(en las cajas donde t no es admisible, cualquier s vale). Cambiar t por s en cualquier solución no
empeora ni la peor pérdida ni la suma de P ni la suma de pérdidas, así que la poda conserva el óptimo
de las tres etapas del p-centro. De los candidatos con vectores idénticos se queda uno.
"""

import numpy as np


def podar_dominados(perdida, pen):
    """perdida, pen: matrices (cajas x candidatos); perdida = inf donde no es admisible.
    Devuelve los índices de los candidatos que sobreviven."""
    adm = np.isfinite(perdida)
    V = np.vstack([perdida, np.where(adm, pen, np.inf)]).T  # n_t x 2·n_c
    vivos = np.flatnonzero(adm.any(axis=0))
    # Duplicados exactos (redondeando para no separar por ruido numérico)
    _, primeros = np.unique(np.round(V[vivos], 9), axis=0, return_index=True)
    vivos = vivos[np.sort(primeros)]
    # Orden: un dominador va siempre antes que su dominado (más cajas admisibles, menos pérdida, menos P)
    suma_l = np.where(adm, perdida, 0).sum(axis=0)
    suma_p = np.where(adm, pen, 0).sum(axis=0)
    orden = vivos[np.lexsort((suma_p[vivos], suma_l[vivos], -adm[:, vivos].sum(axis=0)))]
    K = np.empty((len(orden), V.shape[1]))
    m = 0
    quedan = []
    for t in orden:
        v = V[t]
        if m and np.all(K[:m] <= v + 1e-12, axis=1).any():
            continue
        K[m] = v
        m += 1
        quedan.append(t)
    return np.array(quedan)
