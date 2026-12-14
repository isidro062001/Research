# -*- coding: utf-8 -*-
"""
Evaluación cruzada: Z, HHI y P de cada árbol candidato en cada caja.

Un árbol es la unión de 10 subárboles (uno por raíz) y las tres métricas son sumas por raíz, así que
cada subárbol distinto se evalúa una vez por caja y cada candidato es la suma de 10 consultas.
"""

import numpy as np

import config as cfg
from ipf.arboles import cond_raiz, mascara_cond
from ipf.dp_caja import clave_nodo
from ipf.test_estadistico import evaluar_test


def _comprobar_cobertura(opt, cond, var, ramas):
    """Todo valor de var presente en el nodo (vencidos o stock vivo) debe caer en alguna rama.
    Si no, esos depósitos no sumarían ni Z ni HHI y la pérdida saldría negativa."""
    cubiertos = set()
    for g in ramas:
        cubiertos |= set(g) if isinstance(g, tuple) else {g}
    presentes = set()
    for df in (opt.coh, opt.stock):
        presentes |= set(df.loc[mascara_cond(df, cond), var].dropna().unique())
    assert presentes <= cubiertos, (f"Árbol incompleto en {cond}: los valores {presentes - cubiertos} "
                                    f"de {var} no caen en ninguna rama")


def evaluar_subarbol(sub, raiz, opt, cache_test):
    """(Z, HHI, P) de un subárbol con los datos de la caja de opt.
    P = particiones que no pasan el test en esta caja. 'un_hijo' no cuenta (un segmento vacío en una
    caja es normal en un árbol común); 'min_cohortes' sí cuenta como fallo."""
    z = h = 0.0
    p = 0

    def rec(sub, cond):
        nonlocal z, h, p
        if sub is None:  # hoja
            zn, hn, _, _ = opt.datos_nodo(cond)
            z += zn
            h += hn
            return
        var, ramas = sub
        clave = (clave_nodo(cond), var, tuple(ramas))
        if clave not in cache_test:
            _comprobar_cobertura(opt, cond, var, ramas)
            muestras = []
            for g in ramas:
                _, _, m, vacio = opt.datos_nodo({**cond, var: g})
                if not vacio:
                    muestras.append(m)
            cache_test[clave] = evaluar_test(muestras)
        if cache_test[clave] not in ("pasa", "un_hijo"):
            p += 1
        for g, hijo in ramas.items():
            rec(hijo, {**cond, var: g})

    rec(sub, cond_raiz(raiz))
    return z, h, p


def evaluacion_cruzada(reg, cajas, opts):
    """Matrices (cajas x candidatos) de Z, HHI y P."""
    ids = np.array(reg.filas)  # n_candidatos x 10
    n_c, n_t = len(cajas), len(ids)
    Z = np.zeros((n_c, n_t))
    H = np.zeros((n_c, n_t))
    P = np.zeros((n_c, n_t), dtype=int)
    for i, c in enumerate(cajas):
        cache = {}
        for r, raiz in enumerate(cfg.RAICES):
            sz, sh, sp = np.array([evaluar_subarbol(s_, raiz, opts[c], cache) for s_ in reg.subs[r]]).T
            Z[i] += sz[ids[:, r]]
            H[i] += sh[ids[:, r]]
            P[i] += sp[ids[:, r]].astype(int)
    return Z, H, P
