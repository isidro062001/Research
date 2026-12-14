# -*- coding: utf-8 -*-
"""
Diagnóstico de una caja SIN ningún árbol con HHI <= HHI_MAX y P <= p_max.

Responde a dos preguntas:
  1. ¿Es imposible bajar de HHI_MAX aunque se parta todo lo posible? (bloqueo por HHI)
  2. Si no, ¿cuál es el menor P con el que se cumple el HHI? (bloqueo por P)
"""

import numpy as np

import config as cfg
from ipf.arboles import cond_raiz, etiqueta
from ipf.dp_caja import clave_nodo
from ipf.particiones import agrupaciones
from ipf.test_estadistico import evaluar_test


def _particiones(opt, cond):
    """Particiones posibles de un nodo: [(var, [(grupo, cond_hijo)], motivo)], con todas las fusiones
    que permitan las reglas."""
    out = []
    for var in cfg.VARS_LIBRES:
        if var in cond:
            continue
        for grupos in agrupaciones(var, opt.reglas.fusiones):
            hijos, muestras = [], []
            for g in grupos:
                ch = {**cond, var: g}
                _, _, m, vacio = opt.datos_nodo(ch)
                if not vacio:
                    hijos.append((g, ch))
                    muestras.append(m)
            out.append((var, hijos, evaluar_test(muestras)))
    return out


def hhi_minimo(opt):
    """HHI mínimo alcanzable partiendo todo lo posible, sin mirar Z ni el test (solo se excluyen las
    particiones con un único hijo con datos). Devuelve (HHI mínimo, [(cuota, nombre)] de las hojas
    del árbol que lo consigue, de mayor a menor)."""
    memo = {}

    def rec(cond):
        k = clave_nodo(cond)
        if k not in memo:
            _, h, _, _ = opt.datos_nodo(cond)
            mejor = (h, [cond])
            for var, hijos, motivo in _particiones(opt, cond):
                if motivo == "un_hijo":
                    continue
                res = [rec(ch) for _, ch in hijos]
                hs = sum(r[0] for r in res)
                if hs < mejor[0] - 1e-12:
                    mejor = (hs, [hoja for r in res for hoja in r[1]])
            memo[k] = mejor
        return memo[k]

    total, hojas_ = 0.0, []
    for raiz in cfg.RAICES:
        h, hs = rec(cond_raiz(raiz))
        total += h
        hojas_ += hs
    cuotas = sorted(((opt.datos_nodo(c)[1] ** 0.5 / 100, "-".join(etiqueta(v) for v in c.values())) for c in hojas_),
                    reverse=True)
    return total, cuotas


def p_minimo(opt, contar_min_cohortes=True):
    """Menor P con el que la caja puede cumplir HHI <= HHI_MAX, y el HHI mínimo para cada P.
    DP exacta sobre tablas f[p] = menor HHI con exactamente p particiones que no pasan; al partir se
    combinan las tablas de los hijos (convolución min-plus). Con contar_min_cohortes=False, las
    particiones que fallan solo por 'min_cohortes' no cuentan."""
    memo = {}
    inf = np.full(cfg.P_DIAG_MAX + 1, np.inf)

    def conv(a, b):
        out = inf.copy()
        for i in np.flatnonzero(np.isfinite(a)):
            out[i:] = np.minimum(out[i:], a[i] + b[:len(out) - i])
        return out

    def rec(cond):
        k = clave_nodo(cond)
        if k not in memo:
            _, h, _, _ = opt.datos_nodo(cond)
            f = inf.copy()
            f[0] = h
            for var, hijos, motivo in _particiones(opt, cond):
                if motivo == "un_hijo":
                    continue
                pen = 0 if motivo == "pasa" or (motivo == "min_cohortes" and not contar_min_cohortes) else 1
                g = inf.copy()
                g[0] = 0.0
                for _, ch in hijos:
                    g = conv(g, rec(ch))
                if pen:
                    g = np.r_[np.inf, g[:-1]]
                f = np.minimum(f, g)
            memo[k] = f
        return memo[k]

    tot = inf.copy()
    tot[0] = 0.0
    for raiz in cfg.RAICES:
        tot = conv(tot, rec(cond_raiz(raiz)))
    ok = np.flatnonzero(tot <= cfg.HHI_MAX + 1e-9)
    return (int(ok[0]) if len(ok) else None), tot


def diagnosticar_caja(opt, csb, p_max):
    """Imprime por qué la caja no tiene árbol admisible. Devuelve el P mínimo (None si el bloqueo es el HHI)."""
    h_min, cuotas = hhi_minimo(opt)
    p_min, tabla = p_minimo(opt, True)
    p_min_sin_mc, _ = p_minimo(opt, False)
    print(f"  DIAGNÓSTICO CSB {csb}: ningún árbol con HHI <= {cfg.HHI_MAX} y P <= {p_max}")
    print(f"    HHI mínimo alcanzable (partiendo todo lo posible, sin mirar el test): {h_min:.0f}")
    print("    Hojas con más cuota en ese árbol: "
          + "; ".join(f"{nombre} {100 * q:.1f} %" for q, nombre in cuotas[:5]))
    if p_min is None:
        print(f"    BLOQUEO = HHI: ni partiendo al máximo baja de {cfg.HHI_MAX}. No hay árbol admisible con "
              "estas variables; hace falta una variable más o una excepción a la regla.")
        return None
    hhi_por_p = ", ".join(f"P={p}: {tabla[p]:.0f}" for p in range(min(len(tabla), p_min + 3)) if np.isfinite(tabla[p]))
    print(f"    BLOQUEO = P. P mínimo con HHI <= {cfg.HHI_MAX}: {p_min} "
          f"(sin contar los fallos por mínimo de cohortes: {p_min_sin_mc})")
    print(f"    HHI mínimo según P: {hhi_por_p}")
    return p_min
