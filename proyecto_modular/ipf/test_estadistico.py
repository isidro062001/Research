# -*- coding: utf-8 -*-
"""
Test de diferencia entre hermanos (hijos de una misma partición).

Para una partición con hijos h1, h2, ..., hk:
  1. Cada hijo aporta una muestra: la TDRR de cada una de sus cohortes válidas (>= umbral).
  2. Se compara cada par de hijos con Mann-Whitney (dos colas).
  3. Se corrige por comparaciones múltiples con Holm dentro de esa partición.
  4. La partición "pasa" si TODOS los pares son significativos.

Nunca se compara con segmentos de otras ramas: por eso el test es local y la DP sigue siendo exacta.

Resultado del test (el "motivo"):
  'un_hijo'      -> menos de 2 hijos con datos: partir no segmenta nada
  'min_cohortes' -> algún hijo con menos de MIN_COHORTES_TEST cohortes válidas
  'test_KdeM'    -> K de los M pares no son significativos tras Holm
  'pasa'         -> todos los pares difieren
"""

from itertools import combinations

import numpy as np
from scipy.stats import chi2, mannwhitneyu

import config as cfg
from ipf.arboles import cond_raiz, etiqueta


def p_valor_par(a, b):
    """p-valor de un par de hermanos. a, b = dicts {variable: array con un valor por cohorte}."""
    ps = []
    for var in cfg.VARIABLES_TEST:
        p = mannwhitneyu(a[var], b[var], alternative="two-sided").pvalue
        ps.append(1.0 if np.isnan(p) else p)
    if len(ps) == 1:
        return ps[0]
    if cfg.COMBINACION_PVALORES == "producto":
        return float(np.prod(ps))
    return float(chi2.sf(-2 * np.sum(np.log(ps)), 2 * len(ps)))  # Fisher


def holm_no_significativos(pvals):
    """Nº de p-valores NO rechazados con el procedimiento de Holm a nivel ALPHA.
    Holm: se ordenan de menor a mayor y se rechaza p_(k) mientras p_(k) <= ALPHA / (M - k);
    al primer fallo se para."""
    pvals = sorted(pvals)
    m = len(pvals)
    rechazadas = 0
    for k, pk in enumerate(pvals):
        if pk > cfg.ALPHA / (m - k):
            break
        rechazadas += 1
    return m - rechazadas


def evaluar_test(muestras):
    """Motivo de una partición. muestras = lista con un dict {variable: array} por hijo NO vacío."""
    if len(muestras) < 2:
        return "un_hijo"
    if any(len(m["TDRR"]) < cfg.MIN_COHORTES_TEST for m in muestras):
        return "min_cohortes"
    pvals = [p_valor_par(a, b) for a, b in combinations(muestras, 2)]
    no_sig = holm_no_significativos(pvals)
    return "pasa" if no_sig == 0 else f"test_{no_sig}de{len(pvals)}"


def particion_permitida(motivo, reglas):
    """¿Se permite la partición según las reglas de la DP? Devuelve (permitida, penalización)."""
    if motivo == "un_hijo":
        return False, 0
    if reglas.modo_test == "off" or motivo == "pasa":
        return True, 0
    if reglas.modo_test == "veto" or (motivo == "min_cohortes" and reglas.min_cohortes_veto):
        return False, 0
    return True, 1  # modo penalización: se permite y suma 1 a P


def fallos_test(segmentacion, opt):
    """Particiones de un árbol que NO pasan el test en la caja de opt: [(descripción, motivo)].
    Se usa para el árbol actual y para verificar la P de la DP."""
    fallos = []

    def rec(sub, cond, nombre):
        if sub is None:
            return
        var, ramas = sub
        muestras = []
        for rama in ramas:
            _, _, m, vacio = opt.datos_nodo({**cond, var: rama})
            if not vacio:
                muestras.append(m)
        motivo = evaluar_test(muestras)
        if motivo != "pasa":
            fallos.append((f"{nombre} por {var}", motivo))
        for rama, hijo in ramas.items():
            rec(hijo, {**cond, var: rama}, f"{nombre}-{etiqueta(rama)}")

    for (fv, sec), sub in segmentacion.items():
        rec(sub, cond_raiz((fv, sec)), f"{fv}-{sec}")
    return fallos


def resumen_motivos(motivos):
    """Counter de motivos -> texto ordenado: un_hijo, min_cohortes, test_* y pasa."""
    orden = ["un_hijo", "min_cohortes"] + sorted(k for k in motivos if k.startswith("test_")) + ["pasa"]
    return ", ".join(f"{k} = {motivos[k]}" for k in orden if motivos.get(k))
