# -*- coding: utf-8 -*-
"""
Verificación: la DP y la evaluación cruzada deben dar lo mismo que el cálculo directo
(salida del modelo -> Z y HHI; recorrido del árbol -> P).
"""

import numpy as np

import config as cfg
from ipf.metricas import calcular_HHI, calcular_Z, salida_modelo
from ipf.test_estadistico import fallos_test


def indices_a_verificar(n_frente):
    """Índices del frente que se verifican: los MAX_FILAS_FRENTE primeros (los que se imprimen) y
    N_VERIFICAR_EXTRA más al azar. El cálculo directo es lento, por eso no se verifican todos."""
    rng = np.random.default_rng(0)
    mostrar = list(range(min(cfg.MAX_FILAS_FRENTE, n_frente)))
    resto = np.arange(len(mostrar), n_frente)
    muestra = sorted(rng.choice(resto, min(cfg.N_VERIFICAR_EXTRA, len(resto)), replace=False).tolist())
    return mostrar, muestra


def verificar_punto(punto, venc, viv, opt):
    """Recalcula Z, HHI y P de un punto del frente y falla si no coinciden con los de la DP.
    Devuelve la salida del modelo de ese árbol (para el informe)."""
    z, h, p, seg = punto
    salida = salida_modelo(venc, seg)
    z2, h2 = calcular_Z(salida), calcular_HHI(viv, seg)
    p2 = len(fallos_test(seg, opt)) if opt.reglas.modo_test == "penalizacion" else 0
    assert np.isclose(z, z2, rtol=1e-9, atol=1e-6) and abs(h - h2) < 1e-6 and p == p2, (z, z2, h, h2, p, p2)
    return salida


def verificar_asignacion(asign, cajas, reg, Z, H, venc_total, viv_total):
    """Agrupación: comprueba que Z y HHI de la evaluación cruzada coinciden con el cálculo directo
    para cada caja con el árbol que se le ha asignado."""
    for i, t in asign.items():
        c = cajas[i]
        venc, viv = venc_total[venc_total["CSB"] == c], viv_total[viv_total["CSB"] == c]
        arbol = reg.arbol(t)
        z2, h2 = calcular_Z(salida_modelo(venc, arbol)), calcular_HHI(viv, arbol)
        assert np.isclose(Z[i, t], z2, rtol=1e-9, atol=1e-6) and abs(H[i, t] - h2) < 1e-6, (c, Z[i, t], z2, H[i, t], h2)
