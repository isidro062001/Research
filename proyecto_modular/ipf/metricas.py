# -*- coding: utf-8 -*-
"""
Salida del modelo y métricas Z y HHI calculadas DIRECTAMENTE a partir de los depósitos.

Es el cálculo "de referencia": lento pero evidente. La DP calcula lo mismo de forma rápida y en
cada ejecución se comprueba que ambos coinciden.

  Z   = suma del Saldo_inicial de las cohortes de salida con Saldo_final = 0
        (con Z_PONDERADA = False: nº de esas cohortes). Solo cohortes con Saldo_inicial >= umbral.
  HHI = suma por segmento de (100 * saldo vivo del segmento / saldo vivo total de la caja)^2
"""

import config as cfg
from ipf.arboles import asignar_grupo


def salida_modelo(venc, segmentacion):
    """Salida del modelo: una fila por (CSB, grupo, perInicio) con Saldo_final, Saldo_inicial y TDRR."""
    v = venc.assign(grupo=asignar_grupo(venc, segmentacion))
    out = (v.groupby(["CSB", "grupo", "perInicio"], as_index=False)
             .agg(Saldo_final=("Saldo_final", "sum"), Saldo_inicial=("Saldo_inicio", "sum")))
    out["TDRR"] = 1 - out["Saldo_final"] / out["Saldo_inicial"]
    return out


def z_cohortes(saldo_inicial, saldo_final):
    """Z de un conjunto de cohortes ya filtradas por umbral. La usan la DP y el cálculo directo."""
    ceros = saldo_final == 0
    return float(saldo_inicial[ceros].sum()) if cfg.Z_PONDERADA else int(ceros.sum())


def _aplicar_umbral(salida):
    if cfg.UMBRAL_SALDO_INICIAL is None:
        return salida
    return salida[salida["Saldo_inicial"] >= cfg.UMBRAL_SALDO_INICIAL]


def calcular_Z(salida):
    s = _aplicar_umbral(salida)
    return z_cohortes(s["Saldo_inicial"], s["Saldo_final"])


def n_cohortes_cero(salida):
    """Nº de filas de salida con Saldo_final 0 (la Z antigua). Solo informativo."""
    s = _aplicar_umbral(salida)
    return int((s["Saldo_final"] == 0).sum())


def calcular_HHI(viv, segmentacion):
    v = viv.assign(grupo=asignar_grupo(viv, segmentacion))
    cuotas = v.groupby("grupo")["Saldo_acreedor"].sum() / v["Saldo_acreedor"].sum()
    return float(((100 * cuotas) ** 2).sum())


def formato_z(base_z):
    """Función que pasa Z a texto: en % de base_z (saldo inicial de la caja) si Z es ponderada."""
    if cfg.Z_PONDERADA:
        return lambda z: f"{100 * z / base_z:.2f} %"
    return str
