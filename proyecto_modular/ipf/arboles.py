# -*- coding: utf-8 -*-
"""
Representación de un árbol de segmentación.

Una SEGMENTACIÓN es un dict {(FV, sector): subárbol}, con una entrada por cada una de las 10 raíces.
Un SUBÁRBOL es:
  - None                       -> hoja (un segmento)
  - (variable, {rama: subárbol}) -> el nodo se parte por esa variable

Una rama es un valor ("12M") o una tupla de valores fusionados (("24M", "36M")).

Ejemplo: F-MINORISTA partido por plazo, y 12M partido además por tipoSaldo:
    ("tipoPlazo", {"12M": ("tipoSaldo", {"ALTO": None, "MEDIO": None, "BAJO": None}),
                   "24M": None,
                   "36M": None})

Un NODO se describe con un dict de condiciones, p.ej. {"Fijo_Variable": "F", "sector": "MINORISTA",
"tipoPlazo": "12M"}. El nombre de un segmento es FV-SECTOR seguido de los valores del camino.
"""

import numpy as np
import pandas as pd

import config as cfg


def cond_raiz(raiz):
    """Condiciones del nodo raíz (FV, sector)."""
    fv, sec = raiz
    return {cfg.COL_FV: fv, cfg.COL_SECTOR: sec}


def etiqueta(rama):
    """Texto de una rama: "12M" o "24M+36M" si es una tupla."""
    return "+".join(rama) if isinstance(rama, tuple) else rama


def mascara_cond(df, cond):
    """Máscara booleana de las filas de df que cumplen cond = {variable: valor o tupla de valores}."""
    m = np.ones(len(df), dtype=bool)
    for var, val in cond.items():
        m &= (df[var].isin(val) if isinstance(val, tuple) else df[var] == val).to_numpy()
    return m


def hojas(segmentacion):
    """Lista [(condiciones, nombre_segmento)] de todas las hojas."""
    salida = []

    def recorrer(sub, cond, nombre):
        if sub is None:
            salida.append((cond, nombre))
            return
        var, ramas = sub
        for rama, hijo in ramas.items():
            recorrer(hijo, {**cond, var: rama}, f"{nombre}-{etiqueta(rama)}")

    for (fv, sec), sub in segmentacion.items():
        recorrer(sub, cond_raiz((fv, sec)), f"{fv}-{sec}")
    return salida


def asignar_grupo(df, segmentacion):
    """Columna con el nombre del segmento de cada fila de df. Falla si alguna fila no cae en ninguno."""
    grupo = pd.Series(pd.NA, index=df.index, dtype="object")
    for cond, nombre in hojas(segmentacion):
        grupo[mascara_cond(df, cond)] = nombre
    assert grupo.notna().all(), "Hay depósitos sin segmento"
    return grupo


def imprimir_arbol(segmentacion):
    """Imprime las raíces que se parten; las que no se parten se resumen en una línea."""
    sin_partir = []

    def rec(sub, nivel):
        var, ramas = sub
        for rama, hijo in ramas.items():
            print("    " * nivel + f"{var} = {etiqueta(rama)}")
            if hijo is not None:
                rec(hijo, nivel + 1)

    for (fv, sec), sub in segmentacion.items():
        if sub is None:
            sin_partir.append(f"{fv}-{sec}")
        else:
            print(f"  {fv}-{sec}")
            rec(sub, 2)
    if sin_partir:
        print("  Sin partir: " + ", ".join(sin_partir))


def arbol_actual():
    """Árbol vigente, como referencia. Fuera de minorista se parte en 12M y >12M (tupla ("24M", "36M")).
    OJO: usa los valores de juguete de tipoPlazo, tipoSaldo y tipoRemuneracion. Si los datos reales
    tienen otros valores, hay que adaptarlo."""
    plazos = {p: None for p in cfg.VARS_LIBRES["tipoPlazo"]}

    def por_saldo(sub):
        return ("tipoSaldo", {s: sub for s in cfg.VARS_LIBRES["tipoSaldo"]})

    seg = {}
    for fv, sec in cfg.RAICES:
        if sec != "MINORISTA":
            seg[(fv, sec)] = ("tipoPlazo", {"12M": None, ("24M", "36M"): None})
        elif fv == "F":
            seg[(fv, sec)] = ("tipoPlazo", {
                "12M": por_saldo(("tipoRemuneracion", {"REM": None, "NOREM": None})),
                "24M": por_saldo(None),
                "36M": por_saldo(None),
            })
        else:
            seg[(fv, sec)] = ("tipoPlazo", dict(plazos))
    return seg


def arbol_sin_partir():
    """Las 10 raíces como hojas."""
    return {r: None for r in cfg.RAICES}


def clave_subarbol(sub):
    """Representación canónica (hashable) de un subárbol, para detectar duplicados."""
    if sub is None:
        return None
    var, ramas = sub
    return (var, tuple(sorted((repr(k), clave_subarbol(v)) for k, v in ramas.items())))
