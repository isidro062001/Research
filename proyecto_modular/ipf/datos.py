# -*- coding: utf-8 -*-
"""
Lectura y validación de los dos CSV, y preagregación por caja.

- df_vencidos: depósitos ya vencidos (una fila por acuerdo). De aquí salen la salida del modelo y Z.
    CSB, Sub_acuerdo, Acuerdo, perInicio, Saldo_inicio, perVencimientoAnterior, Fijo_Variable,
    sector, tipoPlazo, tipoSaldo, tipoRemuneracion, Saldo_final, TDRR
- df_vivos: stock vivo a FECHA_HHI. De aquí sale el HHI.
    CSB, Acuerdo, Sub_acuerdo, perInicio, Saldo_acreedor, Fijo_Variable, sector, tipoPlazo,
    tipoSaldo, tipoRemuneracion
"""

import pandas as pd

import config as cfg
from ipf.juguete import escribir_csv_juguete


def cargar_datos():
    """Devuelve (df_vencidos, df_vivos). Con USAR_DATOS_JUGUETE genera antes los CSV de juguete
    (en su propia carpeta); con datos reales solo lee."""
    if cfg.USAR_DATOS_JUGUETE:
        ruta_venc, ruta_viv = escribir_csv_juguete()
    else:
        ruta_venc, ruta_viv = cfg.RUTA_VENCIDOS_REAL, cfg.RUTA_VIVOS_REAL
    venc = pd.read_csv(ruta_venc)
    viv = pd.read_csv(ruta_viv)
    validar(venc, viv)
    return venc, viv


def _valores_validos(var):
    if var == cfg.COL_FV:
        return cfg.VALORES_FV
    if var == cfg.COL_SECTOR:
        return cfg.SECTORES
    return cfg.VARS_LIBRES[var]


def validar(venc, viv):
    """Comprueba columnas, valores permitidos y nulos. Para con un error claro si algo no cuadra."""
    columnas = [
        ("df_vencidos", venc, cfg.VARS_TODAS + ["CSB", "perInicio", "Saldo_inicio", "Saldo_final"]),
        ("df_vivos", viv, cfg.VARS_TODAS + ["CSB", "Saldo_acreedor"]),
    ]
    for nombre, df, cols in columnas:
        faltan = set(cols) - set(df.columns)
        assert not faltan, f"{nombre}: faltan columnas {faltan}"
        for var in cfg.VARS_TODAS:
            raros = set(df[var].dropna().unique()) - set(_valores_validos(var))
            assert not raros, f"{nombre}.{var}: valores no previstos {raros} (añadirlos en config.py)"
            # tipoRemuneracion: obligatorio en F y vacío en V; el resto, siempre informado
            if var == "tipoRemuneracion":
                debe_estar = df[cfg.COL_FV] == "F"
            else:
                debe_estar = pd.Series(True, index=df.index)
            assert df.loc[debe_estar, var].notna().all(), f"{nombre}.{var}: nulos donde no debería"
            if var == "tipoRemuneracion":
                assert df.loc[~debe_estar, var].isna().all(), f"{nombre}: hay V con tipoRemuneracion informado"
    if cfg.COL_PER_VENC in venc.columns and (venc[cfg.COL_PER_VENC] > cfg.FECHA_ANALISIS).any():
        print(f"AVISO: hay vencidos con {cfg.COL_PER_VENC} > {cfg.FECHA_ANALISIS}")


def datos_de_caja(venc, viv, csb):
    """Filas de una caja en cada DataFrame."""
    return venc[venc["CSB"] == csb], viv[viv["CSB"] == csb]


def preagregar(venc, viv):
    """Se hace UNA vez por caja para que la DP vaya rápida:
    - cohortes: suma de saldos por las 5 variables x perInicio (columnas Si = inicial, Sf = final)
    - stock: saldo vivo por las 5 variables."""
    # dropna=False: tipoRemuneracion es NaN en los V y no deben perderse al agrupar
    cohortes = (venc.groupby(cfg.VARS_TODAS + ["perInicio"], as_index=False, dropna=False)
                    .agg(Si=("Saldo_inicio", "sum"), Sf=("Saldo_final", "sum")))
    stock = viv.groupby(cfg.VARS_TODAS, as_index=False, dropna=False)["Saldo_acreedor"].sum()
    return cohortes, stock
