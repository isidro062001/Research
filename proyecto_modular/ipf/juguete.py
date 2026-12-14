# -*- coding: utf-8 -*-
"""
Generación de los dos CSV de juguete (df_vencidos y df_vivos), solo para probar el código.

Solo escribe en config.DIR_JUGUETE: nunca toca las rutas de los datos reales.
"""

import numpy as np
import pandas as pd

import config as cfg


# Utilidades de periodos YYYYMM <-> índice mensual (meses desde el año 0)
def ym_a_idx(ym):
    ym = np.asarray(ym)
    return (ym // 100) * 12 + (ym % 100) - 1


def idx_a_ym(idx):
    idx = np.asarray(idx)
    return (idx // 12) * 100 + (idx % 12) + 1


def _atributos(n, rng):
    """Variables de segmentación y saldo de apertura de n acuerdos sintéticos."""
    fv = rng.choice(cfg.VALORES_FV, n, p=[0.8, 0.2])
    sector = rng.choice(cfg.SECTORES, n, p=[0.08, 0.10, 0.55, 0.10, 0.17])
    es_min = sector == "MINORISTA"
    # 36M existe en todos los sectores; fuera de minorista es menos frecuente
    plazo = np.where(es_min,
                     rng.choice(["12M", "24M", "36M"], n, p=[0.50, 0.30, 0.20]),
                     rng.choice(["12M", "24M", "36M"], n, p=[0.55, 0.30, 0.15]))
    tsaldo = rng.choice(["ALTO", "MEDIO", "BAJO"], n, p=[0.15, 0.35, 0.50])
    rem = rng.choice(["REM", "NOREM"], n, p=[0.6, 0.4]).astype(object)
    rem[fv == "V"] = np.nan  # los variables no tienen REM/NOREM
    media_log = pd.Series(tsaldo).map({"ALTO": np.log(150_000), "MEDIO": np.log(25_000),
                                       "BAJO": np.log(4_000)}).to_numpy().astype(float)
    media_log += np.where(np.isin(sector, ["FINANCIERO", "MAYORISTA"]), np.log(20), 0)
    saldo = np.round(rng.lognormal(media_log, 0.6), 2)
    return fv, sector, plazo, tsaldo, rem, saldo


def generar_vencidos(csb, n, rng, perfil):
    """n acuerdos vencidos de la caja csb, con reembolsos totales y parciales."""
    fv, sector, plazo, tsaldo, rem, saldo = _atributos(n, rng)
    meses = pd.Series(plazo).map(cfg.MESES_PLAZO).to_numpy()
    # inicio tal que el vencimiento sea <= FECHA_ANALISIS
    primero = ym_a_idx(201601)
    ini = primero + (rng.random(n) * (ym_a_idx(cfg.FECHA_ANALISIS) - meses - primero + 1)).astype(int)

    # Probabilidad de reembolso TOTAL anticipado (logística). Hay señal en sector, plazo y saldo;
    # tipoRemuneracion solo influye en F-MINORISTA.
    es_min = sector == "MINORISTA"
    score = pd.Series(sector).map({"FINANCIERO": 0.3, "MAYORISTA": 0.0, "MINORISTA": -1.6,
                                   "PYME_MAY": -0.6, "PYME_MIN": -0.9}).to_numpy().astype(float)
    k_plazo, k_saldo, k_rem = cfg.PERFILES_JUGUETE[perfil]
    score += k_plazo * pd.Series(plazo).map({"12M": -0.5, "24M": 0.0, "36M": 0.6}).to_numpy()
    score += k_saldo * np.where(es_min, pd.Series(tsaldo).map({"ALTO": 0.8, "MEDIO": 0.2, "BAJO": -0.3}).to_numpy(), 0)
    score += k_rem * np.where(es_min & (fv == "F") & (rem == "NOREM"), 0.7, 0)
    score += np.where(fv == "V", 0.4, 0)
    score += rng.normal(0, 0.1)  # efecto caja
    p_total = 1 / (1 + np.exp(-score))

    total = rng.random(n) < p_total
    parcial = ~total & (rng.random(n) < 0.20)          # 20 % del resto: reembolso parcial
    fraccion_restante = np.where(total, 0.0, np.where(parcial, rng.uniform(0.2, 0.95, n), 1.0))
    saldo_final = np.round(saldo * fraccion_restante, 2)

    return pd.DataFrame({
        "CSB": csb,
        "Sub_acuerdo": rng.integers(1, 3, n),
        "Acuerdo": rng.choice(10**8, n, replace=False),
        "perInicio": idx_a_ym(ini),
        "Saldo_inicio": saldo,
        cfg.COL_PER_VENC: idx_a_ym(ini + meses),
        cfg.COL_FV: fv,
        cfg.COL_SECTOR: sector,
        "tipoPlazo": plazo,
        "tipoSaldo": tsaldo,
        "tipoRemuneracion": rem,
        "Saldo_final": saldo_final,
        "TDRR": 1 - saldo_final / saldo,
    })


def generar_vivos(csb, n, rng):
    """Stock vivo a FECHA_HHI, generado de forma independiente de los vencidos."""
    fv, sector, plazo, tsaldo, rem, saldo = _atributos(n, rng)
    meses = pd.Series(plazo).map(cfg.MESES_PLAZO).to_numpy()
    fecha = ym_a_idx(cfg.FECHA_HHI)
    ini = fecha - (rng.random(n) * meses).astype(int)   # vivo: fecha - meses < inicio <= fecha
    saldo = np.where(rng.random(n) < 0.10, np.round(saldo * rng.uniform(0.3, 0.95, n), 2), saldo)
    return pd.DataFrame({
        "CSB": csb,
        "Acuerdo": rng.choice(10**8, n, replace=False),
        "Sub_acuerdo": rng.integers(1, 3, n),
        "perInicio": idx_a_ym(ini),
        "Saldo_acreedor": saldo,
        cfg.COL_FV: fv,
        cfg.COL_SECTOR: sector,
        "tipoPlazo": plazo,
        "tipoSaldo": tsaldo,
        "tipoRemuneracion": rem,
    })


def escribir_csv_juguete():
    """Genera los dos CSV de juguete en DIR_JUGUETE y devuelve sus rutas (vencidos, vivos)."""
    rng = np.random.default_rng(cfg.SEMILLA)
    cfg.DIR_JUGUETE.mkdir(exist_ok=True)
    venc = pd.concat([generar_vencidos(c, nv, rng, pf) for c, (nv, _, pf) in cfg.CAJAS_JUGUETE.items()],
                     ignore_index=True)
    viv = pd.concat([generar_vivos(c, nvi, rng) for c, (_, nvi, _) in cfg.CAJAS_JUGUETE.items()],
                    ignore_index=True)
    ruta_venc = cfg.DIR_JUGUETE / "df_vencidos.csv"
    ruta_viv = cfg.DIR_JUGUETE / "df_vivos.csv"
    venc.to_csv(ruta_venc, index=False)
    viv.to_csv(ruta_viv, index=False)
    return ruta_venc, ruta_viv
