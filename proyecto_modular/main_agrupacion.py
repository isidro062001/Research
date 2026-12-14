# -*- coding: utf-8 -*-
"""
PROGRAMA 2: agrupación de cajas en K grupos (K = 3) con un árbol común por grupo.

Pasos:
  1. DP por caja en modo penalización: frente (Z, HHI, P) y Z_min(c), la menor Z que la caja
     consigue sola con HHI <= HHI_MAX y P <= p_max. Las cajas sin solución se diagnostican.
  2. Candidatos: los árboles de los frentes de todas las cajas, el árbol sin partir y el actual.
  3. Evaluación cruzada: Z, HHI y P de cada candidato en cada caja.
  4. Pérdida: L(t, c) = Z(t, c) - Z_min(c), en % del saldo inicial de la caja (o en euros);
     infinita si el árbol no es admisible en la caja (HHI > HHI_MAX o P > p_max).
  5. Poda de candidatos dominados.
  6. p-centro con programación lineal entera: minimizar la peor pérdida con K árboles
     (desempates: suma de P y suma de pérdidas).
  7. Verificación contra el cálculo directo e informe.

Ejecutar:  python main_agrupacion.py
"""

import time
from dataclasses import replace

import numpy as np

import config as cfg
from ipf import informe_agrupacion as informe
from ipf.arboles import arbol_actual, arbol_sin_partir
from ipf.candidatos import Registro, seleccionar_candidatos
from ipf.datos import cargar_datos, datos_de_caja, preagregar
from ipf.diagnostico import diagnosticar_caja
from ipf.dp_caja import OptimizadorCaja
from ipf.evaluacion_cruzada import evaluacion_cruzada
from ipf.p_centro import p_centro
from ipf.poda import podar_dominados
from ipf.verificacion import verificar_asignacion


def dp_por_caja(df_venc, df_viv, cajas, reglas):
    """Paso 1 y 2. Devuelve un dict con, por caja: optimizador, Z_min, saldo inicial total y tope de P;
    el registro de candidatos y la lista de cajas excluidas."""
    res = {"opt": {}, "zmin": {}, "base": {}, "p_cap": {}}
    reg = Registro()
    excluidas = []
    n_frentes = 0
    print(f"DP por caja (modo {reglas.modo_test}, P_MAX = {reglas.p_max}, fusiones {reglas.fusiones}):")
    for c in cajas:
        t1 = time.time()
        venc, viv = datos_de_caja(df_venc, df_viv, c)
        opt = OptimizadorCaja(*preagregar(venc, viv), reglas)
        frente = opt.optimizar()
        if not frente:
            p_min = diagnosticar_caja(opt, c, reglas.p_max)
            if p_min is None or not cfg.P_MAX_AUTO:
                print(f"  CSB {c}: EXCLUIDA de la agrupación")
                excluidas.append(c)
                continue
            # Se repite la DP con el tope de P subido solo para esta caja (reutilizando la caché de nodos)
            reglas_caja = replace(reglas, p_max=p_min + cfg.P_HOLGURA)
            print(f"  CSB {c}: se le sube el tope de P a {reglas_caja.p_max}")
            cache = opt.cache_nodo
            opt = OptimizadorCaja(opt.coh, opt.stock, reglas_caja)
            opt.cache_nodo = cache
            frente = opt.optimizar()
            assert frente, "La DP de diagnóstico y la DP principal no cuadran"
        res["opt"][c] = opt
        res["zmin"][c] = frente[0][0]
        res["base"][c] = venc["Saldo_inicio"].sum()
        res["p_cap"][c] = opt.reglas.p_max
        n_frentes += len(frente)
        for s_ in seleccionar_candidatos(frente):
            reg.anadir(s_)
        print(f"  CSB {c}: frente de {len(frente)}, Z_min = {100 * res['zmin'][c] / res['base'][c]:.2f} %, "
              f"{time.time() - t1:.1f} s")
    if excluidas:
        print(f"  AVISO: cajas excluidas por HHI imposible: {excluidas}")
    for extra in (arbol_sin_partir(), arbol_actual()):
        reg.anadir(extra)
    print(f"Candidatos ({cfg.CANDIDATOS}): {n_frentes} puntos de frente en total, {len(reg)} árboles distintos "
          f"(con el árbol sin partir y el actual); {sum(len(s) for s in reg.subs)} subárboles de raíz distintos")
    return res, reg, excluidas


def matrices_perdida(Z, H, P, cajas, res):
    """Paso 4. Pérdidas en porcentaje y en euros (inf donde el árbol no es admisible en la caja)."""
    p_cap = np.array([res["p_cap"][c] for c in cajas])[:, None]   # tope de P de cada caja
    admisible = (H <= cfg.HHI_MAX + 1e-9) & (P <= p_cap)
    zmin = np.array([res["zmin"][c] for c in cajas])[:, None]
    base = np.array([res["base"][c] for c in cajas])[:, None]
    assert np.where(admisible, Z - zmin, 0).min() > -1e-6 * base.max(), "Pérdida negativa: Z_min mal calculada"
    perdidas = {"porcentaje": np.where(admisible, 100 * (Z - zmin) / base, np.inf),
                "euros": np.where(admisible, Z - zmin, np.inf)}
    return perdidas, admisible


def resolver(perd, P, k):
    """Pasos 5 y 6 para una unidad y un K. Devuelve la solución con índices de candidato originales."""
    quedan = podar_dominados(perd, P)
    sol = p_centro(perd[:, quedan], P[:, quedan], k)
    if sol is not None:
        sol["asign"] = {i: int(quedan[t]) for i, t in sol["asign"].items()}
    return sol


def main():
    tiempos = {}
    reglas = cfg.REGLAS_AGRUPACION
    df_venc, df_viv = cargar_datos()
    cajas = sorted(int(c) for c in df_venc["CSB"].unique())

    # 1-2. DP por caja y candidatos
    t0 = time.time()
    res, reg, excluidas = dp_por_caja(df_venc, df_viv, cajas, reglas)
    cajas = [c for c in cajas if c not in excluidas]
    tiempos["frentes (DP por caja)"] = time.time() - t0

    # 3-4. Evaluación cruzada y pérdidas
    t0 = time.time()
    Z, H, P = evaluacion_cruzada(reg, cajas, res["opt"])
    perdidas, admisible = matrices_perdida(Z, H, P, cajas, res)
    tiempos["evaluación cruzada"] = time.time() - t0
    print(f"Evaluación cruzada: {len(cajas)} cajas x {len(reg)} candidatos; pares admisibles: {admisible.mean():.0%}")

    # 5-6. Poda y p-centro, para cada unidad y cada K
    resultados = {}
    for unidad, perd in perdidas.items():
        t0 = time.time()
        quedan = podar_dominados(perd, P)
        tiempos[f"poda ({unidad})"] = time.time() - t0
        print(f"Poda de dominados ({unidad}): de {len(reg)} a {len(quedan)} candidatos")
        for k in cfg.K_COMPARAR:
            t0 = time.time()
            sol = p_centro(perd[:, quedan], P[:, quedan], k)
            tiempos[f"MILP ({unidad}, K = {k})"] = time.time() - t0
            if sol is None:
                print(f"  [{unidad}] K = {k}: sin solución (con {k} árboles no todas las cajas tienen uno admisible)")
                continue
            sol["asign"] = {i: int(quedan[t]) for i, t in sol["asign"].items()}
            resultados[(unidad, k)] = sol
            informe.linea_k(unidad, k, sol, perdidas["porcentaje"], tiempos[f"MILP ({unidad}, K = {k})"])

    # Si con K_GRUPOS no hay solución, buscar el menor K que la tiene
    if (cfg.PERDIDA_EN, cfg.K_GRUPOS) not in resultados:
        for k in range(cfg.K_GRUPOS + 1, len(cajas) + 1):
            sol = resolver(perdidas[cfg.PERDIDA_EN], P, k)
            if sol is not None:
                print(f"\nCon K = {cfg.K_GRUPOS} no hay solución: el menor número de árboles que da uno admisible "
                      f"a todas las cajas es {k}. Se muestra esa solución.")
                resultados[(cfg.PERDIDA_EN, cfg.K_GRUPOS)] = sol
                break
        else:
            print("\nNi con un árbol por caja hay solución.")
            return

    # 7. Verificación e informe de la solución principal
    sol = resultados[(cfg.PERDIDA_EN, cfg.K_GRUPOS)]
    verificar_asignacion(sol["asign"], cajas, reg, Z, H, df_venc, df_viv)
    print("\nVerificación OK: Z y HHI de la evaluación cruzada coinciden con el cálculo directo en la solución.")
    informe.grupos(sol, cajas, reg, Z, H, P, res["zmin"], res["base"], perdidas["porcentaje"])
    informe.comparar_unidades(resultados, sol["asign"], cajas)
    informe.tiempos(tiempos)


if __name__ == "__main__":
    main()
