# -*- coding: utf-8 -*-
"""
PROGRAMA 1: segmentación óptima CAJA A CAJA.

Para cada caja:
  1. Mide el árbol actual (Z, HHI y particiones que no pasan el test).
  2. Calcula con la DP el frente de Pareto (Z, HHI, P) de todos los árboles posibles.
  3. Verifica una muestra del frente contra el cálculo directo.
  4. Imprime el frente y el árbol de mínimo Z.

Ejecutar:  python main_segmentacion.py
"""

import time

import config as cfg
from ipf import informe_segmentacion as informe
from ipf.arboles import arbol_actual
from ipf.datos import cargar_datos, datos_de_caja, preagregar
from ipf.dp_caja import OptimizadorCaja
from ipf.metricas import calcular_HHI, calcular_Z, formato_z, salida_modelo
from ipf.test_estadistico import fallos_test


def main():
    reglas = cfg.REGLAS_SEGMENTACION
    df_vencidos, df_vivos = cargar_datos()
    actual = arbol_actual()
    salida_actual = salida_modelo(df_vencidos, actual)
    informe.cabecera(df_vencidos, df_vivos, salida_actual, reglas)

    for csb in sorted(df_vencidos["CSB"].unique()):
        venc, viv = datos_de_caja(df_vencidos, df_vivos, csb)
        opt = OptimizadorCaja(*preagregar(venc, viv), reglas)

        # 1. Árbol actual en esta caja
        sal = salida_actual[salida_actual["CSB"] == csb]
        fallos_act = fallos_test(actual, opt)
        p_act = len(fallos_act) if reglas.modo_test == "penalizacion" else 0  # P solo existe en penalización
        metr_actual = (calcular_Z(sal), calcular_HHI(viv, actual), p_act)
        fmt_z = formato_z(venc["Saldo_inicio"].sum())
        informe.arbol_actual_en_caja(csb, venc, viv, sal, actual, metr_actual, fallos_act, fmt_z)

        # 2. DP
        t0 = time.time()
        frente = opt.optimizar()
        informe.diagnostico_dp(opt, frente, time.time() - t0)
        if not frente:
            print(f"  Ninguna segmentación admisible cumple HHI <= {cfg.HHI_MAX}.")
            continue

        # 3-4. Verificación e informe
        informe.frente_en_caja(frente, metr_actual, venc, viv, opt, fmt_z)


if __name__ == "__main__":
    main()
