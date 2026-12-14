# -*- coding: utf-8 -*-
"""
Informe por pantalla de la segmentación caja a caja (main_segmentacion.py).
"""

from collections import Counter

import pandas as pd

import config as cfg
from ipf.arboles import hojas, imprimir_arbol
from ipf.metricas import n_cohortes_cero
from ipf.pareto import domina_debil
from ipf.test_estadistico import resumen_motivos
from ipf.verificacion import indices_a_verificar, verificar_punto


def cabecera(df_vencidos, df_vivos, salida_actual, reglas):
    print("df_vencidos (cabeza):")
    print(df_vencidos.head().to_string(index=False))
    print("\ndf_vivos (cabeza):")
    print(df_vivos.head().to_string(index=False))
    print("\nSalida del modelo con el árbol actual (cabeza):")
    print(salida_actual.head().to_string(index=False))
    print(f"\nModo del test: {reglas.modo_test}; mínimo de cohortes como veto: {reglas.min_cohortes_veto}; "
          f"fusiones: {reglas.fusiones} (solo si falla la completa: {reglas.fusiones_solo_si_falla}); "
          f"variables del test: {cfg.VARIABLES_TEST}")


def arbol_actual_en_caja(csb, venc, viv, sal, actual, metr_actual, fallos_act, fmt_z):
    z_act, h_act, _ = metr_actual
    print("\n" + "=" * 78)
    print(f"CSB {csb}: {len(venc)} acuerdos vencidos, {len(viv)} vivos a {cfg.FECHA_HHI}")
    print(f"Árbol actual: Z = {fmt_z(z_act)}, cohortes a 0 = {n_cohortes_cero(sal)}, "
          f"HHI = {h_act:.0f}, {len(hojas(actual))} segmentos, {len(sal)} filas de salida")
    print(f"  Particiones del árbol actual que NO pasan el test: {len(fallos_act)}"
          + (f" ({resumen_motivos(Counter(m for _, m in fallos_act))})" if fallos_act else ""))


def diagnostico_dp(opt, frente, segundos):
    print(f"Diagnóstico de las particiones evaluadas en la DP: {resumen_motivos(opt.diag)}")
    if opt.diag_fusion:
        print(f"  Candidatas con categorías fusionadas: {resumen_motivos(opt.diag_fusion)}")
    print(f"Frente de Pareto (HHI <= {cfg.HHI_MAX}, modo {opt.reglas.modo_test}): {len(frente)} soluciones; "
          f"nodos evaluados: {len(opt.memo)}; {segundos:.1f} s")


def frente_en_caja(frente, metr_actual, venc, viv, opt, fmt_z):
    """Resumen del frente, verificación contra el cálculo directo, tabla y árboles de mínimo Z."""
    modo = opt.reglas.modo_test
    es_actual = lambda s_: s_[:3] == metr_actual
    dominan = sum(domina_debil(s_, metr_actual) and not es_actual(s_) for s_ in frente)
    print(f"  Soluciones que dominan al árbol actual en (Z, HHI, P): {dominan}")
    if modo == "penalizacion":
        res = pd.DataFrame([{"P": p, "Z": z, "HHI": h} for z, h, p, _ in frente]).groupby("P").agg(
            soluciones=("Z", "size"), Z_min=("Z", "min"), HHI_min=("HHI", "min"))
        res["Z_min"] = res["Z_min"].map(fmt_z)
        res["HHI_min"] = res["HHI_min"].round().astype(int)
        print("  Resumen por P (nº de particiones que no pasan el test):")
        print("    " + res.to_string().replace("\n", "\n    "))

    # Verificación y tabla
    mostrar, muestra = indices_a_verificar(len(frente))
    filas = []
    for i in mostrar + muestra:
        salida = verificar_punto(frente[i], venc, viv, opt)
        if i in mostrar:
            z, h, p, seg = frente[i]
            domina = domina_debil((z, h, p), metr_actual) and (z, h, p) != metr_actual
            filas.append({"Z": fmt_z(z), "cohortes a 0": n_cohortes_cero(salida), "HHI": round(h),
                          "P": p, "segmentos": len(hojas(seg)), "domina al actual": "sí" if domina else ""})
    print(f"  Verificación OK en {len(mostrar) + len(muestra)} de {len(frente)} soluciones: "
          "la DP coincide con el cálculo directo (Z, HHI y P).")
    if len(frente) > len(mostrar):
        print(f"  Se muestran las {len(mostrar)} de menor Z:")
    print("    " + pd.DataFrame(filas).to_string(index=False).replace("\n", "\n    "))

    # Árboles de mínimo Z
    z, h, p, seg = frente[0]
    print(f"\n  Solución de mínimo Z (Z = {fmt_z(z)}, HHI = {h:.0f}, P = {p}):")
    imprimir_arbol(seg)
    sin_fallos = [s for s in frente if s[2] == 0]
    if sin_fallos and sin_fallos[0] is not frente[0]:
        z, h, p, seg = sin_fallos[0]
        print(f"\n  Solución de mínimo Z con P = 0 (Z = {fmt_z(z)}, HHI = {h:.0f}):")
        imprimir_arbol(seg)
