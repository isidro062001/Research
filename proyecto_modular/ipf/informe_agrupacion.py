# -*- coding: utf-8 -*-
"""
Informe por pantalla de la agrupación de cajas (main_agrupacion.py).
"""

import pandas as pd

import config as cfg
from ipf.arboles import hojas, imprimir_arbol


def linea_k(unidad, k, sol, perdidas_pct, segundos):
    """Una línea por (unidad, K) con la peor pérdida y el estado del MILP."""
    peor_pct = max(perdidas_pct[i, t] for i, t in sol["asign"].items())
    if unidad == "porcentaje":
        texto = f"{sol['L']:.2f} puntos de %"
    else:
        texto = f"{sol['L'] / 1e6:.2f} M€ ({peor_pct:.2f} puntos de %)"
    print(f"  [{unidad}] K = {k}: peor pérdida = {texto}; {sol['n_x']} variables x; "
          f"estado: {', '.join(sol['estados'])}; {segundos:.1f} s")


def grupos(sol, cajas, reg, Z, H, P, zmin, base, perdidas_pct):
    """Tabla de cajas y árbol de cada grupo de la solución."""
    asign = sol["asign"]
    print("\n" + "=" * 78)
    print(f"Solución con {len(set(asign.values()))} árboles (K pedido = {cfg.K_GRUPOS}) y pérdida en {cfg.PERDIDA_EN}")
    arboles = sorted(set(asign.values()), key=lambda t: min(i for i, tt in asign.items() if tt == t))
    for g, t in enumerate(arboles, 1):
        miembros = [i for i, tt in asign.items() if tt == t]
        print(f"\nGrupo {g}: {len(miembros)} cajas, árbol con {len(hojas(reg.arbol(t)))} segmentos")
        filas = []
        for i in miembros:
            c = cajas[i]
            fila = {"CSB": c}
            if cfg.USAR_DATOS_JUGUETE:  # el perfil latente solo existe en los datos de juguete
                fila["perfil"] = cfg.CAJAS_JUGUETE[c][2]
            fila.update({"Z_min %": round(100 * zmin[c] / base[c], 2),
                         "Z %": round(100 * Z[i, t] / base[c], 2),
                         "pérdida (pts %)": round(perdidas_pct[i, t], 2),
                         "HHI": round(H[i, t]), "P": P[i, t]})
            filas.append(fila)
        print("  " + pd.DataFrame(filas).to_string(index=False).replace("\n", "\n  "))
        imprimir_arbol(reg.arbol(t))


def comparar_unidades(resultados, asign, cajas):
    """¿Cambian los grupos si la pérdida se mide en la otra unidad?"""
    otra = "euros" if cfg.PERDIDA_EN == "porcentaje" else "porcentaje"
    if (otra, cfg.K_GRUPOS) not in resultados:
        return
    a2 = resultados[(otra, cfg.K_GRUPOS)]["asign"]
    grupos_de = lambda a: sorted(sorted(cajas[i] for i, tt in a.items() if tt == t) for t in set(a.values()))
    igual = grupos_de(a2) == grupos_de(asign)
    print(f"\nCon la pérdida en {otra}, los grupos {'son los mismos' if igual else 'cambian'}: {grupos_de(a2)}")


def tiempos(t):
    print("\nTiempos por fase (s):")
    for fase, s in t.items():
        print(f"  {fase:<28} {s:8.1f}")
