# -*- coding: utf-8 -*-
"""
Programación dinámica (DP): frente de Pareto exacto (Z, HHI, P) de los árboles de UNA caja.

Idea:
- La raíz es fija: Fijo/Variable x sector (10 raíces).
- Bajo cada raíz, un NODO es una combinación parcial de valores de las variables libres.
- En cada nodo hay dos opciones:
    a) dejarlo como hoja (un segmento);
    b) partirlo por una variable libre aún no usada (por todos sus valores o con fusiones).
- Como Z, HHI y P son sumas por hoja, lo mejor de cada hijo no depende de lo que pase fuera de él.
  Por eso basta con calcular el frente de cada nodo una sola vez (memoización) y combinar los
  frentes de los hijos (ver pareto.suma_frentes).
- El frente total de la caja es la combinación de los frentes de las 10 raíces.
"""

from collections import Counter

import config as cfg
from ipf.arboles import cond_raiz, mascara_cond
from ipf.metricas import z_cohortes
from ipf.pareto import filtro_pareto, suma_frentes
from ipf.particiones import agrupaciones
from ipf.test_estadistico import evaluar_test, particion_permitida


def clave_nodo(cond):
    """Clave hashable de un nodo, para las cachés."""
    return tuple(sorted(cond.items()))


class OptimizadorCaja:
    """DP de una caja. cohortes y stock salen de datos.preagregar; reglas es un config.ReglasDP."""

    def __init__(self, cohortes, stock, reglas):
        self.coh = cohortes
        self.stock = stock
        self.reglas = reglas
        self.saldo_total = stock["Saldo_acreedor"].sum()
        self.memo = {}         # frente de cada nodo ya resuelto
        self.cache_nodo = {}   # datos de cada nodo (Z, HHI, muestras, vacío)
        self.diag = Counter()         # motivos de las particiones completas evaluadas
        self.diag_fusion = Counter()  # motivos de las particiones con categorías fusionadas

    # ------------------------------------------------------------------
    # Datos de un nodo
    # ------------------------------------------------------------------
    def datos_nodo(self, cond):
        """(Z, contribución al HHI, muestras para el test, vacío) del nodo si fuera hoja. Con caché."""
        clave = clave_nodo(cond)
        if clave not in self.cache_nodo:
            self.cache_nodo[clave] = self._calcular_datos_nodo(cond)
        return self.cache_nodo[clave]

    def _calcular_datos_nodo(self, cond):
        c = self.coh[mascara_cond(self.coh, cond)].groupby("perInicio")[["Si", "Sf"]].sum()
        n_cohortes_brutas = len(c)  # antes del umbral: un nodo con cohortes pequeñas NO está vacío
        if cfg.UMBRAL_SALDO_INICIAL is not None:
            c = c[c["Si"] >= cfg.UMBRAL_SALDO_INICIAL]
        z = z_cohortes(c["Si"], c["Sf"])
        saldo = self.stock[mascara_cond(self.stock, cond)]["Saldo_acreedor"].sum()
        hhi = (100 * saldo / self.saldo_total) ** 2
        muestras = {"TDRR": (1 - c["Sf"] / c["Si"]).to_numpy(), "Saldo_inicial": c["Si"].to_numpy()}
        vacio = n_cohortes_brutas == 0 and saldo == 0
        return z, hhi, muestras, vacio

    # ------------------------------------------------------------------
    # Frente de un nodo
    # ------------------------------------------------------------------
    def frente(self, cond):
        """Frente de Pareto [(Z, HHI, P, subárbol)] del nodo cond."""
        clave = clave_nodo(cond)
        if clave not in self.memo:
            z, hhi, _, _ = self.datos_nodo(cond)
            candidatos = [(z, hhi, 0, None)]  # opción a: hoja
            for var in cfg.VARS_LIBRES:       # opción b: partir por una variable libre
                if var not in cond:
                    candidatos += self._candidatos_partiendo(cond, var)
            self.memo[clave] = filtro_pareto(candidatos, self.reglas.p_max)
        return self.memo[clave]

    def _candidatos_partiendo(self, cond, var):
        """Puntos (Z, HHI, P, subárbol) que se obtienen partiendo el nodo cond por var."""
        candidatos = []
        motivo_completa = None
        for i, grupos in enumerate(agrupaciones(var, self.reglas.fusiones)):
            # i = 0: partición por todos los valores; i > 0: con categorías fusionadas
            if i > 0 and self.reglas.fusiones_solo_si_falla and motivo_completa in ("pasa", "un_hijo"):
                break
            hijos, vacios = self._separar_hijos(cond, var, grupos)
            motivo = evaluar_test([m for _, _, m in hijos])
            if i == 0:
                motivo_completa = motivo
                self.diag[motivo] += 1
            else:
                self.diag_fusion[motivo] += 1
            permitida, pen = particion_permitida(motivo, self.reglas)
            if not permitida:
                continue
            # Combinar los frentes de los hijos. La penalización de esta partición se suma una vez.
            comb = [(0, 0.0, pen, {})]
            for grupo, cond_h, _ in hijos:
                comb = suma_frentes(comb, self.frente(cond_h),
                                    lambda ramas, sub, g=grupo: {**ramas, g: sub}, self.reglas.p_max)
            # Las ramas vacías se añaden como hojas para que el árbol cubra todos los valores
            for zc, hc, pc, ramas in comb:
                candidatos.append((zc, hc, pc, (var, {**ramas, **{g: None for g in vacios}})))
        return candidatos

    def _separar_hijos(self, cond, var, grupos):
        """Separa los hijos con datos de los vacíos.
        hijos = [(grupo, cond_hijo, muestras)], vacios = [grupo].
        Las ramas vacías no entran en el test ni en la suma de frentes (p.ej. REM/NOREM en las raíces V,
        donde tipoRemuneracion es NaN), pero se conservan en el árbol como hojas: si no, aplicado a otra
        caja que sí tenga depósitos en esa rama, esos depósitos no caerían en ninguna hoja."""
        hijos, vacios = [], []
        for grupo in grupos:
            cond_h = {**cond, var: grupo}  # grupo = valor o tupla de valores fusionados
            _, _, muestras_h, vacio = self.datos_nodo(cond_h)
            if vacio:
                vacios.append(grupo)
            else:
                hijos.append((grupo, cond_h, muestras_h))
        return hijos, vacios

    # ------------------------------------------------------------------
    # Frente de la caja
    # ------------------------------------------------------------------
    def optimizar(self):
        """Frente global de la caja: combinación de los frentes de las 10 raíces."""
        total = [(0, 0.0, 0, {})]
        for raiz in cfg.RAICES:
            f = self.frente(cond_raiz(raiz))
            total = suma_frentes(total, f, lambda seg, sub, k=raiz: {**seg, k: sub}, self.reglas.p_max)
        return total
