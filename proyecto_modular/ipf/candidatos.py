# -*- coding: utf-8 -*-
"""
Candidatos de la agrupación: árboles que se pueden asignar a un grupo de cajas.

Salen de los frentes de todas las cajas, más el árbol sin partir y el árbol actual.
Para ahorrar cálculo, cada árbol se guarda como 10 índices: uno por raíz, que apunta a la lista de
subárboles distintos de esa raíz (muchos árboles comparten subárboles).
"""

import numpy as np

import config as cfg
from ipf.arboles import clave_subarbol


def seleccionar_candidatos(frente):
    """Árboles del frente de una caja que pasan a ser candidatos.
    "completo": todo el frente.
    "reducido": para cada nivel de P, los N_MEJORES_POR_P de menor Z y N_REPARTIDOS_POR_P repartidos
    por el resto (más Z pero menos HHI: más opciones de cumplir HHI en otras cajas)."""
    if cfg.CANDIDATOS == "completo":
        return [s[3] for s in frente]
    elegidos = []
    for p in sorted({s[2] for s in frente}):
        nivel = [s for s in frente if s[2] == p]  # ya ordenado por Z creciente
        elegidos += nivel[:cfg.N_MEJORES_POR_P]
        resto = nivel[cfg.N_MEJORES_POR_P:]
        if resto:
            idx = np.unique(np.linspace(0, len(resto) - 1, min(cfg.N_REPARTIDOS_POR_P, len(resto))).round().astype(int))
            elegidos += [resto[i] for i in idx]
    return [s[3] for s in elegidos]


class Registro:
    """Candidatos sin duplicados.
    subs[r]    = lista de subárboles distintos de la raíz r
    filas[t][r] = índice en subs[r] del subárbol de la raíz r en el candidato t"""

    def __init__(self):
        self.subs = [[] for _ in cfg.RAICES]
        self._idx = [{} for _ in cfg.RAICES]
        self._vistos = set()
        self.filas = []

    def anadir(self, seg):
        fila = []
        for r, raiz in enumerate(cfg.RAICES):
            k = clave_subarbol(seg[raiz])
            if k not in self._idx[r]:
                self._idx[r][k] = len(self.subs[r])
                self.subs[r].append(seg[raiz])
            fila.append(self._idx[r][k])
        fila = tuple(fila)
        if fila not in self._vistos:  # si no, es el mismo árbol que otro candidato
            self._vistos.add(fila)
            self.filas.append(fila)

    def arbol(self, t):
        """Segmentación completa del candidato t."""
        return {raiz: self.subs[r][i] for r, (raiz, i) in enumerate(zip(cfg.RAICES, self.filas[t]))}

    def __len__(self):
        return len(self.filas)
