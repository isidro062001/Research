# -*- coding: utf-8 -*-
"""
p-centro exacto con programación lineal entera (scipy.optimize.milp, HiGHS).

Datos: matriz de pérdidas L(c, t) (cajas x candidatos; inf = no admisible) y matriz P(c, t).

Variables:
  x[c,t] = 1 si la caja c usa el árbol t (solo para pares admisibles)
  y[t]   = 1 si el árbol t es uno de los elegidos
  L      = peor pérdida
Restricciones:
  cada caja usa exactamente un árbol:        sum_t x[c,t] = 1
  solo árboles elegidos:                     x[c,t] <= y[t]
  como mucho k árboles:                      sum_t y[t] <= k
  la pérdida de cada caja no supera L:       sum_t L(c,t) x[c,t] <= L
Se resuelve en tres etapas (cada una fija el óptimo de la anterior):
  a) minimizar L (peor pérdida)
  b) minimizar la suma de P
  c) minimizar la suma de pérdidas
"""

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

import config as cfg


def _restricciones(perdida, c_idx, t_idx, k):
    """Matriz A y límites lb <= A·v <= ub del problema. v = [x (pares admisibles) | y | L]."""
    n_c, n_t = perdida.shape
    n_x = len(c_idx)
    n_var = n_x + n_t + 1
    i_L = n_x + n_t
    j = np.arange(n_x)
    filas, cols, vals, lb, ub = [], [], [], [], []
    # cada caja, a un árbol: sum_t x_ct = 1
    filas.append(c_idx); cols.append(j); vals.append(np.ones(n_x)); lb += [1] * n_c; ub += [1] * n_c
    # solo a árboles elegidos: x_ct - y_t <= 0
    r0 = n_c
    filas += [r0 + j, r0 + j]; cols += [j, n_x + t_idx]; vals += [np.ones(n_x), -np.ones(n_x)]
    lb += [-np.inf] * n_x; ub += [0] * n_x
    # como mucho k árboles
    r1 = r0 + n_x
    filas.append(np.full(n_t, r1)); cols.append(n_x + np.arange(n_t)); vals.append(np.ones(n_t)); lb.append(0); ub.append(k)
    # pérdida de cada caja <= L
    r2 = r1 + 1
    filas += [r2 + c_idx, r2 + np.arange(n_c)]; cols += [j, np.full(n_c, i_L)]
    vals += [perdida[c_idx, t_idx], -np.ones(n_c)]; lb += [-np.inf] * n_c; ub += [0] * n_c
    A = coo_matrix((np.concatenate(vals), (np.concatenate(filas), np.concatenate(cols))),
                   shape=(r2 + n_c, n_var)).tocsr()
    return A, lb, ub


def p_centro(perdida, pen, k, limite_s=cfg.MILP_LIMITE_S):
    """Devuelve {"asign": {caja: candidato}, "L": peor pérdida, "estados": [...], "n_x": nº de x},
    o None si con k árboles no se puede dar un árbol admisible a todas las cajas."""
    n_c, n_t = perdida.shape
    if not np.isfinite(perdida).any(axis=1).all():
        return None
    c_idx, t_idx = np.nonzero(np.isfinite(perdida))
    n_x = len(c_idx)
    n_var = n_x + n_t + 1
    i_L = n_x + n_t
    A, lb, ub = _restricciones(perdida, c_idx, t_idx, k)
    base = LinearConstraint(A, lb, ub)
    integr = np.r_[np.ones(n_x + n_t), 0]              # x e y enteras (binarias); L continua
    bounds = Bounds(np.zeros(n_var), np.r_[np.ones(n_x + n_t), np.inf])
    vec_perd = perdida[c_idx, t_idx]
    vec_pen = pen[c_idx, t_idx].astype(float)
    estados = []

    def resolver(obj, extra=()):
        res = milp(obj, constraints=[base] + list(extra), integrality=integr,
                   bounds=bounds, options={"time_limit": limite_s})
        return res

    # a) peor pérdida
    obj = np.zeros(n_var); obj[i_L] = 1
    res = resolver(obj)
    if res.status == 2:  # infactible
        return None
    estados.append("óptimo" if res.status == 0 else res.message)
    assert res.x is not None, res.message
    L_opt = res.x[i_L]
    fija_L = LinearConstraint(np.eye(1, n_var, i_L), -np.inf, L_opt + 1e-9 + 1e-7 * abs(L_opt))

    # b) suma de P, con la peor pérdida fijada
    obj = np.zeros(n_var); obj[:n_x] = vec_pen
    res = resolver(obj, [fija_L])
    estados.append("óptimo" if res.status == 0 else res.message)
    assert res.x is not None, res.message
    fija_P = LinearConstraint(np.r_[vec_pen, np.zeros(n_t + 1)].reshape(1, -1), -np.inf, res.fun + 1e-6)

    # c) suma de pérdidas, con la peor pérdida y la suma de P fijadas
    obj = np.zeros(n_var); obj[:n_x] = vec_perd
    res = resolver(obj, [fija_L, fija_P])
    estados.append("óptimo" if res.status == 0 else res.message)
    assert res.x is not None, res.message

    asign = {int(c_idx[q]): int(t_idx[q]) for q in np.flatnonzero(res.x[:n_x] > 0.5)}
    return {"asign": asign, "L": L_opt, "estados": estados, "n_x": n_x}
