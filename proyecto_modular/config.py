# -*- coding: utf-8 -*-
"""
CONFIGURACIÓN: el único fichero que hay que tocar para un uso normal.

Contiene:
  1. Qué datos se usan (juguete o reales) y dónde están.
  2. Nombres de columnas y valores permitidos de cada variable.
  3. Parámetros de las métricas (Z, HHI) y del test estadístico.
  4. Reglas de la DP (ReglasDP): cambian entre la segmentación por caja y la agrupación.
  5. Parámetros de la agrupación de cajas (p-centro).
  6. Definición de las cajas de juguete.
"""

from dataclasses import dataclass, replace
from pathlib import Path

# =============================================================================
# 1. DATOS
# =============================================================================
DIR_PROYECTO = Path(__file__).resolve().parent

# True: se generan datos de juguete en DIR_JUGUETE y se leen de ahí.
# False: se leen RUTA_VENCIDOS_REAL y RUTA_VIVOS_REAL. NUNCA se escribe nada en esas rutas.
USAR_DATOS_JUGUETE = True

DIR_JUGUETE = DIR_PROYECTO / "datos_juguete"
RUTA_VENCIDOS_REAL = Path("RUTA/A/df_vencidos.csv")   # cambiar por la ruta de vuestros CSV
RUTA_VIVOS_REAL = Path("RUTA/A/df_vivos.csv")

FECHA_ANALISIS = 202512   # fecha de análisis de los vencidos (para generar el juguete y para un aviso)
FECHA_HHI = 202509        # fecha del stock vivo

# =============================================================================
# 2. COLUMNAS Y VALORES
# =============================================================================
COL_FV = "Fijo_Variable"
COL_SECTOR = "sector"
COL_PER_VENC = "perVencimientoAnterior"

VALORES_FV = ["F", "V"]
SECTORES = ["FINANCIERO", "MAYORISTA", "MINORISTA", "PYME_MAY", "PYME_MIN"]

# Variables libres (las que puede usar la optimización) y sus valores.
# El ORDEN importa: con FUSIONES = "contiguas" solo se fusionan valores vecinos en esta lista.
VARS_LIBRES = {
    "tipoPlazo": ["12M", "24M", "36M"],
    "tipoSaldo": ["ALTO", "MEDIO", "BAJO"],
    "tipoRemuneracion": ["REM", "NOREM"],
}
VARS_TODAS = [COL_FV, COL_SECTOR] + list(VARS_LIBRES)

# Raíces fijas del árbol: Fijo/Variable x sector (10 raíces)
RAICES = [(fv, sec) for fv in VALORES_FV for sec in SECTORES]

# =============================================================================
# 3. MÉTRICAS Y TEST
# =============================================================================
HHI_MAX = 2500                 # restricción obligatoria
Z_PONDERADA = True             # True: Z = saldo inicial de las cohortes con Saldo_final 0; False: nº de cohortes
UMBRAL_SALDO_INICIAL = 1000    # cohortes con Saldo_inicial < umbral no cuentan en Z ni en el test (None = sin umbral)

ALPHA = 0.05
MIN_COHORTES_TEST = 5            # mínimo de cohortes válidas por hijo para poder hacer el test
VARIABLES_TEST = ["TDRR"]        # añadir "Saldo_inicial" para un test combinado como el de producción
COMBINACION_PVALORES = "producto"  # "producto" (como en producción; NO es un p-valor válido) o "fisher"


# =============================================================================
# 4. REGLAS DE LA DP
# =============================================================================
@dataclass
class ReglasDP:
    """Reglas que usa la DP por caja. Se agrupan aquí porque la agrupación de cajas usa unas
    distintas de la segmentación por caja (ver REGLAS_AGRUPACION).

    modo_test:
        "veto":         la partición que no pasa el test se prohíbe
        "penalizacion": se permite y suma 1 a P (tercer objetivo del frente)
        "off":          no se aplica el test
    min_cohortes_veto:
        True: un hijo con menos de MIN_COHORTES_TEST cohortes prohíbe la partición (salvo modo off).
        False: en modo penalización cuenta como un fallo más (P + 1).
    fusiones:
        "contiguas": solo grupos de valores consecutivos (12M | 24M+36M)
        "todas":     cualquier agrupación en 2 o más grupos
        "ninguna":   solo la partición por todos los valores
    fusiones_solo_si_falla:
        True: las fusiones solo se prueban si la partición por todos los valores no pasa el test.
    p_max:
        modo penalización: se descartan árboles con más de p_max particiones que no pasan.
        None = sin límite (el frente puede crecer mucho).
    """
    modo_test: str = "veto"
    min_cohortes_veto: bool = True
    fusiones: str = "contiguas"
    fusiones_solo_si_falla: bool = True
    p_max: int = 5


# Segmentación caja a caja (main_segmentacion.py)
REGLAS_SEGMENTACION = ReglasDP()

# Agrupación de cajas (main_agrupacion.py). Diferencias y por qué:
#  - penalización: el test se hace caja a caja y penaliza, no veta.
#  - min_cohortes_veto=False: un árbol común impone particiones que en una caja pequeña dejan hijos
#    con pocas cohortes; si vetara en la DP pero no en la evaluación cruzada, un árbol de otra caja
#    podría dar menos Z que el "óptimo" propio y la pérdida saldría negativa.
#  - fusiones_solo_si_falla=False: por la misma razón, la DP de cada caja debe explorar todas las
#    fusiones que pueda traer el árbol de otra caja.
REGLAS_AGRUPACION = replace(REGLAS_SEGMENTACION, modo_test="penalizacion",
                            min_cohortes_veto=False, fusiones_solo_si_falla=False)

# Salida de main_segmentacion.py
MAX_FILAS_FRENTE = 40      # filas del frente que se imprimen por caja
N_VERIFICAR_EXTRA = 20     # soluciones adicionales, al azar, que se verifican con el cálculo directo

# =============================================================================
# 5. AGRUPACIÓN DE CAJAS
# =============================================================================
K_GRUPOS = 3
PERDIDA_EN = "porcentaje"      # "porcentaje" (Z / saldo inicial de la caja) o "euros"
CANDIDATOS = "completo"        # "completo": todos los árboles de todos los frentes; "reducido": ver abajo
N_MEJORES_POR_P = 15           # solo "reducido": por caja y nivel de P, los N árboles de menor Z...
N_REPARTIDOS_POR_P = 10        # ...más N repartidos por el resto del frente
# Caja sin árbol con HHI <= HHI_MAX y P <= p_max: si el bloqueo es P, se le sube el tope solo a esa
# caja hasta su P mínimo + P_HOLGURA. Si el bloqueo es el HHI, la caja se excluye.
P_MAX_AUTO = True
P_HOLGURA = 0
P_DIAG_MAX = 60                # tamaño de la tabla de la DP de diagnóstico (P posibles)
MILP_LIMITE_S = 600            # límite de tiempo de cada resolución del MILP (s)
K_COMPARAR = [1, 2, 3]         # nº de grupos con los que se compara la peor pérdida

# =============================================================================
# 6. DATOS DE JUGUETE
# =============================================================================
SEMILLA = 42
MESES_PLAZO = {"12M": 12, "24M": 24, "36M": 36}
# Perfil = multiplicadores del efecto de plazo, saldo y remuneración sobre la cancelación.
# Tres perfiles latentes para que haya grupos "naturales" de cajas.
PERFILES_JUGUETE = {"A": (1.0, 1.0, 1.0), "B": (0.2, 1.8, 0.0), "C": (1.8, 0.3, 0.5)}
CAJAS_JUGUETE = {  # CSB -> (nº de acuerdos vencidos, nº de vivos, perfil)
    198: (3500, 600, "A"), 2048: (10000, 1700, "A"), 3058: (25000, 4000, "A"), 3076: (7000, 1200, "A"),
    2100: (6000, 1000, "B"), 2103: (15000, 2500, "B"), 3025: (20000, 3300, "B"), 3187: (4500, 800, "B"),
    2038: (8000, 1400, "C"), 3008: (12000, 2000, "C"), 3035: (18000, 3000, "C"), 3159: (5000, 900, "C"),
}
