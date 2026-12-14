# Segmentación IPF: proyecto modular

Es el mismo código que `corregido/segmentacion_optima_juguete.py` y `corregido/agrupacion_cajas.py`,
repartido en módulos cortos. Con los datos de juguete da **exactamente los mismos resultados** que esos
dos scripts (comprobado línea a línea, quitando los tiempos de ejecución).

## Requisitos

Python 3.10 o superior, con pandas, numpy y scipy.

## Cómo ejecutarlo

Desde esta carpeta:

```
python main_segmentacion.py     # programa 1: frente óptimo caja a caja
python main_agrupacion.py       # programa 2: 3 grupos de cajas con un árbol común por grupo
```

### Con datos reales

En `config.py`:

```python
USAR_DATOS_JUGUETE = False
RUTA_VENCIDOS_REAL = Path("C:/ruta/a/df_vencidos.csv")
RUTA_VIVOS_REAL = Path("C:/ruta/a/df_vivos.csv")
```

Con `USAR_DATOS_JUGUETE = False` el programa **solo lee** esos CSV. Los datos de juguete se escriben
siempre en `datos_juguete/` y nunca en las rutas reales.

Si vuestros datos tienen valores que no están en `VARS_LIBRES` o `SECTORES` (por ejemplo, un plazo
`6M`), el programa se para al leer y dice qué valores faltan. Hay que añadirlos en `config.py`.

## Columnas de entrada

- **df_vencidos**: `CSB, Sub_acuerdo, Acuerdo, perInicio, Saldo_inicio, perVencimientoAnterior,
  Fijo_Variable, sector, tipoPlazo, tipoSaldo, tipoRemuneracion, Saldo_final, TDRR`
- **df_vivos**: `CSB, Acuerdo, Sub_acuerdo, perInicio, Saldo_acreedor, Fijo_Variable, sector,
  tipoPlazo, tipoSaldo, tipoRemuneracion`

`Sector` se llama ahora `sector` y `perVencimiento` se llama `perVencimientoAnterior`. Los nombres
están en `config.py` (`COL_SECTOR`, `COL_PER_VENC`) por si hay que cambiarlos otra vez.

## Estructura

```
config.py                    TODOS los parámetros. Es el único fichero que hay que tocar.
main_segmentacion.py         Programa 1 (caja a caja)
main_agrupacion.py           Programa 2 (agrupación de cajas)
ipf/
  juguete.py                 Genera los CSV de juguete
  datos.py                   Lee, valida y preagrega por caja
  arboles.py                 Cómo se representa un árbol; árbol actual
  metricas.py                Salida del modelo, Z y HHI calculados directamente (referencia)
  test_estadistico.py        Mann-Whitney + Holm entre hermanos
  particiones.py             Particiones de una variable, con fusiones (12M | 24M+36M)
  pareto.py                  Filtro de Pareto y suma de frentes
  dp_caja.py                 La DP: frente (Z, HHI, P) de una caja
  verificacion.py            Comprueba la DP contra el cálculo directo
  informe_segmentacion.py    Lo que imprime el programa 1
  diagnostico.py             Por qué una caja no tiene solución (HHI o P)
  candidatos.py              Árboles candidatos para la agrupación
  evaluacion_cruzada.py      Z, HHI y P de cada candidato en cada caja
  poda.py                    Quita candidatos dominados
  p_centro.py                MILP: elegir K árboles minimizando la peor pérdida
  informe_agrupacion.py      Lo que imprime el programa 2
```

## Orden de lectura recomendado

1. `config.py`: qué se puede ajustar.
2. `ipf/arboles.py`: qué es un árbol en el código (un ejemplo arriba del fichero).
3. `ipf/metricas.py`: Z y HHI "a mano".
4. `ipf/test_estadistico.py`: cuándo una partición pasa el test.
5. `ipf/pareto.py` y `ipf/dp_caja.py`: la optimización.
6. `main_segmentacion.py`: cómo se encadena todo.
7. Para la agrupación: `main_agrupacion.py`, y desde ahí `candidatos`, `evaluacion_cruzada`,
   `poda` y `p_centro`.

## Flujo del programa 1 (main_segmentacion.py)

```
cargar_datos ──> por cada caja:
                   preagregar ──> OptimizadorCaja
                   árbol actual: Z, HHI, fallos del test
                   optimizar() ──> frente de Pareto (Z, HHI, P)
                   verificar una muestra contra el cálculo directo
                   imprimir frente y árbol de mínimo Z
```

## Flujo del programa 2 (main_agrupacion.py)

```
cargar_datos
  ──> DP por caja (modo penalización) ──> Z_min de cada caja + candidatos
        (caja sin solución: diagnóstico; si el bloqueo es P, se le sube el tope)
  ──> evaluación cruzada: matrices Z, HHI, P (cajas x candidatos)
  ──> pérdida = Z - Z_min (inf si no es admisible)
  ──> poda de dominados
  ──> p-centro (MILP) para K = 1, 2, 3, en % y en euros
  ──> verificación + informe por grupo
```

## Reglas de la DP: por qué hay dos juegos

En `config.py` hay una clase `ReglasDP` con dos versiones:

- `REGLAS_SEGMENTACION` (programa 1): test como veto y fusiones solo si falla la partición completa.
- `REGLAS_AGRUPACION` (programa 2): test como penalización, `min_cohortes` cuenta como fallo y las
  fusiones se prueban siempre. Si no, un árbol de otra caja podría dar menos Z que el "óptimo"
  propio de la caja y la pérdida saldría negativa.

Antes, `agrupacion_cajas.py` cambiaba estas opciones sobrescribiendo variables del otro script.
Ahora cada programa pasa sus reglas de forma explícita.

## Cambios respecto a los scripts anteriores

- Columnas renombradas: `sector` y `perVencimientoAnterior`.
- Con `USAR_DATOS_JUGUETE = False` no se escribe ningún CSV (antes, si `GENERAR_JUGUETE` se
  quedaba en `True`, se sobrescribían los ficheros de las rutas configuradas).
- La columna `perfil` del informe de la agrupación solo sale con datos de juguete.
- Ningún cambio en los cálculos.

## Aviso pendiente

`arbol_actual()` (en `ipf/arboles.py`) usa los valores de juguete (12M/24M/36M, REM/NOREM). Si los
datos reales tienen otros valores en esas variables, hay que adaptarlo; si no, el árbol actual no
cubre todos los depósitos.
