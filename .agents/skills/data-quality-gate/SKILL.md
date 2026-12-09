---
name: data-quality-gate
description: Verificar frescura, completitud y coherencia de precios, tipo de cambio y datos personales antes de analizar, simular, optimizar o recomendar, y al modificar sync o ingest.
---

# Data Quality Gate

## Comprobaciones
1. Antigüedad dentro de `config/decision.yaml`, para cada ticker involucrado (monitor diario en `src/jobs/data_health.py`).
2. Ninguna fecha posterior a la fecha de corte (*sin look-ahead bias*, sin `.bfill()` en precios ni FX).
3. Sin precios nulos, cero o negativos; revisar saltos diarios anómalos (`> max_salto_diario_pct`, posible split o error de fuente) y bloquear sobrescritura si dos fuentes divergen `> 2%` en `src/jobs/sync_market_multi.py`.
4. Moneda de cada serie conocida (escala `GBp` normalizada a libras) y tipo de cambio disponible hacia `moneda_base` (`PEN`): la frescura FX se valida **por cada par requerido** (`min()` entre los pares requeridos, nunca un `MAX()` global entre todos los pares) y rechaza saltos diarios superiores a `max_salto_diario_pct`.
5. Historia suficiente (`>= min_observaciones_metrica`) para la métrica pedida; si no, declarar que no se puede calcular.

## Ante un fallo
No rellenar ni estimar datos. Devolver `BLOQUEADO`, informar el problema y el job que lo corrige (`sync`, `sync_market_multi` o `ingest`).

## Alcance actual
`src/engine/decision_gate.py` (`evaluate` + `validate_market_data_quality`) implementa las reglas 1 a 5 y rechaza entradas ausentes, booleanas o no finitas, cubiertas por `tests/test_decision_gate.py` y `tests/test_plan_pen_fixes.py`.
