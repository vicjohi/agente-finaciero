---
name: data-quality-gate
description: Verificar frescura, completitud y coherencia de precios, tipo de cambio y datos personales antes de analizar, simular, optimizar o recomendar, y al modificar sync o ingest.
---

# Data Quality Gate

## Comprobaciones
1. Antigüedad dentro de `config/decision.yaml`, para cada ticker involucrado.
2. Ninguna fecha posterior a la fecha de corte (*sin look-ahead bias*).
3. Sin precios nulos, cero o negativos; revisar saltos diarios anómalos (`> max_salto_diario_pct`, posible split o error de fuente).
4. Moneda de cada serie conocida y tipo de cambio disponible hacia `moneda_base`.
5. Historia suficiente (`>= min_observaciones_metrica`) para la métrica pedida; si no, declarar que no se puede calcular.

## Ante un fallo
No rellenar ni estimar datos. Devolver `BLOQUEADO`, informar el problema y el job que lo corrige (`sync` o `ingest`).

## Alcance actual
`src/engine/decision_gate.py` (`evaluate` + `validate_market_data_quality`) implementa las reglas 1 a 5 y rechaza entradas ausentes, booleanas o no finitas, cubiertas por `tests/test_decision_gate.py`.
