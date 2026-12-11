---
name: decision-protocol
description: Seguir un protocolo fijo antes de recomendar, rebalancear, aportar, comprar, vender o enviar órdenes paper. Usar siempre que se pregunte qué hacer con el dinero o la cartera, aunque no se mencione la palabra decisión.
---

# Decision Protocol

## Orden obligatorio
1. Aplicar `data-quality-gate` (reglas 1 a 5 en `src/engine/decision_gate.py`, incluyendo frescura FX por par requerido y ventana móvil de saltos diarios `ventana_salto_dias`).
2. Calcular liquidez ajustada en `PEN` (efectivo `PEN` al `100%`, ETFs `USD` de liquidez como `IB01` con haircut `10%` -> `90%` vía `compute_effective_liquidity_base`), desviaciones contra `config/objetivo.yaml`, plan (`optimizer.py` leyendo sección unificada `costos` con `min_fee_usd`), `validator.py` y simulación pre-orden (`simulator.py` con `denominate="PEN"` y spread FX) usando `prices_in_base` (`src/engine/fx.py`) antes del `proposal_hash`.
3. Evaluar con `src/engine/decision_gate.py` (`evaluate`). Su estado manda; el LLM no lo cambia.
4. Explicar según el estado:
   - `BLOQUEADO`: listar los motivos y qué dato o job los resuelve. No proponer órdenes.
   - `REPONER_LIQUIDEZ`: proponer reponer la reserva hasta `liquidez_meses_gasto` (`6` meses en `PEN`, con `IB01` al `90%`) sin comprar activos de riesgo. *(Si un aporte nuevo cubre primero el déficit de liquidez y deja liquidez proyectada ≥ `liquidez_meses_gasto`, solo el excedente puede pasar a `PROPONER`.)*
   - `NO_ACTUAR`: decirlo como resultado válido (incluyendo cuando el aporte en soles aún no alcanza `aporte_minimo_pen: 3000` o el costo con `min_fee_usd` supera `costo_operacion_max_pct` y conviene acumular).
   - `PROPONER`: presentar la ficha y pedir confirmación explícita ligada al `proposal_hash`.
5. Registrar en `journal.db` la ficha y la respuesta humana (sellando `fx_snapshot_date` y `fx_pen_usd`), también cuando no se actúa.

## Ficha de decisión
- Fecha de corte y antigüedad de cada fuente (y tipo de cambio `PEN/USD`).
- Alternativas comparadas en `PEN`, incluida "no hacer nada" y `benchmark_retorno`.
- Pesos antes y después, costos todo incluido (`costo_operacion_incluye_fx: true`: bróker IBKR Tiered `0.05%` mín. `US$ 1.90` + slippage `0.05%` + spread FX `0.35%` ≤ `0.65%`, ticket mínimo `S/ 3,000` por orden) y drawdown (cifras de Python).
- Tesis, principal argumento en contra y condición que la invalidaría.
- Fecha de revisión: proceso a 30/90 días, resultado a 12 meses o más.
- `proposal_hash` de las órdenes que se confirman.

## Reglas
- RAG e hipótesis son contexto: nunca cambian cifras, límites ni el estado del control.
- Un veredicto de otro modelo (`hipotesis_revisada`) es una segunda opinión, no una verificación contra datos reales.
- Si cambian las órdenes o el snapshot FX del corte, la confirmación anterior no vale (`can_execute(...)` exige coincidencia exacta de `proposal_hash`).

## Criterios de verificación
- [ ] `tests/test_decision_gate.py`, `tests/test_phase5.py`, `tests/test_plan_pen_fixes.py` y `tests/test_pen_native_engines.py` pasan en Docker (`docker compose build test && docker compose run --rm test`).
- [ ] Ninguna ruta de ejecución llama al bróker sin `can_execute(...) == True` y simulación pre-orden.
