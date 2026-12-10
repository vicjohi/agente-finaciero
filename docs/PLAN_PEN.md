# Plan de ajustes: moneda base PEN, datos gratuitos frescos y endurecimiento

> **Documento histórico (V1):** este borrador fue reemplazado por [`docs/PLAN_PEN_V2.md`](PLAN_PEN_V2.md) y su cierre operativo en [`docs/EVALUACION_2026-12-09.md`](EVALUACION_2026-12-09.md). Se conserva solo como referencia.

*Diciembre 2026. Complementa `docs/PLAN.md`. Cifras de tipo de cambio en este documento son ilustrativas (S/ 3.70 por US$ → 0.27 US$ por S/).*

## 0. Principio rector

> Todo se **mide, decide y reporta en soles (PEN)**. El dólar es solo la moneda de cotización de los ETFs: se convierte en el borde (precios, órdenes, costos) y nunca se mezcla con cifras en soles.

Convención única de FX en todo el código (ya usada por `simulation_lab` y `fx_rates`):
`fx_pen_usd` = **US$ por 1 S/** (≈ 0.27). Precio en PEN = `precio_usd / fx_pen_usd`. Valor en PEN = `valor_usd / fx_pen_usd`.

## 1. Clasificación de gobernanza

| Cambio | Archivos | Nivel | Requiere |
| --- | --- | --- | --- |
| Texto de política en PEN, claves nuevas de FX/costos/liquidez | `config/politica_inversion.md`, `config/politica.yaml` | **3** | Tu confirmación explícita |
| Regla de FX por par en el gate (documentación) | `.agents/skills/data-quality-gate/SKILL.md`, `decision-protocol/SKILL.md` | **3** | Tu confirmación explícita |
| Código del gate, optimizer, ingest, simulador, compose, tests | `src/**`, `compose.yaml`, `tests/**` | Código | `docker compose build test && docker compose run --rm test` en verde |
| Fuentes de datos | `config/mercados.yaml` (nuevo), `src/data/providers.py` | Código | Tests offline |

**Ningún archivo de Nivel 3 se modifica hasta que confirmes la Fase A.**

## 2. Decisiones que necesito de ti (Fase A)

| # | Decisión | Mi recomendación |
| --- | --- | --- |
| D1 | Cambiar `politica_inversion.md` (§1, §2, §3) de USD a PEN y alinear `PLAN.md`/README | Sí. `politica.yaml` ya dice `moneda_base: PEN`; el resto está desalineado y el LLM hoy recibe una política que dice USD. |
| D2 | Definir si el tope `costo_operacion_max_pct: 0.5%` **incluye** el spread cambiario PEN→USD | Sí, incluirlo (el propio texto dice "comisión + spread"). Hoy el optimizer solo cuenta comisión. Ver §3.2. |
| D3 | Cómo cumplir ese tope con aportes pequeños | Aportes **acumulados trimestrales** y 1–2 ETFs por orden (ver §3.2). |
| D4 | Instrumento del colchón de liquidez (6 meses de gasto **en soles**) | Contar como liquidez plena solo soles (cuenta remunerada/depósito). `IB01` cuenta con un descuento por riesgo cambiario (propongo 10 %). |
| D5 | Fuente y canal del tipo de cambio de ejecución | Referencia: BCRP interbancario. Para costos reales: el spread de tu banco/casa de cambio. Dime cuál usarás para fijar `fx.spread_pct`. |

### 2.1 Cambios propuestos a `config/politica.yaml` (Nivel 3)

```yaml
moneda_base: PEN                  # ya vigente
fx:
  par_referencia: PEN/USD
  fuente: bcrp_interbancario
  spread_pct: 0.0035              # ajustar al canal real (D5)
costo_operacion_max_pct: 0.005
costo_operacion_incluye_fx: true  # D2
liquidez:
  meses_gasto: 6                  # reemplaza liquidez_meses_gasto (mantener alias durante la migración)
  haircut_usd_pct: 0.10           # D4: descuento a liquidez en ETFs en USD
```
Si prefieres no tocar claves existentes, se agregan las nuevas y `liquidez_meses_gasto` se conserva.

### 2.2 Cambios propuestos a `config/politica_inversion.md` (Nivel 3)
- §1: "Moneda base de referencia y consolidación: `PEN`. Los ETFs cotizan en USD y se convierten en el borde."
- §2: benchmark 80/20 evaluado **en PEN** (retorno USD ajustado por FX), mostrando USD como dato secundario.
- §3 KPI 5: costo total por operación = comisión + slippage + spread cambiario.
- §5: colchón en soles; ETFs T-bills con descuento cambiario.
- §7: columna "Cotiza en" (USD) para dejar claro que la moneda del ETF no es la base.

## 3. Hallazgos que justifican los ajustes

### 3.1 Críticos (producen cifras erróneas con base PEN)

| ID | Problema | Dónde | Efecto |
| --- | --- | --- | --- |
| C1 | **Cantidad de acciones mal calculada**: `amount_base` está en PEN pero se divide entre el precio en USD | `paper_executor._compute_order_quantity`, `canonical_orders_for_hash` (vía `run_paper`/`orchestrator`) | Cantidad y `proposal_hash` ~3.7× demasiado altos |
| C2 | **`fx_reference` nunca se llena desde `market.db`**; las vistas hacen `COALESCE(rate_to_base, 1.0)` | `schema.py` vistas `v_*`, `ingest_personal.upsert_fx_reference` sin llamador | Un ETF de US$1,000 se valora como S/1,000; pesos, liquidez y gate incorrectos |
| C3 | **Valoración desactualizada**: `positions.market_price` es el último precio de **compra**, no el de mercado | `rebuild_positions_and_cash` | Pesos de cartera y desviaciones de banda erróneos |
| C4 | **El gate puede aprobar FX viejo**: `fx_date` es la fecha máxima de **cualquier** par (EUR/USD fresco enmascara PEN/USD viejo) | `decision_gate.validate_market_data_quality` | Decisiones con tipo de cambio desactualizado |
| C5 | **Transferencias propias suman como gasto** y, al reconstruir caja, los tipos desconocidos *suman* siempre | `categorias_bancos.yaml`, `v_gasto_mensual`, `rebuild_positions_and_cash` (`else: delta_cash = amount`) | Gasto inflado → `meses_liquidez` subestimada → falsos `REPONER_LIQUIDEZ`; caja inflada |
| C6 | **Ranking del barrido mezcla monedas**: retorno en PEN pero drawdown/Sortino/Calmar desde la curva en USD | `batch_sweep._simulate_window_with_costs` | Un inversionista en soles se rankea con riesgo medido en dólares |
| C7 | **Look-ahead leve en FX**: `ffill().bfill()` rellena el inicio con tipo de cambio futuro | `batch_sweep.load_untruncated_price_and_fx`, `run_batch_sweep` | Sesgo pequeño pero evitable |

### 3.2 Costos: el tope de 0.5 % es inalcanzable con aportes pequeños
Supuestos del propio repositorio: FX 0.35 %, comisión 0.10 %, slippage 0.05 %, mínimo US$1 por orden.

| Aporte por orden | US$ aprox. | Costo FX | Comisión+slippage | **Total** |
| --- | ---: | ---: | ---: | ---: |
| S/ 400 en 1 ETF | 108 | 0.35 % | 0.93 % (mín. US$1) | **1.28 %** |
| S/ 1,500 en 1 ETF | 405 | 0.35 % | 0.25 % | **0.60 %** |
| S/ 1,500 en 4 ETFs | 405 | 0.35 % | 1.00 % | **1.35 %** |
| S/ 2,500 en 1 ETF | 675 | 0.35 % | 0.15 % | **0.50 %** (límite) |

Conclusión: con estos supuestos el tope solo se cumple con ≥ ~US$667 (≈ S/ 2,470) por orden. Por eso D3: acumular aportes y concentrar órdenes. Verifica la tarifa real de tu bróker (el mínimo de US$1 es un supuesto del simulador).

## 4. Plan por fases

Estimación: S = < 0.5 día, M = 1–2 días, L = 3+ días.

### Fase A — Decisiones y política (Nivel 3) · S
1. Responder D1–D5.
2. Aplicar §2.1 y §2.2 tras tu confirmación.
3. Actualizar `data-quality-gate/SKILL.md`: "El tipo de cambio se evalúa **por par requerido** (moneda del activo ↔ moneda base), no por el máximo global".
4. Actualizar `docs/PLAN.md` (ejemplo de `politica.yaml`) y README.
5. **Aceptación:** `grep -R "USD" config/politica_inversion.md` solo aparece como moneda de cotización, nunca como base.

### Fase B — Correcciones críticas · M–L
**B1. Refrescar `fx_reference` (C2).** Nuevo `src/jobs/refresh_fx.py`:
```python
# Lee market.db en :ro y escribe personal.db (corre dentro del servicio ingest)
def refresh_fx_reference(personal_db, market_db, policy):
    base = policy["moneda_base"]                      # "PEN"
    pen_usd, d = _get_fx_pen_usd(market_db, today)    # US$ por S/
    rates = [{"currency": "USD", "rate_to_base": 1.0 / pen_usd, "as_of_date": d}]
    # EUR->PEN = (USD por EUR) / pen_usd, si hay cuentas en EUR
    upsert_fx_reference(personal_db, rates, moneda_base=base)
```
- `compose.yaml`: agregar `market_data:/data/market:ro` al servicio `ingest`.
- `upsert_fx_reference` ya limpia filas de otra `moneda_base`, lo que migra una `personal.db` creada con USD.
- **Tests:** USD→PEN = 1/0.27; reejecución idempotente; sin fila PEN/USD falla cerrado (no usa 1.0).

**B2. Valoración a mercado (C3).** En el mismo job, después de `rebuild_positions_and_cash`, actualizar `positions.market_price` con el último `close` de `market.db` y `as_of_date`. Si falta precio, **no** actualizar y marcar la posición como obsoleta (el gate ya bloquea por antigüedad).
- **Orden fijo:** `ingest` → `refresh_fx` → `mark_to_market`.

**B3. Precios en moneda base para cantidades y hash (C1).**
```python
def prices_in_base(prices_usd: dict[str, float], pen_usd: float) -> dict[str, float]:
    return {t: px / pen_usd for t, px in prices_usd.items()}   # S/ por acción
```
- Aplicar en `run_paper.run_paper_cycle` y `orchestrator` antes de `canonical_orders_for_hash` y `execute_rebalance_plan`.
- Sellar el FX usado (`fx_snapshot_date`, `fx_pen_usd`) en `decisions.metrics_json` y en `paper_orders` (columnas nuevas `amount_usd`, `fx_pen_usd` con `ALTER TABLE ... ADD COLUMN` protegido por verificación en `init_journal_db`).
- El hash usa FX de la **fecha de corte** (no tiempo real) para que no cambie dentro del día.
- **Test de aceptación:** S/ 1,000, `pen_usd=0.27`, precio US$100 → cantidad **2.7** (no 10).

**B4. FX por par en el gate (C4).** En `validate_market_data_quality`:
```python
needed = {(ccy, base_ccy) for ccy in foreign_currencies}
fx_date = min(max_date_of_pair(p) for p in needed)   # el par más viejo manda
```
Agregar chequeo de salto diario del FX (usar `max_salto_diario_pct` o un umbral propio en `decision.yaml`, Nivel 3). **Tests:** EUR/USD fresco + PEN/USD viejo → `BLOQUEADO`.

**B5. Transferencias y caja (C5).**
- `categorias_bancos.yaml`: crear `transferencia_interna` (`entre cuentas`, `cuentas propias`, `traslado`, `pago tarjeta`, `transferencia interna`) evaluada **antes** de `transferencia`.
- `convert_bank_csv`: categoría interna → `tx_type` `transfer_in`/`transfer_out` (según el signo inferido).
- `rebuild_positions_and_cash`: `transfer_in` suma, `transfer_out` resta; tipo desconocido **lanza error** (hoy suma).
- Las vistas `v_gasto_mensual`/`v_flujo_caja_mensual` ya ignoran estos tipos.
- `v_liquidez_meses`: usar la mediana de los últimos 6 meses completos en vez del promedio histórico con mes parcial.
- **Tests:** dos patas de una transferencia propia → gasto 0, caja neta 0.

**B6. Deduplicación sin falsos positivos.** En `compute_tx_hash`/ingesta: contador de ocurrencias por hash dentro de cada archivo; la 1ª ocurrencia conserva el hash actual (compatible con filas existentes), la n-ésima usa `sha256(hash + "#n")`. **Test:** dos cafés idénticos el mismo día se guardan ambos; reingestar el archivo no duplica.

**B7. Saldos iniciales.** `convert_bank_csv --opening-balance 1234.56 --opening-date YYYY-MM-DD` genera una fila `deposit` con categoría `saldo_inicial` (no cuenta como ingreso).

**B8. Conversor con salida persistente.** Servicio nuevo `convert` (perfil `convert`) con **solo** `./inbox:/inbox` (lectura/escritura) y `./config:ro`, sin bases de datos; salida por defecto `/inbox/normalized/`. `ingest` sigue con `inbox` en `:ro`. Actualizar README.

**B9. Red de `ib-gateway`.** Una red `internal: true` no tiene salida a internet. Agregar a `ib-gateway` una segunda red con egress (`egress`), manteniendo `executor` solo en `broker_net`. Verificar con `docker compose --profile broker up ib-gateway` y revisar los logs de login.

**B10. Barrido en PEN (C6, C7).** En `_simulate_window_with_costs` calcular `curve_pen = curve_usd / fx_window` y derivar `max_drawdown`, Sortino y Calmar de `curve_pen`; mantener métricas USD como secundarias. Reemplazar `ffill().bfill()` por `ffill()` y recortar fechas anteriores al primer FX.

### Fase C — Datos gratuitos y frescos · M
1. **Ya entregado:** `src/data/providers.py`, `src/jobs/sync_market_multi.py`, `config/mercados.yaml` (ejemplo), `tests/test_providers.py`.
2. Completar `mercados.yaml` para los 12 ETFs de `universo_etfs` y los ~35 de `rubros.yaml`, cada uno con ≥ 2 fuentes y moneda/escala verificadas. **Verificar manualmente** una vez cada símbolo (moneda de cotización y GBp vs USD).
3. Verificar que el código de serie BCRP y su formato de fecha siguen vigentes (el parser está probado solo con datos sintéticos).
4. Backfill inicial: `docker compose --profile sync run --rm sync python -m src.jobs.sync_market_multi --period max`.
5. Rutina diaria (Programador de Tareas de Windows o cron, hora de Lima, p. ej. 18:30 tras los cierres de EE. UU. y Londres): `sync_market_multi --period 5d` → `refresh_fx` → `ingest` → `data_health`. Una vez por semana `--period 1mo` para sanear huecos.
6. **Nuevo `src/jobs/data_health.py`:** por ticker, última fecha, fuente, antigüedad en días hábiles y comparación contra `config/decision.yaml`; código de salida ≠ 0 si algo está vencido (lo consume `watcher` para alertar).
7. Contraste entre fuentes: si dos fuentes difieren > 2 % en el último cierre, registrar advertencia y no sobrescribir.
8. **Límites honestos:** gratis = cierre diario (o ~15 min de retraso), no tiempo real; BVL sin API gratuita fiable; Yahoo/Stooq pueden cambiar o bloquear sin aviso (por eso la cadena de respaldo).
9. **Opcional:** servicio `sync-ibkr` (solo `market_data` rw, API en solo lectura, datos con retraso) como fuente adicional directa de bolsa.

### Fase D — Motores nativos en PEN · M
1. `simulator.py`: función `to_base_prices(prices_usd, fx_usd_per_pen)` (`ffill` sin `bfill`) y parámetro `denominate="PEN"` en `simulate_from_market_db` y en el torneo walk-forward. Reportar PEN como principal y USD como secundario (el ruido FX ≈ volatilidad real para un inversionista en soles).
2. `simulation_lab.create_pen_simulation`/`evaluate_simulation`: añadir `fx_spread_pct` en **entrada y salida**; benchmark 80/20 también en PEN (`(1+r_usd)*(fx_inicio/fx_fin)-1`); línea base "no hacer nada" con rendimiento de caja en PEN (parámetro `pen_cash_yield_anual`, tomado de tu cuenta/depósito).
3. `forward_cohort.evaluate_forward_cohort`: valor de **liquidación** (aplicar FX de salida con spread y comisión de venta) además del valor a mercado.
4. `compute_rebalance_plan`: `cost_pct = fee + slippage + fx_spread` en órdenes de compra desde soles (D2); el validador ya compara `cost_pct` contra el tope.
5. Predicción: mantener el retorno esperado en USD (FX asumido sin deriva) y atribuir el FX por separado, como ya hace `evaluate_simulation`.

### Fase E — Rigor, seguridad y operación · M
1. **Selección múltiple en el barrido:** reportar `n_windows` efectivo y solapamiento; marcar rankings como exploratorios; exigir que una cartera supere al benchmark y a la caja en PEN en la mayoría de ventanas **y** en el forward-test antes de promoverla.
2. **Respaldos:** unificar `BACKUP_ENCRYPTION_KEY` vs `AGE_PUBLIC_KEY` en `.env.example`, incluir LanceDB, retención (p. ej. 12 diarios + 12 mensuales) y prueba de restauración mensual.
3. **TimescaleDB:** exigir `TIMESCALE_PASSWORD` desde `.env` (sin valor por defecto).
4. **Tests:** fixture `tests/fixtures/politica_pen.yaml` (README trampa #6) para no depender del archivo vivo.
5. `eval_sim.sh`: recibir `SIM_ID` como argumento y usar el sync multi-fuente.
6. Revisar con tu contador las reglas tributarias aplicables a ETFs del exterior para residentes en Perú (la política ya lo indica; no es asesoría).

## 5. Orden de ejecución y dependencias

```
A (decisiones) ─┬─> B4, B10 (no dependen de A)
                ├─> B1 → B2 → B3          (FX y valoración antes de órdenes)
                ├─> B5 → B6 → B7          (ingesta limpia)
                ├─> B8, B9                (infraestructura)
                └─> C (datos) → D (motores PEN) → E
```
Cada paso termina con `docker compose build test && docker compose run --rm test` en verde y un commit descriptivo.

## 6. Criterios de aceptación globales
- [ ] Ninguna cifra en pantalla, journal o prompt está en USD sin etiqueta; todas las principales dicen `S/`.
- [ ] Prueba: S/ 1,000 con `pen_usd=0.27` y precio US$100 → 2.7 acciones; el hash cambia solo si cambia la fecha de FX.
- [ ] Un ETF de US$1,000 aparece en `v_posiciones` como ≈ S/ 3,700 (no S/ 1,000).
- [ ] Con PEN/USD vencido y EUR/USD fresco, el gate devuelve `BLOQUEADO`.
- [ ] Transferencia entre cuentas propias: gasto = 0 y caja neta = 0.
- [ ] Dos movimientos idénticos el mismo día se conservan; reingestar es idempotente.
- [ ] `data_health` en verde tras la rutina diaria; fallo de una fuente se resuelve por la siguiente.
- [ ] `ib-gateway` inicia sesión; `executor` sigue sin salida a internet.
- [ ] Suite completa en verde, sin `.env` modificado.

## 7. Riesgos
| Riesgo | Mitigación |
| --- | --- |
| Yahoo/Stooq cambian formato o bloquean | Cadena de respaldo, `data_health`, tests con fixtures |
| Spread FX real distinto al supuesto | Parametrizado en `politica.yaml`; medir con tus operaciones reales |
| Migración de una `personal.db` con base USD | `upsert_fx_reference` limpia otras bases; respaldo cifrado antes de migrar |
| Cambios al gate | Pruebas negativas obligatorias (FX viejo, FX ausente, salto de FX) |
