# Plan Ejecutivo Corregido: Migración Completa a Moneda Base PEN (`PLAN_PEN_V2`)

*Evaluación y replanificación sobre `docs/PLAN_PEN.md` tras auditar el código fuente actual del repositorio (`main`), respetando `config/governance_evolucion.yaml`, `config/politica.yaml` y la cohorte en vivo `cohorte_1500_2026_12`.*

---

## 0. Principio rector y convención FX única

> Todo se **mide, decide y reporta en soles (`PEN`)**. El dólar (`USD`) es únicamente la moneda de cotización de los ETFs y se convierte en el borde (precios, cantidades de órdenes, valoración a mercado y fricción cambiaria).

Convención única ya usada en `market.db` (`fx_rates`, `base_currency='PEN'`, `quote_currency='USD'`) y en `src/engine/simulation_lab.py` / `src/engine/batch_sweep.py`:
- `fx_pen_usd` = **US$ por 1 S/** (ej. `0.289352` en el corte `2026-12-08`, equivalente a ≈ S/ 3.456 por US$).
- `precio_pen = precio_usd / fx_pen_usd`
- `valor_pen = valor_usd / fx_pen_usd`

---

## 1. Auditoría verificada de `docs/PLAN_PEN.md` frente al código actual

### 1.1 Hallazgos críticos confirmados (100% reales en el código)

| ID | Hallazgo en `PLAN_PEN.md` | Verificación en el repositorio actual | Severidad |
| --- | --- | --- | --- |
| **C1** | Cantidad de acciones mal calculada (`amount_base` PEN dividido entre precio USD) | **Confirmado**: en `src/jobs/run_paper.py` (`_load_latest_market_prices`) los precios vienen en USD, pero `run_paper_cycle` pasa `prices_by_ticker` directo a `execute_rebalance_plan`, donde `paper_executor._compute_order_quantity` hace `order.amount_base / px` (~3.45× más acciones y `proposal_hash` inflado). | Crítico |
| **C2** | `fx_reference` nunca se pobla desde `market.db`; las vistas usan `COALESCE(rate_to_base, 1.0)` | **Confirmado**: `ingest_personal.upsert_fx_reference` no tiene ningún llamador en `src/` ni en `compose.yaml` (el servicio `ingest` ni siquiera monta `market_data:ro`). Las vistas `v_*` en `src/db/schema.py` hacen `LEFT JOIN fx_reference` con `COALESCE(..., 1.0)`. | Crítico |
| **C3** | `positions.market_price` queda congelado al último precio de compra | **Confirmado**: en `src/jobs/ingest_personal.py` (`rebuild_positions_and_cash`), `pos["market_price"]` solo se actualiza con `unit_price` de transacciones `buy`/`sell` y nunca hace *mark-to-market* con `market.db`. | Crítico |
| **C4** | `fx_date` del gate toma el máximo global de cualquier par | **Confirmado**: en `src/engine/decision_gate.py` (`validate_market_data_quality`), `fx_date` toma `MAX(date)` global entre todos los pares (`EUR/USD` fresco enmascara un `PEN/USD` vencido). | Crítico |
| **C5** | Transferencias propias y tipos desconocidos alteran gasto/caja | **Confirmado**: en `src/jobs/ingest_personal.py` (`rebuild_positions_and_cash`), la rama `else: delta_cash = amount - abs(fee)` suma cualquier `tx_type` desconocido al efectivo. | Crítico |
| **C6** | `batch_sweep` mide retorno en PEN pero riesgo (`max_drawdown`, Sortino, Calmar) en USD | **Confirmado**: en `src/engine/batch_sweep.py` (`_simulate_window_with_costs`), `mdd`, `cagr_usd`, `sortino` y `calmar` salen de `curve_usd`, mientras `ret_pen` se convierte al final con `fx_end`. | Alto |
| **C7** | `load_untruncated_price_and_fx` usa `.ffill().bfill()` en `fx_series` | **Confirmado**: en `src/engine/batch_sweep.py`, `fx_raw.reindex(matrix.index).ffill().bfill()` puede rellenar fechas iniciales con el primer FX futuro si faltara el inicio. | Medio |
| **B9** | `ib-gateway` aislado en red `internal: true` | **Confirmado**: en `compose.yaml`, `ib-gateway` solo pertenece a `broker_net` (`internal: true`), por lo que no puede conectarse a IBKR sin una red adicional con salida para `ib-gateway` (manteniendo `executor` aislado). | Bloqueante para Fase 6 |
| **A1** | Desalineación `politica.yaml` vs `politica_inversion.md` | **Confirmado**: `config/politica.yaml` ya declara `moneda_base: PEN`, mientras `config/politica_inversion.md` (§1, §2, §3, §5, §7) aún dice `Moneda base: USD`. | Nivel 3 |

### 1.2 Inconsistencias detectadas en `PLAN_PEN.md` y corregidas aquí

1. **Archivos de Fase C inexistentes:** `PLAN_PEN.md` (§4 Fase C.1) afirma que ya existen `src/data/providers.py`, `src/jobs/sync_market_multi.py`, `config/mercados.yaml` y `tests/test_providers.py`. **Ninguno de esos 4 archivos existe en el repositorio actual**; en este plan se reubican como desarrollo completo desde cero en el **Bloque 4**.
2. **Orden subóptimo frente a Nivel 3:** `PLAN_PEN.md` bloquea el inicio en la Fase A (Nivel 3), cuando **C1, C2, C3, C4, C5, C6, C7 y B9** son bugs deterministas de código e infraestructura que no requieren cambios a `politica.yaml` ni `politica_inversion.md`. En `PLAN_PEN_V2` se ejecutan primero (**Bloque 1**) en paralelo o antes de esperar decisiones de Nivel 3 (**Bloque 2**).
3. **Conflicto operativo en S/ 1,500 si se combinan D2 + D3 sin ajuste:** con `fx_spread_pct = 0.35%` + mínimo `$1.00 USD`/orden (`~0.23%` sobre S/ 1,500) + `slippage = 0.05%`, una sola compra de S/ 1,500 en 1 ETF tiene un costo de `~0.60%`–`0.63%`, superando `costo_operacion_max_pct: 0.005` (`0.50%`). Si se aprueba **D2** (`costo_operacion_incluye_fx: true`), cualquier aporte de S/ 1,500 sería bloqueado por `validator.py` salvo que:
   - se acumulen aportes hasta `>= S/ 2,500` en 1 ETF (**D3**), **o**
   - se ajuste el tope en `politica.yaml` / se use un bróker sin mínimo de `$1.00 USD`.
4. **Protección de la cohorte en vivo activa (`cohorte_1500_2026_12`):** `journal.db` ya contiene `batch_sweeps` (`id=1`, 400 carteras, 19,430 evaluaciones) y `forward_cohorts` (`cohorte_1500_2026_12`, 24 carteras iniciadas el `2026-12-08`). Todos los cambios a `journal.db`, `batch_sweep.py` y `forward_cohort.py` deben ser **estrictamente aditivos y retrocompatibles** (no borrar ni alterar las 24 filas de inicio; sumar campos nuevos como valor de liquidación neto manteniendo los existentes).
5. **Residuo de sistema de archivos:** existe `./PLAN_PEN.md:Zone.Identifier` en la raíz del proyecto (metadato NTFS de descarga en Windows) que conviene eliminar manualmente cuando confirmes.

---

## 2. Decisiones requeridas del usuario (Nivel 3 — antes del Bloque 2)

De acuerdo con `config/governance_evolucion.yaml`, **ningún archivo de Nivel 3** (`config/politica.yaml`, `config/politica_inversion.md`, `config/decision.yaml`, `.agents/skills/*/SKILL.md`) se edita sin tu confirmación explícita en **D1–D5**:

| ID | Decisión | Opciones / Recomendación |
| --- | --- | --- |
| **D1** | Alinear `config/politica_inversion.md` (§1, §2, §3, §5, §7), `docs/PLAN.md` y `README.md` a `moneda_base: PEN` | **Recomendado: Sí.** Hoy `politica.yaml` dice `PEN` y `politica_inversion.md` dice `USD`. |
| **D2** | ¿`costo_operacion_max_pct` (`0.50%`) incluye el spread cambiario PEN→USD además de comisión + slippage? | **Recomendado: Sí** (`costo_operacion_incluye_fx: true`), asumiendo la consecuencia de **D3**. |
| **D3** | ¿Cómo manejar la fricción en aportes de S/ 1,500 si D2 = Sí? | **Opción A (Recomendada):** acumular aportes en soles hasta `>= S/ 2,500` en 1 ETF por orden (manteniendo tope `0.50%`). **Opción B:** subir `costo_operacion_max_pct` a `0.010` (`1.0%`) si operas tickets de S/ 1,500. |
| **D4** | Colchón de liquidez (6 meses de gasto en PEN): descuento cambiario a ETFs T-Bills en USD (`IB01`) | **Recomendado:** soles en cuenta remunerada cuentan al `100%`; `IB01` cuenta al `90%` (`haircut_usd_pct: 0.10`). |
| **D5** | Fuente de referencia FX (`bcrp_interbancario` vs `yfinance`) y spread real de tu canal cambiario (`fx.spread_pct`) | **Recomendado:** `0.0035` (`0.35%`) como base; indícanos el spread real de tu banco/casa de cambio. |

---

## 3. Nuevo Plan de Ejecución en 5 Bloques (dividido para Prompts del IDE)

```text
Bloque 1 (Bugs críticos sin Nivel 3: Prompts 1.1 -> 1.2 -> 1.3 -> 1.4)
   │
   ├── (Requiere D1-D5 del usuario) ──> Bloque 2 (Nivel 3 Políticas/Skills: Prompt 2.1)
   │
   ├──> Bloque 3 (Infraestructura Docker/Backups/IBKR: Prompt 3.1)
   │
   ├──> Bloque 4 (Multi-proveedor + BCRP + data_health: Prompts 4.1 -> 4.2)
   │
   └──> Bloque 5 (Motores nativos PEN + Rigor estadístico: Prompt 5.1)
```

Regla transversal en **cada prompt**:
- No modificar `.env` ni exponer claves reales.
- Mantener `PRAGMA journal_mode=DELETE;` en `market.db`, `personal.db` y `journal.db`.
- Validar cada bloque con `docker compose build test && docker compose run --rm test` en verde antes de pasar al siguiente.

---

### Bloque 1 — Correcciones críticas de dinero, FX y riesgo (sin tocar Nivel 3)

#### Prompt 1.1 — Refresco de `fx_reference` y *mark-to-market* en `personal.db` (**C2 + C3**)
> **Alcance:** `compose.yaml` (agregar `market_data:/data/market:ro` a `ingest`), nuevo `src/jobs/refresh_fx.py`, llamada integrada en `src/jobs/ingest_personal.py` (`ingest` → `refresh_fx` → `mark_to_market`), pruebas en `tests/test_phase2_3.py`.
> - Lee `PEN/USD` (y `EUR/USD` si existen cuentas en EUR) desde `market.db` en `:ro` y llama `upsert_fx_reference(personal_db, ..., moneda_base=policy["moneda_base"])`. Falla cerrado si no hay fila `PEN/USD` (nunca usa `1.0`).
> - Actualiza `positions.market_price` y `as_of_date` con el último cierre disponible en `market.db` (si falta precio para un ticker, no sobrescribe y conserva su fecha antigua para que el gate lo bloquee).
> - **Aceptación:** ETF de `US$ 1,000` con `pen_usd=0.27` aparece en `v_posiciones` como `≈ S/ 3,703.70` (no `S/ 1,000`); reejecución idempotente; `pytest` en verde.

#### Prompt 1.2 — Conversión de precios a `moneda_base` en órdenes Paper y trazabilidad FX (**C1**)
> **Alcance:** `src/broker/paper_executor.py`, `src/jobs/run_paper.py`, `src/agent/orchestrator.py`, `src/db/journal.py` (columnas aditivas opcionales `amount_usd`, `fx_pen_usd` en `paper_orders` vía `ALTER TABLE` seguro), pruebas en `tests/test_decision_gate.py` / `tests/test_phase4.py`.
> - Añadir helper puro `prices_in_base(prices_usd, pen_usd)` (`px_usd / pen_usd` cuando `moneda_base == 'PEN'`).
> - Aplicar antes de `canonical_orders_for_hash` y `execute_rebalance_plan`, sellando `fx_snapshot_date` y `fx_pen_usd` en `decisions.metrics_json` y `paper_orders` para que el `proposal_hash` sea determinista dentro de la fecha de corte.
> - **Aceptación:** orden de `S/ 1,000` con `pen_usd=0.27` y precio `US$ 100` calcula `2.7000` acciones (nunca `10.0`); `pytest` en verde.

#### Prompt 1.3 — Gate FX por par requerido y limpieza de transferencias/liquidez (**C4 + C5 + B6 + B7**)
> **Alcance:** `src/engine/decision_gate.py`, `config/categorias_bancos.yaml`, `src/jobs/ingest_personal.py`, `src/jobs/convert_bank_csv.py` (o módulo conversor), `src/db/schema.py` (`v_liquidez_meses`).
> - En `validate_market_data_quality`, calcular `fx_date = min(max_date_of_pair(p) for p in required_pairs)` y añadir validación de salto diario anómalo en FX usando `max_salto_diario_pct`.
> - Agregar categoría `transferencia_interna` evaluada antes de `transferencia` (`transfer_in` / `transfer_out`); en `rebuild_positions_and_cash`, lanzar `ValueError` ante `tx_type` desconocido (eliminar `else: delta_cash = amount`).
> - Mediana de últimos 6 meses completos en `v_liquidez_meses`; desambiguación de hashes duplicados dentro del mismo archivo (`#n`) y soporte `--opening-balance` / `--opening-date`.
> - **Aceptación:** `EUR/USD` fresco + `PEN/USD` vencido → `BLOQUEADO`; 2 patas de transferencia propia → gasto `0` y caja neta `0`; 2 consumos idénticos el mismo día se conservan y no se duplican al reingestar.

#### Prompt 1.4 — Riesgo en PEN y eliminación de `bfill()` look-ahead en `batch_sweep.py` (**C6 + C7**)
> **Alcance:** `src/engine/batch_sweep.py`, `tests/test_batch_sweep.py` (sin tocar `sweep_id=1` ni `cohorte_1500_2026_12` existentes en `journal.db`).
> - En `_simulate_window_with_costs`, calcular `curve_pen = curve_usd / fx_window` y derivar `max_drawdown`, Sortino y Calmar desde `curve_pen` (manteniendo métricas USD como referencia secundaria).
> - Reemplazar `.ffill().bfill()` en `fx_series` por `.ffill()`, descartando fechas anteriores a la primera observación real de `FX_PEN_USD`.
> - **Aceptación:** métricas de riesgo en PEN reflejan caídas y volatilidad cambiaria real de un inversionista en soles; `pytest` en verde.

---

### Bloque 2 — Políticas y Skills en PEN (Nivel 3 — **solo tras confirmar D1–D5**)

#### Prompt 2.1 — Actualización gobernada de Nivel 3 (`D1–D5`)
> **Prerrequisito:** confirmación explícita del usuario sobre **D1–D5**.
> **Alcance:** `config/politica.yaml`, `config/politica_inversion.md`, `.agents/skills/data-quality-gate/SKILL.md`, `.agents/skills/decision-protocol/SKILL.md`, `docs/PLAN.md`, `README.md`, `tests/fixtures/politica_pen.yaml` (fixture para desacoplar tests del archivo vivo).
> - Aplicar exactamente los valores aprobados en **D1–D5** (manteniendo `liquidez_meses_gasto` como alias retrocompatible).
> - Documentar regla de FX por par en `data-quality-gate/SKILL.md` y regla de costo total PEN→USD en `decision-protocol/SKILL.md`.
> - **Aceptación:** `USD` en `config/politica_inversion.md` aparece únicamente como moneda de cotización de ETFs, nunca como moneda base; `pytest` en verde.

---

### Bloque 3 — Infraestructura Docker, `ib-gateway` y Respaldos (**B8 + B9 + Fase E.2/E.3**)

#### Prompt 3.1 — Servicio `convert`, red egress para `ib-gateway` y endurecimiento operativo
> **Alcance:** `compose.yaml`, `src/jobs/backup.py`, `.env.example`, `README.md`, `tests/test_backup.py`.
> - Agregar perfil `convert` con `./inbox:/inbox` rw y `./config:/app/config:ro` (sin DBs).
> - Añadir red `egress` (no interna) solo a `ib-gateway`, manteniendo `executor` exclusivamente en `broker_net` (`internal: true`).
> - Incluir `lancedb/` en `backup.py`, unificar `AGE_PUBLIC_KEY` / `BACKUP_ENCRYPTION_KEY` en `.env.example` y exigir `TIMESCALE_PASSWORD` desde `.env` (sin contraseña hardcodeada por defecto en `compose.yaml`).
> - **Aceptación:** `docker compose config` válido; `executor` sigue aislado de internet; backup incluye LanceDB y restauración pasa pruebas en `pytest`.

---

### Bloque 4 — Datos gratuitos multi-fuente, BCRP y salud diaria (**Fase C desde cero**)

#### Prompt 4.1 — Capa multi-proveedor (`yfinance` + `stooq` + BCRP) y `config/mercados.yaml`
> **Alcance:** nuevo `config/mercados.yaml` (mapeando los 12 ETFs de `politica.yaml` + ETFs de `rubros.yaml` con ≥ 2 fuentes y moneda/escala verificadas), nuevo `src/data/providers.py`, nuevo `src/jobs/sync_market_multi.py`, pruebas offline en `tests/test_providers.py`.
> - Verificar el código de serie BCRP vigente para `PEN/USD` interbancario y validar escala (`GBp` vs `USD`) antes de guardar.
> - Implementar validación cruzada entre fuentes: si dos fuentes difieren `> 2%` en el último cierre, emitir advertencia y no sobrescribir.
> - **Aceptación:** `tests/test_providers.py` 100% offline en verde; backfill real opcional sin romper `prices_daily` existente.

#### Prompt 4.2 — Monitor diario de frescura `src/jobs/data_health.py`
> **Alcance:** nuevo `src/jobs/data_health.py`, integración de lectura en `src/jobs/watcher.py`, pruebas offline.
> - Reporta por ticker última fecha, fuente, antigüedad en días hábiles vs `config/decision.yaml` y devuelve código de salida `!= 0` si hay series vencidas.
> - **Aceptación:** pruebas en verde para escenario sano (`exit 0`) y serie vencida (`exit != 0`).

---

### Bloque 5 — Motores nativos PEN, valor de liquidación de cohorte y rigor estadístico (**Fase D + E**)

#### Prompt 5.1 — `simulator.py`, `simulation_lab.py`, `optimizer.py` y `forward_cohort.py` en PEN
> **Alcance:** `src/engine/simulator.py`, `src/engine/simulation_lab.py`, `src/engine/optimizer.py`, `src/engine/forward_cohort.py` (retrocompatible con `cohorte_1500_2026_12`), `eval_sim.sh`.
> - `simulator.py`: `to_base_prices(prices_usd, fx_pen_usd)` (`ffill` sin `bfill`) y `denominate="PEN"` en `simulate_from_market_db` y torneo walk-forward.
> - `simulation_lab.py`: `fx_spread_pct` en entrada y salida, benchmark `80/20` en PEN y `pen_cash_yield_anual` opcional para "no hacer nada".
> - `forward_cohort.py`: agregar campo aditivo `liquidation_value_pen` / `liquidation_return_pen` (aplicando spread FX de salida + comisión de venta) sin alterar `return_pen` a mercado ni las filas guardadas el `2026-12-08`.
> - `optimizer.py`: incluir `fx_spread` en `cost_pct` de compras desde PEN cuando `costo_operacion_incluye_fx` esté activo.
> - **Aceptación:** `forward-report --cohort cohorte_1500_2026_12` sigue funcionando sobre las 24 carteras reales mostrando valor a mercado y valor neto de liquidación en `S/`, y `docker compose build test && docker compose run --rm test` pasa al 100%.

---

## 4. Criterios globales de aceptación (`PLAN_PEN_V2`)

- [x] **C1–C5 cerrados:** `run_paper`, `orchestrator`, `ingest_personal` y `decision_gate` operan en PEN sin dividir PEN entre precios USD ni usar `rate_to_base = 1.0`.
- [x] **Nivel 3 alineado:** `politica.yaml`, `politica_inversion.md` y skills concuerdan en `PEN` tras aprobación de **D1–D5**.
- [x] **Cohorte activa preservada:** `cohorte_1500_2026_12` continúa sus cortes de 30, 60, 90 y 120 días sin pérdida de continuidad y reportando también valor neto de liquidación.
- [x] **Multi-fuente y `data_health` operativos** sin depender únicamente de Yahoo Finance.
- [x] **`docker compose build test && docker compose run --rm test` al 100% en verde**, con `PRAGMA journal_mode=DELETE` en todas las SQLite y sin `.env` modificado.
