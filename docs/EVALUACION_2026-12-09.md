# Evaluación de `PLAN_PEN_V2.md` y del proyecto (9-dic-2026)

Base de análisis: el código y los documentos del repositorio tal como los subiste. No ejecuté tu suite Docker; todo lo marcado **(verificar)** es una sospecha fundada, no una prueba.

## 0. Correcciones a mis respuestas anteriores

Me equivoqué en varios puntos y conviene que los descartes:

1. `docs/PLAN_PEN_V2.md` **sí existe** en el repo (estaba entre los documentos). Dije que no lo encontré porque solo busqué en el sistema de archivos del sandbox.
2. Mi "plan" de PEN reprodujo casi literalmente tu `docs/PLAN_PEN.md` y lo presenté como nuevo.
3. Varios "hallazgos" ya estaban **corregidos** en tu código: `refresh_fx.py` y valoración a mercado, `prices_in_base`, FX por par en el gate, hash con número de ocurrencia, `--opening-balance`, tipos `transfer_in/out`, servicio `convert`, red `egress` de `ib-gateway`, curva en PEN y sin `bfill` en `batch_sweep`, `providers.py`, `mercados.yaml`, `sync_market_multi.py` y `data_health.py`.
4. Los archivos que yo había generado (`providers.py`, `mercados.yaml`, `sync_market_multi.py`, planes) duplicaban o pisaban los tuyos: **no los uses** (ya los eliminé de mi carpeta de salida). Solo queda `src/engine/fx.py` + `tests/test_fx.py`, opcionales (ver P2-1).

## 1. Estado real de `PLAN_PEN_V2` (ítem por ítem)

| Ítem V2 | Estado | Evidencia / brecha |
| --- | --- | --- |
| 1.1 `fx_reference` + mark-to-market | **Hecho** | `refresh_fx.py`; `ingest` monta `market_data:ro`; `ingest_personal` lo invoca. Brecha: no valida antigüedad del FX que escribe. |
| 1.2 Precios en moneda base y FX sellado | **Parcial** | `prices_in_base`, columnas `amount_usd`/`fx_pen_usd`. **Brecha P0-2** (fallback sin convertir). |
| 1.3 Gate FX por par, transferencias, hash, saldo inicial | **Hecho** | `min()` de fechas por par, `transferencia_interna`, ocurrencia `#n`, `opening_balance`. Brecha: salto diario revisa toda la historia (P1-3); mediana de gasto incluye el mes parcial (P3). |
| 1.4 Barrido en PEN | **Hecho** | `curve_pen`, `ffill` sin `bfill`. |
| 2.1 Nivel 3 (D1–D5) | **Hecho en texto** | `politica.yaml` y `politica_inversion.md` alineados a PEN. **Brecha:** `aporte_minimo_pen` no se aplica en ningún código (P1-1). |
| 3.1 Infra (convert, egress, backup+LanceDB) | **Parcial** | Falta: contraseña TimescaleDB obligatoria, retención de respaldos, imágenes fijadas (P2). |
| 4.1 Multi-fuente + BCRP | **Hecho** | Brecha: avisos solo a consola; serie BCRP por verificar (P2). |
| 4.2 `data_health` | **Hecho** | Brecha: solo los 12 ETFs de política, fecha local del contenedor. |
| 5.1 Motores en PEN y liquidación | **Mayormente hecho** | `to_base_prices`, `denominate`, spread FX en `simulation_lab`, `liquidation_value_pen`. Brecha: la simulación pre-orden sigue en USD y el torneo no carga spread FX. |

Las casillas "[x]" de los criterios globales de V2 están **sobreestimadas**: C1 no está cerrado mientras exista P0-2, y "Nivel 3 alineado" no incluye la regla de ticket mínimo.

## 2. Hallazgos nuevos, priorizados

### P0 — Bloquean o falsean decisiones

**P0-1. El objetivo por defecto es inválido para tu propio validador, y los objetivos salen de la cartera actual.**
- `validate_portfolio` exige núcleo ≤ 90 %. `VWRA` y `AGGU` son ambos `nucleo`, así que el benchmark 80/20 da núcleo = 100 % → `NUCLEO_ABOVE_MAX` → plan rechazado → gate `BLOQUEADO`. La política obliga a **≥ 10 % de satélites** (≥ 2 activos de 5 %).
- `orchestrator._default_target_weights` devuelve 80/20 (inválido) o, con otros tickers, los pesos actuales; `run_paper` usa siempre los pesos actuales. Con objetivo = presente, la desviación es 0 y nunca se rebalancea; además ambos caminos dan planes y hashes distintos.
- **Arreglo:** `config/objetivo.yaml` explícito (Nivel 3) leído por ambos; falla cerrado si falta; validación de que el objetivo cumple `politica.yaml`. Punto de partida que ya aparece en tu README: `VWRA 66 %, AGGU 20 %, IUIT 4.5 %, DTLA 4.5 %, IGLN 5 %`.
- **Pruebas:** objetivo 80/20 sin satélites → rechazado al cargar; orchestrator y run_paper producen el mismo plan y el mismo `proposal_hash`.

**P0-2. Si falta el FX, se opera con precios sin convertir.** En `run_paper_cycle`, si `base_ccy == "PEN"` y no hay FX, hace `prices_by_ticker = raw_prices` (USD), es decir, reaparece la cantidad ×3.7 errónea. En `orchestrator` el mapa queda `None` y el hash se calcula con cantidad 0.
- **Arreglo:** lanzar error (falla cerrado). `fx.get_usd_per_pen` (mi `fx.py`) lo hace y además corrige P2-1.
- **Prueba:** sin fila PEN/USD → excepción; nunca hash ni cantidad.

**P0-3. Credenciales a todos los contenedores.** `x-base` aplica `env_file: .env` a `agent`, `simulator`, `ingest`, `test`, `backup`, etc. Si `.env` tiene `IBKR_USER/PASS` o `GEMINI_API_KEY`, el `agent` (que procesa documentos del RAG) y `test` las reciben, contra el principio 5 del plan y contra "pruebas sin claves reales".
- **Arreglo:** `.env` solo con lo común; `.env.llm` (Gemini) para `agent`/`ingest`/hipótesis; `.env.broker` solo para `ib-gateway` y `executor`; `test` sin `env_file`.

**P0-4. Datos personales hacia Gemini por defecto.** `answer_question` envía `personal_state` (montos, patrimonio, liquidez) a `llm.ask`, y sin `LLM_PROVIDER` el proveedor es `gemini`. Contradice las reglas de `hybrid-knowledge-curator` y `token-budget-guard`.
- **Arreglo:** si el proveedor es externo, enviar solo porcentajes y rangos; consultas con montos → `provider="ollama"`. Definir `LLM_PROVIDER=hybrid` en `.env.example`.
- **Prueba:** con cliente simulado, el prompt externo no contiene saldos ni `patrimonio_total_base`.

### P1 — Distorsionan costos y realismo

**P1-1. Costos inconsistentes entre componentes.** El optimizer, usado por `run_paper` y el orquestador, calcula `comisión 0.1 % + FX 0.35 %` = 0.45 % sin slippage ni mínimo por orden. El barrido y las cohortes usan slippage 0.05 % y mínimo US$1. Para S/ 1,500 (≈ US$405) en 1 ETF el costo con mínimo es ≈ 0.60 %: el gate dice "PROPONER" y tu propio backtest lo consideraría fuera de tope. Además `aporte_minimo_pen: 2500` figura en política y skill, pero **ningún código lo aplica**.
- **Arreglo:** sección única `costos` en `politica.yaml` (`fee_pct`, `slippage_pct`, `min_fee_usd`) leída por optimizer, sweep, cohortes, `sim_lab` y `run_paper`; el gate devuelve `NO_ACTUAR` (acumular) si el aporte < `aporte_minimo_pen` o el costo con mínimo supera el tope.
- **Pruebas:** S/ 1,500 en 1 ETF → costo ≥ 0.60 % → `NO_ACTUAR`; S/ 2,500 → pasa.
- **Consecuencia de P0-1:** con ≥ 3 ETFs obligatorios, cada orden pagaría su mínimo. Conviene comprar núcleo en cada aporte y rotar un satélite por trimestre (la banda ±5 % absoluta lo tolera).

**P1-2. Acciones fraccionarias.** `_compute_order_quantity` redondea a 4 decimales y `forward_cohort`/`batch_sweep` asumen fracciones. Los ETFs UCITS de Londres normalmente se negocian en acciones enteras **(verificar con IBKR)**, lo que deja efectivo residual que hoy nadie contabiliza, importante con S/ 1,500.
- **Arreglo:** redondeo a enteros con el remanente como caja en plan, cohortes y barrido; `contratos.yaml` con `primaryExchange` (p. ej. `LSEETF`), moneda y paso mínimo, y `Stock(..., primaryExchange=...)` en `ibkr_client`. Preferir órdenes límite con tope sobre el último cierre y esperar el estado de la orden tras `placeOrder`.

**P1-3. El control de saltos revisa toda la historia.** `validate_market_data_quality` recorre cada precio histórico: un solo error antiguo (o un cambio de fuente) >35 % bloquea el gate para siempre.
- **Arreglo:** ventana de 90–120 días y lista de excepciones auditada.

**P1-4. Anualización de Sharpe (verificar).** `Portfolio.from_orders(freq="1D")` sobre índice de días hábiles, con `year_freq` por defecto de vectorbt (365 días), inflaría el Sharpe ≈ 20 % frente al Sortino propio que usa 252. Fija `year_freq="252 days"`.

### P2 — Robustez y operación

1. **`simulation_lab._get_fx_pen_usd`:** su respaldo `("1=1","ASC")` devuelve la tasa **más antigua** de toda la serie aunque sea posterior a la fecha pedida (look-ahead) y no valida antigüedad. Reemplázala por `fx.get_usd_per_pen` (`src/engine/fx.py`, ya probada: sin look-ahead, falla si falta o está vencida).
2. **Simulación pre-orden en USD:** `orchestrator` y `run_paper` llaman `simulate_from_market_db` sin `denominate="PEN"` ni spread FX; el torneo tampoco suma spread como costo.
3. **TimescaleDB:** contraseña por defecto `changeme_local_only` en `compose.yaml` y `timescale.py`; `ensure_timescale_schema` ejecuta todo el SQL en una transacción, y `CREATE MATERIALIZED VIEW ... timescaledb.continuous` no puede ir dentro de una **(verificar)**; `cagg_sector_daily` no tiene política de refresco y quedará vacía; imágenes `latest-pg16`, `:stable` y `ollama` sin fijar.
4. **Persistir salud de datos:** avisos de `sync_market_multi`, divergencias omitidas y fallos de proveedor van solo a consola. Una divergencia > 2 % deja el ticker sin actualizar silenciosamente. Tabla `data_health_log` en `journal.db` y que `data_health` cubra los tickers de `rubros.yaml` y use zona `America/Lima`.
5. **Fuente BCRP:** confirma que `PD04637PD` es la serie que quieres. Mi recuerdo es que 04637 es compra y 04638 venta, y para comprar dólares pagas la venta **(verificar en el sitio del BCRP)**.
6. **Respaldos:** sin retención ni prueba de restauración automatizada; unifica nombres de clave en `.env.example` (no lo vi).
7. **Backfill:** el valor por defecto `--period 1mo` no alcanza para walk-forward (≥168 barras) ni ventanas de 90–120 días; haz un backfill `max` único.
8. **Documentación:** `docs/PLAN_PEN.md` (V1) convive con V2; marca V1 como histórico y enlaza V2 desde el README.

### P3 — Menores
- `v_liquidez_meses` toma los 6 últimos meses incluyendo el mes en curso (parcial); exclúyelo.
- `forward_cohort.evaluate` usa `ffill().bfill()` dentro de la ventana; el `bfill` solo debería aplicar a la entrada y ya se rellena con el precio de entrada.
- La cohorte entra al cierre del mismo día (no ejecutable); documentarlo como optimista.
- Ventanas del barrido muy solapadas: reporta `n_windows` efectivo y marca rankings como exploratorios.
- Los ETFs de EE. UU. del laboratorio tienen implicaciones tributarias distintas a las UCITS; verifícalas con tu contador antes de promover alguno a la política.

## 3. Lo que está bien
Principio "Python calcula", puerta única al LLM con presupuesto, `proposal_hash` con confirmación, `journal_mode=DELETE`, mínimo privilegio (`read_only`, `cap_drop`, usuario 10001), aislamiento de `executor` en red interna, point-in-time en datos y cohortes, ingestas idempotentes y la gobernanza en 3 niveles. La base es sólida: lo que falta es sobre todo cerrar P0.

## 4. Plan de cierre

| Ola | Contenido | Esfuerzo | Nivel |
| --- | --- | --- | --- |
| 1 | P0-2 (fail-closed FX), P0-3 (env por servicio), P0-4 (privacidad LLM) | M | código/compose |
| 2 | P0-1 (`objetivo.yaml`, un solo plan y hash) | M | **Nivel 3** (objetivo) |
| 3 | P1-1 (costos unificados + `aporte_minimo_pen` en gate), P1-3 | M | **Nivel 3** (`politica.yaml`, `decision.yaml`) |
| 4 | P1-2 (acciones enteras, contratos IBKR, órdenes límite) y P1-4 | L | código |
| 5 | P2 (TimescaleDB, `data_health_log`, respaldos, simulación pre-orden en PEN) | L | código |

No habilites `--execute` en paper hasta cerrar las olas 1–3.

## 5. Decisiones tuyas
- **D6:** aprobar el objetivo (por ejemplo el de tu README) con ≥ 10 % de satélites.
- **D8:** valores de `costos` (`fee_pct`, `slippage_pct`, `min_fee_usd`) según la tarifa real de tu bróker, que debes confirmar.
- **D9:** política de aportes: acumular hasta `aporte_minimo_pen` y rotar satélites por trimestre.
- **D7:** privacidad del LLM (recomendación: montos solo a Ollama).

## 6. Límites de este análisis
No vi `src/agent/main.py`, `watcher.py`, `.env.example`, `.dockerignore` ni `tests/`. No corrí pruebas ni verifiqué límites actuales de Yahoo, Stooq o BCRP, ni las reglas de IBKR para acciones enteras en Londres. Nada de esto es asesoría financiera ni tributaria.
