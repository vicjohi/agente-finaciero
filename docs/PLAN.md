# Plan Maestro Unificado: `fin-agent` v4.0 (Moneda Base `PEN`, Docker Local → VPS)

*Versión 4.0 · 10 de diciembre de 2026 · Consolida `PLAN.md` (v3.2), `PLAN_PEN.md` (V1), `PLAN_PEN_V2.md` (V2) y `EVALUACION_2026-12-09.md` (Olas 1–5, Nivel 3 D1–D9 y P3) en un único documento maestro alineado con el código vigente del repositorio. No es asesoría financiera ni tributaria.*

---

## 1. Principios rectores y convención `PEN`

### 1.1 Seis invariantes de arquitectura
1. **Python calcula, el LLM explica.** Todo cálculo de pesos, liquidez, costos, métricas (`PyPortfolioOpt`), backtesting (`vectorbt`) y validación (`config/politica.yaml`) vive en funciones deterministas dentro de `src/engine/`.
2. **Tokens mínimos, puerta única al LLM.** Embeddings locales (`BAAI/bge-m3`) con carga diferida (*lazy loading* y `HF_HUB_OFFLINE=1`), consultas SQL sobre vistas `v_*`, modelo ligero para tareas simples y corte por presupuesto mensual (`MONTHLY_TOKEN_BUDGET`). Toda llamada pasa por `src/agent/llm.py` (`ask()`).
3. **La política es código.** `config/politica_inversion.md` guía al modelo en el *system prompt*, `config/politica.yaml` y `config/objetivo.yaml` se validan deterministamente en `src/engine/validator.py`, y el control previo en `src/engine/decision_gate.py` manda sobre la recomendación.
4. **Simular antes de ejecutar.** Ninguna operación llega al bróker sin pasar por simulación pre-orden en `PEN` (`vectorbt` con `shift(1)`, costos y spread FX), `decision_gate.can_execute()` y confirmación humana explícita vía `proposal_hash`.
5. **Mínimo privilegio y aislamiento de secretos.** Cada contenedor monta solo los volúmenes que necesita, corre como `USER app` (UID `10001`), `read_only: true`, `tmpfs: [/tmp]` y `cap_drop: [ALL]`. Los secretos están separados entre `.env`, `.env.llm` y `.env.broker`, y ningún monto personal sale hacia proveedores LLM externos.
6. **Portabilidad Local → VPS.** El mismo `compose.yaml` opera en PC local y migra a VPS Linux 24/7 sin reescribir código.

### 1.2 Qué aporta Docker y qué no
- **Aporta:** entorno reproducible (`torch` CPU-only + `sentence-transformers` + `numpy==1.26.4` + `vectorbt==0.26.2`), aislamiento de privilegios y red (`broker_net` interna), integración segura con `ib-gateway` y pruebas offline repetibles (`docker compose build test && docker compose run --rm test`).
- **No aporta ni autoriza:** no reduce tokens por sí solo ni impide fugas si el prompt expone montos (por eso la redacción en `orchestrator.py`); no se agregan Redis ni servicios administrados de pago. El núcleo transaccional corre en SQLite (`market.db`, `personal.db`, `journal.db`) + LanceDB, y PostgreSQL + TimescaleDB entra únicamente como capa analítica opcional en Docker propio (perfil `analytics`).

### 1.3 Convención única de tipo de cambio (`PEN` como moneda base)
> Todo se **mide, decide y reporta en soles (`PEN`)**. El dólar (`USD`) es únicamente moneda de cotización de los ETFs y se convierte en el borde (`src/engine/fx.py`).

- En `market.db` (`fx_rates`, `base_currency='PEN'`, `quote_currency='USD'`): **`fx_pen_usd` = US$ por 1 S/** (también soporta inversión determinista desde `USD/PEN` sin *look-ahead bias*).
- `precio_pen = precio_usd / fx_pen_usd` · `valor_pen = valor_usd / fx_pen_usd`.
- Comportamiento **fail-closed**: si falta `PEN/USD` o supera `max_antiguedad_dias.fx` de `config/decision.yaml`, `get_usd_per_pen()` y `prices_in_base()` lanzan `FxUnavailableError` / `FxStaleError` (nunca `1.0` ni precios USD sin convertir).

---

## 2. Gobernanza evolutiva y decisiones Nivel 3 vigentes (`D1–D9`)

### 2.1 Matriz de 3 niveles (`config/governance_evolucion.yaml`)
- **Nivel 1 (Autónomo):** sincronización idempotente de `market.db`/TimescaleDB, mapas de calor, registros en `journal.db` (`data_health_log`, `decisions`, `llm_usage`, `simulation_reviews`) y lecciones/hipótesis en LanceDB.
- **Nivel 2 (Propuesta validada por evidencia + tests):** cambios en `config/rubros.yaml`, `.agents/skills/*/SKILL.md` y playbooks sectoriales tras evidencia repetida y con `docker compose build test && docker compose run --rm test` en verde.
- **Nivel 3 (Confirmación humana obligatoria):** modificaciones a `config/politica.yaml`, `config/politica_inversion.md`, `config/objetivo.yaml`, `config/decision.yaml`, `config/contratos.yaml`, `AGENTS.md`, `IBKR_MODE` y cualquier orden real.

### 2.2 Decisiones de Nivel 3 aprobadas y aplicadas (`D1–D9`)
| ID | Decisión aprobada | Implementación vigente |
| --- | --- | --- |
| **D1** | Moneda base `PEN` unificada en política y docs | `config/politica.yaml` (`moneda_base: PEN`) y `config/politica_inversion.md` alineados (`USD` solo como cotización de ETFs). |
| **D2** | Tope de costo incluye spread FX | `costo_operacion_max_pct: 0.0065` (`0.65%` tras D10) y `costo_operacion_incluye_fx: true` en `config/politica.yaml`. |
| **D3** | Fricción en aportes pequeños | `aporte_minimo_pen: 3000` (tras D10); el gate devuelve `NO_ACTUAR` (acumular) si el aporte es menor o el costo con mínimo USD supera el tope. |
| **D4** | Colchón de liquidez (6 meses en PEN) | `liquidez_meses_gasto: 6` y `liquidez.haircut_etf_usd_pct: 0.10` (`IB01` en USD cuenta al `90%`). |
| **D5** | Fuente FX y spread cambiario | Serie BCRP Venta (`PD04638PD`) + `yfinance` en `config/mercados.yaml`; `fx.spread_pct: 0.0035` en `config/politica.yaml`. |
| **D6** | Cartera objetivo explícita y válida | `config/objetivo.yaml` (`VWRA 0.66`, `AGGU 0.20`, `IUIT 0.045`, `DTLA 0.045`, `IGLN 0.05` — ≥ 10% satélites, núcleo ≤ 90%) validado al cargar por `validator.load_target_portfolio()` y compartido por `orchestrator` y `run_paper`. |
| **D7** | Privacidad en LLM externo | `DEFAULT_LLM_PROVIDER = "hybrid"`; si el proveedor es externo, `orchestrator._sanitize_payload_for_external_llm()` redacta saldos/patrimonio/montos y envía solo pesos, meses de liquidez y estado del gate. |
| **D8** | Costos unificados con mínimo por orden | Sección única `costos` en `config/politica.yaml` leída por `optimizer.py`, `simulator.py`, `batch_sweep.py`, `forward_cohort.py`, `simulation_lab.py` y `run_paper.py`. |
| **D9** | Órdenes enteras y concentración | `config/contratos.yaml` para 12 ETFs UCITS (`exchange: SMART`, `primaryExchange: LSEETF`, `allow_fractional: false`, `limit_buffer_pct: 0.005`, órdenes `LMT`), con concentración determinista en `optimizer.py` y efectivo residual (`residual_cash_base`). |
| **D10** | Tarifa real IBKR LSE USD **Tiered** | `costos: {fee_pct: 0.0005, slippage_pct: 0.0005, min_fee_usd: 1.90}` (`$1.70` + tasas de bolsa), `costo_operacion_max_pct: 0.0065` (`0.65%`) y `aporte_minimo_pen: 3000` en `config/politica.yaml`. |

> **Nota tributaria:** los ETFs domiciliados en EE. UU. usados en el laboratorio sectorial (`config/rubros.yaml`) tienen tratamiento fiscal y retención de dividendos distintos a los UCITS domiciliados en Irlanda (`config/politica.yaml`). Verificar con contador antes de promover cualquier ETF de investigación a la política.

---

## 3. Arquitectura Docker, aislamiento de secretos y bases de datos

### 3.1 Servicios y perfiles (`compose.yaml`)
Todos los servicios operativos heredan `&base` (`read_only: true`, `tmpfs: [/tmp]`, `cap_drop: [ALL]`, `security_opt: ['no-new-privileges:true']`, `HF_HUB_OFFLINE: '1'`):

| Servicio | Perfil | Comando / Imagen fijada | Acceso a datos y red |
| --- | --- | --- | --- |
| `test` | `test` | `python -m pytest -q -o cache_dir=/tmp/.pytest_cache` | Sin `env_file`, sin volúmenes persistentes |
| `fetch-models` | `setup` | `python -m src.jobs.fetch_models` (`HF_HUB_OFFLINE: '0'`) | `hf_cache:/hf` |
| `sync` | `sync` | `python -m src.jobs.sync_market_multi --period 5d` | `market_data:/data/market`, `./config:/app/config:ro` |
| `convert` | `convert` | `python -m src.jobs.convert_bank_csv` | `./inbox:/inbox`, `./config:/app/config:ro` (sin DBs) |
| `ingest` | `ingest` | `python -m src.jobs.ingest_personal` | `personal_data`, `market_data:ro`, `agent_state`, `hf_cache:ro`, `./inbox:ro`, `./config:ro` |
| `agent` | `agent` | `python -m src.agent.main` | `.env` + `.env.llm`; `market_data:ro`, `personal_data:ro`, `agent_state`, `hf_cache:ro`, `./config:ro` |
| `simulator` | `sim` | `python -m src.engine.simulator` | `market_data:ro`, `personal_data:ro`, `agent_state:ro`, `./config:ro` |
| `backup` | `backup` | `python -m src.jobs.backup` | `market_data:ro`, `personal_data:ro`, `agent_state:ro`, `./backups:/backups` |
| `executor` | `broker` | `python -m src.jobs.run_paper` | `.env` + `.env.broker`; `market_data:ro`, `personal_data:ro`, `agent_state`, red interna `broker_net` |
| `ib-gateway` | `broker` | `ghcr.io/gnzsnz/ib-gateway:10.50.1k` (`TRADING_MODE: paper`, `READ_ONLY_API: "no"`) | `.env.broker` (`TWS_USERID`, `TWS_PASSWORD`); redes `broker_net` + `egress` (`expose: 4004`), sin SQLite |
| `timescaledb` | `analytics` | `timescale/timescaledb:2.17.2-pg16` (`127.0.0.1:5432`) | Exige `TIMESCALE_PASSWORD`; `timescale_data` + `./sql/timescaledb/init.sql:ro` |
| `analytics-sync` | `analytics` | `python -m src.jobs.sync_timescale` | `market_data:ro`, `./config:ro`, depende de `timescaledb` healthy (`personal.db` nunca replicada) |
| `ollama` | `local-llm` | `ollama/ollama:0.5.4` (`127.0.0.1:11434`) | Volumen `ollama:/root/.ollama` |
| `watcher` | `always-on` | `python -m src.jobs.watcher` | `market_data:ro`, `personal_data:ro`, `./config:ro` |

### 3.2 Aislamiento de variables de entorno y respaldos
- **`.env`** ([`.env.example`](../.env.example)): configuración común sin secretos de LLM ni bróker (`LLM_PROVIDER=hybrid`, `OLLAMA_TIMEOUT_SECONDS`, `MONTHLY_TOKEN_BUDGET`, `AGE_PUBLIC_KEY`, `TZ=America/Lima`, `TIMESCALE_PASSWORD`).
- **`.env.llm`** ([`.env.llm.example`](../.env.llm.example)): `GEMINI_API_KEY` montado **solo** en `agent`.
- **`.env.broker`** ([`.env.broker.example`](../.env.broker.example)): `TWS_USERID`, `TWS_PASSWORD`, `TRADING_MODE=paper`, `IBKR_MODE=paper` montado **solo** en `ib-gateway` y `executor` (`compose.yaml` no define `TWS_USERID`/`TWS_PASSWORD` en `environment` para no sobrescribir `.env.broker` desde `.env`).
- **SQLite compatible con `:ro`:** `PRAGMA journal_mode=DELETE;` obligatorio en `market.db`, `personal.db` y `journal.db`.
- **Respaldos (`src/jobs/backup.py`):** SQLite Backup API (`market.db`, `personal.db`, `journal.db`) + LanceDB cifrados con `age` (`pyrage`), retención `--keep 14` y verificación `--verify-restore` pasando `AGE_SECRET_KEY` únicamente en memoria/sesión (`-e AGE_SECRET_KEY`).

---

## 4. Estructura vigente del repositorio

```text
fin-agent/
├── AGENTS.md / README.md / Dockerfile / compose.yaml / requirements.txt
├── .env.example / .env.llm.example / .env.broker.example
├── docs/PLAN.md                         # Único plan maestro vigente (v4.0)
├── config/
│   ├── politica.yaml / politica_inversion.md / objetivo.yaml / contratos.yaml
│   ├── decision.yaml / mercados.yaml / categorias_bancos.yaml
│   └── rubros.yaml / governance_evolucion.yaml
├── sql/timescaledb/init.sql             # Hipertablas + cagg_sector_daily + política 1d
├── src/
│   ├── data/     (providers.py)
│   ├── db/       (schema.py, journal.py, rag.py, timescale.py)
│   ├── engine/   (fx.py, validator.py, optimizer.py, decision_gate.py,
│   │              simulator.py, simulation_lab.py, batch_sweep.py, forward_cohort.py)
│   ├── broker/   (ibkr_client.py, paper_executor.py)
│   ├── agent/    (llm.py, orchestrator.py, hybrid_review.py, main.py)
│   └── jobs/     (ask_agent.py, backup.py, convert_bank_csv.py, data_health.py,
│                  fetch_models.py, ingest_docs.py, ingest_personal.py, ping.py,
│                  refresh_fx.py, review_hypothesis.py, run_paper.py,
│                  sector_heatmap.py, sim_lab.py, sync_exogenous.py,
│                  sync_market.py, sync_market_multi.py, sync_timescale.py,
│                  watcher.py)
└── tests/        (135 pruebas offline + fixtures sintéticas + validación compose/skills)
```

---

## 5. Estado consolidado por fases y hoja de ruta

### 5.1 Lo ya completado y verificado
- **Fases 0, 1, 2 y 3 — Completadas:** Docker hardened (`app` UID `10001`, `torch` CPU), `BAAI/bge-m3` offline en LanceDB, puerta única `llm.ask()`, SQLite `DELETE` + vistas `v_*`, `tx_hash` idempotente, `validator.py`, `optimizer.py`, `simulator.py`, `decision_gate.py` (`proposal_hash` + `can_execute`), `backup.py` (`--keep 14` y `--verify-restore` probado en vivo).
- **Fase 8 (Capa analítica y agente híbrido) — Completada y verificada en vivo:** PostgreSQL + TimescaleDB (`sector_prices`, `exogenous_series`, `crowd_sentiment`, `cagg_sector_daily`, política diaria en `timescaledb_information.jobs`), `sector_heatmap` 30d/90d, `hybrid_review.py` y `config/governance_evolucion.yaml`.
- **Migración `PEN` + Auditoría de cierre (Bloques 1–5 + Olas 1–5 + P3) — Completada y verificada en vivo:**
  - `src/engine/fx.py` *fail-closed* sin *look-ahead*, `refresh_fx.py` + valoración *mark-to-market* en `personal.db`.
  - `config/objetivo.yaml` y costos unificados (`costos` + `aporte_minimo_pen`) compartidos con paridad entre `orchestrator.py` y `run_paper.py`.
  - `config/contratos.yaml` (acciones enteras, `LSEETF`, órdenes `LMT`), Sharpe a 252 días en `vectorbt`, simulación pre-orden en `PEN` con spread FX.
  - Proveedores múltiples (`yfinance`, `eodhd`, `twelvedata`, BCRP venta `PD04638PD`), `data_health.py` (`America/Lima`, 34 ETFs), `fetched_at`, filtro de barra intradía, marca `SIN_CONTRASTE`, auto-resync si cambia ratio `adj_close/close`, mediana excluyendo mes parcial en `v_liquidez_meses`, y preservación de `cohorte_1500_2026_12`.
- **Cierre Fase 4 y Fase 5 (código implementado) — Verificado:** `src/agent/main.py` (REPL interactivo), `src/jobs/watcher.py` (`:ro`, <150 MB RAM, alertas Telegram sin montos), bloqueo anti-duplicados por `proposal_hash`, `qualifyContracts()` + `--check-contracts`, y privacidad RAG (`inbox/` excluido de LLM externo).

### 5.2 Lo pendiente (operación continua, Fases 6 y 7)

#### A. Operación continua local (Fase 5 operativa)
1. **Rutina operativa local y metas activas:**
   - Activar `docker compose --profile always-on up -d watcher` (o usar `./scripts/daily_ops.sh`, que ejecuta `sync_market_multi --period 5d` → `data_health --include-research` → `watcher --once --include-research --notify-telegram`) tras el cierre de bolsas (`18:30 America/Lima`).
   - En este host WSL2 (sin daemon `cron` activo), programar vía `./scripts/install_windows_tasks.ps1` (crea `FinAgent-DailyOps` L–V `18:30` y `FinAgent-WeeklyOps` sábados `10:00` llamando a `./scripts/run_scheduled_ops.sh`), con `StartWhenAvailable` para recuperar corridas perdidas tras apagar la PC, `flock`, espera a Docker Desktop y control diario de cuota EODHD (`--skip-sync` si ya sincronizó hoy). Logs y marcas en `~/.local/state/fin-agent/logs/`. Más `ingest_personal` cuando haya nuevos CSV en `inbox/` y `--verify-restore` mensual. En el VPS de Fase 7, migrar el disparo a `cron` o `systemd timers`.
   - **Prioridad financiera actual del gate:** reponer el colchón de liquidez (actualmente `~2.5–2.9` meses frente a los `6` meses obligatorios que hoy activan `REPONER_LIQUIDEZ`) y monitorear la cohorte `cohorte_1500_2026_12` en sus cortes de 30, 60, 90 y 120 días.

#### B. Fase 6: Validación en *Paper Trading* y *Shadow Mode* (Meses 4–7)
1. **[Verificado]** `.env.broker` configurado con credenciales paper (`TWS_USERID`, `TWS_PASSWORD`, `TRADING_MODE=paper`, `IBKR_MODE=paper`) y login validado en `ib-gateway:10.50.1k` (`docker compose --profile broker up -d ib-gateway`).
2. **[Verificado]** Validada en cuenta **paper** la resolución de los 12 contratos UCITS de `config/contratos.yaml` (`SMART` + `primaryExchange: LSEETF`, con `conId` verificados mediante `--check-contracts`). Pendiente validar órdenes `LMT` enteras al ejecutar `--execute --confirm-hash`.
3. Ejecutar el flujo completo durante 3 meses en *Shadow Mode*: **`watcher` → `agent` → `simulator.py` → confirmación humana (`--execute --confirm-hash <HASH>`) → orden paper en IBKR**.
4. Auditar al cierre del trimestre tarifas reales del bróker, spread FX real, desviación de pesos y consumo mensual de tokens.

#### C. Fase 7: Migración a VPS 24/7 (tras validar Fase 6)
1. Aprovisionar VPS Linux (4–8 GB RAM), instalar Docker, habilitar `ufw` cerrando puertos entrantes públicos, deshabilitar acceso SSH por contraseña y conectar vía **Tailscale** (cero exposición pública; cualquier UI futura solo en `127.0.0.1`).
2. Restaurar en los volúmenes del VPS el último respaldo cifrado `.tar.gz.age` verificado.
3. Activar operación continua (`docker compose --profile always-on --profile broker up -d`) y programar `sync_market_multi`, `data_health`, `analytics-sync` y `backup --keep 14` en `cron` o `systemd timers`.

---

## 6. Riesgos, hallazgos operativos y criterios globales

| Riesgo / Hallazgo operativo | Mitigación vigente |
| --- | --- |
| Ejecución accidental con dinero real | `agent` sin red `broker_net`; `ibkr_client.py` exige `TRADING_MODE=paper` y bloquea puertos `4001`/`7496`; `run_paper` exige `--execute --confirm-hash` y `decision_gate.can_execute()`. |
| Fuga de datos sensibles a LLM / Timescale | `orchestrator` redacta montos personales para proveedores externos; `.env.llm` aislado en `agent`; `personal.db` nunca se replica a TimescaleDB. |
| Inferencia CPU de `qwen2.5:7b` supera 120s/300s en prompts largos con RAG | En máquina sin GPU, fijar `OLLAMA_MODEL=qwen2.5:3b` (`~1m35s` verificado en vivo) para uso local fluido o usar `gemini` (con estado redactado) para síntesis largas. |
| Cobertura parcial en proveedor gratuito secundario (`stooq`) | Validado `yfinance` + BCRP Venta `PD04638PD` con `data_health` al 100% en 34 ETFs + `PEN/USD`. |
| Edición de código sin reconstruir imagen `test` | `Dockerfile` copia `config/`, `sql/`, `src/` y `tests/` dentro de `fin-agent:local`: ejecutar siempre `docker compose build test && docker compose run --rm test`. |
| Pasar `AGE_SECRET_KEY` en `backup --verify-restore` | Usar `docker compose --profile backup run --rm -e AGE_SECRET_KEY backup ...` para inyectar la variable en el contenedor sin guardarla en `.env`. |

### Criterios de aceptación globales
- [x] Conversión, valoración *mark-to-market*, gate FX por par y simuladores operando nativamente en `PEN` (*fail-closed*).
- [x] Políticas y skills (`politica.yaml`, `politica_inversion.md`, `objetivo.yaml`, `contratos.yaml`, `decision.yaml`) alineadas tras aprobar **D1–D10**.
- [x] Aislamiento de credenciales (`.env`, `.env.llm`, `.env.broker`), respaldo cifrado con `--verify-restore` verificado en vivo y TimescaleDB (`cagg_sector_daily`) operativo en vivo.
- [x] `src/jobs/watcher.py` y `src/agent/main.py` implementados y probados en Docker.
- [x] Suite automatizada al 100% en verde (`docker compose build test && docker compose run --rm test`).
- [ ] 3 meses validados en IBKR *Paper Trading* (`--execute --confirm-hash`) con costos y spreads auditados.
- [ ] Operación continua 24/7 en VPS tras restauración verificada y acceso exclusivo vía Tailscale.

---

## 7. Comandos operativos de referencia (Docker)

```bash
# Pruebas obligatorias tras cada cambio de código
docker compose build test
docker compose run --rm test
docker compose run --rm -v "$(pwd)/compose.yaml:/app/compose.yaml:ro" -v "$(pwd)/.agents:/app/.agents:ro" test pytest -q

# Datos de mercado, salud y capa analítica
docker compose --profile sync run --rm sync python -m src.jobs.sync_market_multi --period 5d
docker compose --profile agent run --rm --no-deps agent python -m src.jobs.data_health --include-research --journal-db /data/state/journal.db
docker compose --profile analytics up -d --wait timescaledb
docker compose --profile analytics run --rm analytics-sync python -m src.jobs.sync_timescale --compute-crowd
docker compose --profile analytics run --rm analytics-sync python -m src.jobs.sector_heatmap --source timescaledb

# Extractos, RAG, consulta, simulación y Paper Trading (--dry-run por defecto)
docker compose --profile ingest run --rm ingest python -m src.jobs.ingest_personal --dry-run
docker compose --profile ingest run --rm ingest python -m src.jobs.ingest_docs
docker compose --profile agent run --rm agent python -m src.jobs.ask_agent "¿Cómo está mi liquidez y qué debo hacer?"
docker compose --profile sim run --rm simulator
docker compose --profile broker run --rm executor python -m src.jobs.run_paper --check-contracts
docker compose --profile broker run --rm executor python -m src.jobs.run_paper --contribution 3000

# Rutinas reproducibles de Fase 5 (diaria, semanal y wrapper resiliente / Task Scheduler)
./scripts/daily_ops.sh
./scripts/weekly_ops.sh
./scripts/run_scheduled_ops.sh daily --dry-run
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/install_windows_tasks.ps1          # instalar/actualizar tareas Windows
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/install_windows_tasks.ps1 -Uninstall # desinstalar tareas Windows

# Respaldo cifrado y verificación de restauración (sin guardar AGE_SECRET_KEY en .env)
docker compose --profile backup run --rm backup python -m src.jobs.backup --keep 14
docker compose --profile backup run --rm -e AGE_SECRET_KEY backup python -m src.jobs.backup --verify-restore /backups/<ARCHIVO>.tar.gz.age
```
