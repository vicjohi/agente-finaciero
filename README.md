# fin-agent — Guía operativa para agentes

Sistema personal de análisis financiero, simulación determinista, RAG local y *Paper Trading* en contenedores Docker (`Local → VPS`).

> **Lectura obligatoria antes de tocar código:**
> 1. `AGENTS.md` (reglas duras del proyecto)
> 2. [`docs/PLAN.md`](docs/PLAN.md) (plan maestro unificado: arquitectura, migración a `PEN`, gobernanza D1–D9 y hoja de ruta Fases 5–7)
> 3. `.agents/skills/*/SKILL.md` (guardrails por dominio; para recomendar u operar, empieza por `decision-protocol`)
> 4. `config/politica.yaml`, `config/politica_inversion.md`, `config/objetivo.yaml` y `config/contratos.yaml` (política financiera vigente)

---

## 1. Invariantes no negociables

1. **Python calcula, el LLM explica:** todo cálculo de pesos, desviaciones, liquidez, comisiones, métricas (`PyPortfolioOpt`), backtesting (`vectorbt`) y validaciones (`config/politica.yaml`) vive en funciones deterministas dentro de `src/engine/`. Nunca delegar aritmética al LLM.
2. **Puerta única al LLM (`src/agent/llm.py`):** prohibido importar `google.genai` o llamar a APIs de LLM fuera de `src/agent/llm.py` (`ask()`). Toda llamada externa verifica `MONTHLY_TOKEN_BUDGET`, reintenta únicamente `429`/`503` (2s, 4s, 8s) y registra consumo en `llm_usage` (`journal.db`) solo al tener éxito; los modelos locales `ollama:*` quedan registrados en `llm_usage` sin consumir presupuesto externo.
3. **Solo Docker, sin instalar en el host:** nunca ejecutar `pip install`, `venv` ni `pytest` en el host. Construir y probar siempre dentro de Docker con `torch` solo CPU (`--extra-index-url https://download.pytorch.org/whl/cpu` en línea 1 de `requirements.txt`).
4. **Mínimo privilegio y solo lectura:** los contenedores corren con `USER app` (UID `10001`), `read_only: true`, `tmpfs: [/tmp]` y `cap_drop: [ALL]`. Cualquier caché temporal (`NUMBA_CACHE_DIR`, `yfinance`, archivos temporales de `backup.py`) debe vivir en `/tmp`.
5. **SQLite compatible con `:ro`:** usar `PRAGMA journal_mode=DELETE;` (nunca `WAL`) en `market.db`, `personal.db` y `journal.db`, y abrir lecturas con `connect_sqlite(..., read_only=True)` (`mode=ro`).
6. **Paper Trading bloqueado contra dinero real:** `src/broker/ibkr_client.py` exige `TRADING_MODE=paper` (o `IBKR_MODE=paper`) y bloquea puertos de producción (`4001`, `7496`) con `LiveTradingBlockedError`. `paper_executor.py` y `run_paper.py` operan en `--dry-run` por defecto, exigen `decision_gate.can_execute()` (simulación pre-orden + `proposal_hash` confirmado) y solo `executor` (perfil `broker` en `broker_net`) tiene acceso de red a `ib-gateway`.
7. **Secretos y datos reales intocables:** nunca leer, escribir ni modificar `.env`, `.env.llm` ni `.env.broker`. Trabajar únicamente con `.env.example`, `.env.llm.example` (para `agent`), `.env.broker.example` (para `ib-gateway`/`executor`) y datos sintéticos en `tests/fixtures/`. `test` no monta ningún `env_file`.
8. **ETFs US del laboratorio vs UCITS:** los ETFs domiciliados en EE. UU. usados en el laboratorio (`config/rubros.yaml`) tienen retención de dividendos e implicaciones tributarias distintas a los UCITS de Irlanda; verificar con contador antes de promover alguno a `config/politica.yaml`.
8. **Sin servicios fuera del plan:** prohibido agregar Redis, servicios administrados de pago o librerías no contempladas en `docs/PLAN.md`. PostgreSQL + TimescaleDB corre solo en Docker propio (perfil `analytics`), sin datos de `personal.db`.

---

## 2. Skills disponibles (`.agents/skills/`)

Lee el `SKILL.md` correspondiente antes de modificar su área:

| Skill | Ruta | Cuándo aplicarlo |
| --- | --- | --- |
| `decision-protocol` | `.agents/skills/decision-protocol/SKILL.md` | Antes de recomendar, rebalancear, aportar o enviar órdenes paper |
| `data-quality-gate` | `.agents/skills/data-quality-gate/SKILL.md` | Frescura, completitud y coherencia de datos antes de analizar o simular |
| `docker-test-runner` | `.agents/skills/docker-test-runner/SKILL.md` | Builds, pruebas `pytest`, verificación `torch` CPU y usuario `10001` |
| `financial-policy-validator` | `.agents/skills/financial-policy-validator/SKILL.md` | Cálculos en `src/engine/`, rebalanceos, costos y reglas de `config/politica.yaml` |
| `sqlite-ro-auditor` | `.agents/skills/sqlite-ro-auditor/SKILL.md` | Esquemas SQLite, vistas `v_*`, `:ro`, `journal_mode=DELETE` e idempotencia |
| `token-budget-guard` | `.agents/skills/token-budget-guard/SKILL.md` | Llamadas en `src/agent/llm.py`, `MONTHLY_TOKEN_BUDGET`, `HF_HUB_OFFLINE=1` y *lazy loading* |
| `backtest-paper-guard` | `.agents/skills/backtest-paper-guard/SKILL.md` | Simulaciones `vectorbt` sin *look-ahead bias* y ejecución segura en Paper Trading |
| `hybrid-knowledge-curator` | `.agents/skills/hybrid-knowledge-curator/SKILL.md` | Hipótesis con Ollama, crítica con Gemini (`hipotesis_revisada`) y memoria en RAG |
| `timescaledb-analytics-architect` | `.agents/skills/timescaledb-analytics-architect/SKILL.md` | Capa analítica TimescaleDB, mapas de calor y cruces multi-fuente |
| `skill-and-config-evolution` | `.agents/skills/skill-and-config-evolution/SKILL.md` | Gobernanza en 3 niveles (`config/governance_evolucion.yaml`) para evolucionar rubros y playbooks |

---

## 3. Mapa del repositorio

| Ruta | Responsabilidad |
| --- | --- |
| `config/politica.yaml` | Fuente máquina de límites en `PEN` (`moneda_base`, `benchmark_retorno`, `bloques`, `banda_rebalanceo`, `liquidez_meses_gasto`, `liquidez.haircut_etf_usd_pct`, `costo_operacion_max_pct`, `costo_operacion_incluye_fx`, `aporte_minimo_pen`, `costos`, `fx`, `universo_etfs`) |
| `config/objetivo.yaml` | Cartera objetivo explícita en Nivel 3 (validada contra `politica.yaml` y leída por `orchestrator` y `run_paper`) |
| `config/contratos.yaml` | Especificación de contratos IBKR (`primaryExchange: LSEETF`, `allow_fractional: false`, `limit_buffer_pct`) |
| `config/politica_inversion.md` | Política en texto (`PEN` base, reglas D1–D9) incluida siempre en el *system prompt* (no depende de RAG) |
| `config/mercados.yaml` | Catálogo multi-proveedor (`yfinance`, `stooq`, `BCRP`) de ETFs y pares FX con moneda/escala esperada |
| `config/decision.yaml` | Umbrales de antigüedad y calidad de datos para el control previo (Nivel 3) |
| `config/categorias_bancos.yaml` | Reglas deterministas por palabras clave para extractos bancarios de Perú |
| `config/rubros.yaml`, `config/governance_evolucion.yaml` | Catálogo extensible de rubros y matriz de gobernanza evolutiva en 3 niveles |
| `src/db/schema.py` | Inicialización idempotente de `market.db` y `personal.db`, `connect_sqlite()`, `fx_reference` y vistas multimoneda (`v_gasto_mensual`, `v_flujo_caja_mensual`, `v_posiciones`, `v_pesos_bloque`, `v_liquidez_meses`, `v_patrimonio_consolidado`) |
| `src/db/journal.py` | Tablas de `journal.db`: `decisions`, `validator_alerts`, `agent_queries`, `paper_orders`, `simulated_portfolios`, `simulation_reviews`, `hypothesis_reviews` (preservando `llm_usage`) |
| `src/db/rag.py` | Carga diferida de `BAAI/bge-m3` (`HF_HUB_OFFLINE=1`), extracción `.md`/`.txt`/`.pdf`, chunking, indexación idempotente por `content_hash` y `search_documents()` en LanceDB |
| `src/db/timescale.py`, `src/jobs/sync_timescale.py` | Sincronización `:ro` hacia TimescaleDB (perfil `analytics`) y mapas de calor deterministas |
| `src/engine/validator.py` | Validador determinista contra `config/politica.yaml` (`validate_portfolio`, `validate_from_personal_db`) |
| `src/engine/optimizer.py` | Planes de rebalanceo (`compute_rebalance_plan`, prioridad liquidez → aportes nuevos → ventas) y métricas con `PyPortfolioOpt` desde `market.db` `:ro` |
| `src/engine/simulator.py` | Backtesting con `vectorbt` usando `shift(1)` ($t \rightarrow t+1$), `fees`, `slippage` y comparación contra `benchmark_retorno` |
| `src/engine/decision_gate.py` | Control determinista (`BLOQUEADO`, `REPONER_LIQUIDEZ`, `NO_ACTUAR`, `PROPONER`), reglas 1–5 de calidad de datos y `proposal_hash` / `can_execute` integrado en `orchestrator.py` y `paper_executor.py` |
| `src/engine/simulation_lab.py` | Ciclo cerrado PEN → USD (`create_pen_simulation`), post-mortem comparando vs `benchmark_retorno` y vs "no hacer nada", e indexación en RAG (`leccion_aprendida`) |
| `src/agent/llm.py` | Única puerta al LLM (`ask()`, `gemini` \| `ollama` \| `hybrid`), corte externo en `MONTHLY_TOKEN_BUDGET` y registro en `llm_usage` |
| `src/agent/orchestrator.py` | Combina estado `:ro` + `validator` + `optimizer` + `decision_gate` + fragmentos RAG en `<fuente_referencia>` + explicación en `llm.ask()` |
| `src/agent/hybrid_review.py`, `src/jobs/review_hypothesis.py` | Flujo híbrido Ollama → Gemini que guarda `hipotesis_revisada` (o `hipotesis_local`) en `journal.db` y RAG |
| `src/broker/ibkr_client.py` | Protocolo `BrokerClient` y `IBKRGatewayClient` (`ib_async` diferido) bloqueado a `TRADING_MODE=paper` y puertos `4002`/`4004`/`7497` |
| `src/broker/paper_executor.py` | Revalida contra `validator.py`, exige `decision_gate.can_execute()` en `--execute`, soporta `dry_run=True` por defecto y registra en `paper_orders` |
| `src/jobs/` | CLIs ejecutables dentro de Docker (ver sección 5) |
| `tests/` | Suites offline con datos sintéticos en `tests/fixtures/` y mocks de LLM/IBKR/Timescale |

---

## 4. Servicios Docker, perfiles y volúmenes (`compose.yaml`)

Todos los servicios operativos heredan `&base` (`read_only: true`, `tmpfs: [/tmp]`, `cap_drop: [ALL]`, `HF_HUB_OFFLINE: '1'`); las credenciales están aisladas por perfil (`.env.llm` solo en `agent`, `.env.broker` solo en `ib-gateway`/`executor`, y `test` sin ningún `env_file`):

| Servicio | Perfil | Comando por defecto | Montajes y red clave |
| --- | --- | --- | --- |
| `test` | `test` | `python -m pytest -q -o cache_dir=/tmp/.pytest_cache` | Ningún volumen persistente |
| `fetch-models` | `setup` | `python -m src.jobs.fetch_models` (`HF_HUB_OFFLINE: '0'`) | `hf_cache:/hf` |
| `sync` | `sync` | `python -m src.jobs.sync_market` | `market_data:/data/market`, `./config:/app/config:ro` (soporta también `src.jobs.sync_market_multi`) |
| `convert` | `convert` | `python -m src.jobs.convert_bank_csv` | `./inbox:/inbox`, `./config:/app/config:ro` (sin DBs) |
| `ingest` | `ingest` | `python -m src.jobs.ingest_personal` | `personal_data:/data/personal`, `market_data:ro`, `agent_state:/data/state`, `hf_cache:/hf:ro`, `./inbox:/inbox:ro`, `./config:/app/config:ro` |
| `agent` | `agent` | `python -m src.agent.main` | `market_data:ro`, `personal_data:ro`, `agent_state`, `hf_cache:ro`, `./config:ro` (sin acceso a `broker_net`) |
| `executor` | `broker` | `python -m src.jobs.run_paper` | `market_data:ro`, `personal_data:ro`, `agent_state`, `./config:ro`, red interna `broker_net` |
| `ib-gateway` | `broker` | `ghcr.io/gnzsnz/ib-gateway:10.30.1s` (`TRADING_MODE=paper`) | Red interna `broker_net` + `egress` (`expose: 4004`), `.env.broker`, sin SQLite |
| `simulator` | `sim` | `python -m src.engine.simulator` | `market_data:ro`, `personal_data:ro`, `agent_state:ro`, `./config:ro` |
| `backup` | `backup` | `python -m src.jobs.backup` | `market_data:ro`, `personal_data:ro`, `agent_state:ro`, `./backups:/backups` |
| `timescaledb` | `analytics` | `timescale/timescaledb:2.17.2-pg16` (`127.0.0.1:5432`) | `timescale_data` |
| `analytics-sync` | `analytics` | `python -m src.jobs.sync_timescale` | `market_data:ro`, sin `personal_data` |
| `watcher` | `always-on` | `python -m src.jobs.watcher` (fase futura) | `market_data:ro`, `personal_data:ro`, `./config:ro` |
| `ollama` | `local-llm` | `ollama/ollama:0.5.4` (`127.0.0.1:11434`) | `ollama:/root/.ollama` |

---

## 5. Comandos frecuentes (siempre en Docker)

### Build y pruebas (obligatorio tras cada cambio)

```bash
docker compose build test
docker compose run --rm test
```

> **Importante:** en `compose.yaml` todos los servicios tienen `profiles`. Por eso `docker compose build` sin nombre de servicio devuelve `WARN[0000] No services to build`. Usa siempre `docker compose build test` para reconstruir `fin-agent:local`. Además, como `Dockerfile` copia `config/`, `sql/`, `src/` y `tests/` dentro de la imagen, **debes reconstruir antes de correr `test`**.

### Verificaciones de infraestructura y salud

```bash
# Verificar torch solo CPU, psycopg y usuario sin privilegios
docker compose run --rm test python -c "import torch, psycopg; assert '+cpu' in torch.__version__ and not torch.cuda.is_available(); print(torch.__version__, psycopg.__version__)"
docker compose run --rm test id

# Descargar BAAI/bge-m3 una sola vez en hf_cache (requiere red)
docker compose --profile setup run --rm fetch-models

# Ping de SQLite (:ro y DELETE), LanceDB y Gemini
docker compose --profile agent run --rm agent python -m src.jobs.ping
```

### Ingesta, mercado, RAG, agente, simulación, paper y respaldos

```bash
# Backfill inicial completo recomendado (>= 168 barras para walk-forward y ventana de 120d)
docker compose --profile sync run --rm sync python -m src.jobs.sync_market_multi --period max
# Precios históricos y FX diarios hacia market.db (y verificación diaria de frescura)
docker compose --profile sync run --rm sync python -m src.jobs.sync_market_multi --period 1mo
docker compose --profile agent run --rm --no-deps agent python -m src.jobs.data_health --include-research

# Conversor de extractos bancarios de Perú (bcp|yape|interbank|bbva|generic)
docker compose --profile convert run --rm convert \
  --input /inbox/raw/extracto.csv --bank interbank --account-id ibk_pen --currency PEN --output /tmp/ibk_norm.csv

# Ingesta de movimientos CSV desde /inbox (--dry-run o real)
docker compose --profile ingest run --rm ingest --dry-run
docker compose --profile ingest run --rm ingest

# Indexar política y documentos (.md/.txt/.pdf) en LanceDB (offline)
docker compose --profile ingest run --rm ingest python -m src.jobs.ingest_docs

# Consulta al agente (estado :ro + decision_gate + RAG + llm.ask)
docker compose --profile agent run --rm agent python -m src.jobs.ask_agent "¿Cómo está mi liquidez y asignación?"

# Backtest histórico con vectorbt
docker compose --profile sim run --rm simulator

# Laboratorio PEN -> USD + Post-Mortem + memoria RAG
docker compose --profile agent run --rm agent python -m src.jobs.sim_lab create --capital-pen 1000
docker compose --profile agent run --rm agent python -m src.jobs.sim_lab evaluate --id 1

# Ciclo de Paper Trading aislado en executor (broker_net):
# 1) --dry-run por defecto calcula y muestra proposal_hash
docker compose --profile broker run --rm executor --contribution 1000
# 2) --execute exige TRADING_MODE=paper, estado PROPONER, simulación previa y --confirm-hash exacto
docker compose --profile broker run --rm executor --contribution 1000 --execute --confirm-hash <HASH>

# Capa analítica
docker compose --profile analytics up -d timescaledb
docker compose --profile analytics run --rm analytics-sync

# Revisión híbrida de hipótesis (local -> crítico externo -> RAG como hipotesis_revisada)
docker compose --profile agent run --rm agent python -m src.jobs.review_hypothesis "<tema>" --sector "<rubro>" --local-only

# Respaldo cifrado con age (pyrage)
docker compose --profile backup run --rm backup --keygen
docker compose --profile backup run --rm backup
```

---

## 6. Trampas conocidas (evita perder turnos)

1. **`Dockerfile` empaqueta `config/`, `sql/`, `src/` y `tests/`:** no hay *bind mount* del código en `test`. Si editas archivos y corres `docker compose run --rm test` sin `docker compose build test`, probarás la versión vieja.
2. **Permisos de `./backups` para UID `10001`:** el contenedor `backup` escribe en `/backups` como `app` (`10001`). Asegúrate de que el directorio `./backups` tenga permisos de escritura para ese UID antes de ejecutar el perfil `backup`.
3. **Cache de `numba` y `yfinance` con `read_only: true`:** `Dockerfile` fija `NUMBA_CACHE_DIR=/tmp/numba_cache` y `sync_market.py` fija `yf.set_tz_cache_location("/tmp/yfinance_cache")`. No mover estas rutas fuera de `/tmp`.
4. **Compatibilidad de versiones fijadas en `requirements.txt`:**
   - `pyarrow==18.1.0` está fijado intencionalmente para convivir con `lancedb==0.17.0` y `numpy==1.26.4` (requerido por `vectorbt==0.26.2`).
   - `torch==2.6.0+cpu` está fijado por CVE-2025-32434 en `transformers`.
   - `yfinance==1.8.0` incluye reintentos y pausas anti-429 en `sync_market.py`.
5. **`fx_reference` en `personal.db`:** debe existir una única `moneda_base` activa en `fx_reference`; `upsert_fx_reference()` limpia filas de otra `moneda_base` para evitar duplicados en los `LEFT JOIN` de las vistas `v_*`.
6. **En `tests/`, al usar `POLICY_YAML` (`config/politica.yaml`):** recuerda que `config/politica.yaml` es editable por el usuario (por ejemplo `moneda_base: PEN` o `USD`). Evita hardcodear asunciones rígidas sobre `moneda_base` contra el archivo vivo si un fixture puede cubrirlo.

---

## 7. Checklist rápido antes de entregar cambios

- [ ] No se modificó `.env` ni se escribieron claves reales en código o pruebas.
- [ ] Todo cálculo nuevo está en Python determinista (`src/engine/`) y toda llamada al LLM pasa solo por `src/agent/llm.py`.
- [ ] Las bases SQLite usan `journal_mode=DELETE` y las pruebas de lectura verifican `:ro`.
- [ ] Ninguna orden se envía al bróker sin `decision_gate.can_execute()` y simulación pre-orden.
- [ ] Las nuevas pruebas usan datos sintéticos en `tests/fixtures/` y mocks sin llamadas a internet.
- [ ] Se ejecutó `docker compose build test && docker compose run --rm test` con el 100% de pruebas en verde.
