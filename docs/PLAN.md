# Agente financiero personal: plan v3.2 con Docker (Local a VPS)

*Versión 3.2 · 5 de diciembre de 2026 · Integra arquitectura en contenedores, blindaje de seguridad, simulación pre-orden (`vectorbt`), conexión a bolsas vía IBKR (*Paper Trading*) y ruta de migración de PC local a VPS 24/7. No es asesoría financiera ni tributaria.*

## 1. Principios de diseño

1. **Python calcula, el LLM explica.** Ninguna cifra sale del modelo: sale de funciones puras o de consultas SQL.
2. **Tokens mínimos, no cero.** Embeddings locales con carga diferida (*lazy loading*), consultas SQL sobre vistas en vez de tablas enteras, modelo ligero para clasificar y un tope mensual. El LLM queda detrás de una sola función (`llm.ask()`) para poder cambiarlo por Ollama.
3. **La política es código.** El texto guía al modelo en el *system prompt* y un validador en Python (`validator.py`) rechaza cualquier propuesta que viole los límites de `politica.yaml`.
4. **Simular antes de ejecutar.** Ninguna operación llega al bróker sin pasar primero por una simulación determinista (*what-if* de pesos, comisiones, spread y *drawdown*) y confirmación humana explícita.
5. **Mínimo privilegio.** Cada contenedor monta solo los datos que necesita, corre sin `root` ni capacidades de kernel, y el agente jamás tiene credenciales de ejecución real.
6. **Portabilidad Local → VPS.** El mismo `compose.yaml` corre al encender tu PC local al inicio y se traslada a un VPS 24/7 sin reescribir código.

## 2. Qué aporta Docker y qué no

* **Aporta:** entorno idéntico entre tu PC local y el futuro VPS (`torch` y `sentence-transformers` son delicados con las versiones), aislamiento del sistema, privilegios mínimos por tarea, integración limpia con `ib-gateway` y pruebas repetibles.
* **No aporta:** no reduce tokens, no impide enviar datos sensibles a la API si el código lo hace y no hace falta levantar Redis ni servicios administrados de pago; el núcleo transaccional corre en SQLite y LanceDB, y PostgreSQL + TimescaleDB entra solo como capa analítica opcional en Docker propio (perfil `analytics` en Fase 8).

## 3. Arquitectura y comunicación con bolsas

Un agente personal no se conecta directamente a bolsas (NYSE, Nasdaq, LSE, BVL); usa **dos capas separadas**:
* **Capa de Datos (lectura):** `yfinance`, `FRED` y extractos de brókers locales (`ingest`).
* **Capa de Bróker (precios en vivo y ejecución):** **Interactive Brokers (IBKR)** mediante el contenedor `ib-gateway` y la librería Python `ib_async`, permitiendo operar ETFs de EE. UU. y ETFs acumulativos UCITS (Europa/Irlanda) desde una sola API. Arranca estrictamente en modo **`paper` (dinero ficticio)**.

| Servicio | Función | Cuándo corre | Acceso a datos |
| --- | --- | --- | --- |
| `agent` | Agente en consola | Bajo demanda | `market` y `personal` en `:ro`; `state` en lectura/escritura |
| `simulator` | Simulación pre-orden (*what-if* y *backtest*) | Bajo demanda / invocado antes de operar | `market` y `personal` en `:ro`; `state` en `:ro` |
| `sync` | Precios (`yfinance`) y macro (`FRED`) | Tarea programada (PC o VPS) | Escribe solo `market` |
| `ingest` | Documentos y extractos bancarios/bróker local | Bajo demanda | Escribe `personal` y `state`; `inbox` en `:ro` |
| `watcher` | Monitoreo de bandas de rebalanceo y alertas | Al prender PC / 24/7 en VPS (`unless-stopped`) | `market` y `personal` en `:ro` |
| `executor` | Ejecución segura en Paper Trading (`decision_gate` + `validator`) | Bajo demanda (`broker`) | `market` y `personal` en `:ro`; `state` en lectura/escritura; red `broker_net` |
| `ib-gateway` | Puente API a bolsas vía Interactive Brokers | Perfil `broker` (por defecto `TRADING_MODE=paper`) | Sin acceso a tus bases SQLite; red `broker_net` |
| `fetch-models` | Descarga los embeddings una vez | Una vez | Escribe solo `hf_cache` |
| `test` | `pytest` sin datos reales | Bajo demanda | Ninguno |
| `ollama` (opcional) | LLM local | Perfil `local-llm` | Volumen propio |

### Volúmenes con nombre

* `market_data`: `market.db` (precios, tipo de cambio, macro).
* `personal_data`: `personal.db` (transacciones, saldos, presupuestos).
* `agent_state`: `journal.db` (diario de decisiones, órdenes propuestas y `llm_usage`) y `lancedb/` (base vectorial).
* `hf_cache`: modelos de embeddings. Tras la primera descarga, `HF_HUB_OFFLINE=1`.

**Red y aislamiento:** `ib-gateway` solo escucha dentro de la red interna de Docker (nunca expuesto a internet). Si añades una interfaz web en el futuro, publícala únicamente en `127.0.0.1` (y en VPS, accede solo mediante VPN privada como **Tailscale**).

## 4. Estructura del repositorio

```text
fin-agent/
├── compose.yaml
├── Dockerfile
├── .dockerignore            # .env, data, backups, .git
├── .env.example
├── requirements.txt         # versiones fijadas + índice CPU de PyTorch
├── config/
│   ├── politica_inversion.md   # siempre en el system prompt
│   └── politica.yaml           # versión máquina para el validador
├── inbox/                   # extractos bancarios, BVL y PDFs por ingerir
├── backups/                 # fuera de git (copias cifradas con age/gpg)
├── src/
│   ├── db/
│   │   ├── schema.py           # tablas, restricciones UNIQUE, vistas v_* y :ro
│   │   ├── journal.py          # decisiones, alertas, paper_orders, simulaciones e hipótesis
│   │   ├── rag.py              # LanceDB + lazy loading de bge-m3
│   │   └── timescale.py        # sincronización :ro hacia TimescaleDB y mapas de calor
│   ├── engine/
│   │   ├── decision_gate.py    # calidad de datos, estado previo y proposal_hash/can_execute
│   │   ├── optimizer.py        # rebalanceo y métricas PyPortfolioOpt
│   │   ├── simulator.py        # simulación pre-orden (vectorbt + costos + estrés)
│   │   ├── simulation_lab.py   # laboratorio PEN->USD, post-mortem y benchmark/no-actuar
│   │   └── validator.py
│   ├── broker/
│   │   ├── ibkr_client.py      # conexión ib_async (paper por defecto, puertos 4002/4004/7497)
│   │   └── paper_executor.py   # valida, exige can_execute y registra en paper_orders
│   ├── agent/
│   │   ├── llm.py              # única puerta al LLM (gemini | ollama | hybrid) y llm_usage
│   │   ├── orchestrator.py     # estado :ro + gate + RAG en <fuente_referencia> + llm.ask()
│   │   └── hybrid_review.py    # hipótesis local (Ollama) + crítica (Gemini) + RAG
│   └── jobs/
│       ├── sync_market.py
│       ├── ingest_personal.py  # deduplicación por tx_hash y modo --dry-run
│       ├── run_paper.py        # flujo dry-run -> --execute --confirm-hash (perfil broker)
│       ├── sim_lab.py
│       ├── review_hypothesis.py
│       ├── sync_timescale.py
│       ├── watcher.py          # alertas de desvío de bandas (Telegram/consola)
│       ├── backup.py           # SQLite Backup API + cifrado age
│       └── fetch_models.py
└── tests/
```

## 5. Dockerfile, compose y variables

### `requirements.txt` (resolución única de PyTorch CPU)

```text
--extra-index-url https://download.pytorch.org/whl/cpu
torch==2.6.0+cpu
sentence-transformers==3.3.1
google-genai==1.5.0
lancedb==0.17.0
pyarrow==18.1.0
pandas==2.2.3
yfinance==1.8.0
fredapi==0.5.2
pyportfolioopt==1.5.6
vectorbt==0.26.2
ib-async==1.0.3
pyyaml==6.0.2
python-dotenv==1.0.1
pyrage==1.4.0
psycopg[binary]==3.2.6
pytest==8.3.4
```

### `Dockerfile` (multi-etapa, usuario sin privilegios)

```dockerfile
FROM python:3.12-slim AS builder
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

FROM python:3.12-slim
ENV PATH=/opt/venv/bin:$PATH PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HOME=/hf
COPY --from=builder /opt/venv /opt/venv
RUN useradd -m -u 10001 app && mkdir -p /data/market /data/personal /data/state /hf && chown -R app /data /hf
WORKDIR /app
COPY src ./src
COPY tests ./tests
USER app
```

### `compose.yaml`

```yaml
name: fin-agent

x-base: &base
  image: fin-agent:local
  build: .
  env_file: .env
  environment:
    TZ: ${TZ:-UTC}
    HF_HUB_OFFLINE: '1'
  read_only: true
  tmpfs: [/tmp]
  cap_drop: [ALL]
  security_opt: ['no-new-privileges:true']

services:
  agent:
    <<: *base
    profiles: [agent]
    command: [python, -m, src.agent.main]
    stdin_open: true
    tty: true
    volumes:
      - market_data:/data/market:ro
      - personal_data:/data/personal:ro
      - agent_state:/data/state
      - hf_cache:/hf:ro
      - ./config:/app/config:ro

  simulator:
    <<: *base
    profiles: [sim]
    command: [python, -m, src.engine.simulator]
    volumes:
      - market_data:/data/market:ro
      - personal_data:/data/personal:ro
      - agent_state:/data/state:ro
      - ./config:/app/config:ro

  sync:
    <<: *base
    profiles: [sync]
    command: [python, -m, src.jobs.sync]
    volumes:
      - market_data:/data/market
      - ./config:/app/config:ro

  ingest:
    <<: *base
    profiles: [ingest]
    command: [python, -m, src.jobs.ingest]
    volumes:
      - personal_data:/data/personal
      - agent_state:/data/state
      - hf_cache:/hf:ro
      - ./inbox:/inbox:ro
      - ./config:/app/config:ro

  watcher:
    <<: *base
    profiles: [always-on]
    command: [python, -m, src.jobs.watcher]
    restart: unless-stopped
    volumes:
      - market_data:/data/market:ro
      - personal_data:/data/personal:ro
      - ./config:/app/config:ro

  ib-gateway:
    image: ghcr.io/gnzsnz/ib-gateway:stable
    profiles: [broker]
    restart: unless-stopped
    environment:
      TWS_USERID: ${IBKR_USER}
      TWS_PASSWORD: ${IBKR_PASS}
      TRADING_MODE: ${IBKR_MODE:-paper}
    expose:
      - "4004"

  fetch-models:
    <<: *base
    profiles: [setup]
    command: [python, -m, src.jobs.fetch_models]
    environment:
      TZ: ${TZ:-UTC}
      HF_HUB_OFFLINE: '0'
    volumes:
      - hf_cache:/hf

  test:
    <<: *base
    profiles: [test]
    command: [python, -m, pytest, -q]

  ollama:
    image: ollama/ollama
    profiles: [local-llm]
    ports: ['127.0.0.1:11434:11434']
    volumes: [ollama:/root/.ollama]

volumes:
  market_data:
  personal_data:
  agent_state:
  hf_cache:
  ollama:
```

### `.env.example`

```env
GEMINI_API_KEY=
FRED_API_KEY=
LLM_MODEL=gemini-3.8-flash
LLM_MODEL_LIGHT=gemini-3.5-flash-lite
EMBEDDING_MODEL=BAAI/bge-m3
MARKET_DB=/data/market/market.db
PERSONAL_DB=/data/personal/personal.db
JOURNAL_DB=/data/state/journal.db
LANCEDB_PATH=/data/state/lancedb
MAX_TOOL_CALLS=4
MONTHLY_TOKEN_BUDGET=500000
BACKUP_ENCRYPTION_KEY=
IBKR_USER=
IBKR_PASS=
IBKR_MODE=paper
TELEGRAM_BOT_TOKEN=
TELEGRAM_CHAT_ID=
TZ=America/Lima
```

### Trampas conocidas

* **SQLite y montajes `:ro`:** usa `journal_mode=DELETE` (no `WAL`) en `market.db` y `personal.db` para evitar bloqueos al leer desde volúmenes `:ro`.
* **Windows:** usa Docker Desktop con backend WSL2 y mantén el repositorio dentro del sistema de archivos de WSL.
* **Memoria RAM en operación continua (`watcher` / VPS):** mantén *lazy loading* en `vector_store.py` para que `BAAI/bge-m3` (~3–4 GB RAM) solo se cargue en `ingest` o al consultar RAG, dejando el contenedor `watcher` consumiendo menos de 150 MB de RAM.

## 6. Fases de ejecución

### Fase 0: Política y entorno local (Día 1)

* Instala Docker Desktop (WSL2) con inicio automático al encender el PC y activa cifrado de disco (BitLocker o equivalente).
* Redacta `config/politica_inversion.md` y `config/politica.yaml` definiendo `moneda_base`, benchmark de retorno, KPIs de conducta, límites por bloque, costos máximos y reglas fiscales con vigencia.

```yaml
# config/politica.yaml
moneda_base: PEN
benchmark_retorno: {VWRA: 0.8, BONOS_GLOBAL: 0.2}
bloques:
  nucleo:    {min: 0.70, max: 0.90}
  satelites: {max_total: 0.25, max_por_activo: 0.05}
banda_rebalanceo: 0.05
liquidez_meses_gasto: 6
ter_max: 0.0025
costo_operacion_max_pct: 0.005
costo_operacion_incluye_fx: true
aporte_minimo_pen: 2500
```

### Fase 1: Contenedores e infraestructura (Semanas 1–2)

* Repositorio con `Dockerfile`, `compose.yaml`, `.dockerignore` y `requirements.txt` con `torch` CPU fijado.
* `fetch-models` descarga `bge-m3` una vez; luego todo corre con `HF_HUB_OFFLINE=1`.
* `llm.py` con registro de tokens en `llm_usage` y corte automático en `MONTHLY_TOKEN_BUDGET`.

### Fase 2: Base de conocimiento curada (Semanas 3–4)

* `ingest` indexa *factsheets* de ETFs, reglas fiscales con vigencia y el esquema del diario con metadatos obligatorios.
* La política vive siempre en el *system prompt*, nunca dependiente del RAG.

### Fase 3: Motor determinista, simulador y pruebas (Semanas 5–8)

* `schema.sql` con vistas consolidadas a `moneda_base` (`v_gasto_mensual`, `v_posiciones`, `v_desviacion_pesos`, `v_patrimonio_consolidado`, `v_consumo_mensual`).
* `sync` incremental e idempotente + `ingest` con `tx_hash` (`SHA-256` + `UNIQUE`) y modo `--dry-run`.
* `rebalance.py` (aportes nuevos sin vender) + `validator.py` (cumplimiento estricto de `politica.yaml`).
* **`simulator.py` (`vectorbt`):** antes de aprobar cualquier operación, simula el escenario *antes vs. después*: nuevos pesos, comisiones de bróker, spread cambiario, impacto fiscal estimado y *drawdown* histórico de la cartera resultante.
* Pruebas automatizadas en `docker compose run --rm test`.

### Fase 4: Agente con herramientas blindadas (Semanas 9–11)

*Function calling* nativo de `google-genai`:
1. `consultar_sql(query)`: solo `SELECT` sobre vistas `v_*`, `mode=ro`, `LIMIT` forzado y `sqlite3.Connection.set_authorizer()`.
2. `buscar_conocimiento(consulta, categoria)`: fragmentos vigentes envueltos en `<fuente_referencia>...</fuente_referencia>`.
3. `calcular_y_simular_rebalanceo(aporte)`: ejecuta `rebalance.py` → `validator.py` → `simulator.py` y devuelve el reporte de impacto.
4. `simular_escenario(aporte, tasa, anios)`: proyección determinista.
5. `registrar_decision(...)`: pide confirmación humana antes de escribir en `journal.db`.

### Fase 5: Operación continua en PC local y mantenimiento (Semana 12+)

* **Al prender el ordenador:** Docker Desktop inicia automáticamente y levanta `watcher` (`restart: unless-stopped`), que revisa al cierre de mercado si algún ETF rompió tu banda de ±5% y envía una alerta por Telegram o consola.
* **Tareas programadas:** Programador de Tareas de Windows ejecuta `docker compose run --rm sync` cada semana con la opción *"ejecutar lo antes posible si se perdió la hora"*.
* `review_journal` mensual (proceso a 30/90 días, resultado a 12+ meses) y `backup.py` (SQLite Backup API + cifrado automático con `age`/`gpg`).

### Fase 6: Validación en *Paper Trading* y *Shadow Mode* (Meses 4–7)

* Activa el perfil `broker` (`ib-gateway` en `TRADING_MODE=paper`) y valida durante 3 meses el flujo completo: **alerta de `watcher` → análisis de `agent` → simulación en `simulator.py` → confirmación humana → orden simulada en IBKR Paper**.
* Audita al cierre del trimestre costos totales, desviación de pesos, tasa de ahorro y consumo de tokens.

### Fase 7: Migración a VPS 24/7 (Opcional, tras validar Fase 6)

Cuando el sistema haya demostrado valor real en tu PC local, migra a un VPS Linux (4–8 GB RAM, ~$6–10/mes):
1. **Hardening base:** instala Docker, configura firewall (`ufw` cerrando todos los puertos entrantes), deshabilita SSH por contraseña y conecta el VPS a tu red privada mediante **Tailscale** (acceso cero-exposición pública).
2. **Traslado de datos:** restaura tu último respaldo cifrado (`backup.py`) en los volúmenes Docker del VPS.
3. **Automatización 24/7:** levanta `docker compose --profile always-on --profile broker up -d` y mueve `sync` y `backup` a `cron` o `systemd timers` del servidor Linux.

## 7. Cronograma

| Tiempo | Entregable | Criterio de aceptación |
| --- | --- | --- |
| Día 1 | Docker local, política `.md` y `.yaml` | `hello-world`, `moneda_base` y universo definidos |
| Semanas 1–2 | Imagen, compose, volúmenes, `ping` | Build desde cero, `torch` CPU y contenedores sin `root` |
| Semanas 3–4 | Base de conocimiento curada | Búsquedas correctas con vigencia y *lazy loading* |
| Semanas 5–8 | Motor, `simulator.py`, vistas, `tx_hash` y pruebas | Pruebas verdes y simulación pre-orden verificada a mano |
| Semanas 9–11 | Agente con 5 herramientas y `set_authorizer()` | Máximo 4 llamadas y tokens registrados |
| Semana 12+ | `watcher` al inicio del PC, `sync` semanal y respaldos cifrados | 3 semanas seguidas y restauración probada |
| Meses 4–7 | *Shadow mode* + IBKR *Paper Trading* | Flujo completo validado sin dinero real |
| Mes 8+ | Migración a VPS 24/7 con Tailscale | Operación continua y alertas automáticas |

## 8. Riesgos y mitigaciones

* **Ejecución accidental con dinero real:** `agent` no tiene acceso de red a `ib-gateway` (aislado en `broker_net` junto a `executor`); `IBKR_MODE` arranca en `paper`; toda orden pasa por `decision_gate.py` (`can_execute` + `proposal_hash`), `simulator.py`, `validator.py` y confirmación humana.
* **Fuga de datos sensibles a la API:** enviar solo agregados; clasificar con reglas locales; usar créditos de pago en AI Studio.
* **Inyección de instrucciones:** delimitadores `<fuente_referencia>`, `set_authorizer()` en SQLite y mínimo privilegio por contenedor.
* **Duplicación de extractos:** `tx_hash` determinista con `UNIQUE` y verificación con `--dry-run`.
* **Consumo de tokens:** `MAX_TOOL_CALLS`, `MONTHLY_TOKEN_BUDGET` y registro en `llm_usage`.
* **Exposición en VPS:** cero puertos públicos, acceso exclusivo por Tailscale y respaldos cifrados con `age`/`gpg`.

## 9. Comandos de arranque

```powershell
# Preparación inicial (PC local)
docker compose build
docker compose run --rm fetch-models   # una sola vez, con internet
docker compose run --rm test

# Operación habitual
docker compose run --rm sync
docker compose run --rm ingest --dry-run
docker compose run --rm ingest
docker compose run --rm agent

# Simulación pre-orden y modo continuo
docker compose run --rm simulator
docker compose --profile always-on up -d        # watcher al iniciar el PC
docker compose --profile broker up -d           # ib-gateway en modo paper
```

---

### Fase 8: Capa Analítica TimescaleDB, Agente Híbrido y Evolución de Skills

Extensión modular de bajo costo (100% *self-hosted* en Docker) para convertir a `fin-agent` en un investigador multi-rubro capaz de generar mapas de calor, cruzar señales macro/políticas/climáticas/masas y evolucionar sus propios skills y catálogos bajo gobernanza explícita:

1. **Capa analítica PostgreSQL + TimescaleDB en Docker propio (perfil `analytics`):**
   - Servicio `timescaledb` (`timescale/timescaledb:latest-pg16`) expuesto solo en `127.0.0.1:5432` con volumen `timescale_data` e inicialización automática vía `sql/timescaledb/init.sql` (`sector_prices`, `exogenous_series`, `crowd_sentiment`, `event_catalysts`, *continuous aggregate* `cagg_sector_daily` y vistas `v_sector_heatmap` / `v_cross_domain_signals`).
   - Servicio `analytics-sync` (`python -m src.jobs.sync_timescale`) que lee `market.db` en `:ro` y sincroniza precios y tipo de cambio de forma idempotente hacia TimescaleDB. `personal.db` **nunca** se replica a TimescaleDB (mínimo privilegio y privacidad).
   - SQLite (`market.db`, `personal.db`, `journal.db`) mantiene `PRAGMA journal_mode=DELETE;` y compatibilidad `:ro`.

2. **Agente híbrido Local (Ollama) + Revisor Externo (Gemini) + RAG:**
   - Puerta única en `src/agent/llm.py` (`LLM_PROVIDER=hybrid`): Ollama genera borradores/hipótesis locales a costo \$0 en tokens (`ollama:*`, excluidos del corte `MONTHLY_TOKEN_BUDGET`) y Gemini actúa como auditor crítico selectivo (`src/agent/hybrid_review.py`, `src/jobs/review_hypothesis.py`), destilando el consenso en `journal.db` (`hypothesis_reviews`) y LanceDB (`hipotesis_verificada` / `hipotesis_local`).

3. **Evolución gobernada de skills y catálogos (`config/governance_evolucion.yaml` y `config/rubros.yaml`):**
   - **Nivel 1 (Autónomo):** sincronización idempotente de datos en `market.db`/TimescaleDB, cálculo de mapas de calor, registros en `journal.db` y lecciones/hipótesis en LanceDB.
   - **Nivel 2 (Propuesta validada por evidencia + tests):** actualización de `config/rubros.yaml`, `.agents/skills/*/SKILL.md` y playbooks sectoriales cuando existan evidencias repetidas en post-mortems/revisiones híbridas y la suite `docker compose run --rm test` pase en verde.
   - **Nivel 3 (Confirmación humana obligatoria):** modificación de límites de riesgo en `config/politica.yaml`, reglas estructurales en `AGENTS.md`, cambio de `IBKR_MODE` y cualquier orden real.

```bash
# Levantar capa analítica TimescaleDB y sincronizar desde market.db (:ro)
docker compose --profile analytics up -d timescaledb
docker compose --profile analytics run --rm analytics-sync
```