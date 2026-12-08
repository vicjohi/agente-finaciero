---
name: sqlite-ro-auditor
description: Diseñar, auditar y modificar esquemas SQLite, vistas, conexiones e ingestas idempotentes en market.db, personal.db y journal.db con compatibilidad para volúmenes :ro.
---

# SQLite RO Auditor

Skill reutilizable para gestionar de forma segura las bases de datos SQLite de `fin-agent` respetando la separación de dominios, el montaje en modo solo lectura (`:ro`) y la idempotencia en ingestas.

## Cuándo usarlo

- Al crear o modificar `src/db/schema.py`, `src/db/journal.py` o cualquier consulta SQL.
- Al implementar o cambiar jobs de escritura (`src/jobs/sync_market.py`, `src/jobs/ingest_personal.py`, `src/jobs/backup.py`) o tablas en `journal.db`.
- Al auditar vistas `v_*`, permisos de contenedores o integridad de montajes `:ro`.

## Reglas obligatorias

1. **Separación estricta de bases de datos y volúmenes:**
   - `market.db` (`market_data:/data/market`): precios, tipo de cambio y series macro. Solo escribe `sync`; montada en `:ro` para `agent`, `simulator` y `watcher`.
   - `personal.db` (`personal_data:/data/personal`): transacciones, saldos y presupuestos. Solo escribe `ingest`; montada en `:ro` para `agent`, `simulator` y `watcher`.
   - `journal.db` (`agent_state:/data/state`): diario de decisiones, órdenes propuestas, revisiones híbridas (`hypothesis_reviews`) y `llm_usage`. Escriben `agent`/`ingest`; montada en `:ro` para `simulator`.
   - Prohibido mezclar tablas entre bases o introducir Redis. Para analítica de series largas, mapas de calor y sentimiento de masas, sincronizar solo datos de mercado (`market.db` en `:ro`) hacia PostgreSQL + TimescaleDB (perfil `analytics` en `compose.yaml`); `personal.db` nunca se replica a TimescaleDB.
2. **`journal_mode=DELETE` obligatorio:** configurar `PRAGMA journal_mode=DELETE;` (nunca `WAL`) en `market.db` y `personal.db` (y mantenerlo en `journal.db`) para evitar bloqueos y fallos al leer desde volúmenes Docker `:ro`.
3. **Idempotencia estricta en ingestas y sincronizaciones:**
   - En `ingest`, calcular `tx_hash` determinista (`SHA-256`) con restricción `UNIQUE` para impedir duplicados al reprocesar extractos, y soportar `--dry-run`.
   - En `sync`, usar claves `UNIQUE` (`ON CONFLICT` / `INSERT OR IGNORE` o `UPSERT`) para que reejecuciones produzcan el mismo estado final.
4. **Lectura blindada para el agente:** toda consulta iniciada por el agente debe abrirse en `mode=ro` (URI SQLite), restringirse a `SELECT` sobre vistas `v_*`, forzar `LIMIT` y protegerse con `sqlite3.Connection.set_authorizer()`.

## Procedimiento

1. **Verificar a qué base pertenece el cambio** y confirmar que coincide con los permisos de montaje en `compose.yaml`.
2. **Garantizar `PRAGMA journal_mode=DELETE;`** al inicializar o abrir cualquier conexión de escritura, y abrir con `file:<ruta>?mode=ro` (`uri=True`) en lecturas desde servicios `:ro`.
3. **Asegurar restricciones de unicidad e idempotencia** (`UNIQUE`, `tx_hash` en `personal.db`, claves compuestas por activo/fecha en `market.db`).
4. **Probar lectura `:ro` e idempotencia en `tests/`:**
   - Escribir datos en una base temporal (`tmp_path`), verificar `PRAGMA journal_mode` == `delete` y reabrirla con `mode=ro`.
   - Ejecutar la misma ingesta dos veces consecutivas y comprobar que el conteo de filas no cambia.
5. **Validar en Docker:**
   ```bash
   docker compose build test
   docker compose run --rm test
   ```

## Criterios de verificación

- [ ] Ninguna tabla cruza fronteras entre `market.db`, `personal.db` y `journal.db`.
- [ ] `PRAGMA journal_mode;` devuelve `delete` en todas las bases creadas/modificadas y la lectura con `mode=ro` funciona sin errores.
- [ ] No se generan archivos `-wal` ni `-shm` residuales.
- [ ] Reejecutar `sync` o `ingest` con la misma entrada es 100% idempotente (cero duplicados) y `--dry-run` no modifica la base.
- [ ] `docker compose run --rm test` pasa sin errores.
