---
name: timescaledb-analytics-architect
description: >-
  Diseñar, auditar y operar la capa analítica PostgreSQL + TimescaleDB en Docker propio (perfil analytics) para mapas de calor sectoriales, comportamiento de masas y cruces multi-fuente sin replicar datos personales.
---

# TimescaleDB Analytics Architect

Skill reutilizable para operar y evolucionar la base analítica `timescaledb` de `fin-agent` con costo \$0 en infraestructura local y mínimo privilegio.

## Cuándo usarlo

- Al modificar `sql/timescaledb/init.sql`, `src/db/timescale.py`, `src/jobs/sync_timescale.py` o los servicios `timescaledb` / `analytics-sync` de `compose.yaml`.
- Al construir mapas de calor sectoriales (`v_sector_heatmap`, `compute_sector_heatmap_dataframe`), índices de comportamiento de masas (`crowd_sentiment`) o cruces con variables políticas/climáticas/macro (`exogenous_series`, `event_catalysts`, `v_cross_domain_signals`).
- Al incorporar nuevas fuentes gratuitas de datos (FRED, NOAA ENSO, CFTC COT, GDELT/RSS).

## Reglas obligatorias

1. **Privacidad y mínimo privilegio:** `personal.db` **nunca** se replica ni se monta en `timescaledb` o `analytics-sync`. Solo se leen datos de mercado (`market.db` en `:ro`) y catálogos (`config/rubros.yaml`).
2. **Esquema e ingestas idempotentes:** todas las hypertables (`sector_prices`, `exogenous_series`, `crowd_sentiment`, `event_catalysts`) deben usar claves primarias con `ts` y `ON CONFLICT ... DO UPDATE` para que las reejecuciones no dupliquen registros.
3. **Sin sesgo de anticipación (*Point-in-Time*):** al cruzar precios con sentimiento o catalizadores para backtesting o diagnóstico, filtrar estrictamente por `ts <= fecha_corte`.
4. **Cálculos en Python o SQL determinista:** el LLM nunca calcula retornos, z-scores ni correlaciones; lee resultados generados por `src/db/timescale.py` o vistas SQL.
5. **Solo Docker propio:** usar el perfil `analytics` en `compose.yaml` (`timescale/timescaledb:latest-pg16`, puerto en `127.0.0.1`), sin servicios administrados de pago.

## Procedimiento

1. **Verificar esquema y mapeo de rubros:** revisar `sql/timescaledb/init.sql` y `config/rubros.yaml` antes de añadir métricas o sectores.
2. **Mantener compatibilidad offline en pruebas:** toda función en `src/db/timescale.py` debe aceptar `conn` inyectada o `DataFrame` de entrada para poder probarse en `pytest` sin depender de un servidor Postgres activo.
3. **Sincronizar desde SQLite en `:ro`:** `sync_market_sqlite_to_timescale()` abre `market.db` con `connect_sqlite(..., read_only=True)` y clasifica tickers con `build_ticker_sector_map()`.
4. **Validar sintaxis y pruebas:**
   ```bash
   docker compose --profile analytics config --quiet
   docker compose build test
   docker compose run --rm test
   ```

## Criterios de verificación

- [ ] `personal_data` no aparece montado en `timescaledb` ni en `analytics-sync` dentro de `compose.yaml`.
- [ ] `sql/timescaledb/init.sql` define las 4 hypertables, `cagg_sector_daily`, `v_sector_heatmap` y `v_cross_domain_signals` de forma idempotente.
- [ ] `docker compose --profile analytics config --quiet` termina con código `0`.
- [ ] `docker compose run --rm test` pasa en verde sin red externa.
