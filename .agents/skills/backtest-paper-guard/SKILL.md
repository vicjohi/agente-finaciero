---
name: backtest-paper-guard
description: Ejecutar y auditar simulaciones históricas con vectorbt (src/engine/simulator.py) y validar integraciones de Paper Trading con ib-gateway respetando politica.yaml y journal.db.
---

# Backtest & Paper Guard

Skill reutilizable para ejecutar y auditar simulaciones históricas con `vectorbt` (`src/engine/simulator.py`) y validar integraciones seguras de *Paper Trading* con `ib-gateway` (`src/broker/ibkr_client.py`), cumpliendo `AGENTS.md` y `docs/PLAN.md`.

## Cuándo usarlo

- Al implementar, modificar o auditar `src/engine/simulator.py` y simulaciones pre-orden (*what-if* de pesos, costos y *drawdown*).
- Al implementar, modificar o auditar `src/broker/ibkr_client.py` o la configuración del servicio `ib-gateway` en `compose.yaml`.
- Al agregar pruebas unitarias de backtesting o de conexión simulada al bróker en `tests/`.

## Reglas obligatorias para backtesting (`vectorbt`)

1. **Solo datos locales o fixtures sintéticos:** usar siempre datos históricos locales leídos desde `market.db` (montado `:ro` con `journal_mode=DELETE`) o fixtures sintéticos en `tests/fixtures/` para pruebas unitarias; nunca realizar descargas en vivo (`yfinance`, HTTP, etc.) durante un test o simulación.
2. **Costos reales explícitos:** incluir explícitamente comisiones (`fees`), deslizamiento (`slippage`) y los costos de operación y `ter_max` definidos en `config/politica.yaml` (respetando `costo_operacion_max_pct`).
3. **Cero sesgo de anticipación (*look-ahead bias*):** ejecutar todas las órdenes únicamente en el cierre o apertura **siguiente** a la barra en que se genera la señal, nunca con precios futuros ni del mismo instante en que se evalúa el indicador.
4. **Aislamiento bajo el perfil `sim`:** correr simulaciones pesadas únicamente bajo el perfil `sim` de Docker (`docker compose --profile sim run --rm simulator`), manteniendo `read_only: true`, `NUMBA_CACHE_DIR=/tmp/numba_cache` y sin escritura sobre `market_data`, `personal_data` ni `agent_state`.

## Reglas obligatorias para Paper Trading (`ib-gateway`)

1. **Bloqueo estricto a modo `paper`:** exigir `TRADING_MODE=paper` (`IBKR_MODE=paper`) y el puerto de Paper Trading (`4002` en IB Gateway directo; nota: el contenedor `ghcr.io/gnzsnz/ib-gateway` en `compose.yaml` expone internamente el puerto `4004` para el tráfico Paper en la red Docker). Bloquear por código cualquier intento de usar `TRADING_MODE=live` / `IBKR_MODE=live` o el puerto real `4001`.
2. **Validación determinista previa obligatoria:** toda orden generada debe aprobar primero el validador determinista (`src/engine/validator.py`) contra `config/politica.yaml` (banda de rebalanceo, liquidez mínima, `ter_max` y `costo_operacion_max_pct`), haber pasado por `simulator.py` y contar con confirmación humana explícita antes de enviarse al bróker.
3. **Trazabilidad en `journal.db`:** registrar cada orden simulada o enviada en `journal.db` con marca de tiempo, motivo/tesis y estado (`simulada`, `aprobada`, `enviada_paper`, `rechazada`, etc.).
4. **Aislamiento bajo el perfil `broker`:** ejecutar `ib-gateway` únicamente bajo el perfil `broker` (`docker compose --profile broker up -d ib-gateway`), escuchando solo dentro de la red interna de Docker (`expose`, nunca puertos públicos) y sin acceso a las bases SQLite.

## Procedimiento

1. **Auditar `simulator.py`:**
   - Verificar que las series provienen de `market.db` en modo `:ro` o de `tests/fixtures/`.
   - Comprobar que `vbt.Portfolio.from_signals` / `from_orders` recibe `fees` y `slippage` coherentes con `config/politica.yaml` y aplica desplazamiento de señal (`shift(1)` / ejecución en la barra siguiente) para impedir *look-ahead bias*.
2. **Auditar `ibkr_client.py` y `compose.yaml`:**
   - Confirmar que se rechaza con excepción cualquier configuración `live` o puerto `4001`.
   - Confirmar que la orden pasa por `validator.py` y se registra en `journal.db` antes y después del envío en *paper*.
3. **Ejecutar pruebas sin red ni bróker real:**
   ```bash
   docker compose run --rm test
   ```
4. **Ejecutar simulaciones pesadas o levantar Paper Trading (cuando corresponda en fases habilitadas):**
   ```bash
   docker compose --profile sim run --rm simulator
   docker compose --profile broker up -d ib-gateway
   ```

## Criterios de verificación

- [ ] Las pruebas unitarias de `simulator.py` y del cliente de Paper Trading (`ibkr_client.py`) corren con mocks/fixtures mediante `docker compose run --rm test` sin requerir conexión real al bróker ni descargas de mercado en vivo.
- [ ] Existen pruebas que confirman la inclusión de `fees`, `slippage` y la ausencia de *look-ahead bias* en `simulator.py`.
- [ ] Existen pruebas negativas que verifican el bloqueo automático ante `TRADING_MODE=live`, `IBKR_MODE=live` o puerto `4001`, y el rechazo de órdenes que violen `config/politica.yaml`.
- [ ] Toda orden simulada o enviada deja registro con marca de tiempo, motivo y estado en `journal.db`.
- [ ] `ib-gateway` solo pertenece al perfil `broker` y no monta volúmenes de SQLite ni expone puertos al host.
