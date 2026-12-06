---
name: financial-policy-validator
description: Implementar o modificar cálculos financieros, rebalanceos, costos, simulaciones y validaciones deterministas contra config/politica.yaml.
---

# Financial Policy Validator

Skill reutilizable para todo desarrollo o modificación del motor financiero determinista de `fin-agent`, garantizando cumplimiento estricto de `config/politica.yaml` y el principio *"Python calcula, el LLM explica"*.

## Cuándo usarlo

- Al crear o modificar módulos en `src/engine/` (`market_data.py`, `cashflow.py`, `rebalance.py`, `simulator.py`, `validator.py`, `metrics.py`).
- Al actualizar reglas, límites o universo de activos en `config/politica.yaml` y `config/politica_inversion.md`.
- Al agregar pruebas de validación de política, comisiones, spread o simulaciones pre-orden.

## Reglas obligatorias

1. **Python determinista, nunca el LLM:** ningún cálculo de pesos, desviaciones, liquidez, comisiones, spread, impuestos estimados ni *drawdown* puede delegarse al modelo de lenguaje.
2. **Fuente única de verdad de política:** toda regla cuantitativa debe leerse de `config/politica.yaml` (`moneda_base`, `benchmark_retorno`, `bloques`, `banda_rebalanceo`, `liquidez_meses_gasto`, `ter_max`, `costo_operacion_max_pct`, `universo_etfs`), manteniéndola alineada con `config/politica_inversion.md`.
3. **Prioridad de aportes y liquidez:**
   - Si la reserva de liquidez cae por debajo de `liquidez_meses_gasto`, priorizar reponerla antes de asignar a activos de riesgo.
   - Al rebalancear fuera de `±banda_rebalanceo`, priorizar aportes nuevos antes de vender posiciones existentes.
4. **Simular antes de operar:** cualquier propuesta de orden debe pasar por `validator.py` y `simulator.py` (*what-if* de pesos antes/después, comisiones, spread y *drawdown*) y requerir confirmación humana explícita.
5. **Solo datos sintéticos en pruebas:** usar fixtures reproducibles en `tests/fixtures/` sin extractos reales, claves reales ni llamadas a APIs externas.

## Procedimiento

1. **Revisar la política vigente:** leer `config/politica.yaml` y confirmar los límites afectados por el cambio.
2. **Implementar funciones puras en `src/engine/`:**
   - Separar claramente la lógica de cálculo (sin efectos secundarios ni llamadas de red) de la capa de E/S.
   - Devolver estructuras explícitas con las cifras exactas y, en validaciones, la lista detallada de reglas incumplidas.
3. **Crear o actualizar datos sintéticos en `tests/fixtures/`:**
   - Cubrir casos nominales (dentro de banda) y casos límite (ruptura de banda del 5%, exceso en bloque satélite > 25%, activo individual > 5%, núcleo < 70%, liquidez < 6 meses, TER > `ter_max`, costo de operación > `costo_operacion_max_pct`).
4. **Escribir pruebas deterministas en `tests/`** y ejecutar la verificación dentro de Docker:
   ```bash
   docker compose build test
   docker compose run --rm test
   ```

## Criterios de verificación

- [ ] Todos los cálculos y validaciones viven en funciones deterministas dentro de `src/engine/` sin invocar a `src/agent/llm.py`.
- [ ] Cada límite de `config/politica.yaml` tiene pruebas positivas (aprobado) y negativas (rechazado) usando datos sintéticos de `tests/fixtures/`.
- [ ] Los cálculos son reproducibles (mismas entradas producen exactamente las mismas salidas numéricas).
- [ ] `config/politica_inversion.md` y `config/politica.yaml` no presentan contradicciones.
- [ ] `docker compose run --rm test` pasa completamente en verde.
