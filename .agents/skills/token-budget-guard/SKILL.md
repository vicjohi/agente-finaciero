---
name: token-budget-guard
description: Auditar cualquier llamada al LLM o uso de embeddings locales para garantizar puerta única en src/agent/llm.py, registro en llm_usage, corte por MONTHLY_TOKEN_BUDGET y HF_HUB_OFFLINE=1.
---

# Token Budget Guard

Skill reutilizable para auditar y controlar el consumo de tokens del LLM y la operación offline de embeddings locales en `fin-agent`.

## Cuándo usarlo

- Al agregar o modificar cualquier módulo que invoque al LLM (`src/agent/`, `src/jobs/`).
- Al tocar `src/agent/llm.py`, `src/db/vector_store.py`, `src/jobs/fetch_models.py` o variables de entorno relacionadas con modelos en `compose.yaml` y `.env.example`.
- Al revisar herramientas del agente (`MAX_TOOL_CALLS`, carga diferida de embeddings y registro en `llm_usage`).

## Reglas obligatorias

1. **Puerta única al LLM (`src/agent/llm.py`):** toda llamada a Gemini (o futuro proveedor local como Ollama) debe pasar exclusivamente por `ask()` en `src/agent/llm.py`. Prohibido instanciar `google.genai.Client` o llamar a APIs de LLM desde otros módulos.
2. **Registro obligatorio en `llm_usage`:** cada invocación debe registrar `timestamp`, `year_month`, `model`, `prompt_tokens`, `completion_tokens`, `total_tokens` y `purpose` en la tabla `llm_usage` de `journal.db`.
3. **Corte automático por presupuesto mensual:** antes de cada llamada, verificar el acumulado del mes actual contra `MONTHLY_TOKEN_BUDGET` y abortar con `TokenBudgetExceededError` si el uso alcanza o supera el tope, sin consumir red ni tokens adicionales.
4. **Uso eficiente de modelos y herramientas:**
   - Usar `light=True` (`LLM_MODEL_LIGHT`) para tareas simples (clasificación, ping, resúmenes cortos) y el modelo principal (`LLM_MODEL`) solo cuando sea necesario.
   - Respetar `MAX_TOOL_CALLS` y enviar solo agregados/vistas SQL (nunca tablas crudas completas ni secretos).
5. **Embeddings locales offline y con carga diferida:**
   - Mantener `HF_HUB_OFFLINE: '1'` por defecto en `compose.yaml`; solo el servicio `fetch-models` (perfil `setup`) puede ejecutar con `HF_HUB_OFFLINE: '0'`.
   - Mantener *lazy loading* de `sentence-transformers` / `BAAI/bge-m3` para no cargar `torch` ni consumir 3–4 GB de RAM en servicios que no usan RAG (como `watcher`).

## Procedimiento

1. **Auditar importaciones de LLM:** comprobar que `google.genai` solo se importe dentro de `src/agent/llm.py`.
2. **Auditar configuración de `compose.yaml` y `.env.example`:**
   - Confirmar `HF_HUB_OFFLINE: '1'` en `x-base` y `HF_HUB_OFFLINE: '0'` únicamente en `fetch-models`.
   - Confirmar que `MONTHLY_TOKEN_BUDGET`, `MAX_TOOL_CALLS`, `LLM_MODEL`, `LLM_MODEL_LIGHT` y `EMBEDDING_MODEL` estén documentados en `.env.example` sin claves reales.
3. **Auditar carga diferida de embeddings:** verificar que importar `src/jobs/fetch_models.py` o `src/db/vector_store.py` no cargue el modelo ni `torch` hasta que se invoque explícitamente la función correspondiente.
4. **Probar sin red en Docker:**
   - Verificar en `tests/` con cliente simulado que `ask()` registra tokens en `llm_usage`, bloquea al superar `MONTHLY_TOKEN_BUDGET` y reinicia el conteo al cambiar de mes.
   ```bash
   docker compose build test
   docker compose run --rm test
   ```

## Criterios de verificación

- [ ] Ningún archivo fuera de `src/agent/llm.py` importa `google.genai` ni realiza llamadas directas a APIs de LLM.
- [ ] Toda llamada a `ask()` queda registrada en `llm_usage` (`journal.db`) y respeta el corte automático en `MONTHLY_TOKEN_BUDGET`.
- [ ] En `compose.yaml`, `HF_HUB_OFFLINE: '1'` rige por defecto y solo `fetch-models` establece `'0'`.
- [ ] Los embeddings usan carga diferida (*lazy loading*) y las pruebas unitarias pasan sin acceso a internet ni claves reales.
- [ ] `docker compose run --rm test` finaliza en verde.
