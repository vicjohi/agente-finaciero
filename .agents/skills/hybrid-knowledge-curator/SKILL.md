---
name: hybrid-knowledge-curator
description: >-
  Ejecutar el ciclo híbrido entre agente local (Ollama) y revisor externo (Gemini) para redactar hipótesis por rubro, determinar causas políticas/climáticas/macro y destilar lecciones en LanceDB RAG.
---

# Hybrid Knowledge Curator

Skill para orquestar la colaboración entre el modelo local (`ollama:*`, costo \$0 en tokens) y el auditor externo (`gemini`), fortaleciendo la memoria del agente en `journal.db` y LanceDB.

## Cuándo usarlo

- Al analizar por qué un rubro o simulación respondió mejor o peor (choques políticos, climáticos, macro, de masas o cambiarios `PEN/USD`).
- Al invocar o modificar `src/agent/hybrid_review.py` o `src/jobs/review_hypothesis.py`.
- Al contrastar hipótesis locales con el modelo externo sin desbordar `MONTHLY_TOKEN_BUDGET`.

## Reglas obligatorias

1. **Local primero (*Local-First*):** los borradores exploratorios, escaneos de volumen alto y resúmenes rutinarios corren en `ollama` (`LLM_PROVIDER=hybrid`).
2. **Solo datos agregados al agente externo:** nunca enviar extractos bancarios crudos, saldos personales ni PII a Gemini; enviar únicamente `DETERMINISTIC_DATA` (métricas de simulación, mapa de calor, factores exógenos) y `<hipotesis_local>`.
3. **Respetar presupuesto y degradación limpia:** si `MONTHLY_TOKEN_BUDGET` se agota (`TokenBudgetExceededError`) o falta `GEMINI_API_KEY`, degradar automáticamente a `solo_local` (`hipotesis_local`) sin abortar el flujo de aprendizaje.
4. **Exigir evidencia causal:** toda hipótesis verificada debe distinguir `macro | politico | climatico | sectorial | fx | ruido` y marcar cualquier supuesto sin fuente fechada como hipótesis pendiente de validar.

## Procedimiento

1. **Reunir métricas deterministas:** obtener métricas de `src/engine/simulation_lab.py`, `src/engine/simulator.py` o `src/db/timescale.py`.
2. **Ejecutar revisión híbrida:**
   ```bash
   docker compose run --rm agent python -m src.jobs.review_hypothesis "<tema>" --sector "<rubro>" --simulation-id <id>
   ```
   *(Para correr sin gastar tokens externos, añadir `--local-only`.)*
3. **Verificar persistencia dual:** confirmar que el consenso quedó guardado en `hypothesis_reviews` (`journal.db`) e indexado en LanceDB (`hipotesis_revisada` cuando hubo crítica externa, o `hipotesis_local` en modo solo local; `hipotesis_verificada` se reserva para contraste posterior contra datos reales).
4. **Auditar recuperación en RAG:** comprobar que `search_documents()` y `answer_question()` recuperan la lección en consultas posteriores sobre ese rubro.

## Criterios de verificación

- [ ] Todas las llamadas LLM pasan exclusivamente por `src/agent/llm.py`.
- [ ] El revisor externo emite `VEREDICTO: confirmada | refinada | rechazada` y el resultado queda registrado en `hypothesis_reviews`.
- [ ] Las pruebas en `tests/test_hybrid_agent.py` pasan en verde dentro de `docker compose run --rm test`.
