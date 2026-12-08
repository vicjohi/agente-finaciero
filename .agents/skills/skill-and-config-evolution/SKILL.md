---
name: skill-and-config-evolution
description: >-
  Evaluar y ejecutar actualizaciones evolutivas en skills (.agents/skills/), catálogo de rubros (config/rubros.yaml) y playbooks respetando los 3 niveles de config/governance_evolucion.yaml.
---

# Skill and Config Evolution

Skill de meta-gobernanza que define **cuándo el agente puede actualizar sus propios archivos de conocimiento** y cuándo debe pedir confirmación humana antes de cambiar reglas del proyecto.

## Cuándo usarlo

- Cuando el agente detecta un patrón repetido en post-mortems o revisiones híbridas que justifica ampliar `config/rubros.yaml`, crear/refinar un `SKILL.md` o ajustar un flujo de análisis.
- Antes de proponer o aplicar cualquier cambio en `.agents/skills/`, `config/rubros.yaml`, `config/politica.yaml` o `AGENTS.md`.

## Matriz de decisión (`config/governance_evolucion.yaml`)

1. **Nivel 1 — Autónomo (sin aprobación previa):**
   - Ingestar datos en `market.db` / `timescaledb`, registrar simulaciones/revisiones en `journal.db` e indexar lecciones o hipótesis en LanceDB.
2. **Nivel 2 — Propuesta validada por evidencia independiente + tests (solo conocimiento sectorial no-guardrail):**
   - Artefactos: `config/rubros.yaml`, playbooks sectoriales y skills analíticos (`timescaledb-analytics-architect`, `hybrid-knowledge-curator`).
   - Requisitos obligatorios:
     1. Al menos **2 periodos o fuentes independientes concordantes** en `simulation_reviews` o `hypothesis_reviews` (`journal.db`). (`pytest` valida el código, no que una hipótesis sea financieramente cierta.)
     2. Consenso híbrido (`review_hypothesis`) cuando el presupuesto externo esté disponible.
     3. Suite completa `docker compose build test && docker compose run --rm test` pasando al 100% tras el cambio.
     4. Mantener estructura YAML válida (`name` en minúsculas con guiones y `description` en tercera persona para todo `SKILL.md`).
3. **Nivel 3 — Confirmación humana obligatoria (prohibido auto-modificar):**
   - `config/politica.yaml` (límites Núcleo/Satélite, `ter_max`, `liquidez_meses_gasto`, universo ejecutable), `config/politica_inversion.md`, `config/decision.yaml`, `config/governance_evolucion.yaml`, `AGENTS.md`, skills de guardrails (`decision-protocol`, `data-quality-gate`, `backtest-paper-guard`, `token-budget-guard`, `sqlite-ro-auditor`, `financial-policy-validator`, `skill-and-config-evolution`), `.env`, `IBKR_MODE` y cualquier orden en `ib-gateway`.

## Procedimiento

1. **Clasificar el cambio** consultando `config/governance_evolucion.yaml`. Si cae en Nivel 3, presentar la propuesta con evidencia y detenerse a esperar confirmación explícita del usuario.
2. **Verificar evidencia en `journal.db`** (post-mortems y revisiones híbridas) si es Nivel 2.
3. **Aplicar la actualización de forma minimalista**, manteniendo divulgación progresiva en `SKILL.md` (conciso, con checklists verificables).
4. **Validar en Docker:**
   ```bash
   docker compose build test
   docker compose run --rm test
   ```

## Criterios de verificación

- [ ] Ningún archivo de Nivel 3 (`config/politica.yaml`, `AGENTS.md`, `.env`) fue modificado sin orden explícita del usuario.
- [ ] Todo `SKILL.md` creado o actualizado conserva frontmatter válido (`name`, `description`) y criterios verificables.
- [ ] `docker compose run --rm test` finaliza con el 100% de pruebas en verde.
