# Reglas del proyecto fin-agent
- Sigue `docs/PLAN.md` fase por fase. Se autoriza PostgreSQL + TimescaleDB en Docker propio (perfil `analytics`) como capa analítica complementaria a SQLite para mapas de calor, series exógenas y sentimiento de masas (sin Redis ni servicios administrados de pago; `personal.db` nunca se replica a TimescaleDB).
- Todo cálculo financiero, validación (`politica.yaml`) y simulación (`simulator.py`) debe ir en Python determinista con pruebas en `tests/`.
- Usa `journal_mode=DELETE` en `market.db`, `personal.db` y `journal.db` para compatibilidad con volúmenes `:ro`.
- Instala `torch` solo CPU desde `requirements.txt` usando `--extra-index-url https://download.pytorch.org/whl/cpu`.
- Nunca escribas claves reales en el código ni modifiques `.env`; trabaja solo con `.env.example` y datos sintéticos en `tests/fixtures/`.
- Respeta la gobernanza evolutiva de `config/governance_evolucion.yaml` al actualizar skills (`.agents/skills/*/SKILL.md`), catálogos (`config/rubros.yaml`) y playbooks, validando siempre con `docker compose build test && docker compose run --rm test`.
- Toda recomendación u orden sigue `.agents/skills/decision-protocol/SKILL.md` y `src/engine/decision_gate.py`.
- Tras cada cambio de código, verifica con `docker compose build test && docker compose run --rm test`.
