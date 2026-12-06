# Reglas del proyecto fin-agent
- Sigue estrictamente `docs/PLAN.md` fase por fase. No agregues Postgres, Redis ni librerías fuera del plan.
- Todo cálculo financiero, validación (`politica.yaml`) y simulación (`simulator.py`) debe ir en Python determinista con pruebas en `tests/`.
- Usa `journal_mode=DELETE` en `market.db` y `personal.db` para compatibilidad con volúmenes `:ro`.
- Instala `torch` solo CPU desde `requirements.txt` usando `--extra-index-url https://download.pytorch.org/whl/cpu`.
- Nunca escribas claves reales en el código ni modifiques `.env`; trabaja solo con `.env.example` y datos sintéticos en `tests/fixtures/`.
- Tras cada cambio de código, verifica con `docker compose run --rm test`.
