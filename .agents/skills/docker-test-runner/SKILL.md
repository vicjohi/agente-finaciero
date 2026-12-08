---
name: docker-test-runner
description: Construir la imagen del proyecto y ejecutar pruebas exclusivamente dentro de Docker sin instalar dependencias en el host ni tocar .env.
---

# Docker Test Runner

Skill reutilizable para construir y validar cualquier cambio en `fin-agent` dentro de contenedores Docker reproducibles, respetando las reglas de `AGENTS.md` y `docs/PLAN.md`.

## Cuándo usarlo

- Después de cualquier cambio en `Dockerfile`, `compose.yaml`, `requirements.txt`, `config/`, `src/` o `tests/`.
- Para verificar dependencias, usuario sin privilegios, modo de solo lectura y suite `pytest`.

## Reglas obligatorias

1. **Nunca instalar dependencias en el host:** no ejecutar `pip install`, `poetry`, `conda` ni crear entornos virtuales (`venv`) en el sistema operativo anfitrión. Todo se instala y ejecuta dentro del contenedor.
2. **Nunca modificar `.env` real ni filtrar secretos:** trabajar únicamente con `.env.example` y variables temporales de prueba en `tests/`.
3. **PyTorch solo CPU:** mantener `--extra-index-url https://download.pytorch.org/whl/cpu` en la primera línea de `requirements.txt` y fijar `torch==...+cpu` (sin CUDA).
4. **Sin servicios ni librerías fuera de `docs/PLAN.md`:** no agregar Redis ni dependencias no autorizadas; TimescaleDB (`timescaledb`, perfil `analytics`) y `ollama` (`local-llm`) son servicios locales opcionales y la suite `test` debe correr 100% offline sin depender de ellos.
5. **Mínimo privilegio y sistema de archivos de solo lectura:** preservar `USER app` (UID `10001`), `read_only: true`, `tmpfs: [/tmp]`, `cap_drop: [ALL]` y `NUMBA_CACHE_DIR=/tmp/numba_cache`.

## Procedimiento

1. **Construir la imagen Docker:**
   - Ejecutar `docker compose build test` (o `docker compose --profile test build`).
   - *Nota:* como todos los servicios en `compose.yaml` usan `profiles`, `docker compose build` sin argumentos no selecciona servicios; usar `docker compose build test` reconstruye la imagen compartida `fin-agent:local`.
2. **Ejecutar la suite de pruebas:**
   ```bash
   docker compose run --rm test
   ```
3. **Verificar `torch` solo CPU y usuario sin privilegios** (cuando cambien `Dockerfile` o `requirements.txt`):
   ```bash
   docker compose run --rm test python -c "import torch; assert '+cpu' in torch.__version__ and not torch.cuda.is_available(); print(torch.__version__)"
   docker compose run --rm test id
   ```
4. **Verificar salud básica de contenedores** (cuando cambie la infraestructura):
   ```bash
   docker compose run --rm agent python -m src.jobs.ping
   ```

## Criterios de verificación

- [ ] `docker compose build test` termina con código de salida `0` sin errores de resolución ni compilación.
- [ ] `docker compose run --rm test` finaliza con el 100% de las pruebas en verde y sin llamadas reales a internet.
- [ ] `torch.__version__` incluye `+cpu` y `torch.cuda.is_available()` devuelve `False`.
- [ ] `docker compose run --rm test id` devuelve `uid=10001(app)` (sin `root`).
- [ ] `git status` confirma que `.env` no fue creado ni modificado y que no se dejaron entornos locales en el host.
