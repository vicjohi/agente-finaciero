# Política de Inversión Personal (IPS)

> **Aviso:** Este documento define reglas personales de disciplina financiera para el agente. No constituye asesoría financiera, legal ni tributaria. Toda regla estructurada se valida de forma determinista contra `config/politica.yaml`.

---

## 1. Propósito, horizonte y moneda base

- **Objetivo:** Hacer crecer el patrimonio real a largo plazo mediante una cartera diversificada, de bajo costo y gestión pasiva disciplinada.
- **Horizonte de inversión:** Largo plazo (≥ 10 años) para el portafolio invertido.
- **Moneda base de referencia y consolidación:** `USD`.
- **Principio rector:** *Python calcula, el LLM explica.* Ninguna orden se ejecuta sin validación determinista, simulación previa y confirmación humana explícita.

---

## 2. Benchmark pasivo de referencia

El desempeño del portafolio se compara contra un **benchmark pasivo 80/20** en `USD`:

| Componente | Proxy de referencia | Peso objetivo |
| --- | --- | --- |
| Renta variable global | `VWRA` (FTSE All-World UCITS Acc) | 80% |
| Renta fija global grado de inversión | `BONOS_GLOBAL` (proxy `AGGU`, Global Aggregate Bond UCITS USD Hedged Acc) | 20% |

Las evaluaciones de resultado financiero se realizan únicamente en ventanas de **12 meses o más** para evitar decisiones reactivas por ruido de corto plazo.

---

## 3. KPIs de conducta (proceso sobre resultado)

El éxito operativo del sistema se mide primero por disciplina de proceso (evaluada a 30 y 90 días):

1. **Tasa de ahorro mensual:** mantener un ahorro sistemático mínimo objetivo (ej. ≥ 20% del ingreso neto mensual) antes de destinar excedentes a satélites.
2. **Adherencia a aportes periódicos:** ejecutar el aporte programado mes a mes sin intentar *market timing*.
3. **Baja rotación y cero operaciones impulsivas:** limitar las operaciones discrecionales fuera del plan; toda orden debe tener tesis registrada en `journal.db` antes de ejecutarse.
4. **Cumplimiento estricto de bandas:** no rebalancear dentro de la banda de tolerancia (±5%) para evitar costos e impuestos innecesarios.
5. **Control de costos:** mantener el TER ponderado de la cartera por debajo de `0.25%` anual y el costo total por operación (comisión + spread) por debajo de `0.50%`.
6. **Revisión del diario de decisiones:** revisar mensualmente calidad del proceso (30/90 días) y anualmente resultados frente al benchmark (12+ meses).

---

## 4. Estructura de bloques (Núcleo / Satélite)

| Bloque | Regla de asignación | Propósito |
| --- | --- | --- |
| **Núcleo (`nucleo`)** | Mínimo **70%**, máximo **90%** del portafolio invertido | Capturar el retorno de mercado global con ETFs amplios, líquidos y acumulativos (UCITS) |
| **Satélites (`satelites`)** | Máximo **25%** en conjunto y máximo **5%** por activo individual | Exposiciones tácticas o diversificadores complementarios (factores, sectores, oro, duración) bajo tesis explícita |

- La suma del portafolio invertido (núcleo + satélites) debe ser 100%, respetando siempre el piso de 70% para el núcleo.
- Ningún instrumento individual del bloque satélite puede superar el 5% del portafolio invertido.
- No se utiliza apalancamiento, derivados especulativos ni compras con margen.

---

## 5. Reserva de liquidez

- **Colchón mínimo obligatorio:** **6 meses de gasto mensual consolidado** (`liquidez_meses_gasto: 6`).
- **Instrumentos permitidos:** cuentas remuneradas de liquidez inmediata o ETFs de letras del Tesoro de EE. UU. de muy corto plazo (ej. `IB01` / `IBTA`).
- **Regla de prioridad:** si la reserva de liquidez cae por debajo de 6 meses de gasto, los nuevos aportes se destinan primero a reponerla antes de comprar renta variable o satélites.

---

## 6. Reglas de rebalanceo y costos

- **Banda de rebalanceo:** **±5%** (`banda_rebalanceo: 0.05`) sobre el peso objetivo de cada bloque o posición objetivo.
- **Prioridad de aportes nuevos:** ante una desviación que rompa la banda, se prioriza dirigir **aportes nuevos** hacia los activos subponderados sin vender posiciones existentes, minimizando comisiones e impacto fiscal.
- **Venta solo por exceso severo o cambio estructural:** solo se venden posiciones si el aporte nuevo no alcanza para corregir una ruptura sostenida de banda o un límite máximo de política.
- **Límites de costo:**
  - TER máximo por ETF: **0.25%** (`ter_max: 0.0025`).
  - Costo máximo estimado por operación (comisión + spread cambiario/mercado): **0.50%** (`costo_operacion_max_pct: 0.005`).

---

## 7. Universo inicial elegible (12 ETFs UCITS / globales)

Preferencia por ETFs domiciliados en Irlanda (UCITS) y de acumulación (`Acc`) negociados en `USD` vía Interactive Brokers para eficiencia operativa y tributaria.

| Ticker | Nombre | Domicilio / Tipo | Bloque | Categoría | TER aprox. |
| --- | --- | --- | --- | --- | --- |
| `VWRA` | Vanguard FTSE All-World UCITS ETF (USD) Acc | IE / UCITS Acc | Núcleo | Renta variable global | 0.22% |
| `IWDA` | iShares Core MSCI World UCITS ETF (USD) Acc | IE / UCITS Acc | Núcleo | Renta variable desarrollados | 0.20% |
| `CSPX` | iShares Core S&P 500 UCITS ETF (USD) Acc | IE / UCITS Acc | Núcleo | Renta variable EE. UU. | 0.07% |
| `EIMI` | iShares Core MSCI EM IMI UCITS ETF (USD) Acc | IE / UCITS Acc | Núcleo | Renta variable emergentes | 0.18% |
| `EXUS` | Xtrackers MSCI World ex USA UCITS ETF (USD) Acc | IE / UCITS Acc | Núcleo | Renta variable desarrollados ex-EE. UU. | 0.15% |
| `AGGU` | iShares Core Global Aggregate Bond UCITS ETF (USD Hedged) Acc | IE / UCITS Acc | Núcleo | Renta fija global grado inversión | 0.10% |
| `IBTA` | iShares $ Treasury Bond 1-3yr UCITS ETF (USD) Acc | IE / UCITS Acc | Núcleo | Renta fija Tesoro EE. UU. corto plazo | 0.07% |
| `IB01` | iShares $ Treasury Bond 0-1yr UCITS ETF (USD) Acc | IE / UCITS Acc | Liquidez | T-Bills EE. UU. (equivalente efectivo) | 0.07% |
| `DTLA` | iShares $ Treasury Bond 20+yr UCITS ETF (USD) Acc | IE / UCITS Acc | Satélite | Renta fija Tesoro EE. UU. larga duración | 0.07% |
| `LQDA` | iShares $ Corp Bond UCITS ETF (USD) Acc | IE / UCITS Acc | Satélite | Crédito corporativo grado inversión | 0.20% |
| `IUIT` | iShares S&P 500 Information Technology Sector UCITS ETF (USD) Acc | IE / UCITS Acc | Satélite | Sector tecnología EE. UU. | 0.15% |
| `IGLN` | iShares Physical Gold ETC (USD) | IE / ETC | Satélite | Oro físico (cobertura) | 0.12% |

---

## 8. Reglas fiscales y vigencia

- **Vigencia de esta versión:** `2026-12-05` (revisión anual obligatoria o ante cambio material de ingresos, residencia fiscal o situación familiar).
- **Criterios generales (verificar con contador local):**
  - Preferir ETFs UCITS domiciliados en Irlanda de acumulación para evitar retenciones del 30% sobre dividendos de EE. UU. y reducir eventos tributarios recurrentes.
  - Registrar fecha, monto, tipo de cambio y costo base de cada operación en `personal.db` para trazabilidad de ganancias de capital.
  - Priorizar rebalanceo con aportes nuevos para diferir realización de ganancias de capital.
