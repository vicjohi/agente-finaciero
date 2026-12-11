# Política de Inversión Personal (IPS)

> **Aviso:** Este documento define reglas personales de disciplina financiera para el agente. No constituye asesoría financiera, legal ni tributaria. Toda regla estructurada se valida de forma determinista contra `config/politica.yaml`.

---

## 1. Propósito, horizonte y moneda base

- **Objetivo:** Hacer crecer el patrimonio real en soles (`PEN`) a largo plazo mediante una cartera diversificada, de bajo costo y gestión pasiva disciplinada.
- **Horizonte de inversión:** Largo plazo (≥ 10 años) para el portafolio invertido.
- **Moneda base de referencia y consolidación:** `PEN` (soles peruanos). Los ETFs globales se cotizan en `USD` y toda valoración, tamaño de orden, costo y desempeño se convierte y consolida a `PEN` al tipo de cambio del corte (`PEN/USD`, referencia `bcrp_interbancario`).
- **Cartera objetivo explícita (`config/objetivo.yaml`, Nivel 3):** la desviación y el rebalanceo se miden siempre contra `config/objetivo.yaml` validado frente a esta política (nunca contra la cartera actual ni contra un 80/20 sin satélites).
- **Privacidad hacia LLM externo (`D7`):** por defecto opera el modelo local (`LLM_PROVIDER=hybrid`); si se consulta un LLM externo, solo se envían pesos porcentuales, métricas y el estado del control (nunca saldos ni montos absolutos).
- **Principio rector:** *Python calcula, el LLM explica.* Ninguna orden se ejecuta sin validación determinista, simulación previa en `PEN` y confirmación humana explícita.

---

## 2. Benchmark pasivo de referencia

El desempeño del portafolio se compara contra un **benchmark pasivo 80/20** consolidado y medido en `PEN` (activos cotizados en `USD` convertidos a soles al tipo de cambio de mercado):

| Componente | Proxy de referencia | Peso objetivo |
| --- | --- | --- |
| Renta variable global | `VWRA` (FTSE All-World UCITS Acc, cotizado en USD) | 80% |
| Renta fija global grado de inversión | `BONOS_GLOBAL` (proxy `AGGU`, Global Aggregate Bond UCITS USD Hedged Acc) | 20% |

Las evaluaciones de resultado financiero se realizan únicamente en ventanas de **12 meses o más** para evitar decisiones reactivas por ruido de corto plazo.

---

## 3. KPIs de conducta (proceso sobre resultado)

El éxito operativo del sistema se mide primero por disciplina de proceso (evaluada a 30 y 90 días):

1. **Tasa de ahorro mensual:** mantener un ahorro sistemático mínimo objetivo (ej. ≥ 20% del ingreso neto mensual en `PEN`) antes de destinar excedentes a satélites.
2. **Adherencia a aportes periódicos:** acumular aportes en `PEN` sin intentar *market timing* hasta alcanzar el mínimo operativo de `S/ 3,000` por orden cuando fraccionar tickets menores exceda el tope de costo (`D10`).
3. **Baja rotación y cero operaciones impulsivas:** limitar las operaciones discrecionales fuera del plan; toda orden debe tener tesis registrada en `journal.db` antes de ejecutarse.
4. **Cumplimiento estricto de bandas:** no rebalancear dentro de la banda de tolerancia (±5%) para evitar costos e impuestos innecesarios.
5. **Control de costos todo incluido (`costo_operacion_incluye_fx: true`, `D10`):** mantener el TER ponderado de la cartera por debajo de `0.25%` anual y el costo total por operación (tarifa IBKR LSE USD **Tiered**: `0.05%` con mínimo `~US$ 1.90` incl. tasas de bolsa + slippage `0.05%` + spread cambiario `PEN/USD` real de `0.35%`) por debajo de `0.65%`.
6. **Revisión del diario de decisiones:** revisar mensualmente calidad del proceso (30/90 días) y anualmente resultados en `PEN` frente al benchmark (12+ meses).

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

- **Colchón mínimo obligatorio:** **6 meses de gasto mensual consolidado en `PEN`** (`liquidez_meses_gasto: 6` / `liquidez.meses_gasto: 6`).
- **Contabilización por moneda y descuento cambiario (`haircut_etf_usd_pct: 0.10`):**
  - El efectivo y cuentas remuneradas de liquidez inmediata en **`PEN`** se contabilizan al **100%**.
  - Los ETFs de letras del Tesoro de EE. UU. de muy corto plazo cotizados en `USD` (ej. `IB01`) se contabilizan con un **haircut de 10%** (**90%** de su valor equivalente en `PEN`) para absorber fricción y volatilidad cambiaria ante un retiro de emergencia en soles.
- **Regla de prioridad:** si la reserva de liquidez ajustada cae por debajo de 6 meses de gasto, los nuevos aportes se destinan primero a reponerla antes de comprar renta variable o satélites.

---

## 6. Reglas de rebalanceo y costos

- **Banda de rebalanceo:** **±5%** (`banda_rebalanceo: 0.05`) sobre el peso objetivo de cada bloque o posición objetivo.
- **Prioridad de aportes nuevos:** ante una desviación que rompa la banda, se prioriza dirigir **aportes nuevos** hacia los activos subponderados sin vender posiciones existentes, minimizando comisiones, spread cambiario e impacto fiscal.
- **Regla de acumulación y concentración de ticket mínimo (`aporte_minimo_pen: 3000`, `D9`/`D10`):** con spread cambiario `PEN/USD` de `0.35%`, slippage de `0.05%` y comisión mínima real IBKR LSE USD **Tiered** (`US$ 1.90` incl. tasas de bolsa, sección `costos` en `config/politica.yaml`), los aportes en soles menores a `S/ 3,000` (o cuyo costo con mínimo supere `0.65%`) quedan en `NO_ACTUAR` y se acumulan en caja `PEN` remunerada; al superar el mínimo, el optimizador concentra la orden en 1 ETF por déficit dentro del tope `0.65%` y rota satélites dentro de la banda `±5%`.
- **Venta solo por exceso severo o cambio estructural:** solo se venden posiciones si el aporte nuevo no alcanza para corregir una ruptura sostenida de banda o un límite máximo de política.
- **Límites de costo (`D8` / `D10`):**
  - TER máximo por ETF: **0.25%** (`ter_max: 0.0025`).
  - Costo máximo estimado por operación todo incluido (`costo_operacion_incluye_fx: true`): **0.65%** (`costo_operacion_max_pct: 0.0065`), sumando `costos.fee_pct` (`0.05%` Tiered, con mínimo `costos.min_fee_usd: 1.90`), `costos.slippage_pct` (`0.05%`) y spread cambiario real de **0.35%** (`fx.spread_compra_pct: 0.0035`, `fx.spread_venta_pct: 0.0035`).

---

## 7. Universo inicial elegible (12 ETFs UCITS / globales)

Preferencia por ETFs domiciliados en Irlanda (UCITS) y de acumulación (`Acc`) cotizados en `USD` vía Interactive Brokers para eficiencia operativa y tributaria, siempre medidos y reportados en `PEN`.

| Ticker | Nombre | Domicilio / Tipo | Bloque | Categoría | TER aprox. |
| --- | --- | --- | --- | --- | --- |
| `VWRA` | Vanguard FTSE All-World UCITS ETF (USD) Acc | IE / UCITS Acc | Núcleo | Renta variable global | 0.22% |
| `IWDA` | iShares Core MSCI World UCITS ETF (USD) Acc | IE / UCITS Acc | Núcleo | Renta variable desarrollados | 0.20% |
| `CSPX` | iShares Core S&P 500 UCITS ETF (USD) Acc | IE / UCITS Acc | Núcleo | Renta variable EE. UU. | 0.07% |
| `EIMI` | iShares Core MSCI EM IMI UCITS ETF (USD) Acc | IE / UCITS Acc | Núcleo | Renta variable emergentes | 0.18% |
| `EXUS` | Xtrackers MSCI World ex USA UCITS ETF (USD) Acc | IE / UCITS Acc | Núcleo | Renta variable desarrollados ex-EE. UU. | 0.15% |
| `AGGU` | iShares Core Global Aggregate Bond UCITS ETF (USD Hedged) Acc | IE / UCITS Acc | Núcleo | Renta fija global grado inversión | 0.10% |
| `IBTA` | iShares $ Treasury Bond 1-3yr UCITS ETF (USD) Acc | IE / UCITS Acc | Núcleo | Renta fija Tesoro EE. UU. corto plazo | 0.07% |
| `IB01` | iShares $ Treasury Bond 0-1yr UCITS ETF (USD) Acc | IE / UCITS Acc | Liquidez | T-Bills EE. UU. (90% tras haircut 10%) | 0.07% |
| `DTLA` | iShares $ Treasury Bond 20+yr UCITS ETF (USD) Acc | IE / UCITS Acc | Satélite | Renta fija Tesoro EE. UU. larga duración | 0.07% |
| `LQDA` | iShares $ Corp Bond UCITS ETF (USD) Acc | IE / UCITS Acc | Satélite | Crédito corporativo grado inversión | 0.20% |
| `IUIT` | iShares S&P 500 Information Technology Sector UCITS ETF (USD) Acc | IE / UCITS Acc | Satélite | Sector tecnología EE. UU. | 0.15% |
| `IGLN` | iShares Physical Gold ETC (USD) | IE / ETC | Satélite | Oro físico (cobertura) | 0.12% |

---

## 8. Reglas fiscales y vigencia

- **Vigencia de esta versión:** `2026-12-10` (revisión anual obligatoria o ante cambio material de ingresos, residencia fiscal o situación familiar; aprobada con decisiones Nivel 3 D1–D10).
- **Criterios generales (verificar con contador local):**
  - Preferir ETFs UCITS domiciliados en Irlanda de acumulación para evitar retenciones del 30% sobre dividendos de EE. UU. y reducir eventos tributarios recurrentes.
  - Registrar fecha, monto, tipo de cambio y costo base en `PEN` de cada operación en `personal.db` para trazabilidad tributaria en Perú.
  - Priorizar rebalanceo con aportes nuevos para diferir realización de ganancias de capital.
