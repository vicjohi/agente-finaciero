"""Validador 100% determinista contra config/politica.yaml."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from src.db.schema import connect_sqlite

DEFAULT_POLICY_PATH = Path("config/politica.yaml")
DEFAULT_OBJECTIVE_PATH = Path("config/objetivo.yaml")
_EPSILON = 1e-9


@dataclass(frozen=True)
class PolicyAlert:
    """Alerta estructurada producida por el validador determinista."""

    code: str
    severity: str  # "ERROR" o "WARNING"
    rule: str
    message: str
    actual: float
    limit: float
    asset: str | None = None


@dataclass(frozen=True)
class ValidationResult:
    """Resultado consolidado de la validación de política."""

    approved: bool
    alerts: list[PolicyAlert] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)


def load_policy(policy_path: str | Path | None = None) -> dict[str, Any]:
    """Carga y valida la presencia básica de config/politica.yaml."""
    path = Path(policy_path or DEFAULT_POLICY_PATH)
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró el archivo de política: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Formato inválido en {path}")
    return data


def load_target_portfolio(
    objetivo_path: str | Path | None = None,
    *,
    policy: dict[str, Any] | None = None,
    policy_path: str | Path | None = None,
) -> dict[str, float]:
    """Carga y valida config/objetivo.yaml contra politica.yaml (falla cerrado)."""
    path = Path(objetivo_path or DEFAULT_OBJECTIVE_PATH)
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró el archivo de cartera objetivo: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("pesos_objetivo"), dict):
        raise ValueError(f"Formato inválido en '{path}': falta mapeo 'pesos_objetivo'.")

    raw_weights = data["pesos_objetivo"]
    if not raw_weights:
        raise ValueError(f"'{path}': 'pesos_objetivo' no puede estar vacío.")

    cfg = policy if policy is not None else load_policy(policy_path)
    etf_lookup: dict[str, dict[str, Any]] = {
        str(etf["ticker"]).strip().upper(): etf
        for etf in cfg.get("universo_etfs", [])
    }

    normalized: dict[str, float] = {}
    block_sums = {"nucleo": 0.0, "satelites": 0.0}
    sat_weights: dict[str, float] = {}
    asset_ters: dict[str, float] = {}

    for raw_t, raw_w in raw_weights.items():
        ticker = str(raw_t).strip().upper()
        if isinstance(raw_w, bool):
            raise ValueError(f"Peso inválido para {ticker} en '{path}': {raw_w!r}")
        w = float(raw_w)
        if not math.isfinite(w) or w <= 0:
            raise ValueError(f"Peso debe ser finito y positivo para {ticker} en '{path}': {raw_w!r}")
        if ticker not in etf_lookup:
            raise ValueError(f"Ticker '{ticker}' en '{path}' no existe en universo_etfs de politica.yaml.")
        meta = etf_lookup[ticker]
        bloque = str(meta.get("bloque", "")).strip().lower()
        if bloque not in {"nucleo", "satelites"}:
            raise ValueError(
                f"Ticker '{ticker}' en '{path}' tiene bloque '{bloque}' (solo nucleo o satelites permitidos)."
            )
        normalized[ticker] = normalized.get(ticker, 0.0) + w
        block_sums[bloque] += w
        if bloque == "satelites":
            sat_weights[ticker] = sat_weights.get(ticker, 0.0) + w
        if "ter" in meta:
            asset_ters[ticker] = float(meta["ter"])

    total = sum(normalized.values())
    if abs(total - 1.0) > 1e-4:
        raise ValueError(f"'{path}': la suma de pesos_objetivo debe ser 1.0 (actual={total:.6f}).")

    res = validate_portfolio(
        policy=cfg,
        block_weights=block_sums,
        satellite_weights=sat_weights if sat_weights else None,
        asset_ters=asset_ters if asset_ters else None,
    )
    if not res.approved:
        errs = "; ".join(f"{a.code}: {a.message}" for a in res.alerts if a.severity == "ERROR")
        raise ValueError(f"Cartera objetivo en '{path}' incumple politica.yaml: {errs}")

    return normalized


def validate_portfolio(
    *,
    policy: dict[str, Any] | None = None,
    policy_path: str | Path | None = None,
    asset_weights: dict[str, float] | None = None,
    target_weights: dict[str, float] | None = None,
    block_weights: dict[str, float] | None = None,
    satellite_weights: dict[str, float] | None = None,
    liquidity_months: float | None = None,
    asset_ters: dict[str, float] | None = None,
    proposed_trades: list[dict[str, Any]] | None = None,
) -> ValidationResult:
    """Evalúa de forma determinista el cumplimiento estricto de config/politica.yaml."""
    cfg = policy if policy is not None else load_policy(policy_path)
    alerts: list[PolicyAlert] = []

    banda = float(cfg["banda_rebalanceo"])
    min_liq = float(cfg["liquidez_meses_gasto"])
    ter_max = float(cfg["ter_max"])
    max_trade_cost = float(cfg["costo_operacion_max_pct"])

    bloques = cfg.get("bloques", {})
    nucleo_cfg = bloques.get("nucleo", {})
    sat_cfg = bloques.get("satelites", {})
    nucleo_min = float(nucleo_cfg.get("min", 0.70))
    nucleo_max = float(nucleo_cfg.get("max", 0.90))
    sat_max_total = float(sat_cfg.get("max_total", 0.25))
    sat_max_asset = float(sat_cfg.get("max_por_activo", 0.05))

    # 1. Banda de rebalanceo por activo (actual vs objetivo).
    max_deviation = 0.0
    if asset_weights is not None and target_weights is not None:
        all_tickers = sorted(set(asset_weights.keys()) | set(target_weights.keys()))
        for ticker in all_tickers:
            actual_w = float(asset_weights.get(ticker, 0.0))
            target_w = float(target_weights.get(ticker, 0.0))
            dev = abs(actual_w - target_w)
            max_deviation = max(max_deviation, dev)
            if dev > banda + _EPSILON:
                alerts.append(
                    PolicyAlert(
                        code="REBALANCE_BAND_EXCEEDED",
                        severity="ERROR",
                        rule="banda_rebalanceo",
                        message=(
                            f"{ticker}: desviación de {dev:.2%} supera la banda "
                            f"permitida de ±{banda:.2%} (actual={actual_w:.2%}, "
                            f"objetivo={target_w:.2%})."
                        ),
                        actual=round(dev, 6),
                        limit=banda,
                        asset=ticker,
                    )
                )

    # 2. Límites de bloques (núcleo y satélites).
    if block_weights is not None:
        nucleo_w = float(block_weights.get("nucleo", 0.0))
        sat_w = float(block_weights.get("satelites", 0.0))

        if nucleo_w < nucleo_min - _EPSILON:
            alerts.append(
                PolicyAlert(
                    code="NUCLEO_BELOW_MIN",
                    severity="ERROR",
                    rule="bloques.nucleo.min",
                    message=(
                        f"Bloque núcleo ({nucleo_w:.2%}) por debajo del mínimo "
                        f"permitido ({nucleo_min:.2%})."
                    ),
                    actual=round(nucleo_w, 6),
                    limit=nucleo_min,
                    asset="nucleo",
                )
            )
        if nucleo_w > nucleo_max + _EPSILON:
            alerts.append(
                PolicyAlert(
                    code="NUCLEO_ABOVE_MAX",
                    severity="ERROR",
                    rule="bloques.nucleo.max",
                    message=(
                        f"Bloque núcleo ({nucleo_w:.2%}) supera el máximo "
                        f"permitido ({nucleo_max:.2%})."
                    ),
                    actual=round(nucleo_w, 6),
                    limit=nucleo_max,
                    asset="nucleo",
                )
            )
        if sat_w > sat_max_total + _EPSILON:
            alerts.append(
                PolicyAlert(
                    code="SATELITES_ABOVE_MAX_TOTAL",
                    severity="ERROR",
                    rule="bloques.satelites.max_total",
                    message=(
                        f"Bloque satélites ({sat_w:.2%}) supera el máximo total "
                        f"permitido ({sat_max_total:.2%})."
                    ),
                    actual=round(sat_w, 6),
                    limit=sat_max_total,
                    asset="satelites",
                )
            )

    if satellite_weights is not None:
        for ticker, weight in sorted(satellite_weights.items()):
            w_val = float(weight)
            if w_val > sat_max_asset + _EPSILON:
                alerts.append(
                    PolicyAlert(
                        code="SATELITE_ASSET_ABOVE_MAX",
                        severity="ERROR",
                        rule="bloques.satelites.max_por_activo",
                        message=(
                            f"Satélite {ticker} ({w_val:.2%}) supera el límite "
                            f"individual de {sat_max_asset:.2%}."
                        ),
                        actual=round(w_val, 6),
                        limit=sat_max_asset,
                        asset=ticker,
                    )
                )

    # 3. Colchón mínimo de liquidez (meses de gasto).
    if liquidity_months is not None:
        liq = float(liquidity_months)
        if liq < min_liq - _EPSILON:
            alerts.append(
                PolicyAlert(
                    code="LIQUIDITY_BELOW_MIN",
                    severity="ERROR",
                    rule="liquidez_meses_gasto",
                    message=(
                        f"Liquidez actual ({liq:.2f} meses) por debajo del mínimo "
                        f"obligatorio ({min_liq:.0f} meses)."
                    ),
                    actual=round(liq, 4),
                    limit=min_liq,
                )
            )

    # 4. TER máximo por ETF.
    if asset_ters is not None:
        for ticker, ter in sorted(asset_ters.items()):
            ter_val = float(ter)
            if ter_val > ter_max + _EPSILON:
                alerts.append(
                    PolicyAlert(
                        code="TER_EXCEEDED",
                        severity="ERROR",
                        rule="ter_max",
                        message=(
                            f"{ticker}: TER de {ter_val:.4%} supera el máximo "
                            f"permitido de {ter_max:.4%}."
                        ),
                        actual=round(ter_val, 6),
                        limit=ter_max,
                        asset=ticker,
                    )
                )

    # 5. Costo máximo por operación.
    if proposed_trades is not None:
        for idx, trade in enumerate(proposed_trades):
            ticker = str(trade.get("ticker", f"trade_{idx}"))
            if "cost_pct" in trade and trade["cost_pct"] is not None:
                cost_pct = float(trade["cost_pct"])
            else:
                amount = float(trade.get("amount_base", 0.0))
                est_cost = float(trade.get("estimated_cost_base", 0.0))
                cost_pct = (est_cost / amount) if amount > 0 else 0.0

            if cost_pct > max_trade_cost + _EPSILON:
                alerts.append(
                    PolicyAlert(
                        code="TRADE_COST_EXCEEDED",
                        severity="ERROR",
                        rule="costo_operacion_max_pct",
                        message=(
                            f"Operación en {ticker}: costo estimado {cost_pct:.3%} "
                            f"supera el máximo de {max_trade_cost:.3%}."
                        ),
                        actual=round(cost_pct, 6),
                        limit=max_trade_cost,
                        asset=ticker,
                    )
                )

    approved = not any(alert.severity == "ERROR" for alert in alerts)
    summary = {
        "moneda_base": cfg.get("moneda_base", "USD"),
        "max_deviation": round(max_deviation, 6),
        "liquidity_months": liquidity_months,
        "error_count": sum(1 for a in alerts if a.severity == "ERROR"),
    }
    return ValidationResult(approved=approved, alerts=alerts, summary=summary)


def compute_effective_liquidity_base(
    liquidez_efectivo_base: float,
    liquidez_etf_base: float,
    policy: dict[str, Any] | None = None,
) -> float:
    """Aplica haircut cambiario configurado a ETFs de liquidez en USD (ej. IB01 al 90%)."""
    cfg = policy or {}
    liq_cfg = cfg.get("liquidez") or {}
    haircut = float(liq_cfg.get("haircut_etf_usd_pct", 0.0))
    haircut = min(1.0, max(0.0, haircut))
    return float(liquidez_efectivo_base) + float(liquidez_etf_base) * (1.0 - haircut)


def validate_from_personal_db(
    personal_db_path: str | Path,
    *,
    policy_path: str | Path | None = None,
    target_weights: dict[str, float] | None = None,
    proposed_trades: list[dict[str, Any]] | None = None,
) -> ValidationResult:
    """Lee las vistas de personal.db en modo :ro y ejecuta la validación determinista."""
    policy = load_policy(policy_path)
    with connect_sqlite(personal_db_path, read_only=True) as conn:
        pos_rows = conn.execute(
            """
            SELECT ticker, bloque, ter, peso_portafolio_invertido
            FROM v_posiciones
            """
        ).fetchall()
        blk_rows = conn.execute(
            "SELECT bloque, peso_portafolio_invertido FROM v_pesos_bloque"
        ).fetchall()
        liq_row = conn.execute(
            """
            SELECT liquidez_efectivo_base, liquidez_etf_base, gasto_mensual_promedio_base, meses_liquidez
            FROM v_liquidez_meses
            """
        ).fetchone()

    asset_weights: dict[str, float] = {}
    satellite_weights: dict[str, float] = {}
    asset_ters: dict[str, float] = {}

    for row in pos_rows:
        ticker = str(row["ticker"])
        bloque = str(row["bloque"])
        weight = float(row["peso_portafolio_invertido"])
        ter = float(row["ter"])
        asset_ters[ticker] = ter
        if bloque in {"nucleo", "satelites"}:
            asset_weights[ticker] = asset_weights.get(ticker, 0.0) + weight
        if bloque == "satelites":
            satellite_weights[ticker] = satellite_weights.get(ticker, 0.0) + weight

    block_weights = {
        str(r["bloque"]): float(r["peso_portafolio_invertido"])
        for r in blk_rows
        if str(r["bloque"]) in {"nucleo", "satelites"}
    }
    if liq_row is not None:
        gasto_mensual = float(liq_row["gasto_mensual_promedio_base"] or 0.0)
        if gasto_mensual > 0:
            eff_liq = compute_effective_liquidity_base(
                float(liq_row["liquidez_efectivo_base"] or 0.0),
                float(liq_row["liquidez_etf_base"] or 0.0),
                policy,
            )
            liquidity_months = eff_liq / gasto_mensual
        else:
            liquidity_months = float(liq_row["meses_liquidez"] or 0.0)
    else:
        liquidity_months = 0.0

    return validate_portfolio(
        policy=policy,
        asset_weights=asset_weights,
        target_weights=target_weights,
        block_weights=block_weights if block_weights else None,
        satellite_weights=satellite_weights if satellite_weights else None,
        liquidity_months=liquidity_months,
        asset_ters=asset_ters if asset_ters else None,
        proposed_trades=proposed_trades,
    )
