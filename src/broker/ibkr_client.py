"""Cliente desacoplado para ib-gateway con bloqueo estricto a TRADING_MODE=paper."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import yaml
from dotenv import load_dotenv

DEFAULT_IBKR_HOST = "ib-gateway"
DEFAULT_IBKR_PAPER_PORT = 4004
DEFAULT_CONTRACTS_PATH = Path("config/contratos.yaml")
ALLOWED_PAPER_PORTS = {4002, 4004, 7497}
BLOCKED_LIVE_PORTS = {4001, 7496}


def load_contracts_config(path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """Carga especificaciones de contratos IBKR (primaryExchange, lotaje, fraccionales)."""
    cfg_path = Path(path or DEFAULT_CONTRACTS_PATH)
    if not cfg_path.is_file():
        return {}
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        return {}
    defaults = dict(data.get("defaults") or {})
    contracts_raw = data.get("contracts") or {}
    resolved: dict[str, dict[str, Any]] = {}
    for raw_t, meta in contracts_raw.items():
        if not isinstance(meta, dict):
            continue
        ticker = str(raw_t).strip().upper()
        merged = {**defaults, **meta}
        resolved[ticker] = merged
    return resolved


class LiveTradingBlockedError(PermissionError):
    """Se lanza ante cualquier intento de operar fuera de TRADING_MODE=paper."""


@dataclass(frozen=True)
class BrokerOrderRequest:
    """Solicitud estructurada de orden para el bróker en Paper Trading."""

    ticker: str
    action: str  # "BUY" o "SELL"
    quantity: float
    amount_base: float
    currency: str = "USD"
    order_type: str = "MKT"
    limit_price: float | None = None
    exchange: str = "SMART"
    primary_exchange: str = ""


@dataclass(frozen=True)
class BrokerOrderAck:
    """Confirmación estructurada devuelta por el cliente del bróker."""

    broker_order_id: str
    ticker: str
    action: str
    quantity: float
    status: str
    message: str = ""


class BrokerClient(Protocol):
    """Interfaz/protocolo que permite inyectar un cliente simulado en tests offline."""

    def connect(self) -> None:
        ...

    def disconnect(self) -> None:
        ...

    def place_order(self, order: BrokerOrderRequest) -> BrokerOrderAck:
        ...


def resolve_trading_mode(trading_mode: str | None = None) -> str:
    """Resuelve el modo de operación priorizando TRADING_MODE y luego IBKR_MODE."""
    if trading_mode is not None:
        return trading_mode.strip().lower()
    env_trading = os.getenv("TRADING_MODE")
    if env_trading is not None:
        return env_trading.strip().lower()
    env_ibkr = os.getenv("IBKR_MODE")
    if env_ibkr is not None:
        return env_ibkr.strip().lower()
    return "paper"


def assert_paper_trading_mode(
    trading_mode: str | None = None,
    port: int | None = None,
) -> str:
    """Exige TRADING_MODE=paper y bloquea puertos de ejecución real (4001/7496)."""
    resolved = resolve_trading_mode(trading_mode)
    if resolved != "paper":
        raise LiveTradingBlockedError(
            f"Ejecución bloqueada: se requiere TRADING_MODE=paper (recibido '{resolved or 'vacío'}')."
        )

    if port is not None:
        int_port = int(port)
        if int_port in BLOCKED_LIVE_PORTS:
            raise LiveTradingBlockedError(
                f"Puerto bloqueado ({int_port}): los puertos de dinero real {sorted(BLOCKED_LIVE_PORTS)} están prohibidos."
            )
        if int_port not in ALLOWED_PAPER_PORTS:
            raise LiveTradingBlockedError(
                f"Puerto no autorizado ({int_port}): solo se permiten puertos de Paper Trading {sorted(ALLOWED_PAPER_PORTS)}."
            )

    return "paper"


class IBKRGatewayClient:
    """Cliente de Interactive Brokers (ib_async) restringido a Paper Trading."""

    def __init__(
        self,
        *,
        host: str | None = None,
        port: int | None = None,
        client_id: int = 1,
        trading_mode: str | None = None,
    ) -> None:
        load_dotenv()
        self.host = host or os.getenv("IBKR_HOST") or DEFAULT_IBKR_HOST
        raw_port = port if port is not None else int(os.getenv("IBKR_PORT") or DEFAULT_IBKR_PAPER_PORT)
        self.port = int(raw_port)
        self.client_id = int(client_id)
        self.trading_mode = resolve_trading_mode(trading_mode)

        # Verificación inmediata al construir el cliente.
        assert_paper_trading_mode(self.trading_mode, self.port)
        self._ib: Any = None

    def connect(self) -> None:
        """Conecta al contenedor ib-gateway verificando previamente TRADING_MODE=paper."""
        assert_paper_trading_mode(self.trading_mode, self.port)
        if self._ib is not None and self._ib.isConnected():
            return

        from ib_async import IB

        ib = IB()
        ib.connect(self.host, self.port, clientId=self.client_id, readonly=False)
        self._ib = ib

    def disconnect(self) -> None:
        """Cierra la sesión con ib-gateway si está abierta."""
        if self._ib is not None:
            try:
                if self._ib.isConnected():
                    self._ib.disconnect()
            finally:
                self._ib = None

    def place_order(self, order: BrokerOrderRequest) -> BrokerOrderAck:
        """Envía una orden en modo paper hacia ib-gateway."""
        assert_paper_trading_mode(self.trading_mode, self.port)
        if self._ib is None or not self._ib.isConnected():
            raise RuntimeError("Cliente IBKR no conectado; llama a connect() antes de place_order().")

        action = order.action.strip().upper()
        if action not in {"BUY", "SELL"}:
            raise ValueError(f"Acción de orden inválida: {order.action}")
        if order.quantity <= 0:
            raise ValueError(f"La cantidad de la orden debe ser positiva: {order.quantity}")

        from ib_async import LimitOrder, MarketOrder, Stock

        stock_kwargs: dict[str, Any] = {}
        if order.primary_exchange and str(order.primary_exchange).strip():
            stock_kwargs["primaryExchange"] = str(order.primary_exchange).strip()
        contract = Stock(
            order.ticker.strip().upper(),
            (order.exchange or "SMART").strip().upper(),
            order.currency.strip().upper(),
            **stock_kwargs,
        )
        if hasattr(self._ib, "qualifyContracts"):
            qualified = self._ib.qualifyContracts(contract)
            if not qualified or len(qualified) != 1:
                raise ValueError(
                    f"No se pudo calificar de forma única el contrato {order.ticker} "
                    f"({order.exchange}/{order.primary_exchange}/{order.currency})."
                )
            con_id = getattr(qualified[0], "conId", None)
            if not con_id:
                raise ValueError(
                    f"Contrato calificado sin conId válido para {order.ticker}."
                )
            contract = qualified[0]

        if order.order_type.upper() == "LMT" and order.limit_price is not None:
            ib_order = LimitOrder(action, float(order.quantity), float(order.limit_price))
        else:
            ib_order = MarketOrder(action, float(order.quantity))

        trade = self._ib.placeOrder(contract, ib_order)
        if hasattr(self._ib, "sleep"):
            pending_statuses = {"", "PendingSubmit", "ApiPending", "PreSubmitted"}
            for _ in range(10):
                cur_status = str(getattr(getattr(trade, "orderStatus", None), "status", ""))
                if cur_status not in pending_statuses:
                    break
                self._ib.sleep(0.2)
        order_id = str(getattr(getattr(trade, "order", None), "orderId", ""))
        status = str(getattr(getattr(trade, "orderStatus", None), "status", "Submitted"))
        return BrokerOrderAck(
            broker_order_id=order_id,
            ticker=order.ticker.strip().upper(),
            action=action,
            quantity=float(order.quantity),
            status=status,
            message="Orden enviada a ib-gateway en modo paper.",
        )

    def verify_contracts(
        self,
        contracts_config: dict[str, dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Califica contratos de config/contratos.yaml en modo paper sin enviar órdenes."""
        assert_paper_trading_mode(self.trading_mode, self.port)
        if self._ib is None or not self._ib.isConnected():
            raise RuntimeError("Cliente IBKR no conectado; llama a connect() antes de verify_contracts().")

        from ib_async import Stock

        results: list[dict[str, Any]] = []
        for raw_ticker, meta in sorted(contracts_config.items()):
            ticker = str(raw_ticker).strip().upper()
            exchange = str(meta.get("exchange") or "SMART").strip().upper()
            currency = str(meta.get("currency") or "USD").strip().upper()
            primary_exch = str(meta.get("primaryExchange") or "").strip()
            kwargs: dict[str, Any] = {}
            if primary_exch:
                kwargs["primaryExchange"] = primary_exch
            contract = Stock(ticker, exchange, currency, **kwargs)
            try:
                qualified = (
                    self._ib.qualifyContracts(contract)
                    if hasattr(self._ib, "qualifyContracts")
                    else [contract]
                )
                if not qualified or len(qualified) != 1 or not getattr(qualified[0], "conId", None):
                    results.append(
                        {
                            "ticker": ticker,
                            "exchange": exchange,
                            "primaryExchange": primary_exch,
                            "currency": currency,
                            "conId": None,
                            "ok": False,
                            "error": "Contrato no resuelto o ambiguo",
                        }
                    )
                else:
                    q = qualified[0]
                    results.append(
                        {
                            "ticker": ticker,
                            "exchange": exchange,
                            "primaryExchange": getattr(q, "primaryExchange", primary_exch),
                            "currency": getattr(q, "currency", currency),
                            "conId": int(getattr(q, "conId", 0) or 0),
                            "ok": True,
                            "error": "",
                        }
                    )
            except Exception as exc:
                results.append(
                    {
                        "ticker": ticker,
                        "exchange": exchange,
                        "primaryExchange": primary_exch,
                        "currency": currency,
                        "conId": None,
                        "ok": False,
                        "error": str(exc),
                    }
                )
        return results
