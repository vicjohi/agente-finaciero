"""Cliente desacoplado para ib-gateway con bloqueo estricto a TRADING_MODE=paper."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Protocol

from dotenv import load_dotenv

DEFAULT_IBKR_HOST = "ib-gateway"
DEFAULT_IBKR_PAPER_PORT = 4004
ALLOWED_PAPER_PORTS = {4002, 4004, 7497}
BLOCKED_LIVE_PORTS = {4001, 7496}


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

        contract = Stock(order.ticker.strip().upper(), "SMART", order.currency.strip().upper())
        if order.order_type.upper() == "LMT" and order.limit_price is not None:
            ib_order = LimitOrder(action, float(order.quantity), float(order.limit_price))
        else:
            ib_order = MarketOrder(action, float(order.quantity))

        trade = self._ib.placeOrder(contract, ib_order)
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
