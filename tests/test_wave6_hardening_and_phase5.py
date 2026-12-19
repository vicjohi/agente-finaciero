"""Pruebas offline para blindaje P0/P1/P2 (Olas 1-3) y Fase 5 (watcher.py + agent/main.py)."""

from __future__ import annotations

import sqlite3
import subprocess
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

import src.data.providers as providers_mod
from src.agent import main as agent_main
from src.agent.orchestrator import answer_question
from src.broker.ibkr_client import (
    BrokerOrderAck,
    BrokerOrderRequest,
    IBKRGatewayClient,
    resolve_increment_from_rules,
    snap_price_to_tick,
)
from src.broker.paper_executor import execute_rebalance_plan
from src.data.providers import (
    fetch_eodhd_prices,
    fetch_twelvedata_prices,
    fetch_with_fallback_and_validate,
    filter_open_market_intraday_rows,
    throttle_twelvedata,
)
from src.db.journal import (
    get_recent_decisions,
    has_executed_proposal_hash,
    init_journal_db,
)
from src.db.rag import index_documents, search_documents
from src.db.schema import connect_sqlite, init_market_db, init_personal_db
from src.engine.decision_gate import PROPONER, canonical_orders_for_hash, evaluate as eval_gate, proposal_hash as compute_hash
from src.engine.decision_gate import DecisionInput
from src.engine.fx import today_lima
from src.engine.optimizer import compute_rebalance_plan
from src.engine.validator import load_policy
from src.jobs import ask_agent, run_paper, watcher
from src.jobs.ingest_personal import ingest_csv_files
from src.jobs.sync_market import upsert_fx_rates, upsert_prices
from src.jobs.sync_market_multi import sync_market_multi

ROOT_DIR = Path(__file__).resolve().parent.parent
POLICY_YAML = ROOT_DIR / "config" / "politica.yaml"
POLICY_MD = ROOT_DIR / "config" / "politica_inversion.md"
OBJETIVO_YAML = ROOT_DIR / "config" / "objetivo.yaml"
DECISION_YAML = ROOT_DIR / "config" / "decision.yaml"
CONTRATOS_YAML = ROOT_DIR / "config" / "contratos.yaml"
COMPOSE_YAML = ROOT_DIR / "compose.yaml"
MERCADOS_YAML = ROOT_DIR / "config" / "mercados.yaml"


class _DummyEmbedder:
    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for t in texts:
            low = t.lower()
            v0 = 1.0 if ("privado" in low or "extracto" in low) else 0.2
            v1 = 1.0 if ("politica" in low or "soles" in low or "ucits" in low) else 0.2
            out.append([v0, v1, 0.1, 0.1])
        return out


class _FakeOllamaClient:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def chat(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        return {
            "message": {"content": "Respuesta local OK."},
            "prompt_eval_count": 10,
            "eval_count": 5,
        }


class _FakeGeminiClient:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.models = self

    def generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return SimpleNamespace(
            text="Respuesta externa OK.",
            usage_metadata=SimpleNamespace(prompt_token_count=10, candidates_token_count=5),
        )


def _make_sample_plan(policy: dict[str, Any]) -> tuple[Any, dict[str, float], list[dict[str, Any]], str]:
    plan = compute_rebalance_plan(
        positions_base={"VWRA": 18600.0, "AGGU": 7200.0, "IUIT": 1400.0, "DTLA": 1400.0, "IGLN": 1400.0},
        target_weights={"VWRA": 0.66, "AGGU": 0.20, "IUIT": 0.045, "DTLA": 0.045, "IGLN": 0.05},
        contribution_base=3000.0,
        liquidity_base=12000.0,
        monthly_expense_base=1500.0,
        fx_pen_usd=0.27,
        policy=policy,
    )
    prices_pen = {"VWRA": 100.0 / 0.27, "AGGU": 50.0 / 0.27}
    canon = canonical_orders_for_hash(plan.orders, prices_pen, allow_fractional=False)
    h = compute_hash(canon)
    return plan, prices_pen, canon, h


def test_duplicate_execute_blocked_by_proposal_hash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRADING_MODE", "paper")
    policy = load_policy(POLICY_YAML)
    journal_db = init_journal_db(tmp_path / "journal.db")
    plan, prices_pen, _, h = _make_sample_plan(policy)
    assert len(plan.orders) == 1  # Concentrado en VWRA por D9/D10

    gate = eval_gate(
        DecisionInput(
            as_of=date(2026, 12, 10),
            price_dates={"VWRA": date(2026, 12, 9)},
            required_tickers=("VWRA",),
            fx_date=date(2026, 12, 9),
            personal_date=date(2026, 12, 9),
            liquidity_months=8.0,
            max_drift=0.06,
            contribution=3000.0,
            estimated_cost_pct=plan.orders[0].cost_pct,
            validator_approved=True,
            simulation_done=True,
        ),
        policy,
        {"max_antiguedad_dias": {"precios": 5, "fx": 5, "personal": 35}},
    )
    assert gate.status == PROPONER

    class _RecordingBroker:
        def __init__(self, status: str = "Submitted") -> None:
            self.connect_calls = 0
            self.sent: list[BrokerOrderRequest] = []
            self.status = status

        def connect(self) -> None:
            self.connect_calls += 1

        def disconnect(self) -> None:
            pass

        def place_order(self, order: BrokerOrderRequest) -> BrokerOrderAck:
            self.sent.append(order)
            return BrokerOrderAck(
                broker_order_id="101",
                ticker=order.ticker,
                action=order.action,
                quantity=order.quantity,
                status=self.status,
            )

    broker = _RecordingBroker("Submitted")
    first = execute_rebalance_plan(
        plan,
        prices_by_ticker=prices_pen,
        dry_run=False,
        broker_client=broker,
        journal_db=journal_db,
        trading_mode="paper",
        policy=policy,
        decision_result=gate,
        confirmed_hash=h,
        fx_snapshot_date="2026-12-09",
        fx_pen_usd=0.27,
        contracts_path=CONTRATOS_YAML,
        raw_prices_usd={"VWRA": 100.0},
    )
    assert first.executed is True
    assert broker.connect_calls == 1
    assert len(broker.sent) == 1
    assert has_executed_proposal_hash(journal_db, h) is True

    second = execute_rebalance_plan(
        plan,
        prices_by_ticker=prices_pen,
        dry_run=False,
        broker_client=broker,
        journal_db=journal_db,
        trading_mode="paper",
        policy=policy,
        decision_result=gate,
        confirmed_hash=h,
        fx_snapshot_date="2026-12-09",
        fx_pen_usd=0.27,
        contracts_path=CONTRATOS_YAML,
        raw_prices_usd={"VWRA": 100.0},
    )
    assert second.executed is False
    assert second.blocked is True
    assert second.decision_status == "DUPLICATE"
    assert broker.connect_calls == 1  # No reconectó ni reenvió orden.


def test_broker_rejection_and_ibkr_qualify_contracts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TRADING_MODE", "paper")
    policy = load_policy(POLICY_YAML)
    journal_db = init_journal_db(tmp_path / "journal.db")
    plan, prices_pen, _, h = _make_sample_plan(policy)
    gate = eval_gate(
        DecisionInput(
            as_of=date(2026, 12, 10),
            price_dates={"VWRA": date(2026, 12, 9)},
            required_tickers=("VWRA",),
            fx_date=date(2026, 12, 9),
            personal_date=date(2026, 12, 9),
            liquidity_months=8.0,
            max_drift=0.06,
            contribution=3000.0,
            estimated_cost_pct=plan.orders[0].cost_pct,
            validator_approved=True,
            simulation_done=True,
        ),
        policy,
        {"max_antiguedad_dias": {"precios": 5, "fx": 5, "personal": 35}},
    )

    class _CancelledBroker:
        def connect(self) -> None:
            pass

        def disconnect(self) -> None:
            pass

        def place_order(self, order: BrokerOrderRequest) -> BrokerOrderAck:
            return BrokerOrderAck(
                broker_order_id="202",
                ticker=order.ticker,
                action=order.action,
                quantity=order.quantity,
                status="Cancelled",
            )

    rej = execute_rebalance_plan(
        plan,
        prices_by_ticker=prices_pen,
        dry_run=False,
        broker_client=_CancelledBroker(),
        journal_db=journal_db,
        trading_mode="paper",
        policy=policy,
        decision_result=gate,
        confirmed_hash=h,
        contracts_path=CONTRATOS_YAML,
        raw_prices_usd={"VWRA": 100.0},
    )
    assert rej.executed is False
    assert rej.blocked is True
    assert get_recent_decisions(journal_db, limit=1)[0]["status"] == "rejected_broker"
    # Una orden rechazada no debe bloquear un reintento posterior con hash válido.
    assert has_executed_proposal_hash(journal_db, h) is False

    # Probar qualifyContracts y verify_contracts directamente en IBKRGatewayClient con ib_async simulado.
    fake_ib_async = SimpleNamespace(
        Stock=lambda sym, exch, ccy, **kw: SimpleNamespace(
            symbol=sym, exchange=exch, currency=ccy, primaryExchange=kw.get("primaryExchange", "")
        ),
        LimitOrder=lambda action, qty, px: SimpleNamespace(action=action, qty=qty, lmt=px),
        MarketOrder=lambda action, qty: SimpleNamespace(action=action, qty=qty),
    )
    monkeypatch.setitem(sys.modules, "ib_async", fake_ib_async)

    client = IBKRGatewayClient(trading_mode="paper", port=4004)
    client._ib = SimpleNamespace(
        isConnected=lambda: True,
        qualifyContracts=lambda c: [],  # Simula contrato ambiguo / no resuelto
        placeOrder=lambda *args: None,
    )
    with pytest.raises(ValueError, match="calificar"):
        client.place_order(
            BrokerOrderRequest(ticker="VWRA", action="BUY", quantity=2, amount_base=3000.0)
        )

    client._ib = SimpleNamespace(
        isConnected=lambda: True,
        qualifyContracts=lambda c: [SimpleNamespace(conId=999, primaryExchange="LSEETF", currency="USD")],
        disconnect=lambda: None,
    )
    checks = client.verify_contracts({"VWRA": {"exchange": "SMART", "primaryExchange": "LSEETF", "currency": "USD"}})
    assert checks[0]["ok"] is True
    assert checks[0]["conId"] == 999


def test_rag_excludes_private_inbox_for_external_llm(tmp_path: Path) -> None:
    lancedb_dir = tmp_path / "lancedb"
    pub_doc = tmp_path / "config" / "politica_inversion.md"
    pub_doc.parent.mkdir(parents=True)
    pub_doc.write_text("Política pública UCITS en soles PEN.", encoding="utf-8")

    priv_doc = tmp_path / "inbox" / "estado_cuenta_privado.txt"
    priv_doc.parent.mkdir(parents=True)
    priv_doc.write_text("Extracto privado confidencial S/ 999888 con CCI secreto.", encoding="utf-8")

    embedder = _DummyEmbedder()
    stats = index_documents([pub_doc, priv_doc], lancedb_path=lancedb_dir, embedder=embedder)
    assert stats["indexed"] == 2

    public_only = search_documents(
        "extracto privado", lancedb_path=lancedb_dir, top_k=5, embedder=embedder, exclude_private=True
    )
    assert all(r["sensitivity"] == "public" for r in public_only)
    assert not any("999888" in r["text"] for r in public_only)

    all_hits = search_documents(
        "extracto privado", lancedb_path=lancedb_dir, top_k=5, embedder=embedder, exclude_private=False
    )
    assert any("999888" in r["text"] for r in all_hits)

    # Verificar end-to-end en orchestrator: Gemini excluye inbox, Ollama lo mantiene.
    personal_db = init_personal_db(tmp_path / "personal.db", moneda_base="PEN")
    market_db = init_market_db(tmp_path / "market.db")
    journal_db = init_journal_db(tmp_path / "journal.db")
    gemini = _FakeGeminiClient()
    ollama = _FakeOllamaClient()

    answer_question(
        "Revisa mi extracto privado",
        personal_db=personal_db,
        market_db=market_db,
        journal_db=journal_db,
        lancedb_path=lancedb_dir,
        policy_path=POLICY_YAML,
        policy_md_path=POLICY_MD,
        objetivo_path=OBJETIVO_YAML,
        embedder=embedder,
        llm_client=gemini,
        as_of=date(2026, 12, 10),
    )
    assert "999888" not in gemini.calls[0]["contents"]

    answer_question(
        "Revisa mi extracto privado",
        personal_db=personal_db,
        market_db=market_db,
        journal_db=journal_db,
        lancedb_path=lancedb_dir,
        policy_path=POLICY_YAML,
        policy_md_path=POLICY_MD,
        objetivo_path=OBJETIVO_YAML,
        embedder=embedder,
        llm_client=ollama,
        as_of=date(2026, 12, 10),
    )
    assert "999888" in ollama.calls[0]["messages"][1]["content"]


def test_wave2_providers_fetched_at_intraday_uncontrasted_and_adj_resync(tmp_path: Path) -> None:
    td_json = '{"status":"ok","values":[{"datetime":"2026-12-09","open":"100","high":"101","low":"99","close":"100.5","volume":"1000"}]}'
    td_rows = fetch_twelvedata_prices("SMH", ticker="SMH", api_key="k", http_get=lambda _u: td_json)
    assert len(td_rows) == 1 and td_rows[0]["source"] == "twelvedata" and td_rows[0]["close"] == pytest.approx(100.5)

    eod_json = '[{"date":"2026-12-09","open":130,"high":132,"low":129,"close":131.0,"adjusted_close":131.0,"volume":500}]'
    eod_rows = fetch_eodhd_prices("VWRA.LSE", ticker="VWRA", api_key="k", http_get=lambda _u: eod_json)
    assert len(eod_rows) == 1 and eod_rows[0]["source"] == "eodhd" and eod_rows[0]["close"] == pytest.approx(131.0)

    # Filtro intradía descarta hoy si NYSE (10:00 NY) está abierto y conserva cuando ya cerró (17:00 NY).
    rows_today = [
        {"ticker": "SMH", "date": "2026-12-09", "close": 100.0},
        {"ticker": "SMH", "date": "2026-12-10", "close": 101.0},
    ]
    open_filtered, dropped_open = filter_open_market_intraday_rows(
        rows_today, exchange="NYSE", now_utc=datetime(2026, 12, 10, 15, 0, tzinfo=timezone.utc)
    )
    assert dropped_open is True and [r["date"] for r in open_filtered] == ["2026-12-09"]

    closed_filtered, dropped_closed = filter_open_market_intraday_rows(
        rows_today, exchange="NYSE", now_utc=datetime(2026, 12, 10, 22, 0, tzinfo=timezone.utc)
    )
    assert dropped_closed is False and len(closed_filtered) == 2

    # SIN_CONTRASTE cuando solo 1 fuente responde.
    single = fetch_with_fallback_and_validate(
        [{"provider": "yfinance"}, {"provider": "eodhd"}],
        lambda s: [{"date": "2026-12-09", "close": 130.0, "source": "yfinance"}] if s["provider"] == "yfinance" else [],
        cross_validate=True,
    )
    assert single["contrast_status"] == "SIN_CONTRASTE"

    # fetched_at + auto-resync cuando cambia ratio adj_close/close en sync parcial.
    db_path = init_market_db(tmp_path / "market.db")
    journal_db = init_journal_db(tmp_path / "journal.db")
    upsert_prices(
        db_path,
        [
            {"ticker": "SMH", "date": "2026-12-01", "close": 100.0, "adj_close": 100.0, "source": "yfinance"},
            {"ticker": "SMH", "date": "2026-12-08", "close": 102.0, "adj_close": 102.0, "source": "yfinance"},
        ],
    )
    with connect_sqlite(db_path, read_only=True) as conn:
        cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(prices_daily);").fetchall()}
        assert "fetched_at" in cols
        assert str(conn.execute("SELECT fetched_at FROM prices_daily LIMIT 1").fetchone()["fetched_at"])

    seen_periods: list[str] = []

    def _mock_price_fetcher(ticker: str, cfg: dict, src: dict, period: str) -> list[dict]:
        if src["provider"] == "twelvedata":
            return []
        seen_periods.append(period)
        if period == "max":
            return [
                {"ticker": "SMH", "date": "2026-12-01", "close": 100.0, "adj_close": 98.0, "source": "yfinance"},
                {"ticker": "SMH", "date": "2026-12-08", "close": 102.0, "adj_close": 99.96, "source": "yfinance"},
                {"ticker": "SMH", "date": "2026-12-09", "close": 103.0, "adj_close": 103.0, "source": "yfinance"},
            ]
        return [
            {"ticker": "SMH", "date": "2026-12-08", "close": 102.0, "adj_close": 99.96, "source": "yfinance"},
            {"ticker": "SMH", "date": "2026-12-09", "close": 103.0, "adj_close": 103.0, "source": "yfinance"},
        ]

    stats = sync_market_multi(
        db_path=db_path,
        mercados_path=MERCADOS_YAML,
        policy_path=POLICY_YAML,
        journal_db=journal_db,
        tickers=["SMH"],
        fx_pairs=[],
        period="5d",
        filter_intraday=False,
        price_source_fetcher=_mock_price_fetcher,
    )
    assert "SMH" in stats["uncontrasted"]
    assert "SMH" in stats["adj_resynced"]
    assert "max" in seen_periods
    with connect_sqlite(db_path, read_only=True) as conn:
        row_old = conn.execute("SELECT adj_close FROM prices_daily WHERE ticker='SMH' AND date='2026-12-01'").fetchone()
    assert float(row_old["adj_close"]) == pytest.approx(98.0)

    mercados = yaml.safe_load(MERCADOS_YAML.read_text(encoding="utf-8"))
    assert "stooq" not in MERCADOS_YAML.read_text(encoding="utf-8")
    assert mercados["etfs"]["VWRA"]["sources"][1]["provider"] == "eodhd"
    assert mercados["etfs"]["SMH"]["sources"][1]["provider"] == "twelvedata"


def test_wave3_d10_concentration_and_hygiene(capsys: pytest.CaptureFixture[str]) -> None:
    policy = load_policy(POLICY_YAML)
    plan = compute_rebalance_plan(
        positions_base={"VWRA": 18600.0, "AGGU": 7200.0, "IUIT": 1400.0, "DTLA": 1400.0, "IGLN": 1400.0},
        target_weights={"VWRA": 0.66, "AGGU": 0.20, "IUIT": 0.045, "DTLA": 0.045, "IGLN": 0.05},
        contribution_base=3000.0,
        fx_pen_usd=0.27,
        policy=policy,
    )
    assert len(plan.orders) == 1
    assert plan.orders[0].ticker == "VWRA"
    assert plan.orders[0].amount_base == pytest.approx(3000.0)
    assert plan.orders[0].cost_pct <= 0.0065
    assert plan.validation.approved is True

    assert isinstance(today_lima(), date)
    if COMPOSE_YAML.is_file():
        cfg = yaml.safe_load(COMPOSE_YAML.read_text(encoding="utf-8"))
        assert "src.jobs.sync_market_multi" in " ".join(str(x) for x in cfg["services"]["sync"]["command"])


def test_wave4_watcher_and_agent_repl(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # 1. watcher no importa torch, sentence_transformers ni lancedb (bajo consumo RAM < 150 MB).
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, src.jobs.watcher; bad=[m for m in ('torch','sentence_transformers','lancedb') if m in sys.modules]; assert not bad, bad; print('CLEAN')",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "CLEAN" in probe.stdout

    # 2. watcher detecta liquidez baja, ruptura de banda y datos vencidos en :ro + envía Telegram mock sin montos.
    personal_db = tmp_path / "personal.db"
    market_db = init_market_db(tmp_path / "market.db")
    upsert_prices(market_db, [{"ticker": "VWRA", "date": "2026-12-09", "close": 100.0}])
    upsert_fx_rates(market_db, [{"base_currency": "PEN", "quote_currency": "USD", "date": "2026-12-09", "rate": 0.27}])

    tx_csv = tmp_path / "watcher_tx.csv"
    tx_csv.write_text(
        "date,account_id,account_name,account_type,is_liquid,tx_type,category,ticker,quantity,price,amount,fee,currency,description\n"
        "2026-11-05,cash_pen,Caja,checking,1,deposit,ingreso,,0,0,2000,0,PEN,Ingreso\n"
        "2026-11-10,cash_pen,Caja,checking,1,expense,gasto,,0,0,1000,0,PEN,Gasto nov\n"
        "2026-11-15,ibkr,IBKR,brokerage,0,buy,nucleo,AGGU,10,100,1000,0,USD,AGGU\n",
        encoding="utf-8",
    )
    ingest_csv_files(
        [tx_csv],
        db_path=personal_db,
        policy_path=POLICY_YAML,
        market_db=market_db,
    )

    sent_msgs: list[str] = []
    rc = watcher.main(
        [
            "--once",
            "--fail-on-alert",
            "--notify-telegram",
            "--personal-db",
            str(personal_db),
            "--market-db",
            str(market_db),
            "--policy",
            str(POLICY_YAML),
            "--objetivo",
            str(OBJETIVO_YAML),
            "--decision",
            str(DECISION_YAML),
            "--as-of",
            "2026-12-10",
        ],
        telegram_sender=lambda msg: (sent_msgs.append(msg), True)[1],
    )
    assert rc == 2
    assert len(sent_msgs) == 1
    assert "LIQUIDITY_BELOW_MIN" in sent_msgs[0]
    assert "BAND_BREACH" in sent_msgs[0]

    # Test directo de send_telegram_alert mockeado.
    posts: list[dict[str, Any]] = []
    ok_tg = watcher.send_telegram_alert(
        "Alerta prueba",
        bot_token="tok",
        chat_id="123",
        http_post=lambda url, payload: (posts.append({"url": url, **payload}), {"ok": True})[1],
    )
    assert ok_tg is True and posts[0]["chat_id"] == "123"

    # 3. REPL src/agent/main.py y ask_agent --provider.
    inputs = iter(["/help", "/contribution 3000", "/provider ollama", "/light", "¿Cómo voy?", "/exit"])
    seen_calls: list[dict[str, Any]] = []

    def _fake_answer(q: str, **kw: Any) -> Any:
        seen_calls.append({"q": q, **kw})
        return SimpleNamespace(
            decision_gate=SimpleNamespace(status="PROPONER", reasons=["ok"]),
            proposal_hash="abc123",
            answer="Todo claro.",
            validation=None,
            rebalance_plan=None,
        )

    repl_rc = agent_main.main([], input_fn=lambda _p: next(inputs), answer_fn=_fake_answer)
    assert repl_rc == 0
    assert seen_calls[0]["contribution_base"] == pytest.approx(3000.0)
    assert seen_calls[0]["provider"] == "ollama"
    assert seen_calls[0]["light"] is True
    out_repl = capsys.readouterr().out
    assert "[decision-gate] status=PROPONER proposal_hash=abc123" in out_repl

    # ask_agent CLI imprime --provider y [decision-gate].
    orig_answer = ask_agent.answer_question
    try:
        ask_agent.answer_question = _fake_answer  # type: ignore[assignment]
        rc_cli = ask_agent.main(["¿Estado?", "--provider", "ollama", "--light"])
        assert rc_cli == 0
    finally:
        ask_agent.answer_question = orig_answer  # type: ignore[assignment]
    out_cli = capsys.readouterr().out
    assert "[decision-gate] status=PROPONER proposal_hash=abc123" in out_cli


def test_twelvedata_throttle_respects_min_interval() -> None:
    clock = [100.0]
    sleeps: list[float] = []

    def _now() -> float:
        return clock[0]

    def _sleep(sec: float) -> None:
        sleeps.append(sec)
        clock[0] += sec

    prev_ts = providers_mod._LAST_TWELVEDATA_CALL_TS
    providers_mod._LAST_TWELVEDATA_CALL_TS = None
    try:
        s1 = throttle_twelvedata(8.0, now_fn=_now, sleep_fn=_sleep)
        assert s1 == pytest.approx(0.0)
        assert sleeps == []

        clock[0] += 2.5
        s2 = throttle_twelvedata(8.0, now_fn=_now, sleep_fn=_sleep)
        assert s2 == pytest.approx(5.5)
        assert sleeps == [pytest.approx(5.5)]

        clock[0] += 9.0
        s3 = throttle_twelvedata(8.0, now_fn=_now, sleep_fn=_sleep)
        assert s3 == pytest.approx(0.0)
        assert len(sleeps) == 1
    finally:
        providers_mod._LAST_TWELVEDATA_CALL_TS = prev_ts


def test_ibkr_price_tick_snapping_and_market_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    rules = [
        SimpleNamespace(lowEdge=0.0, increment=0.005),
        SimpleNamespace(lowEdge=100.0, increment=0.02),
        SimpleNamespace(lowEdge=200.0, increment=0.05),
    ]
    assert resolve_increment_from_rules(181.7643, rules, fallback_min_tick=0.0001) == pytest.approx(0.02)
    assert resolve_increment_from_rules(50.0, rules, fallback_min_tick=0.01) == pytest.approx(0.005)
    assert resolve_increment_from_rules(181.7643, [], fallback_min_tick=0.01) == pytest.approx(0.01)

    assert snap_price_to_tick(181.7643, 0.02, action="BUY") == pytest.approx(181.76)
    assert snap_price_to_tick(181.7643, 0.02, action="SELL") == pytest.approx(181.78)

    captured_orders: list[Any] = []

    class _FakeStock:
        def __init__(self, symbol: str, exchange: str, currency: str, **kwargs: Any) -> None:
            self.symbol = symbol
            self.exchange = exchange
            self.currency = currency
            self.conId = 375855577
            self.primaryExchange = kwargs.get("primaryExchange", "")

    class _FakeLimitOrder:
        def __init__(self, action: str, quantity: float, lmt_price: float) -> None:
            self.action = action
            self.totalQuantity = quantity
            self.lmtPrice = lmt_price

    class _FakeMarketOrder:
        def __init__(self, action: str, quantity: float) -> None:
            self.action = action
            self.totalQuantity = quantity

    class _FakeIB:
        def isConnected(self) -> bool:
            return True

        def qualifyContracts(self, contract: Any) -> list[Any]:
            return [contract]

        def reqContractDetails(self, _contract: Any) -> list[Any]:
            return [SimpleNamespace(minTick=0.0001, marketRuleIds="1909,1909")]

        def reqMarketRule(self, rule_id: int) -> list[Any]:
            assert rule_id == 1909
            return rules

        def placeOrder(self, _contract: Any, order: Any) -> Any:
            captured_orders.append(order)
            return SimpleNamespace(
                order=SimpleNamespace(orderId=42),
                orderStatus=SimpleNamespace(status="PreSubmitted"),
                log=[],
            )

    fake_mod = SimpleNamespace(Stock=_FakeStock, LimitOrder=_FakeLimitOrder, MarketOrder=_FakeMarketOrder)
    monkeypatch.setitem(sys.modules, "ib_async", fake_mod)

    client = IBKRGatewayClient(trading_mode="paper", port=4004)
    client._ib = _FakeIB()
    ack = client.place_order(
        BrokerOrderRequest(
            ticker="VWRA",
            action="BUY",
            quantity=5.0,
            amount_base=3500.0,
            currency="USD",
            order_type="LMT",
            limit_price=181.7643,
            exchange="SMART",
            primary_exchange="LSEETF",
        )
    )
    assert len(captured_orders) == 1
    assert captured_orders[0].lmtPrice == pytest.approx(181.76)
    assert captured_orders[0].tif == "DAY"
    assert ack.broker_order_id == "42"
    assert ack.status == "PreSubmitted"
