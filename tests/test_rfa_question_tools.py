import json
import subprocess
import sys
from pathlib import Path

from rfa.answer import apply as apply_answer
from rfa.question import apply as apply_question

ROOT = Path(__file__).resolve().parents[1]


def test_question_decomposes_crash_and_maps_proxies():
    doc = apply_question(
        {"schema": "rfa/1"},
        "If the market crashes, what will happen for my BTC, gold, and SPX holdings?",
        retrieve=False,
    )
    assert doc["question"]["kind"] == "market_crash_scenario"
    assert {x["canonical"] for x in doc["question"]["entities"]} >= {
        "BTC-USD",
        "IAU",
        "SPX",
    }
    assert "null_or_transient" in {
        x["claim_type"] for x in doc["hypotheses"]["hypotheses"]
    }


def test_question_decomposes_ai_ipo_impact():
    doc = apply_question(
        {"schema": "rfa/1"},
        "How will the coming Anthropic and OpenAI IPO offerings impact GLD and BTC?",
        retrieve=False,
    )
    assert doc["question"]["kind"] == "ipo_market_impact"
    assert {x["canonical"] for x in doc["question"]["entities"]} >= {
        "ANT",
        "OPENAI",
        "GLD",
        "BTC-USD",
    }
    assert {x["claim_type"] for x in doc["hypotheses"]["hypotheses"]} == {
        "risk_on_liquidity",
        "risk_off_capital_rotation",
        "macro_dominant",
    }


def test_answer_runs_bayes_and_returns_paper_only():
    doc = apply_question(
        {"schema": "rfa/1"},
        "If the market crashes, what happens to BTC, gold, and SPX?",
        retrieve=False,
    )
    out = apply_answer(doc)
    assert out["answer"]["conclusion"]["confidence"] == "low"
    assert out["bayes"]["tradeability"]["status"] == "paper_only"
    assert out["bayes"]["winner"] in {"H1", "H2", "H3"}


def test_question_and_answer_unix_pipeline(tmp_path):
    context = tmp_path / "context.json"
    context.write_text(json.dumps({"schema": "rfa/1"}))
    q = subprocess.run(
        [
            sys.executable,
            "scripts/rfa-question",
            "--question",
            "Is the AI concern still there?",
            "--no-retrieve",
            "--in",
            str(context),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    a = subprocess.run(
        [
            sys.executable,
            "scripts/rfa-answer",
        ],
        cwd=ROOT,
        input=q.stdout,
        text=True,
        capture_output=True,
        check=True,
    )
    result = json.loads(a.stdout)
    assert result["question"]["kind"] == "theme_risk"
    assert result["answer"]["case_id"].startswith("USER-Q1-")
    assert result["bayes"]["tradeability"]["status"] == "paper_only"
