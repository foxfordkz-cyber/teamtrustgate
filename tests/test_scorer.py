import pytest

from scorer import Scorer


async def test_recomputes_priority_instead_of_trusting_model_total(llm, model_reply):
    model_reply(
        {
            "reach_score": 5,
            "impact_score": "8/10",
            "confidence_score": "0.8 (confirmed)",
            "strategy_fit_score": 7,
            "total_score": 400,
            "priority": "Highest",
            "justification": "Экспорт нужен всему сегменту.",
        }
    )

    result = await Scorer(llm).score({"reach": "segment", "revenue_at_risk": 8})

    assert result == {
        "reach_score": 5,
        "impact_score": 8.0,
        "confidence_score": 0.8,
        "strategy_fit_score": 7.0,
        "total_score": 89.6,
        "priority": "Medium",
        "justification": "Экспорт нужен всему сегменту.",
    }


@pytest.mark.parametrize(
    ("reach", "impact", "confidence", "fit", "total", "priority"),
    [
        (1, 3, 0.6, 5, 3.6, "Low"),
        (5, 5, 0.89, 5.6, 49.8, "Low"),
        (5, 5, 0.98, 5.1, 50.0, "Medium"),  # 49.98 before rounding
        (5, 6.8, 0.90, 9.8, 120.0, "High"),  # 119.952
        (10, 7, 0.93, 9.6, 250.0, "Highest"),  # 249.984
        (10, 10, 1, 10, 400.0, "Highest"),
    ],
)
async def test_priority_matches_displayed_score(
    llm, model_reply, reach, impact, confidence, fit, total, priority
):
    model_reply(
        {
            "reach_score": reach,
            "impact_score": impact,
            "confidence_score": confidence,
            "strategy_fit_score": fit,
        }
    )
    result = await Scorer(llm).score({})
    assert (result["total_score"], result["priority"]) == (total, priority)


async def test_snaps_reach_and_clamps_components_before_multiplying(llm, model_reply):
    model_reply(
        {
            "reach_score": 7,
            "impact_score": 12,
            "confidence_score": 1.2,
            "strategy_fit_score": -2,
        }
    )
    result = await Scorer(llm).score({})
    assert result["reach_score"] == 5
    assert result["impact_score"] == 10
    assert result["confidence_score"] == 1
    assert result["strategy_fit_score"] == 1
    assert result["total_score"] == 20


@pytest.mark.parametrize(
    ("risk", "revenue", "reach", "fit", "total"),
    [
        (" да ", 9, 5, 10, 180),
        ("false", 9, 1, 5, 18),
        (True, 8, 1, 5, 16),
    ],
)
async def test_enterprise_boost_requires_both_risk_and_revenue(
    llm, model_reply, risk, revenue, reach, fit, total
):
    model_reply(
        {
            "reach_score": 1,
            "impact_score": revenue,
            "confidence_score": 1,
            "strategy_fit_score": 5,
        }
    )
    result = await Scorer(llm).score(
        {
            "is_enterprise_risk": risk,
            "revenue_at_risk": revenue,
        }
    )
    assert (result["reach_score"], result["strategy_fit_score"]) == (reach, fit)
    assert result["total_score"] == total


@pytest.mark.parametrize(
    ("analysis", "total", "priority"),
    [
        (
            {"reach": "segment", "revenue_at_risk": 5.1, "confidence": 0.98},
            50.0,
            "Medium",
        ),
        (
            {"reach": "all_clients", "revenue_at_risk": 8, "confidence": 0.8},
            128.0,
            "High",
        ),
        (
            {
                "reach": "one_client",
                "revenue_at_risk": 9,
                "is_enterprise_risk": True,
                "confidence": 1,
            },
            180.0,
            "High",
        ),
        ({"revenue_at_risk": ".", "confidence": "unknown"}, 5.0, "Low"),
    ],
)
async def test_scores_locally_when_model_rejects_request(
    llm, http, analysis, total, priority
):
    http.post(llm.base_url, status=403)
    result = await Scorer(llm).score(analysis)
    assert (result["total_score"], result["priority"]) == (total, priority)
