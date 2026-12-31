"""Unit economics, hosting/inference cost benchmark, and payment rail margins."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from furfund_ml import SCHEMA_VERSION


def compute_unit_economics(out_path: Path, artifact_origin: str) -> dict[str, Any]:
    """Compute monthly cost per 1,000 MAU and Bear/Base/Bull net funds raised."""
    infra_per_1k_mau_usd = 0.25  # Static CDN + browser ONNX ($0 inference); conservative edge KV reserve
    llm_competitor_per_1k_mau_usd = 72.00  # Multimodal LLM API + backend GPU hosting reference

    scenarios = []
    for name, conv_rate, avg_gift_usd in [
        ("Bear", 0.015, 3.0),
        ("Base", 0.035, 5.0),
        ("Bull", 0.060, 6.0),
    ]:
        gross_usd = 1000.0 * conv_rate * avg_gift_usd
        net_duitnow_ngo = gross_usd - infra_per_1k_mau_usd
        net_stripe_my = gross_usd * (1.0 - 0.03) - (1000.0 * conv_rate * 0.22) - infra_per_1k_mau_usd
        scenarios.append(
            {
                "scenario": name,
                "donor_conversion_rate": conv_rate,
                "avg_donation_usd": avg_gift_usd,
                "gross_raised_per_1k_mau_usd": round(gross_usd, 2),
                "infra_plus_inference_cost_usd": infra_per_1k_mau_usd,
                "net_after_infra_duitnow_ngo_usd": round(net_duitnow_ngo, 2),
                "net_after_infra_stripe_my_usd": round(net_stripe_my, 2),
                "margin_pct_duitnow_ngo": round((net_duitnow_ngo / gross_usd) * 100.0, 2),
            }
        )

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "artifact_origin": artifact_origin,
        "architecture": "Static Edge Hosting + Browser-Side ONNX Runtime (WASM/WebGPU) + Pure-JSON LightGBM",
        "monthly_cost_per_1k_mau_usd": {
            "browser_inference_usd": 0.0,
            "static_asset_cdn_usd": 0.0,
            "edge_rate_limit_kv_reserve_usd": 0.25,
            "total_usd": infra_per_1k_mau_usd,
            "typical_llm_api_competitor_usd": llm_competitor_per_1k_mau_usd,
            "cost_reduction_factor": round(llm_competitor_per_1k_mau_usd / infra_per_1k_mau_usd, 1),
        },
        "payment_rails": [
            {"rail": "DuitNow QR (Registered Malaysian NGO)", "fee_pct": 0.0, "fixed_rm": 0.0},
            {"rail": "DuitNow QR (Standard Merchant)", "fee_pct": 0.25, "fixed_rm": 0.0},
            {"rail": "Stripe Malaysia Card/FPX", "fee_pct": 3.0, "fixed_rm": 1.0},
        ],
        "scenarios_per_1k_mau": scenarios,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
