"""copilot.py -- Part D Task 5: End-to-End Subscriber Retention Brief Copilot."""

import json
import os
import sqlite3
from typing import Any, Dict, Literal, Optional
import joblib
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
import numpy as np
import pandas as pd
from pydantic import BaseModel

import mock_llm
from features import ALL_FEATURES, build_feature_table
from llm_client import call_llm
from part_d_support_copilot import POL_DIR, PolicyRAG

DB_PATH = os.path.join("data", "tataplay.db")
MODEL_PATH = os.path.join("outputs", "churn_model.joblib")
SEGMENTS_PATH = os.path.join("outputs", "segments.csv")
PRIORITY_PATH = os.path.join("outputs", "retention_priority.csv")
BRIEFS_PATH = os.path.join("outputs", "retention_briefs.jsonl")


class RetentionBrief(BaseModel):
    """Validated output schema for a retention desk action brief."""

    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def derive_risk_band(prob: float) -> str:
    """Map churn probability to High (>= 0.40), Medium (>= 0.20), or Low."""
    if prob >= 0.40:
        return "High"
    if prob >= 0.20:
        return "Medium"
    return "Low"


def build_brief(
    subscriber_id: str,
    conn: sqlite3.Connection,
    model: Any,
    rag: PolicyRAG,
    segments_map: Dict[str, str],
    expected_prob: Optional[float] = None,
) -> Dict[str, Any]:
    """Generate and validate a grounded retention brief for a single subscriber."""
    # (i) Read subscriber & recharge rows from SQLite and build shared feature row
    sub_df = pd.read_sql_query(
        "SELECT * FROM subscribers WHERE subscriber_id = ?",
        conn,
        params=(subscriber_id,),
    )
    rech_df = pd.read_sql_query(
        "SELECT * FROM recharges WHERE subscriber_id = ?",
        conn,
        params=(subscriber_id,),
    )

    feat_df = build_feature_table(sub_df, rech_df)
    tenure_months = int(feat_df.loc[0, "tenure_months"])
    n_failed = int(feat_df.loc[0, "n_failed_6m"])

    # (ii) Score with saved Part B model and verify parity if expected_prob is provided
    scored_prob = float(model.predict_proba(feat_df[ALL_FEATURES])[0, 1])
    if expected_prob is not None:
        assert abs(scored_prob - expected_prob) < 1e-4, (
            f"Probability mismatch for {subscriber_id}: scored={scored_prob:.6f} vs file={expected_prob:.6f}"
        )

    risk_band = derive_risk_band(scored_prob)

    # (iii) Lookup segment name from outputs/segments.csv
    segment_name = segments_map[subscriber_id]

    # (iv) Retrieve top-3 policy chunks
    query = (
        f"retention offer for a {risk_band} risk subscriber with "
        f"{tenure_months} months tenure and {n_failed} failed recharges"
    )
    hits = rag.retrieve(query, k=3)
    policy_context = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)

    # (v) Build prompt and call model with Pydantic validation & consistency checks
    parser = PydanticOutputParser(pydantic_object=RetentionBrief)
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "RETENTION BRIEF. Reply with one JSON object only and use only the policy context.\n{format_instructions}",
        ),
        (
            "human",
            "FACTS:\n"
            "subscriber_id: {subscriber_id}\n"
            "risk_band: {risk_band}\n"
            "tenure_months: {tenure_months}\n"
            "failed_recharges_6m: {failed_recharges_6m}\n"
            "segment: {segment}\n\n"
            "POLICY CONTEXT:\n{policy_context}",
        ),
    ]).partial(format_instructions=parser.get_format_instructions())

    prompt_val = prompt.invoke({
        "subscriber_id": subscriber_id,
        "risk_band": risk_band,
        "tenure_months": tenure_months,
        "failed_recharges_6m": n_failed,
        "segment": segment_name,
        "policy_context": policy_context,
    })
    role_map = {"system": "system", "human": "user", "ai": "assistant"}
    messages = [
        {"role": role_map.get(m.type, "user"), "content": m.content}
        for m in prompt_val.to_messages()
    ]

    valid_policy_files = set(os.listdir(POL_DIR))
    brief_obj: Optional[RetentionBrief] = None

    for attempt in range(3):
        raw_reply = call_llm(messages, temperature=0.0, max_tokens=300)
        try:
            candidate = parser.parse(raw_reply)
            if candidate.subscriber_id != subscriber_id:
                raise ValueError(f"Expected subscriber_id={subscriber_id}, got {candidate.subscriber_id}")
            if candidate.risk_band != risk_band:
                raise ValueError(f"Expected risk_band={risk_band}, got {candidate.risk_band}")
            if candidate.policy_source not in valid_policy_files:
                raise ValueError(f"Invalid policy_source={candidate.policy_source}")
            brief_obj = candidate
            break
        except (OutputParserException, ValueError) as err:
            if attempt < 2:
                messages.append({"role": "assistant", "content": raw_reply})
                messages.append({
                    "role": "user",
                    "content": f"VALIDATION ERROR: {err}. Return corrected JSON only.",
                })
            else:
                raise RuntimeError(f"Failed to validate RetentionBrief for {subscriber_id}: {err}") from err

    return {
        "facts": {
            "subscriber_id": subscriber_id,
            "churn_probability": round(scored_prob, 6),
            "risk_band": risk_band,
            "tenure_months": tenure_months,
            "failed_recharges_6m": n_failed,
            "segment": segment_name,
        },
        "brief": json.loads(brief_obj.model_dump_json()),
    }


def run_copilot() -> None:
    """Generate validated retention briefs for all 15 subscribers in outputs/retention_priority.csv."""
    print("\n--- Task 5: Retention Brief Copilot (Top 15 Priority Subscribers) ---")
    priority_df = pd.read_csv(PRIORITY_PATH)
    segments_df = pd.read_csv(SEGMENTS_PATH)
    segments_map = dict(zip(segments_df["subscriber_id"], segments_df["segment_name"]))

    model = joblib.load(MODEL_PATH)
    rag = PolicyRAG("tataplay_copilot_policies", chunk_size=400, overlap=60)

    mock_llm.reset()
    records = []
    with sqlite3.connect(DB_PATH) as conn:
        for _, row in priority_df.iterrows():
            sid = row["subscriber_id"]
            exp_prob = float(row["churn_probability"])
            result = build_brief(
                subscriber_id=sid,
                conn=conn,
                model=model,
                rag=rag,
                segments_map=segments_map,
                expected_prob=exp_prob,
            )
            records.append(result)

    with open(BRIEFS_PATH, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    # Summary statistics for README reporting
    briefs = [r["brief"] for r in records]
    risk_counts = pd.Series([b["risk_band"] for b in briefs]).value_counts().to_dict()
    action_counts = pd.Series([b["recommended_action"] for b in briefs]).value_counts().to_dict()
    sources_used = set(b["policy_source"] for b in briefs)

    print(f"Valid & consistent briefs generated: {len(briefs)} / {len(priority_df)}")
    print(f"Counts by risk_band: {risk_counts}")
    print("Counts by distinct recommended_action:")
    for act, cnt in action_counts.items():
        print(f"  - {act}: {cnt}")
    print(f"Policy sources cited: {sources_used}")
    print(f"Wrote {BRIEFS_PATH} ({len(records)} lines).")


if __name__ == "__main__":
    run_copilot()