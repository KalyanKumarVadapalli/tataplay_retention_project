"""part_d_support_copilot.py -- Part D Tasks 1-4: Client Demos, Classification, Extraction & Policy RAG."""

import glob
import json
import os
import re
from typing import Any, Dict, List, Literal, Optional
import chromadb
from chromadb.utils import embedding_functions
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
import pandas as pd
from pydantic import BaseModel, Field, ValidationError

import mock_llm
from llm_client import call_llm, get_client_stats, reset_client_stats, run_client_demos

RAW_DIR = os.path.join("data", "raw")
POL_DIR = os.path.join("data", "policies")
OUTPUT_DIR = "outputs"

VALID_CATEGORIES = ["billing", "signal", "plan_change", "cancellation"]


def invoke_prompt_value(prompt_value: Any) -> str:
    """Convert a LangChain ChatPromptValue into OpenAI-style message dicts and call call_llm."""
    role_map = {"system": "system", "human": "user", "ai": "assistant"}
    messages = [
        {"role": role_map.get(m.type, "user"), "content": m.content}
        for m in prompt_value.to_messages()
    ]
    return call_llm(messages, temperature=0.0, max_tokens=300)


# ----------------------------------------------------------------------
# Task 2: Prompt Design & Few-Shot Ticket Classification
# ----------------------------------------------------------------------
def run_task2_classification() -> None:
    """Compare weak, strong zero-shot, and few-shot prompts on the 146 readable tickets."""
    print("\n--- Task 2: Ticket Classification (146 Readable Tickets) ---")
    tickets_df = pd.read_csv(os.path.join(RAW_DIR, "tickets.csv"))
    examples_df = pd.read_csv(os.path.join(RAW_DIR, "few_shot_examples.csv"))

    readable = tickets_df[tickets_df["text"].str.strip() != "..."].copy().reset_index(drop=True)
    assert len(readable) == 146

    weak_sys = "TICKET CLASSIFIER. Classify the ticket."
    zero_shot_sys = (
        "TICKET CLASSIFIER. You are a Tata Play customer support triage specialist. "
        "Classify the customer ticket into exactly one of these four allowed labels: "
        "billing, signal, plan_change, cancellation. "
        "Respond with only the label and do not create new labels."
    )
    formatted_examples = "\n\n".join(
        f"Ticket: {row['text']}\nLabel: {row['label']}"
        for _, row in examples_df.iterrows()
    )
    few_shot_sys = f"{zero_shot_sys}\n\nExamples:\n{formatted_examples}"

    results: Dict[str, List[str]] = {}
    for name, sys_prompt in [
        ("weak", weak_sys),
        ("zero_shot", zero_shot_sys),
        ("few_shot", few_shot_sys),
    ]:
        mock_llm.reset()
        reset_client_stats()
        prompt = ChatPromptTemplate.from_messages([
            ("system", "{system_instruction}"),
            ("human", "{ticket_text}"),
        ])
        chain = prompt | invoke_prompt_value | StrOutputParser()

        preds = [
            chain.invoke({"system_instruction": sys_prompt, "ticket_text": txt}).strip()
            for txt in readable["text"]
        ]
        results[name] = preds

        valid_mask = [p in VALID_CATEGORIES for p in preds]
        correct_mask = [
            (p == truth) for p, truth in zip(preds, readable["true_category"])
        ]
        n_valid = sum(valid_mask)
        n_correct = sum(correct_mask)
        acc = (n_correct / len(readable)) * 100.0
        retries = get_client_stats()["rate_limit_retries"]
        print(
            f"  {name:10s} -> valid labels: {n_valid}/146 | "
            f"correct: {n_correct}/146 ({acc:.2f}%) | recovered 429s: {retries}"
        )

    out_df = pd.DataFrame({
        "ticket_id": readable["ticket_id"],
        "true_category": readable["true_category"],
        "zero_shot": results["zero_shot"],
        "few_shot": results["few_shot"],
    })
    out_path = os.path.join(OUTPUT_DIR, "ticket_classification.csv")
    out_df.to_csv(out_path, index=False)
    print(f"Wrote {out_path} ({len(out_df)} rows).")

    # Inspect remaining few-shot errors
    errors = readable[readable["true_category"] != pd.Series(results["few_shot"])].copy()
    errors["few_shot_pred"] = [results["few_shot"][i] for i in errors.index]
    print(f"\nFew-shot misclassifications ({len(errors)} tickets):")
    for _, row in errors.iterrows():
        print(
            f"  [{row['ticket_id']}] true={row['true_category']} | "
            f"pred={row['few_shot_pred']} | text=\"{row['text']}\""
        )


# ----------------------------------------------------------------------
# Task 3: Validated Structured Extraction with Retry & Graceful Failure
# ----------------------------------------------------------------------
class TicketRecord(BaseModel):
    """Structured schema for extracted support ticket fields."""

    subscriber_id: Optional[str] = Field(default=None, description="Subscriber ID like TP00001 or null")
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(..., ge=1, le=5, description="Urgency score from 1 (low) to 5 (critical)")
    wants_refund: bool = Field(..., description="Whether the customer is asking for a refund or money back")


def run_task3_extraction() -> None:
    """Demonstrate Pydantic validation, then extract all 150 tickets with self-correcting retries."""
    print("\n--- Task 3: Validated Structured Extraction (All 150 Tickets) ---")

    # 1. Three hand-made Pydantic validation demonstrations
    coerced = TicketRecord(subscriber_id="TP00001", category="billing", urgency="3", wants_refund=True)
    print(f"Pydantic coercion ('3' -> int): urgency={coerced.urgency!r} (type={type(coerced.urgency).__name__})")

    for bad_label, bad_kwargs in [
        ("urgency=9", {"subscriber_id": None, "category": "signal", "urgency": 9, "wants_refund": False}),
        ("category='refund'", {"subscriber_id": None, "category": "refund", "urgency": 2, "wants_refund": True}),
    ]:
        try:
            TicketRecord(**bad_kwargs)
        except ValidationError as exc:
            err = exc.errors()[0]
            print(f"Pydantic error ({bad_label}) -> field={err['loc']}, type={err['type']}, msg={err['msg']}")

    # 2. Build LangChain prompt + PydanticOutputParser
    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "TICKET EXTRACTOR. Extract structured ticket fields.\n{format_instructions}"),
        ("human", "{ticket_text}"),
    ]).partial(format_instructions=parser.get_format_instructions())

    tickets_df = pd.read_csv(os.path.join(RAW_DIR, "tickets.csv"))
    mock_llm.reset()
    reset_client_stats()

    first_pass_valid = 0
    retry_valid = 0
    manual_review_count = 0
    invalid_json_failures = 0
    schema_failures = 0
    out_records: List[str] = []

    for _, row in tickets_df.iterrows():
        tid = row["ticket_id"]
        txt = str(row["text"])

        prompt_val = prompt.invoke({"ticket_text": txt})
        role_map = {"system": "system", "human": "user", "ai": "assistant"}
        messages = [
            {"role": role_map.get(m.type, "user"), "content": m.content}
            for m in prompt_val.to_messages()
        ]

        parsed_obj: Optional[TicketRecord] = None
        attempts = 0
        max_attempts = 3  # 1 initial attempt + up to 2 retries

        while attempts < max_attempts:
            attempts += 1
            raw_reply = call_llm(messages, temperature=0.0, max_tokens=300)
            try:
                parsed_obj = parser.parse(raw_reply)
                break
            except OutputParserException as parse_err:
                if attempts == 1:
                    # Distinguish invalid JSON vs valid JSON violating schema
                    stripped = raw_reply.strip()
                    try:
                        json.loads(stripped)
                        schema_failures += 1
                    except Exception:
                        invalid_json_failures += 1

                if attempts < max_attempts:
                    messages.append({"role": "assistant", "content": raw_reply})
                    messages.append({
                        "role": "user",
                        "content": f"VALIDATION ERROR: {parse_err}. Return valid JSON matching the schema.",
                    })

        if parsed_obj is not None:
            if attempts == 1:
                first_pass_valid += 1
            else:
                retry_valid += 1
            entry = {
                "ticket_id": tid,
                "status": "valid",
                "attempts": attempts,
                "record": json.loads(parsed_obj.model_dump_json()),
            }
        else:
            manual_review_count += 1
            entry = {
                "ticket_id": tid,
                "status": "manual_review",
                "attempts": attempts,
                "record": None,
            }
        out_records.append(json.dumps(entry))

    out_path = os.path.join(OUTPUT_DIR, "ticket_extractions.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(out_records) + "\n")

    valid_parsed = [
        json.loads(line)["record"]
        for line in out_records
        if json.loads(line)["status"] == "valid"
    ]
    refund_true = sum(1 for r in valid_parsed if r["wants_refund"] is True)
    null_sid = sum(1 for r in valid_parsed if r["subscriber_id"] is None)
    retries_429 = get_client_stats()["rate_limit_retries"]

    print(
        f"Outcomes (150 tickets) -> first-attempt valid: {first_pass_valid}, "
        f"valid after retry: {retry_valid}, manual_review: {manual_review_count}"
    )
    print(
        f"First-attempt failures ({invalid_json_failures + schema_failures} total) -> "
        f"invalid JSON: {invalid_json_failures}, schema violations: {schema_failures}"
    )
    print(f"Recovered 429 rate limits: {retries_429}")
    print(f"Among {len(valid_parsed)} valid records -> wants_refund=True: {refund_true}, null subscriber_id: {null_sid}")
    print(f"Wrote {out_path} ({len(out_records)} lines).")


# ----------------------------------------------------------------------
# Task 4: Retrieval-Augmented Policy Assistant (ChromaDB)
# ----------------------------------------------------------------------
def chunk_text(text: str, size: int = 400, overlap: int = 60) -> List[str]:
    """Split text into overlapping character chunks without trailing redundant slices."""
    step = size - overlap
    chunks: List[str] = []
    start = 0
    while start == 0 or (start + overlap < len(text)):
        chunks.append(text[start : start + size])
        start += step
    return chunks


class PolicyRAG:
    """In-memory ChromaDB policy retriever and grounded answerer."""

    def __init__(self, collection_name: str, chunk_size: int = 400, overlap: int = 60):
        self.client = chromadb.Client()
        try:
            self.client.delete_collection(collection_name)
        except Exception:
            pass

        # Built-in ONNXMiniLM_L6_V2 runs all-MiniLM-L6-v2 without PyTorch and matches within 0.001
        self.embed_fn = embedding_functions.ONNXMiniLM_L6_V2()
        self.collection = self.client.create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
            embedding_function=self.embed_fn,
        )
        self.chunk_counts_by_file: Dict[str, int] = {}
        self._index_policies(chunk_size, overlap)

    def _index_policies(self, chunk_size: int, overlap: int) -> None:
        ids, docs, metas = [], [], []
        for path in sorted(glob.glob(os.path.join(POL_DIR, "*.txt"))):
            fname = os.path.basename(path)
            with open(path, "r", encoding="utf-8") as f:
                content = f.read().strip()
            chunks = chunk_text(content, size=chunk_size, overlap=overlap)
            self.chunk_counts_by_file[fname] = len(chunks)
            for idx, ch in enumerate(chunks):
                ids.append(f"{fname}::chunk_{idx}")
                docs.append(ch)
                metas.append({"source": fname, "chunk": idx})

        self.collection.add(ids=ids, documents=docs, metadatas=metas)

    def retrieve(self, query: str, k: int = 3) -> List[Dict[str, Any]]:
        """Return top-k policy chunks with source filename, cosine similarity (1 - distance), and text."""
        res = self.collection.query(query_texts=[query], n_results=k)
        hits = []
        for doc, meta, dist in zip(
            res["documents"][0], res["metadatas"][0], res["distances"][0]
        ):
            hits.append({
                "source": meta["source"],
                "chunk": meta["chunk"],
                "similarity": float(1.0 - dist),
                "text": doc,
            })
        return hits

    def answer(self, question: str, threshold: float = 0.32, grounded: bool = True) -> tuple[str, List[str]]:
        """Answer a policy question using retrieved context above threshold, or ungrounded when specified."""
        if not grounded:
            reply = call_llm(
                [
                    {"role": "system", "content": "POLICY ASSISTANT. Answer the question."},
                    {"role": "user", "content": question},
                ],
                temperature=0.0,
                max_tokens=300,
            )
            return reply, []

        hits = self.retrieve(question, k=3)
        if not hits or hits[0]["similarity"] < threshold:
            return "I don't have enough information to answer that.", []

        context_block = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)
        user_msg = f"CONTEXT:\n{context_block}\nQUESTION:\n{question}"
        sys_msg = (
            "POLICY ASSISTANT. Answer the question using only the context below. "
            "If the context does not contain the answer, say I don't have enough information to answer that."
        )
        reply = call_llm(
            [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.0,
            max_tokens=300,
        )
        sources = list(dict.fromkeys(h["source"] for h in hits))
        return reply, sources


def keyword_baseline_predict(question: str, policy_texts: Dict[str, str]) -> str:
    """Predict best matching policy file using shared non-stopword count (alphabetical tie-break)."""
    q_words = set(re.findall(r"[a-z]+", question.lower())) - mock_llm.STOP
    best_file = ""
    best_overlap = -1
    for fname in sorted(policy_texts.keys()):
        p_words = set(re.findall(r"[a-z]+", policy_texts[fname].lower())) - mock_llm.STOP
        overlap = len(q_words & p_words)
        if overlap > best_overlap:
            best_overlap = overlap
            best_file = fname
    return best_file


def run_task4_rag() -> None:
    """Run chunking, embedding evaluation, keyword baseline, grounded answering, and chunk-size ablation."""
    print("\n--- Task 4: Policy RAG Evaluation ---")
    rag = PolicyRAG("tataplay_policies_400_60", chunk_size=400, overlap=60)
    total_chunks = sum(rag.chunk_counts_by_file.values())
    print(f"Chunk counts (400/60): total={total_chunks} -> {rag.chunk_counts_by_file}")

    eval_df = pd.read_csv(os.path.join(RAW_DIR, "policy_eval.csv")).fillna("")
    policy_texts = {}
    for path in sorted(glob.glob(os.path.join(POL_DIR, "*.txt"))):
        with open(path, "r", encoding="utf-8") as f:
            policy_texts[os.path.basename(path)] = f.read()

    ans_top1_sims, ans_top1_hits, ans_top3_hits, kw_hits = [], [], [], []
    unans_top1_sims = []

    for _, row in eval_df.iterrows():
        q = row["question"]
        exp_file = row["expected_file"]
        hits = rag.retrieve(q, k=3)
        top1_src = hits[0]["source"]
        top1_sim = hits[0]["similarity"]
        top3_srcs = [h["source"] for h in hits]

        if exp_file:
            ans_top1_sims.append(top1_sim)
            ans_top1_hits.append(top1_src == exp_file)
            ans_top3_hits.append(exp_file in top3_srcs)
            kw_hits.append(keyword_baseline_predict(q, policy_texts) == exp_file)
        else:
            unans_top1_sims.append((q, top1_src, round(top1_sim, 3)))

    print(
        f"Answerable (12 Qs) -> Top-3 file hits: {sum(ans_top3_hits)}/12 | "
        f"Top-1 file hits: {sum(ans_top1_hits)}/12 | "
        f"Top-1 similarity range: {min(ans_top1_sims):.3f} to {max(ans_top1_sims):.3f} "
        f"(mean={sum(ans_top1_sims)/len(ans_top1_sims):.3f})"
    )
    print(f"Unanswerable (4 Qs) -> Top-1 similarities: {unans_top1_sims}")
    print(f"Keyword baseline top-1 accuracy (12 answerable Qs): {sum(kw_hits)}/12")

    # Calibrated threshold midpoint
    threshold = round((min(ans_top1_sims) + max(x[2] for x in unans_top1_sims)) / 2.0, 2)
    margin = min(ans_top1_sims) - max(x[2] for x in unans_top1_sims)
    print(f"Chosen rejection threshold: {threshold:.2f} (margin between ranges: {margin:.3f})")

    # Grounded vs Ungrounded generation across all 16 questions
    mock_llm.reset()
    rag_rows = []
    grounded_fact_hits = 0
    unans_fallbacks = 0

    for _, row in eval_df.iterrows():
        q = row["question"]
        exp_file = row["expected_file"]
        exp_fact = row["expected_fact"]

        hits = rag.retrieve(q, k=3)
        top1_src = hits[0]["source"]
        top1_sim = round(hits[0]["similarity"], 4)
        hit_at_3 = bool(exp_file and (exp_file in [h["source"] for h in hits]))

        g_ans, _ = rag.answer(q, threshold=threshold, grounded=True)
        u_ans, _ = rag.answer(q, threshold=threshold, grounded=False)

        if exp_file:
            if exp_fact.lower() in g_ans.lower():
                grounded_fact_hits += 1
        else:
            if g_ans == "I don't have enough information to answer that.":
                unans_fallbacks += 1

        rag_rows.append({
            "question": q,
            "expected_file": exp_file,
            "top1_source": top1_src,
            "top1_similarity": top1_sim,
            "hit_at_3": hit_at_3,
            "grounded_answer": g_ans,
            "ungrounded_answer": u_ans,
        })

    rag_eval_path = os.path.join(OUTPUT_DIR, "rag_eval.csv")
    pd.DataFrame(rag_rows).to_csv(rag_eval_path, index=False)
    print(
        f"Grounded evaluation -> answerable facts matched: {grounded_fact_hits}/12 | "
        f"unanswerable exact fallbacks: {unans_fallbacks}/4"
    )
    print(f"Wrote {rag_eval_path} ({len(rag_rows)} rows).")

    # Task 4(e): Chunk size ablation (size=200, overlap=30)
    rag_small = PolicyRAG("tataplay_policies_200_30", chunk_size=200, overlap=30)
    small_total_chunks = sum(rag_small.chunk_counts_by_file.values())
    mock_llm.reset()
    small_top3_fact_hits = 0
    small_grounded_fact_hits = 0

    for _, row in eval_df[eval_df["expected_file"] != ""].iterrows():
        q = row["question"]
        exp_fact = row["expected_fact"].lower()
        hits = rag_small.retrieve(q, k=3)
        if any(exp_fact in h["text"].lower() for h in hits):
            small_top3_fact_hits += 1
        g_ans, _ = rag_small.answer(q, threshold=threshold, grounded=True)
        if exp_fact in g_ans.lower():
            small_grounded_fact_hits += 1

    print(
        f"Chunk ablation (200/30) -> chunks: {small_total_chunks} | "
        f"fact in top-3 chunks: {small_top3_fact_hits}/12 | "
        f"grounded answer contains fact: {small_grounded_fact_hits}/12"
    )


def run_part_d_tasks_1_to_4() -> None:
    """Execute Part D Tasks 1 through 4."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    run_client_demos()
    run_task2_classification()
    run_task3_extraction()
    run_task4_rag()


if __name__ == "__main__":
    run_part_d_tasks_1_to_4()