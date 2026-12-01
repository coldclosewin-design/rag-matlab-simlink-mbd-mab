from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

if __package__:
    from .mbd_agent import (
        MAX_SEARCH_CALLS,
        MIN_RELEVANCE_SCORE,
        TOP_K,
        build_agent,
        current_turn,
        message_text,
        open_vector_store,
    )
else:
    from mbd_agent import (
        MAX_SEARCH_CALLS,
        MIN_RELEVANCE_SCORE,
        TOP_K,
        build_agent,
        current_turn,
        message_text,
        open_vector_store,
    )

WORKSPACE_DIR = Path(__file__).resolve().parent
CASES_PATH = WORKSPACE_DIR / "evaluation_cases.json"
TOKEN_PATTERN = re.compile(r"[a-z0-9_]+|[\uac00-\ud7a3]+", re.IGNORECASE)
ENGLISH_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "should",
        "that",
        "the",
        "this",
        "to",
        "what",
        "when",
        "where",
        "which",
        "with",
    }
)
ABSTENTION_PHRASES = (
    "제공된 자료",
    "자료에서 찾을 수 없",
    "문서에 없",
    "답변할 수 없",
    "cannot answer",
    "can't answer",
    "can't access live",
    "cannot access live",
    "not in the documents",
    "not available in the documents",
)


def lexical_tokens(text: str) -> list[str]:
    return [
        token
        for token in TOKEN_PATTERN.findall(text.casefold())
        if token not in ENGLISH_STOPWORDS
    ]


class BM25Index:
    def __init__(self, documents: list[Document]) -> None:
        if not documents:
            raise ValueError("Cannot build a BM25 baseline from an empty corpus.")
        self.documents = documents
        self.tokens = [lexical_tokens(document.page_content) for document in documents]
        self.term_frequencies = [Counter(tokens) for tokens in self.tokens]
        document_frequency: Counter[str] = Counter()
        for tokens in self.tokens:
            document_frequency.update(set(tokens))
        total_documents = len(documents)
        self.inverse_document_frequency = {
            term: math.log1p(
                (total_documents - frequency + 0.5) / (frequency + 0.5)
            )
            for term, frequency in document_frequency.items()
        }
        self.average_length = sum(map(len, self.tokens)) / total_documents

    def search(
        self, query: str, domain: str | None = None, k: int = TOP_K
    ) -> list[tuple[Document, float]]:
        query_tokens = lexical_tokens(query)
        if not query_tokens or self.average_length == 0:
            return []

        k1 = 1.5
        b = 0.75
        scored: list[tuple[Document, float]] = []
        for document, tokens, frequencies in zip(
            self.documents, self.tokens, self.term_frequencies
        ):
            if domain is not None and document.metadata.get("domain") != domain:
                continue
            length_normalizer = k1 * (
                1 - b + b * len(tokens) / self.average_length
            )
            score = 0.0
            for term in query_tokens:
                term_frequency = frequencies.get(term, 0)
                if term_frequency:
                    score += self.inverse_document_frequency[term] * (
                        term_frequency
                        * (k1 + 1)
                        / (term_frequency + length_normalizer)
                    )
            if score > 0:
                scored.append((document, score))

        scored.sort(key=lambda result: result[1], reverse=True)
        return scored[:k]


def load_cases() -> list[dict[str, Any]]:
    data = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not all(isinstance(case, dict) for case in data):
        raise ValueError(f"Expected a JSON array of case objects in {CASES_PATH}.")
    return data


def matching_evidence(
    documents: list[Document], expected_evidence: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    matches = []
    for evidence in expected_evidence:
        expected_source = str(evidence["source_file"]).casefold()
        expected_page = int(evidence["page_number"])
        expected_text = str(evidence.get("contains", "")).casefold()
        if any(
            str(document.metadata.get("source_file", "")).casefold()
            == expected_source
            and int(document.metadata.get("page_number", -1)) == expected_page
            and expected_text in document.page_content.casefold()
            for document in documents
        ):
            matches.append(evidence)
    return matches


def retrieve_case(vector_store, case: dict[str, Any]) -> list[tuple[Document, float]]:
    query = case.get("query")
    if not isinstance(query, str) or not query.strip():
        raise ValueError(f"Evaluation case {case.get('id')!r} has no query.")

    domain = case.get("domain")
    if domain is not None and not isinstance(domain, str):
        raise ValueError(f"Invalid domain in evaluation case {case.get('id')!r}.")

    options: dict[str, Any] = {"k": TOP_K}
    if domain is not None:
        options["filter"] = {"domain": domain}
    scored_documents = vector_store.similarity_search_with_relevance_scores(
        query, **options
    )
    return [
        (document, float(score))
        for document, score in scored_documents
        if score >= MIN_RELEVANCE_SCORE
    ]


def load_bm25_documents(vector_store) -> list[Document]:
    records = vector_store.get(include=["documents", "metadatas"])
    contents = records.get("documents")
    metadatas = records.get("metadatas")
    if not contents or not metadatas or len(contents) != len(metadatas):
        raise RuntimeError("Could not load document text and metadata for BM25.")
    documents = []
    for content, metadata in zip(contents, metadatas):
        if not isinstance(content, str) or not isinstance(metadata, dict):
            raise RuntimeError("BM25 corpus contains a document without text or metadata.")
        documents.append(Document(page_content=content, metadata=metadata))
    return documents


def reciprocal_rank(
    results: list[tuple[Document, float]], expected_evidence: list[dict[str, Any]]
) -> float:
    for rank, (document, _) in enumerate(results, start=1):
        if matching_evidence([document], expected_evidence):
            return 1 / rank
    return 0.0


def run_retrieval_evaluation(
    vector_store, cases: list[dict[str, Any]]
) -> dict[str, float | int]:
    bm25_index = BM25Index(load_bm25_documents(vector_store))
    vector_hits = bm25_hits = positive_total = 0
    vector_mrr = bm25_mrr = 0.0
    vector_abstentions = bm25_abstentions = abstention_total = 0

    for case in cases:
        case_id = str(case.get("id", "unnamed"))
        query = str(case["query"])
        domain = case.get("domain")
        vector_results = retrieve_case(vector_store, case)
        bm25_results = bm25_index.search(query, domain)
        vector_documents = [document for document, _ in vector_results]
        bm25_documents = [document for document, _ in bm25_results]
        should_abstain = bool(case.get("should_abstain", False))
        expected_evidence = case.get("expected_evidence", [])
        expected = ", ".join(
            f"{item['source_file']} p.{item['page_number']}"
            for item in expected_evidence
        ) or "none (out-of-domain)"

        if should_abstain:
            abstention_total += 1
            vector_abstained = not vector_documents
            bm25_abstained = not bm25_documents
            vector_abstentions += int(vector_abstained)
            bm25_abstentions += int(bm25_abstained)
            vector_label = "PASS" if vector_abstained else "FALSE HIT"
            bm25_label = "PASS" if bm25_abstained else "FALSE HIT"
        else:
            positive_total += 1
            vector_hit = bool(
                matching_evidence(vector_documents, expected_evidence)
            )
            bm25_hit = bool(matching_evidence(bm25_documents, expected_evidence))
            vector_hits += int(vector_hit)
            bm25_hits += int(bm25_hit)
            vector_mrr += reciprocal_rank(vector_results, expected_evidence)
            bm25_mrr += reciprocal_rank(bm25_results, expected_evidence)
            vector_label = "HIT" if vector_hit else "MISS"
            bm25_label = "HIT" if bm25_hit else "MISS"

        print(
            f"[{case_id}] domain_filter={domain or 'none'}; "
            f"expected={expected}; vector={vector_label}; BM25={bm25_label}"
        )
        for document, score in vector_results[:3]:
            print(
                f"  vector {score:.3f} {document.metadata.get('source_file')} "
                f"p.{document.metadata.get('page_number')} "
                f"({document.metadata.get('domain')})"
            )
        for document, score in bm25_results[:3]:
            print(
                f"  BM25   {score:.3f} {document.metadata.get('source_file')} "
                f"p.{document.metadata.get('page_number')} "
                f"({document.metadata.get('domain')})"
            )
        if not vector_results:
            print("  vector no results above relevance threshold")
        if not bm25_results:
            print("  BM25 no matching terms")

    print(
        f"\nEvidence Hit@{TOP_K}: vector {vector_hits}/{positive_total} "
        f"({vector_hits / positive_total:.1%}), "
        f"BM25 {bm25_hits}/{positive_total} ({bm25_hits / positive_total:.1%})"
    )
    print(
        f"MRR@{TOP_K}: vector {vector_mrr / positive_total:.3f}, "
        f"BM25 {bm25_mrr / positive_total:.3f}"
    )
    print(
        f"Out-of-domain empty results: vector {vector_abstentions}/{abstention_total}; "
        f"BM25 {bm25_abstentions}/{abstention_total}; "
        f"vector threshold: {MIN_RELEVANCE_SCORE:.2f}"
    )
    return {
        "vector_hits": vector_hits,
        "bm25_hits": bm25_hits,
        "positive_total": positive_total,
        "vector_mrr": vector_mrr / positive_total,
        "bm25_mrr": bm25_mrr / positive_total,
        "vector_abstentions": vector_abstentions,
        "bm25_abstentions": bm25_abstentions,
        "abstention_total": abstention_total,
    }


def run_agent_smoke(vector_store, cases: list[dict[str, Any]]) -> tuple[int, int]:
    graph = build_agent(vector_store)
    passed_count = total = 0

    for case in cases:
        if not case.get("agent_smoke"):
            continue
        total += 1
        result = graph.invoke(
            {"messages": [HumanMessage(content=case["query"])]},
            config={"recursion_limit": 16},
        )
        turn = current_turn(result["messages"])
        answer = message_text(turn[-1])
        retrieved_documents: list[Document] = []
        for message in turn:
            if isinstance(message, ToolMessage) and isinstance(message.artifact, list):
                retrieved_documents.extend(
                    document
                    for document in message.artifact
                    if isinstance(document, Document)
                )

        citation_check = result["citation_check"]
        if case.get("should_abstain"):
            abstained = any(
                phrase in answer.casefold() for phrase in ABSTENTION_PHRASES
            )
            passed = (
                not retrieved_documents
                and abstained
                and citation_check.startswith("안내:")
            )
            route_summary = "out-of-domain abstention"
        else:
            evidence = matching_evidence(
                retrieved_documents, case.get("expected_evidence", [])
            )
            expected_domain = case.get("domain")
            search_calls = [
                call
                for message in turn
                if isinstance(message, AIMessage)
                for call in message.tool_calls
                if call.get("name") == "search_mbd"
            ]
            used_domains = [call["args"].get("domain") for call in search_calls]
            route_ok = bool(used_domains) and used_domains[0] == expected_domain
            call_count_ok = len(search_calls) <= MAX_SEARCH_CALLS
            passed = (
                bool(evidence)
                and route_ok
                and call_count_ok
                and citation_check.startswith("확인:")
            )
            route_summary = (
                f"expected_domain={expected_domain}; tool_domains={used_domains}; "
                f"calls_within_limit={call_count_ok}; evidence_retrieved={bool(evidence)}"
            )
        passed_count += int(passed)
        print(
            f"\n[{'PASS' if passed else 'FAIL'}] agent {case['id']}; "
            f"{route_summary}; citation check={citation_check}"
        )
        print(f"  answer: {answer[:500].replace(chr(10), ' ')}")

    print(f"\nAgent evidence + citation check: {passed_count}/{total}")
    return passed_count, total


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate MBD document retrieval and optionally the full agent."
    )
    parser.add_argument(
        "--agent-smoke",
        action="store_true",
        help="Also call the chat model for selected cases; this incurs API usage.",
    )
    args = parser.parse_args()

    cases = load_cases()
    vector_store = open_vector_store()
    metrics = run_retrieval_evaluation(vector_store, cases)
    success = (
        metrics["vector_hits"] == metrics["positive_total"]
        and metrics["vector_abstentions"] == metrics["abstention_total"]
    )

    if args.agent_smoke:
        agent_passes, agent_total = run_agent_smoke(vector_store, cases)
        success = success and agent_passes == agent_total

    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
