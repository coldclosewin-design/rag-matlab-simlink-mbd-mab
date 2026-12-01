from __future__ import annotations

import unittest

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from workspace_matlab.evaluate_rag import BM25Index
from workspace_matlab.mbd_agent import (
    MIN_RELEVANCE_SCORE,
    citation_status,
    retrieve_documents,
    run_query,
)


class FakeVectorStore:
    def __init__(self, results):
        self.results = results
        self.query = None
        self.options = None

    def similarity_search_with_relevance_scores(self, query, **options):
        self.query = query
        self.options = options
        return self.results


class FakeGraph:
    def invoke(self, state, config):
        if config["recursion_limit"] != 16:
            raise AssertionError("Unexpected graph recursion limit.")
        messages = [
            *state["messages"],
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_mbd",
                        "args": {"query": "guideline"},
                        "id": "call_1",
                        "type": "tool_call",
                    }
                ],
            ),
            ToolMessage(content="retrieved evidence", tool_call_id="call_1"),
            AIMessage(content="Grounded answer."),
        ]
        return {"messages": messages, "citation_check": "Checked."}


class MbdAgentTests(unittest.TestCase):
    def test_bm25_ranks_exact_terms_and_respects_domain_filter(self):
        codegen_doc = Document(
            page_content="Lookup Table breakpoints should follow code generation guidance.",
            metadata={"domain": "CG", "source_file": "simulink_cg_guidelines.pdf"},
        )
        mab_doc = Document(
            page_content="Calibration parameters are defined by MAB guidance.",
            metadata={"domain": "MAB", "source_file": "simulink_mab_guidelines.pdf"},
        )
        index = BM25Index([codegen_doc, mab_doc])

        results = index.search("lookup table breakpoints", domain="CG", k=5)

        self.assertEqual([document for document, _ in results], [codegen_doc])

    def test_bm25_returns_empty_for_queries_without_matching_terms(self):
        index = BM25Index(
            [
                Document(
                    page_content="Lookup Table code generation guidance.",
                    metadata={"domain": "CG"},
                )
            ]
        )

        self.assertEqual(index.search("weather tomorrow", domain="CG"), [])

    def test_retrieval_applies_domain_filter_and_relevance_threshold(self):
        relevant = Document(
            page_content="Code generation guidance",
            metadata={"source_file": "simulink_cg_guidelines.pdf", "page_number": 8},
        )
        weak = Document(
            page_content="Unrelated passage",
            metadata={"source_file": "simulink_ug.pdf", "page_number": 100},
        )
        store = FakeVectorStore(
            [(relevant, MIN_RELEVANCE_SCORE), (weak, MIN_RELEVANCE_SCORE - 0.01)]
        )

        documents = retrieve_documents(store, "code generation", "CG")

        self.assertEqual(documents, [relevant])
        self.assertEqual(store.query, "code generation")
        self.assertEqual(store.options, {"k": 5, "filter": {"domain": "CG"}})

    def test_retrieval_omits_domain_filter_when_unspecified(self):
        store = FakeVectorStore([])

        retrieve_documents(store, "MBD question")

        self.assertEqual(store.options, {"k": 5})

    def test_citation_status_rejects_unretrieved_file_page(self):
        retrieved = [
            Document(
                page_content="Guideline",
                metadata={"source_file": "simulink_cg_guidelines.pdf", "page_number": 8},
            )
        ]

        status = citation_status(
            "Use this rule [출처: simulink_cg_guidelines.pdf, p. 9].",
            retrieved,
            searched=True,
        )

        self.assertIn("경고", status)
        self.assertIn("p. 9", status)

    def test_empty_weak_retrieval_allows_abstention(self):
        status = citation_status(
            "제공된 자료에서 찾을 수 없습니다.",
            [],
            searched=True,
        )

        self.assertIn("보류", status)

    def test_run_query_keeps_conversation_but_drops_tool_payloads(self):
        previous_history = [
            HumanMessage(content="Previous question"),
            AIMessage(content="Previous answer"),
        ]

        answer, status, history = run_query(
            FakeGraph(), "New question", previous_history
        )

        self.assertEqual(answer, "Grounded answer.")
        self.assertEqual(status, "Checked.")
        self.assertEqual(
            [message.content for message in history],
            [
                "Previous question",
                "Previous answer",
                "New question",
                "Grounded answer.",
            ],
        )
        self.assertTrue(all(not isinstance(message, ToolMessage) for message in history))


if __name__ == "__main__":
    unittest.main()
