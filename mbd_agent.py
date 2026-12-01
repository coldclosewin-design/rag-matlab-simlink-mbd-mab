from __future__ import annotations

import argparse
import os
import re
from pathlib import Path
from typing import Annotated, Literal, TypedDict

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

WORKSPACE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = WORKSPACE_DIR.parent
DB_DIR = WORKSPACE_DIR / "chroma_db_mbd"
COLLECTION_NAME = "mbd_documents"
EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_CHAT_MODEL = "gpt-6-luna"
TOP_K = 5
MIN_RELEVANCE_SCORE = 0.35
MAX_SEARCH_CALLS = 3

Domain = Literal["CG", "HI", "MAB", "Simulink", "Simulink Variants"]

SYSTEM_PROMPT = """당신은 MBD(Model-Based Design) 문서 검색 도우미입니다.

검색 기준:
- 제공된 문서의 모델링 지침, 코드 생성, 하드웨어 구현, MAB, Simulink 사용자 가이드 또는 Variants 관련 사실은 반드시 search_mbd 도구로 검색한 뒤 답합니다.
- 질문에 도메인이 명확히 드러나면 해당 domain으로 좁혀 검색하고, 애매하면 domain을 지정하지 않아 전체 문서를 검색합니다.
- 도메인 선택은 다음 규칙을 우선합니다: High-Integrity, safety-critical modeling, ISO 26262는 HI(코드 생성 언급보다 우선); MAB/JMAAB 또는 캘리브레이션 대상은 MAB; variant control/activation은 Simulink Variants; Diagnostic Viewer나 일반 Simulink 사용법은 Simulink; 그 외 일반 코드 생성은 CG입니다.
- 검색 결과가 비어 있거나 질문에 답할 근거가 없으면 추측하지 말고 "제공된 자료에서 찾을 수 없습니다."라고 답합니다.
- 먼저 한 번 검색하고, 첫 결과가 질문의 일부를 놓친 경우에만 검색어를 바꾸어 재검색합니다. 같은 검색을 반복하지 말고 질문당 최대 세 번만 검색합니다.
- 문서 범위 밖 질문이나 실시간 정보는 모델의 기억으로 답하지 말고, 제공 자료에 없다고 안내합니다.
- 인사말 등 문서 사실이 필요하지 않은 질문에는 짧게 답해도 됩니다. 문서의 사실이나 수치를 기억만으로 답하지 않습니다.

답변 규칙:
- 한국어로 간결하게 답하되, 필요한 기술 용어와 문서 표현은 원문 그대로 병기할 수 있습니다.
- 검색 결과에 있는 내용만 사용합니다. 서로 다른 지침이나 기준이 함께 검색되면 하나로 섞지 말고 문서별로 구분합니다.
- 사실을 설명할 때마다 [출처: 파일명.pdf, p. 페이지번호] 형식으로 인용합니다. 검색 결과에 표시된 파일명과 페이지 번호를 그대로 사용합니다.
- 검색 결과를 근거로 해석한 내용과 문서에 직접 쓰여 있는 내용을 구분합니다."""

CITATION_PATTERN = re.compile(
    r"\[출처:\s*(?P<source>[^,\]\s]+\.pdf)\s*,?\s*p\.\s*(?P<page>\d+)\s*\]",
    re.IGNORECASE,
)


class AgentState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]
    citation_check: str


def retrieve_documents(
    vector_store: Chroma,
    query: str,
    domain: Domain | None = None,
) -> list[Document]:
    if domain is None:
        scored_documents = vector_store.similarity_search_with_relevance_scores(
            query, k=TOP_K
        )
    else:
        scored_documents = vector_store.similarity_search_with_relevance_scores(
            query, k=TOP_K, filter={"domain": domain}
        )
    return [
        document
        for document, score in scored_documents
        if score >= MIN_RELEVANCE_SCORE
    ]


def format_documents(documents: list[Document]) -> str:
    return "\n\n".join(
        (
            f"[출처: {document.metadata['source_file']}, "
            f"p. {document.metadata['page_number']}; "
            f"domain={document.metadata['domain']}]\n"
            f"{document.page_content}"
        )
        for document in documents
    )


def make_search_tool(vector_store: Chroma):
    @tool(response_format="content_and_artifact")
    def search_mbd(
        query: str, domain: Domain | None = None
    ) -> tuple[str, list[Document]]:
        """MBD 문서 모음에서 모델링 지침과 Simulink 사용 정보를 찾습니다.

        대상 도메인은 CG(코드 생성), HI(하드웨어 구현), MAB, Simulink 사용자 가이드,
        Simulink Variants입니다. 질문에 도메인이 분명하면 domain을 지정하고, 확실하지
        않으면 생략해 전체 문서를 검색하세요. 검색 결과에는 원문 파일명과 PDF 쪽수가
        포함됩니다. High-Integrity/ISO 26262는 HI, MAB/JMAAB/캘리브레이션은 MAB,
        Variants 질문은 Simulink Variants, 나머지 코드 생성 질문은 CG입니다.
        query에는 찾고 싶은 질문이나 핵심 용어를 입력합니다.
        """
        documents = retrieve_documents(vector_store, query, domain)
        if not documents:
            return (
                "관련도 기준을 넘는 검색 결과가 없습니다. 자료에 근거해 답할 수 없으면 "
                "'제공된 자료에서 찾을 수 없습니다.'라고 답하세요.",
                [],
            )
        return format_documents(documents), documents

    return search_mbd


def message_text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    return str(content)


def citation_status(
    answer: str,
    retrieved_documents: list[Document],
    searched: bool,
) -> str:
    citations = {
        (match.group("source").casefold(), int(match.group("page")))
        for match in CITATION_PATTERN.finditer(answer)
    }

    if not searched:
        if citations:
            return "경고: 검색 없이 출처를 인용했습니다. 해당 출처를 확인할 수 없습니다."
        return "안내: 이번 답변에서는 문서를 검색하지 않았습니다."

    if not citations:
        if not retrieved_documents and "찾을 수 없" in answer:
            return "안내: 관련 근거를 찾지 못해 답변을 보류했습니다."
        return "경고: 검색했지만 답변에 확인 가능한 파일명·쪽수 인용이 없습니다."

    available = {
        (
            str(document.metadata["source_file"]).casefold(),
            int(document.metadata["page_number"]),
        )
        for document in retrieved_documents
    }
    unsupported = citations - available
    if unsupported:
        locations = ", ".join(
            f"{source} p. {page}" for source, page in sorted(unsupported)
        )
        return f"경고: 검색 결과에 없는 출처를 인용했습니다: {locations}"

    return "확인: 인용한 파일명과 쪽수가 검색 결과에 있습니다. 원문에서 내용을 대조하세요."


def current_turn(messages: list[BaseMessage]) -> list[BaseMessage]:
    user_indices = [
        index for index, message in enumerate(messages) if isinstance(message, HumanMessage)
    ]
    if not user_indices:
        raise ValueError("Citation checking requires a user message.")
    return messages[user_indices[-1] :]


def check_citations(state: AgentState) -> dict[str, str]:
    turn = current_turn(state["messages"])
    retrieved_documents: list[Document] = []
    searched = False
    for message in turn:
        if isinstance(message, ToolMessage):
            searched = True
            if isinstance(message.artifact, list):
                retrieved_documents.extend(
                    document
                    for document in message.artifact
                    if isinstance(document, Document)
                )

    answer = message_text(turn[-1])
    return {
        "citation_check": citation_status(answer, retrieved_documents, searched)
    }


def open_vector_store() -> Chroma:
    load_dotenv(PROJECT_ROOT / ".env")
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY is missing. Set it in the project .env file; "
            "do not paste it into source code."
        )
    if not (DB_DIR / "chroma.sqlite3").is_file():
        raise FileNotFoundError(
            f"Vector database not found at {DB_DIR}. "
            "Build it first with workspace_matlab\\build_vector_db.py."
        )

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=OpenAIEmbeddings(model=EMBEDDING_MODEL),
        persist_directory=str(DB_DIR),
    )
    if vector_store._collection.count() == 0:
        raise RuntimeError(f"Chroma collection {COLLECTION_NAME!r} is empty.")
    return vector_store


def build_agent(vector_store: Chroma, model: ChatOpenAI | None = None):
    if model is None:
        load_dotenv(PROJECT_ROOT / ".env")
        model_name = os.environ.get("MBD_CHAT_MODEL", DEFAULT_CHAT_MODEL)
        model = ChatOpenAI(model=model_name, use_responses_api=True)

    search_tool = make_search_tool(vector_store)
    model_with_tools = model.bind_tools([search_tool])

    def agent_node(state: AgentState) -> dict[str, list[BaseMessage]]:
        turn = current_turn(state["messages"])
        completed_searches = sum(
            isinstance(message, ToolMessage) for message in turn
        )
        if completed_searches >= MAX_SEARCH_CALLS:
            response = model.invoke(
                [
                    SystemMessage(
                        content=SYSTEM_PROMPT
                        + "\n검색 횟수 제한에 도달했습니다. 이미 찾은 근거만으로 답하거나, "
                        "근거가 부족하면 답변을 보류하세요."
                    ),
                    *state["messages"],
                ]
            )
        else:
            response = model_with_tools.invoke(
                [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
            )
        return {"messages": [response]}

    graph_builder = StateGraph(AgentState)
    graph_builder.add_node("agent", agent_node)
    graph_builder.add_node("tools", ToolNode([search_tool]))
    graph_builder.add_node("check_citations", check_citations)
    graph_builder.add_edge(START, "agent")
    graph_builder.add_conditional_edges(
        "agent",
        tools_condition,
        {"tools": "tools", END: "check_citations"},
    )
    graph_builder.add_edge("tools", "agent")
    graph_builder.add_edge("check_citations", END)
    return graph_builder.compile()


def run_query(
    graph, query: str, history: list[BaseMessage]
) -> tuple[str, str, list[BaseMessage]]:
    result = graph.invoke(
        {"messages": [*history, HumanMessage(content=query)]},
        config={"recursion_limit": 16},
    )
    turn = current_turn(result["messages"])
    compact_history = [
        message
        for message in result["messages"]
        if isinstance(message, HumanMessage)
        or (isinstance(message, AIMessage) and not message.tool_calls)
    ]
    return (
        message_text(turn[-1]),
        result["citation_check"],
        compact_history[-8:],
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ask questions about the indexed MBD and Simulink PDFs."
    )
    parser.add_argument(
        "--query",
        help="Ask one question and exit; omit this option for interactive mode.",
    )
    args = parser.parse_args()

    vector_store = open_vector_store()
    graph = build_agent(vector_store)
    if args.query:
        answer, status, _ = run_query(graph, args.query, [])
        print(answer)
        print(f"\n[{status}]")
        return

    history: list[BaseMessage] = []
    print("MBD 문서 도우미입니다. 종료하려면 exit 또는 quit을 입력하세요.")
    while True:
        try:
            query = input("\n질문> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if query.casefold() in {"exit", "quit"}:
            return
        if not query:
            continue

        answer, status, history = run_query(graph, query, history)
        print(f"\n{answer}\n\n[{status}]")


if __name__ == "__main__":
    main()
