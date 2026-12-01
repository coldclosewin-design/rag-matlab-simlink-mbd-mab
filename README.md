# MBD 문서 RAG Agent

`input` 폴더의 Simulink/MBD PDF를 대상으로 하는 로컬 Chroma + LangGraph 질의응답 예제입니다. PDF 색인은 [`build_vector_db.py`](build_vector_db.py)로 만들고, [`mbd_agent.py`](mbd_agent.py)가 질문별 검색, 답변 생성, 인용 검사를 수행합니다.

## 실행

프로젝트 루트에서 PowerShell을 열고 먼저 벡터 DB를 한 번 만듭니다.

> 공개 저장소에는 원본 PDF와 생성된 Chroma DB를 포함하지 않습니다. 색인을 만들려면 권한이 있는 PDF를 `workspace_matlab\input` 폴더에 직접 준비하세요. DB는 아래 빌드 명령으로 로컬에 생성됩니다.

```powershell
.\venv\Scripts\python.exe workspace_matlab\build_vector_db.py
```

`.env`에 `OPENAI_API_KEY`가 있어야 합니다. 문서 임베딩과 질문 임베딩, 답변 생성 요청은 OpenAI API로 전송됩니다. 생성된 DB는 `workspace_matlab\chroma_db_mbd`에 저장되며 Git에는 포함되지 않습니다.

대화형으로 질문합니다.

```powershell
.\venv\Scripts\python.exe workspace_matlab\mbd_agent.py
```

한 번만 질문할 수도 있습니다.

```powershell
.\venv\Scripts\python.exe workspace_matlab\mbd_agent.py --query "Simulink code generation 모델링 지침을 요약해 줘"
```

종료는 `exit` 또는 `quit`입니다. 대화 중에는 최근 네 번의 질문·답변만 문맥으로 유지합니다. 기본 대화 모델은 과정 예제와 같은 `gpt-6-luna`이며, 필요하면 `.env`의 `MBD_CHAT_MODEL`로 바꿀 수 있습니다.

## 검색과 근거 확인

- Agent가 질문을 보고 `CG`, `HI`, `MAB`, `Simulink`, `Simulink Variants` 중 명확한 도메인을 선택해 필터링하거나, 불확실하면 전체 문서를 검색합니다.
- 검색 결과가 관련도 기준(`0.35`)보다 낮으면 답변 근거로 넘기지 않고 자료에 근거한 답변을 보류합니다. 이 값은 초기 기준입니다. 현재 시험 질문의 점수와 문서·질문 표현에 따라 조정이 필요할 수 있습니다.
- 답변의 `[출처: 파일명.pdf, p. 쪽수]`가 실제 검색된 파일·쪽수 조합과 일치하는지 코드가 검사합니다. 출처 일치는 문장 해석이나 숫자의 정확성까지 보증하지 않으므로, 중요한 내용은 PDF 원문에서 확인하세요.
- 색인은 PDF 텍스트 추출 기반입니다. 현재 75쪽에서 텍스트를 추출하지 못했으며, 이미지·도표·스캔 자료는 검색되지 않을 수 있습니다.

## 확인

API를 호출하지 않는 단위 테스트:

```powershell
.\venv\Scripts\python.exe -m unittest workspace_matlab.test_mbd_agent
```

검색 품질 평가(임베딩 벡터 검색과 로컬 BM25 비교):

```powershell
.\venv\Scripts\python.exe workspace_matlab\evaluate_rag.py
```

위 명령은 같은 청크를 대상으로 임베딩 벡터 검색과 API를 쓰지 않는 로컬 BM25 검색을 비교하고, 기준 파일·쪽수 검색 여부를 검사합니다. 벡터 검색 쿼리 임베딩에는 OpenAI 임베딩 API를 사용합니다. 대표 질문에 실제 답변 생성, 도메인 선택, 인용 검증까지 하려면 추가 API 사용이 발생하는 다음 명령을 실행합니다.

```powershell
.\venv\Scripts\python.exe workspace_matlab\evaluate_rag.py --agent-smoke
```
