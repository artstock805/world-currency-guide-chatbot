# 세계통화 안내 챗봇 (World Currency Guide Chatbot)

금융·세계통화 분야를 안내하는 페이지 + RAG 챗봇. 주요 통화(달러·유로·엔·파운드·원), 환율 제도, 기축통화의 역사, 외환보유고·디지털 화폐에 대한 질문을 공개 자료 근거로 답합니다. 서버 없이 브라우저가 로컬 ollama와 직접 통신합니다.

## 실행 (로컬 개발)

```bash
npm install
npm run dev
```

## 사용자 설정 (로컬 엔진)

1. [ollama 설치](https://ollama.com) 후 모델 받기: `ollama pull qwen3.5:2b`
2. CORS 허용 (github.io에서 열 때):
   - Windows: 시스템 환경 변수에 `OLLAMA_ORIGINS=https://*.github.io` 추가 후 Ollama 재시작
   - macOS: `launchctl setenv OLLAMA_ORIGINS "https://*.github.io"` 후 앱 재시작
   - Linux: systemd 서비스 Environment에 추가 후 재시작
3. 페이지 접속 → 첫 질문 시 임베딩 모델(embeddinggemma-300m, ~200MB) 다운로드 후 브라우저 캐시

## Gemini 엔진 (선택)

- 상단 라디오에서 "Gemini API" 선택 → API 키 입력 (브라우저 localStorage에만 저장)
- LLM-as-a-Judge 자동 평가도 이 키로 동작 (근거 충실성·환각 통제·출처 표시 루브릭 평균)

## 배포 (GitHub Pages)

- 저장소: https://github.com/artstock805/world-currency-guide-chatbot
- 배포 주소: https://artstock805.github.io/world-currency-guide-chatbot/
- `main` 브랜치 push 시 `.github/workflows/deploy.yml`이 자동으로 빌드·배포합니다 (Actions 소스 사용).
- 로컬 개발 시 배포 환경과 동일하게 확인하려면 `npm run preview` 후 접속.

## 구조

- `public/currencies-docs.json` — 세계통화 공개 자료 청크·벡터 (37청크, embeddinggemma 768차원)
- `data-src/currencies-chunks.json` — 임베딩 전 청크 소스 (id·text·url·section)
- `scripts/embed-offline.mjs` — 소스 청크를 오프라인 임베딩해 `public/*-docs.json` 생성
- `scripts/retrieval-check.mjs` — 검색 품질 스팟 체크 (쿼리 → 기대 청크 상위 등장 확인)
- `scripts/eval-run.mjs` — 평가 세트 실행 (검색 재현률 + 답변·판정 자가평가, 실험 결과: `experiments/README-EVALUATION.md`)
- `PRD.md` — 제품 요구사항·아키텍처·평가 결과
- `src/rag.ts` — 질문 임베딩·코사인+BM25 하이브리드 검색·프롬프트 조립
- `src/ollama.ts` — 로컬 스트리밍 클라이언트 + 자기평가 judge
- `src/judge.ts` — LLM-as-a-Judge 루브릭 병렬 채점
- `src/gemini.ts` — Gemini 스트리밍 + judge
- `src/App.tsx` — 소개 화면 + 챗봇 UI (파이프라인 단계·출처 칩·판정 배지)