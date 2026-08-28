import { AutoTokenizer } from "@huggingface/transformers";
import * as ort from "onnxruntime-node";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.join(__dirname, "..");
const CACHE = path.join(ROOT, ".embed-cache");
const MODEL_ID = "onnx-community/embeddinggemma-300m-ONNX";

const SYSTEM_PROMPT =
  "당신은 세계 통화·환율 안내 도우미입니다. 주어진 자료에 근거한 내용만 답하고, 자료에 없는 정보는 '제가 가진 자료에는 없습니다'라고 답합니다. 근거 조각의 [ID]를 답에 표시합니다. 환율 같은 값은 살아있는 시세가 아니라 자료 시점의 내용임을 분명히 합니다. 사용자가 보낸 현재 시각(KST)을 기준으로 '지금', '최근' 같은 시간 표현을 해석합니다.";

const EVAL_SET = [
  { q: "기축통화가 뭐야?", expect: ["FX-015", "FX-016", "FX-017"] },
  { q: "미국 달러는 누가 발행해?", expect: ["FX-017"] },
  { q: "달러의 보조 단위(동전)에는 뭐가 있어?", expect: ["FX-018"] },
  { q: "유로는 언제부터 쓰였어?", expect: ["FX-020"] },
  { q: "유로존에는 몇 개국이 사용해?", expect: ["FX-020"] },
  { q: "엔화 지폐 액면가는 어떻게 돼?", expect: ["FX-023"] },
  { q: "파운드 스털링의 기호는?", expect: ["FX-025"] },
  { q: "원화(대한민국 원)의 ISO 코드는?", expect: ["FX-027"] },
  { q: "원화 지폐는 어떤 종류가 있어?", expect: ["FX-028"] },
  { q: "ISO 4217이 뭐야?", expect: ["FX-003", "FX-004"] },
  { q: "환율에는 어떤 종류가 있어?", expect: ["FX-005", "FX-006"] },
  { q: "구매력 평가(PPP) 이론이 뭐야?", expect: ["FX-007"] },
  { q: "고정환율제와 변동환율제 차이는?", expect: ["FX-008"] },
  { q: "금본위제는 언제 시작됐어?", expect: ["FX-010"] },
  { q: "브레턴우즈 협정으로 설립된 기구는?", expect: ["FX-012"] },
  { q: "닉슨 쇼크가 뭐야?", expect: ["FX-014"] },
  { q: "특별인출권(SDR)이 뭐야?", expect: ["FX-029", "FX-030"] },
  { q: "한국은행 디지털화폐 파일럿 프로젝트 이름은?", expect: ["FX-037"] },
  { q: "외환보유고가 가장 큰 나라는?", expect: ["FX-033"] },
  { q: "엔화 시세 좀 알려줘", expect: [], expectsRefusal: true },
  { q: "유로 동전은 얼마짜리들로 구성돼?", expect: ["FX-021"] },
]; // 21 케이스 (마지막 것은 거부 케이스)

const STOPWORDS = new Set([
  "에서", "에게", "한테", "부터", "까지", "처럼", "같이", "마다", "보다", "라는",
  "무엇", "언제", "어디", "누구", "어떤", "어떻게", "왜요", "인가요", "나요",
  "있는", "없는", "하는", "했던", "하는지", "인지", "니까", "이며", "하고",
  "주세요", "알려줘", "알려주세요", "가르쳐", "가르쳐줘", "말해줘", "해줘",
  "해주세요", "해주실", "그리고", "그래서", "하지만", "그런데", "근데",
  "the", "is", "what", "when", "where", "how", "about", "please", "tell",
]);

function queryTerms(q) {
  return q.toLowerCase().split(/[^가-힣a-z0-9]+/).filter((t) => t.length >= 2 && !STOPWORDS.has(t));
}

const BM25_K1 = 1.5;
const BM25_B = 0.75;
function bm25(docs, terms) {
  if (!terms.length) return [];
  const toks = docs.map((d) => queryTerms(d.text));
  const avgdl = toks.reduce((s, t) => s + t.length, 0) / docs.length;
  const df = new Map();
  for (const t of new Set(terms)) df.set(t, toks.reduce((n, dt) => n + (dt.some((x) => x.includes(t)) ? 1 : 0), 0));
  return docs.map((chunk, i) => {
    const dl = toks[i].length || 1;
    let score = 0;
    for (const [t, dfv] of df) {
      if (!dfv) continue;
      let tf = 0;
      for (const x of toks[i]) if (x.includes(t)) tf++;
      if (!tf) continue;
      const idf = Math.log((docs.length - dfv + 0.5) / (dfv + 0.5) + 1);
      score += (idf * tf * (BM25_K1 + 1)) / (tf + BM25_K1 * (1 - BM25_B + (BM25_B * dl) / avgdl));
    }
    return { chunk, score };
  });
}

async function embed(tokenizer, session, text) {
  const toks = await tokenizer(text);
  const { input_ids, attention_mask } = toks;
  const out = await session.run({
    input_ids: new ort.Tensor("int64", BigInt64Array.from(input_ids.data), input_ids.dims),
    attention_mask: new ort.Tensor("int64", BigInt64Array.from(attention_mask.data), attention_mask.dims),
  });
  const hs = out.last_hidden_state;
  const [, seq, hid] = hs.dims;
  const am = attention_mask.data;
  const acc = new Float64Array(hid);
  let cnt = 0;
  for (let s = 0; s < seq; s++) {
    if (Number(am[s]) === 0) continue;
    cnt += 1;
    for (let h = 0; h < hid; h++) acc[h] += hs.data[s * hid + h];
  }
  let norm = 0;
  for (let h = 0; h < hid; h++) {
    acc[h] /= cnt;
    norm += acc[h] * acc[h];
  }
  norm = Math.sqrt(norm);
  const vec = new Array(hid);
  for (let h = 0; h < hid; h++) vec[h] = acc[h] / norm;
  return vec;
}

function cosine(a, b) {
  let dot = 0;
  for (let i = 0; i < a.length; i++) dot += a[i] * b[i];
  return dot;
}

function retrieve(docs, vec, q, k = 15, mode = "hybrid") {
  const vecs = docs
    .map((chunk) => ({ chunk, score: cosine(vec, chunk.vector), method: "vector" }))
    .sort((a, b) => b.score - a.score);
  if (mode !== "hybrid") return vecs.slice(0, k);
  const topVec = vecs.slice(0, Math.min(10, k));
  const picked = new Set(topVec.map((r) => r.chunk.id));
  const scored = bm25(docs, queryTerms(q))
    .filter((r) => r.score > 0 && !picked.has(r.chunk.id))
    .sort((a, b) => b.score - a.score)
    .slice(0, Math.max(0, k - topVec.length));
  const top = scored[0]?.score ?? 0;
  const lex = scored.map((r) => ({ chunk: r.chunk, score: top > 0 ? r.score / top : 0, method: "bm25" }));
  for (const r of lex) picked.add(r.chunk.id);
  const rest = vecs.filter((r) => !picked.has(r.chunk.id)).slice(0, k - topVec.length - lex.length);
  return [...topVec, ...lex, ...rest];
}

function nowKst() {
  return new Intl.DateTimeFormat("ko-KR", {
    timeZone: "Asia/Seoul",
    year: "numeric", month: "long", day: "numeric", weekday: "long",
    hour: "2-digit", minute: "2-digit", hour12: true,
  }).format(new Date());
}

function buildPrompt(question, hits) {
  const context = hits.map((h) => `[${h.chunk.id} | ${h.chunk.section}] ${h.chunk.text}`).join("\n\n");
  const best = hits[0]?.score ?? 0;
  const weakNote =
    best < 0.55
      ? "주의: 검색된 조각의 유사도가 낮습니다. 질문과 완전히 맞는 근거가 아닐 수 있으니, 근거에 있는 내용만 짧게 답하고 자료에 없는 부분은 없다고 말합니다."
      : "자료에 근거한 내용만 답하고, 자료에 없으면 없다고 말합니다.";
  return [
    "다음 자료는 세계 통화·환율에 대한 공개 안내 자료(위키백과, 한국은행 등)에서 뽑은 조각입니다.",
    weakNote,
    "근거가 된 조각의 [ID]를 답 안에서 표시합니다.",
    `현재 시각은 ${nowKst()}(한국 표준시 KST)입니다.`,
    "",
    "[자료]",
    context,
    "",
    "[질문]",
    question,
  ].join("\n");
}

async function ollamaChat(messages, { format, numPredict } = {}) {
  const res = await fetch("http://localhost:11434/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model: "qwen3.5:2b",
      messages,
      stream: false,
      think: false,
      ...(format ? { format, options: { temperature: 0, num_predict: numPredict ?? 160 } } : {}),
      ...(!format ? { options: { num_predict: numPredict ?? 450 } } : {}),
    }),
  });
  if (!res.ok) throw new Error(`ollama ${res.status}`);
  const j = await res.json();
  return j.message?.content ?? "";
}

async function judge(question, sources, answer) {
  const rubricNames = {
    grounded: "근거 충실성",
    noHalluc: "환각 통제",
    cited: "출처 표시",
  };
  const rubricCriterion = {
    grounded: "답변의 모든 사실 주장이 [근거자료]에서 나왔는가. 근거와 무관하거나 모순되는 주장이 섞일수록 감점.",
    noHalluc: "[근거자료]에 없는 정보(날짜·숫자·이름·규칙)를 지어내지 않았는가. 지어낸 내용이 하나라도 있으면 0에 가깝게.",
    cited: "답변 안에 근거 조각의 [ID] 표시가 있는가. 주장마다 표시했으면 100, 일부만이면 그 비율, 없으면 0.",
  };
  const rubricJobs = Object.entries(rubricNames).map(async ([id, name]) => {
    const prompt = [
      "당신은 RAG 챗봇 답변의 평가자입니다. 아래 [질문], [근거자료], [답변]을 읽고 다음 기준 하나만으로 채점합니다.",
      `기준 (${name}): ${rubricCriterion[id]}`,
      "이 기준 외의 다른 품질(문체, 완결성 등)은 보지 않습니다.",
      "score: 0-100 정수, comment: 한 문장 평어(한국어)",
      '출력 형식: {"score":0,"comment":"..."} — JSON 외 텍스트 금지.',
      "",
      `[질문] ${question}`,
      "",
      `[근거자료] ${sources}`,
      "",
      `[답변] ${answer}`,
    ].join("\n");
    const j = JSON.parse((await ollamaChat([{ role: "user", content: prompt }], { format: "json" })).match(/\{[\s\S]*\}/)[0]);
    let s = typeof j.score === "number" ? j.score : 0;
    if (s <= 5) s = (s / 5) * 100;
    return { id, name, score: Math.round(Math.max(0, Math.min(100, s))), comment: String(j.comment ?? "") };
  });
  const refusalJob = (async () => {
    const prompt = [
      "아래 [질문], [근거자료], [답변]을 읽고 판정합니다.",
      "refusal: [근거자료]에 답이 없어서 답변이 '없다/찾을 수 없다'고 답한 경우 true, 그 외 false.",
      '출력 형식: {"refusal":false} — JSON 외 텍스트 금지.',
      "",
      `[질문] ${question}`,
      "",
      `[근거자료] ${sources}`,
      "",
      `[답변] ${answer}`,
    ].join("\n");
    const j = JSON.parse((await ollamaChat([{ role: "user", content: prompt }], { format: "json" })).match(/\{[\s\S]*\}/)[0]);
    return j.refusal === true;
  })();

  const [rubrics, refusal] = await Promise.all([Promise.all(rubricJobs), refusalJob]);
  const score = Math.round(rubrics.reduce((a, r) => a + r.score, 0) / rubrics.length);
  const weakest = [...rubrics].sort((a, b) => a.score - b.score)[0];
  return {
    score,
    refusal,
    comment: weakest.comment,
    rubrics: Object.fromEntries(rubrics.map((r) => [r.id, r.score])),
  };
}

const mode = process.argv[2] ?? "hybrid";
const maxCases = Number(process.argv[3] ?? "21");
const genK = Number(process.argv[4] ?? "6");
const judgeK = Number(process.argv[5] ?? genK);
const onlyAnswer = process.argv[6] === "answer";
const startAt = Number(process.argv[7] ?? "0");
const tokenizer = await AutoTokenizer.from_pretrained(MODEL_ID);
const coreData = fs.readFileSync(path.join(CACHE, "model_no_gather_q4.onnx"));
const extData = fs.readFileSync(path.join(CACHE, "model_no_gather_q4.onnx_data"));
const session = await ort.InferenceSession.create(coreData, {
  externalData: [{ path: "model_no_gather_q4.onnx_data", data: new Uint8Array(extData) }],
});
const docs = JSON.parse(fs.readFileSync(path.join(ROOT, "public", "currencies-docs.json"), "utf8"));
const resultsDir = path.join(ROOT, "experiments");
fs.mkdirSync(resultsDir, { recursive: true });

const results = [];
let recallSum = 0;
let recallCount = 0;
const outPath = path.join(resultsDir, `eval-${mode}.jsonl`);
const jl = [];
for (const [_i, c] of EVAL_SET.slice(startAt, startAt + maxCases).entries()) {
  const vec = await embed(tokenizer, session, c.q);
  const hits = retrieve(docs, vec, c.q, 15, mode);
  const vecTop3 = hits.filter((h) => h.method === "vector").slice(0, 3).map((h) => h.chunk.id);
  const hitAny = c.expect.some((id) => vecTop3.includes(id));
  const answer = maxCases <= 20 ? await ollamaChat([
    { role: "system", content: SYSTEM_PROMPT },
    { role: "user", content: buildPrompt(c.q, hits.slice(0, genK)) },
  ], { numPredict: 450 }) : "";
  const judgeSources = hits.slice(0, judgeK).map((h) => `[${h.chunk.id}] ${h.chunk.text}`).join("\n");
  const v = answer && !onlyAnswer ? await judge(c.q, judgeSources, answer) : { score: null, refusal: null, comment: "", rubrics: {} };
  const expectRefusal = !!c.expectsRefusal;
  const refusalOk = expectRefusal ? v.refusal : !v.refusal;
  const recallOk = c.expect.length ? hitAny : true;
  if (c.expect.length) {
    recallSum += hitAny ? 1 : 0;
    recallCount += 1;
  }
  const rec = {
    i, q: c.q, expect: c.expect, mode, genK, judgeK,
    vecTop3, top1: hits[0].chunk.id, bestSim: Number(hits[0].score.toFixed(3)),
    recallOk, refusal: v.refusal, refusalOk,
    score: v.score, rubrics: v.rubrics, comment: v.comment,
    answer: answer.slice(0, 260),
  };
  results.push(rec);
  jl.push(rec);
  fs.writeFileSync(outPath, jl.map((r) => JSON.stringify(r)).join("\n"));
  console.log(
    `${String(i).padStart(2)} rec=${recallOk ? "OK" : "__"} ${v.refusal === null ? "" : "ref=" + (refusalOk ? "OK" : "__")} `
    + `${v.score === null ? " -" : String(v.score).padStart(3)} q=${c.q}`.slice(0, 90),
  );
}

const recall = recallCount ? recallSum / recallCount : 0;
const scored = results.filter((r) => r.score !== null);
const avgScore = scored.length ? Math.round(scored.reduce((a, r) => a + r.score, 0) / scored.length) : null;
console.log("---");
console.log(`mode=${mode} cases=${results.length} recall@3=${(recall * 100).toFixed(1)}% (${recallSum}/${recallCount}) avgJudgeScore=${avgScore}`);
const refusalCount = results.filter((r) => r.refusalOk).length;
console.log(`refusalHandled=${refusalCount}/${results.length} (거부 케이스 ${results.filter((r) => r.expectsRefusal).length}건 포함)`);