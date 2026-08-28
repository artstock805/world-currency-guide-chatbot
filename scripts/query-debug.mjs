import { AutoTokenizer } from "@huggingface/transformers";
import * as ort from "onnxruntime-node";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.join(__dirname, "..");
const MODEL_ID = "onnx-community/embeddinggemma-300m-ONNX";
const HF = `https://huggingface.co/${MODEL_ID}/resolve/main/onnx`;
const CACHE = path.join(ROOT, ".embed-cache");
const query = process.argv[2] ?? "원화가 얼마인지";

async function fetchCached(name) {
  const p = path.join(CACHE, name);
  if (fs.existsSync(p)) return fs.readFileSync(p);
  const res = await fetch(`${HF}/${name}`);
  if (!res.ok) throw new Error(`download failed ${name}: ${res.status}`);
  const buf = Buffer.from(await res.arrayBuffer());
  fs.writeFileSync(p, new Uint8Array(buf));
  return buf;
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

const tokenizer = await AutoTokenizer.from_pretrained(MODEL_ID);
const coreData = await fetchCached("model_no_gather_q4.onnx");
const extData = await fetchCached("model_no_gather_q4.onnx_data");
const session = await ort.InferenceSession.create(coreData, {
  externalData: [{ path: "model_no_gather_q4.onnx_data", data: new Uint8Array(extData) }],
});

const docs = JSON.parse(fs.readFileSync(path.join(ROOT, "public", "currencies-docs.json"), "utf8"));
const qv = await embed(tokenizer, session, query);
const vecHits = docs
  .map((chunk) => {
    let dot = 0;
    for (let i = 0; i < chunk.vector.length; i++) dot += chunk.vector[i] * qv[i];
    return { chunk, score: dot, method: "vector" };
  })
  .sort((a, b) => b.score - a.score);

const topVec = vecHits.slice(0, 10);
const best = vecHits[0].score;
console.log("best sim:", best.toFixed(3), best < 0.55 ? "(weak -> weakNote 표시됨)" : "(정상)");
console.log("top6:", topVec.slice(0, 6).map((t) => `${t.chunk.id} ${t.score.toFixed(3)} ${t.chunk.section}`).join(" | "));

const weakNote = best < 0.55
  ? "주의: 검색된 조각의 유사도가 낮습니다. 질문과 완전히 맞는 근거가 아닐 수 있으니, 근거에 있는 내용만 짧게 답하고 자료에 없는 부분은 없다고 말합니다."
  : "자료에 근거한 내용만 답하고, 자료에 없으면 없다고 말합니다.";

const context = topVec.map((h) => `[${h.chunk.id} | ${h.chunk.section}] ${h.chunk.text}`).join("\n\n");
const sys = "당신은 세계 통화·환율 안내 도우미입니다. 주어진 자료에 근거한 내용만 답하고, 자료에 없는 정보는 '제가 가진 자료에는 없습니다'라고 답합니다. 근거 조각의 [ID]를 답에 표시합니다. 환율 같은 값은 살아있는 시세가 아니라 자료 시점의 내용임을 분명히 합니다. 사용자가 보낸 현재 시각(KST)을 기준으로 '지금', '최근' 같은 시간 표현을 해석합니다.";

const prompt = [
  "다음 자료는 세계 통화·환율에 대한 공개 안내 자료(위키백과, 한국은행 등)에서 뽑은 조각입니다.",
  weakNote,
  "근거가 된 조각의 [ID]를 답 안에서 표시합니다.",
  "[자료]",
  context,
  "",
  "[질문]",
  query,
].join("\n");

const res = await fetch("http://localhost:11434/api/chat", {
  method: "POST",
  headers: { "content-type": "application/json", origin: "https://example.github.io" },
  body: JSON.stringify({
    model: "qwen3.5:2b",
    messages: [
      { role: "system", content: sys },
      { role: "user", content: prompt },
    ],
    stream: false,
    think: false,
    options: { temperature: 0, num_predict: 450 },
  }),
});
const j = await res.json();
console.log("doneReason:", j.done_reason);
console.log("answer>>>", JSON.stringify(j.message.content), "<<<answer");