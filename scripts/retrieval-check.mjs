import { AutoTokenizer } from "@huggingface/transformers";
import * as ort from "onnxruntime-node";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.join(__dirname, "..");
const MODEL_ID = "onnx-community/embeddinggemma-300m-ONNX";
const CACHE = path.join(ROOT, ".embed-cache");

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
const coreData = fs.readFileSync(path.join(CACHE, "model_no_gather_q4.onnx"));
const extData = fs.readFileSync(path.join(CACHE, "model_no_gather_q4.onnx_data"));
const session = await ort.InferenceSession.create(coreData, {
  externalData: [{ path: "model_no_gather_q4.onnx_data", data: new Uint8Array(extData) }],
});
const docs = JSON.parse(fs.readFileSync(path.join(ROOT, "public", "currencies-docs.json"), "utf8"));

function cosine(a, b) {
  let dot = 0;
  for (let i = 0; i < a.length; i++) dot += a[i] * b[i];
  return dot;
}

const queries = [
  ["기축통화로 사용되는 통화는 무엇인가요", ["FX-015", "FX-016", "FX-017"]],
  ["환율이란 무엇인가요", ["FX-005", "FX-006"]],
  ["한국은행 디지털화폐 프로젝트 이름은 무엇인가요", ["FX-037"]],
  ["SDR이 무엇이고 언제 만들어졌나요", ["FX-029", "FX-030"]],
  ["닉슨 쇼크로 바뀐 환율 제도는", ["FX-014", "FX-008"]],
  ["엔화의 동전은 몇 종류인가요", ["FX-023"]],
  ["미국 달러를 발행하는 기관은", ["FX-017"]],
  ["유로존에는 몇 개국이 사용하나요", ["FX-020"]],
  ["외환보유고가 가장 큰 나라는", ["FX-033"]],
  ["금 본위제는 언제 끝났나요", ["FX-010", "FX-014"]],
];

for (const [q, expect] of queries) {
  const v = await embed(tokenizer, session, q);
  const ranked = docs
    .map((d) => ({ id: d.id, c: cosine(v, d.vector) }))
    .sort((a, b) => b.c - a.c)
    .slice(0, 5);
  const topPos = ranked.findIndex((r) => expect.includes(r.id));
  const hit = topPos !== -1 && topPos < 3 ? "OK " : "WEAK";
  console.log(`${hit} ${q}`);
  console.log(`      top5: ${ranked.map((r) => r.id).join(" ")} (expect ${expect.join("|")} @<=2)`);
}