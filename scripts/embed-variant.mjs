import { AutoTokenizer } from "@huggingface/transformers";
import * as ort from "onnxruntime-node";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const MODEL_ID = "onnx-community/embeddinggemma-300m-ONNX";
const HF = `https://huggingface.co/${MODEL_ID}/resolve/main/onnx`;
const CACHE = path.join(__dirname, "..", ".embed-cache");
fs.mkdirSync(CACHE, { recursive: true });

async function fetchCached(name) {
  const p = path.join(CACHE, name);
  if (fs.existsSync(p)) return fs.readFileSync(p);
  const res = await fetch(`${HF}/${name}`);
  if (!res.ok) throw new Error(`download failed ${name}: ${res.status}`);
  const buf = Buffer.from(await res.arrayBuffer());
  fs.writeFileSync(p, new Uint8Array(buf));
  return buf;
}

async function embedWith(tok, session, text, variant) {
  const toks = await tok(text);
  const { input_ids, attention_mask } = toks;
  const out = await session.run({
    input_ids: new ort.Tensor("int64", BigInt64Array.from(input_ids.data), input_ids.dims),
    attention_mask: new ort.Tensor("int64", BigInt64Array.from(attention_mask.data), attention_mask.dims),
  });
  const hs = out.last_hidden_state;
  const [, seq, hid] = hs.dims;
  const ids = Array.from(input_ids.data).map(Number);
  const am = attention_mask.data;
  const acc = new Float64Array(hid);
  let cnt = 0;
  for (let s = 0; s < seq; s++) {
    if (Number(am[s]) === 0) continue;
    if (variant === "noSpecial" && (ids[s] === 1 || ids[s] === 2)) continue;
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

const tokenizer = await AutoTokenizer.from_pretrained(MODEL_ID);
const coreData = await fetchCached("model_no_gather_q4.onnx");
const extData = await fetchCached("model_no_gather_q4.onnx_data");
const session = await ort.InferenceSession.create(coreData, {
  externalData: [{ path: "model_no_gather_q4.onnx_data", data: new Uint8Array(extData) }],
});
const docs = JSON.parse(fs.readFileSync(path.join(__dirname, "..", "public", "moducon-docs.json"), "utf8"));

const probe = docs.slice(0, 6);
for (const variant of ["maskAll", "noSpecial"]) {
  let sum = 0;
  let min = 1;
  for (const d of probe) {
    const v = await embedWith(tokenizer, session, d.text, variant);
    const c = cosine(v, d.vector);
    sum += c;
    min = Math.min(min, c);
  }
  console.log(`${variant}: avg=${(sum / probe.length).toFixed(6)} min=${min.toFixed(6)}`);
}