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

const [, , srcFile, outNameArg] = process.argv;
if (!srcFile || !outNameArg) {
  console.error("usage: node scripts/embed-offline.mjs <chunks.json> <outName>");
  console.error("  writes <outName>-docs.json into public/ and prints dim/count");
  process.exit(1);
}

const srcPath = path.join(ROOT, srcFile);
const outFile = outNameArg.replace("-docs.json", "");

const tokenizer = await AutoTokenizer.from_pretrained(MODEL_ID);
const coreData = await fetchCached("model_no_gather_q4.onnx");
const extData = await fetchCached("model_no_gather_q4.onnx_data");
const session = await ort.InferenceSession.create(coreData, {
  externalData: [{ path: "model_no_gather_q4.onnx_data", data: new Uint8Array(extData) }],
});

const chunks = JSON.parse(fs.readFileSync(srcPath, "utf8"));
const out = [];
for (const c of chunks) {
  const vector = await embed(tokenizer, session, c.text);
  out.push({ id: c.id, text: c.text, url: c.url, section: c.section, vector });
}
const target = path.join(ROOT, "public", `${outFile}-docs.json`);
fs.writeFileSync(target, JSON.stringify(out));
console.log(`wrote ${target}: chunks=${out.length} dim=${out[0].vector.length}`);