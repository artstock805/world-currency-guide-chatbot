import { judgeAll, type JudgeResult } from "./judge";

export type { JudgeResult };
export interface GeminiMsg {
  role: "user" | "model";
  text: string;
}

export async function geminiStream(
  msgs: GeminiMsg[],
  apiKey: string,
  onToken: (t: string) => void,
  signal?: AbortSignal,
  model = "gemini-3.5-flash",
): Promise<string> {
  const url =
    `https://generativelanguage.googleapis.com/v1beta/models/${model}:streamGenerateContent?alt=sse&key=${apiKey}`;
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      contents: msgs.map((m) => ({
        role: m.role === "user" ? "user" : "model",
        parts: [{ text: m.text }],
      })),
    }),
    signal,
  });
  if (!res.ok) throw Object.assign(new Error(`gemini ${res.status}`), { status: res.status });
  const reader = res.body!.getReader();
  const dec = new TextDecoder();
  let full = "";
  let buf = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    const lines = buf.split("\n");
    buf = lines.pop() ?? "";
    for (const line of lines) {
      if (!line.startsWith("data: ")) continue;
      const payload = line.slice(6).trim();
      if (!payload || payload === "[DONE]") continue;
      try {
        const j = JSON.parse(payload);
        const parts = j.candidates?.[0]?.content?.parts ?? [];
        for (const p of parts) {
          if (typeof p.text === "string" && p.text && !p.thoughtSignature) {
            full += p.text;
            onToken(p.text);
          }
        }
      } catch { /* 완전하지 않은 SSE 라인 */ }
    }
  }
  return full;
}

export async function judgeTurn(
  question: string,
  sources: string,
  answer: string,
  apiKey: string,
  model = "gemini-3.5-flash",
): Promise<JudgeResult> {
  const call = async (prompt: string): Promise<string> => {
    const url = `https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent?key=${apiKey}`;
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ contents: [{ parts: [{ text: prompt }] }] }),
    });
    if (!res.ok) throw new Error(`judge ${res.status}`);
    const j = await res.json();
    return j.candidates?.[0]?.content?.parts?.[0]?.text ?? "";
  };
  return judgeAll(question, sources, answer, call);
}