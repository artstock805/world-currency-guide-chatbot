import { judgeAll, type JudgeResult } from "./judge";

export interface ChatMsg {
  role: "system" | "user" | "assistant";
  content: string;
}

export type onToken = (text: string) => void;

export async function chatStream(
  messages: ChatMsg[],
  onToken: onToken,
  model = "qwen3.5:2b",
  signal?: AbortSignal,
): Promise<string> {
  const res = await fetch("http://localhost:11434/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model,
      messages,
      stream: true,
      think: false,
      options: { temperature: 0, num_predict: 450 },
    }),
    signal,
  });
  if (!res.ok) {
    throw Object.assign(new Error(`ollama ${res.status}`), { status: res.status });
  }
  const reader = res.body!.getReader();
  const decoder = new TextDecoder();
  let full = "";
  let buf = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    const lines = buf.split("\n");
    buf = lines.pop() ?? "";
    for (const line of lines) {
      const s = line.trim();
      if (!s) continue;
      try {
        const j = JSON.parse(s);
        const piece: string = j.message?.content ?? "";
        if (piece) {
          full += piece;
          onToken(piece);
        }
      } catch {
      }
    }
  }
  return full;
}

export async function judgeWithOllama(
  question: string,
  sources: string,
  answer: string,
  model = "qwen3.5:2b",
): Promise<JudgeResult> {
  const call = async (prompt: string): Promise<string> => {
    const res = await fetch("http://localhost:11434/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model,
        messages: [{ role: "user", content: prompt }],
        stream: false,
        think: false,
        format: "json",
        options: { temperature: 0 },
      }),
    });
    if (!res.ok) {
      throw Object.assign(new Error(`ollama judge ${res.status}`), { status: res.status });
    }
    const j = await res.json();
    return j.message?.content ?? "";
  };
  return judgeAll(question, sources, answer, call);
}

export async function pingOllama(): Promise<boolean> {
  try {
    const res = await fetch("http://localhost:11434/api/tags", { method: "GET" });
    return res.ok;
  } catch {
    return false;
  }
}