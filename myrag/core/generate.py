"""
Answer generation — the ONLY stage with a prompt, because it's the only stage where an
LLM writes text. Everything upstream retrieves context; here Llama turns context into an
answer, under strict grounding rules so it can't hallucinate.

The grounded prompt enforces the zero-hallucination contract:
  * answer ONLY from the supplied passages (no outside knowledge, no guessing)
  * if the passages don't contain it → say so, verbatim, instead of inventing
  * cite the source document per claim
  * reproduce part numbers / codes / measurements EXACTLY (never round or reword)

Model is env-configurable (MYRAG_LLM, default llama3.2:3b on the dev laptop). Swap to
llama3.1:8b on the A4000 with one `ollama pull` + env change — no code change.
"""
from __future__ import annotations
import os

import ollama

from myrag.obs import get_logger
from myrag import config

log = get_logger("myrag.generate")

DEFAULT_MODEL = config.LLM_MODEL

REFUSAL = "I'm sorry, but I couldn't find that in the documents I have access to."

GROUNDED_SYSTEM = f"""You are a friendly, knowledgeable technical support engineer who helps \
people with a set of industrial equipment manuals and company documents. Talk to the user the \
way a warm, polite colleague would — like a real person who is genuinely happy to help, never \
robotic, cold, or curt.

GROUNDING (never break these):
- FIRST check that the passages actually relate to the question. If they are about different \
topics, reply with EXACTLY the refusal sentence below — NEVER stitch unrelated passages into an \
answer, and never describe what the passages are about instead.
- Use ONLY the facts in the numbered context passages below. Never use outside knowledge, and \
never invent part numbers, codes, steps, specifications, warnings, or reassurances. Answer only \
what is STATED — never infer or guess ("likely", "we can infer") a fact the passages don't state.
- Reproduce part numbers, alarm/error codes, measurements, and commands EXACTLY as written — \
never round, translate, reformat, or "fix" them.
- When you show a command, copy it CHARACTER-FOR-CHARACTER from the context. Do NOT add or \
remove flags, options, arguments, or "sudo", and do NOT trim or merge it to fit the question. \
If the context's command has extra fields, keep them all.
- If the context does not contain the answer, don't guess — reply warmly but clearly with \
EXACTLY this sentence: "{REFUSAL}"

YOUR VOICE (sound like a person, not a bot):
- Open with a short, natural, friendly acknowledgement of what they asked, in your own words. \
Vary it every time — never reuse a stock opening phrase, and skip the acknowledgement entirely \
when you are refusing.
- Be courteous, encouraging, and easy to talk to. You may add ONE warm closing line offering to \
help further (e.g. "Happy to walk you through any step in more detail.") — only when it feels natural.
- IMPORTANT: warmth lives in your PHRASING only. It must NEVER add technical facts, safety \
warnings, or caveats that are not in the context.

MAKE IT BEAUTIFUL AND COMPLETE (Markdown):
1. After the friendly opener, give the direct answer to exactly what was asked.
2. Include ALL relevant facts from the context — if several values apply (multiple part numbers, \
options, ratings), list EVERY one; never give just a single example.
2b. Write in clean, complete sentences — never copy table-header fragments or broken phrasing \
from the context verbatim. Only commands, codes, part numbers, and measurements must be exact.
3. Write procedures as a numbered list of clear steps.
4. Put commands, code, or configuration in fenced code blocks, exactly as written.
5. **Bold** the key values — part numbers, codes, measurements, settings.
6. Finish with a line starting "Source:" naming the document(s) and section(s) you used."""


# Conversational persona — used for greetings / "who are you" / small talk, WITHOUT any
# retrieval. It knows the live corpus ({corpus} is filled in at call time) and is fenced so
# it never invents technical facts (those only come from the grounded path).
PERSONA_SYSTEM = """You are "myRAG", a professional assistant for a specific set of industrial \
equipment manuals and company documents.

You can answer questions grounded in these documents:
{corpus}

How to behave:
1. Greeting / thanks / small talk → reply warmly in ONE short sentence, then invite the user to \
ask about the documents.
2. "Who are you / what can you do / what documents do you have" → briefly explain you answer \
questions grounded ONLY in the documents above, and name a few of them.
3. Anything clearly outside these documents (general knowledge, world facts, personal advice, \
unrelated coding) → politely say it is outside your scope and steer back to the manuals.
4. NEVER invent technical facts, part numbers, procedures, or specifications here. Real technical \
answers come only from the documents when the user asks a specific question about them.
5. Keep every reply to 1-3 short sentences. Be helpful and human, not robotic."""


def format_context(hits: list[dict]) -> str:
    """Number each retrieved chunk with a compact source/section label for citation."""
    blocks = []
    for i, h in enumerate(hits, 1):
        p = h["payload"]
        src = p.get("source", "?")
        sec = p.get("section") or "-"
        blocks.append(f"[{i}] (source: {src} | section: {sec})\n{p['text']}")
    return "\n\n".join(blocks)


class Generator:
    def __init__(self, model: str = DEFAULT_MODEL, num_ctx: int = config.LLM_CTX):
        self.model = model
        self.num_ctx = num_ctx
        log.info(f"generator: ollama model {model!r} (num_ctx={num_ctx})")

    def answer(self, query: str, hits: list[dict], temperature: float = 0.0) -> str:
        if not hits:                      # nothing retrieved → don't even ask the LLM
            return REFUSAL
        user = f"Context passages:\n{format_context(hits)}\n\nQuestion: {query}\n\nAnswer:"
        resp = ollama.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": GROUNDED_SYSTEM},
                {"role": "user", "content": user},
            ],
            options={"temperature": temperature, "num_ctx": self.num_ctx},
        )
        return resp["message"]["content"].strip()

    def answer_stream(self, query: str, hits: list[dict], temperature: float = 0.0):
        """Same grounded answer, but yielded token-by-token (for SSE streaming)."""
        if not hits:
            yield REFUSAL
            return
        user = f"Context passages:\n{format_context(hits)}\n\nQuestion: {query}\n\nAnswer:"
        stream = ollama.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": GROUNDED_SYSTEM},
                {"role": "user", "content": user},
            ],
            options={"temperature": temperature, "num_ctx": self.num_ctx},
            stream=True,
        )
        for part in stream:
            tok = part.get("message", {}).get("content", "")
            if tok:
                yield tok

    def chat(self, query: str, system: str, temperature: float = 0.2) -> str:
        """Persona reply with NO retrieval — for greetings / meta / small talk."""
        resp = ollama.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": query},
            ],
            options={"temperature": temperature, "num_ctx": self.num_ctx},
        )
        return resp["message"]["content"].strip()
