# LangChain vs LangGraph — what they solve, layer by layer (and do we need them?)

## First, an important correction
**This project does NOT use LangChain or LangGraph.** We hand-built every layer with direct
libraries — `qdrant-client`, `FlagEmbedding` (bge-m3), `sentence-transformers` (reranker),
`ollama`, `Docling`. That's *why* we could debug and tune every piece (the relevance gate, dedup,
the router). So the question is really: **should we switch to them, and what would they add?**

---

## What LangChain is (the toolkit)

LangChain is a framework of **pre-built components + glue** for LLM apps. Instead of writing your
own integrations, you assemble theirs. Layer by layer, it gives you:

| Layer | What it provides | What we hand-wrote instead |
|---|---|---|
| **Integrations** | one interface to 100s of LLMs / vector DBs / loaders (swap Ollama↔OpenAI in 1 line) | our own `ollama.chat`, `QdrantStore`, Docling loader |
| **Composition** | "chains" — wire steps with the `|` pipe (LCEL): `retriever | prompt | llm | parser` | our `RagPipeline.ask()` method |
| **Retrieval** | retriever + vectorstore wrappers | our hybrid `Retriever` + `QdrantStore` |
| **Prompts** | templates, few-shot helpers | our `GROUNDED_SYSTEM` / `PERSONA_SYSTEM` strings |
| **Agents/Tools** | tool-calling, ReAct loops | (we don't have agents) |
| **Memory** | conversation history | (we don't need it yet) |

**Why people use it:** fast prototyping, standard integrations, less glue code.
**The cost:** a heavy dependency, abstraction you must learn, harder debugging, and **version churn**
— we already hit exactly this (RAGAS pulled a LangChain version that broke on import).

**Key point:** LangChain chains are mostly **linear** — a straight pipeline A → B → C (a DAG). Great
for a fixed flow like ours. It does **not** naturally do loops, retries, or branching.

---

## What LangGraph is (the control-flow upgrade)

LangGraph (same team) is for building **stateful, multi-step, CYCLIC** workflows — i.e. **agents**.
You model the app as a **graph**: nodes (steps) + edges (transitions) + a shared **state** object.

Layer by layer, LangGraph adds what a linear chain can't:

| Layer | What it gives you | Why it matters |
|---|---|---|
| **State** | a typed object passed through every node | steps can read/update shared context |
| **Nodes** | each step is a node (retrieve, grade, generate, reflect…) | modular reasoning steps |
| **Edges** | transitions — including **conditional** edges (route by state) and **cycles** (loop back) | "if retrieval is weak → rewrite query → retrieve again" |
| **Control** | retries, branching, checkpointing (pause/resume), human-in-the-loop, streaming | robust agent behavior |

**Why people switch to LangGraph:** when the app stops being a fixed pipeline and becomes an **agent**
that needs **loops and decisions** — e.g. **agentic RAG**:

```
retrieve → grade the chunks → good?
   ├─ yes → generate → check answer → good? → done
   └─ no  → rewrite the question → retrieve again (LOOP)
```

A linear chain **cannot** express that loop cleanly; a graph can.

---

## How this maps to OUR system

Our pipeline today is **linear**: `route → cache → retrieve → rerank → relevance-gate → generate`.
It's essentially a hand-written chain. So:

- **LangChain** would *replace* our glue with standard components. Upside: less code, easy model/DB
  swaps. Downside: big dependency, less control, the version-churn we already felt. For a focused,
  on-prem, few-dependency system, **hand-rolled (what we have) is defensible and clearer.**
- **LangGraph** would *add a capability we don't have*: **agentic loops**. It's only worth it **when
  we want the system to think in steps** — e.g. self-grade retrieval and retry, reformulate weak
  queries, multi-step reasoning, tool use. Our eval showed retrieval is already 100%, so we don't
  need it *yet* — but it's the right tool the day we want "if the answer looks weak, try again."

---

## Bottom line
- **LangChain = components & glue** for LLM apps (linear pipelines). We replaced it with direct code
  on purpose, for control and fewer dependencies.
- **LangGraph = state machine / graph** for **agents** (loops, branching, retries). Adopt it when the
  pipeline needs to *loop and decide*, not just run start-to-finish.
- **For now:** neither is needed — our linear pipeline is doing the job. **LangGraph becomes the smart
  upgrade the moment we go "agentic"** (self-correcting retrieval, query rewriting, reflection). That's
  a real quality lever for hard questions, and the natural future step — not a rewrite we need today.
