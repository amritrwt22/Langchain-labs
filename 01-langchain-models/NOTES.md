# LangChain Models

> Study notes on LangChain's Models component: concepts, diagrams, and what changed in LangChain v1

---

## Contents

1. [The big picture](#1-the-big-picture)
2. [Language models: LLMs vs chat models](#2-language-models-llms-vs-chat-models)
3. [How LangChain structures models (the class tree)](#3-how-langchain-structures-models-the-class-tree)
4. [Setup: keys, `.env`, packages](#4-setup-keys-env-packages)
5. [Calling a model: `invoke()` and what comes back](#5-calling-a-model-invoke-and-what-comes-back)
6. [Model parameters: temperature and max tokens](#6-model-parameters-temperature-and-max-tokens)
7. [Closed-source chat models: OpenAI, Anthropic, Google](#7-closed-source-chat-models-openai-anthropic-google)
8. [Open-source models](#8-open-source-models)
9. [Embedding models](#9-embedding-models)
10. [Mini-app: document similarity](#10-mini-app-document-similarity)
11. [What changed in LangChain v1 (vs 0.3)](#11-what-changed-in-langchain-v1-vs-03)
12. [How this connects to RepoLens and Issue Navigator](#12-how-this-connects-to-repolens-and-issue-navigator)
13. [Revision: cheat sheet, common errors, self-quiz](#13-revision-cheat-sheet-common-errors-self-quiz)

---|---|
| 2:20 | What the Models component is |
| 6:59 | Plan of action |
| 9:02 | Language models: LLMs vs chat models |
| 16:24 | Setup (venv, requirements, test) |
| 20:41 | Code demo begins: API keys, `.env` |
| 25:28 | First LLM demo (`OpenAI`) |
| 30:56 | First chat model demo (`ChatOpenAI`) |
| 37:57 | `temperature` |
| 41:48 | Max completion tokens |
| 43:54 | Claude (`ChatAnthropic`) |
| ~49:40 | Gemini (`ChatGoogleGenerativeAI`) |
| 53:28 | Open-source models: theory |
| 1:03:04 | Hugging Face Inference API |
| 1:09:46 | Running a model locally (`HuggingFacePipeline`) |
| 1:17:58 | Embedding models: OpenAI query vs documents |
| 1:24:54 | Open-source embeddings (`all-MiniLM-L6-v2`) |
| 1:29:06 | Embedding cost |
| 1:29:47 | Document-similarity mini-app |

---

## 1. The big picture

### The problem LangChain's Models component solves

Every AI company exposes its models differently: different SDKs, request formats, parameter names
and response shapes. Code written for OpenAI doesn't work with Claude or Gemini.

**The Models component is a common interface.** You learn one way of talking to models, and it
works across providers. Switching providers becomes a change of one import and one class name, not
a rewrite.

```mermaid
flowchart LR
    APP["Your code"] --> IF["LangChain Models interface<br/>same methods, same response shape"]
    IF --> O["OpenAI"]
    IF --> A["Anthropic"]
    IF --> G["Google Gemini"]
    IF --> H["Hugging Face<br/>API or local"]
```

### Two kinds of models

> **The most important idea here:** LangChain works with two kinds of models.

```mermaid
flowchart TD
    M["Models component"] --> LM["Language models<br/>text in → text out"]
    M --> EM["Embedding models<br/>text in → numbers out"]

    LM --> LLM["LLMs<br/>string → string<br/>(legacy)"]
    LM --> CM["Chat models<br/>messages → message<br/>(use these)"]

    CM --> CS["Closed source<br/>OpenAI · Anthropic · Google"]
    CM --> OS["Open source<br/>Hugging Face: API or local"]

    EM --> ECS["Closed source<br/>OpenAI · Google"]
    EM --> EOS["Open source<br/>sentence-transformers, local"]

    LM -.->|used to build| U1["chatbots, agents,<br/>coding assistants"]
    EM -.->|used to build| U2["semantic search → RAG"]
```

| | Language model | Embedding model |
|---|---|---|
| **Input** | text, e.g. "What is the capital of India?" | text, e.g. "What is the capital of India?" |
| **Output** | text, e.g. "New Delhi" | a vector, e.g. `[0.12, -0.48, 0.03, …]` |
| **What the output means** | an answer | the text's *meaning*, as a point in space |
| **Used for** | chatbots, agents, generation, summarisation | **semantic search**, and therefore **RAG** |

**Embeddings** are vectors: fixed-length lists of numbers that capture the contextual meaning of a
text. Texts with similar meaning end up as vectors that point in similar directions.

---

## 2. Language models: LLMs vs chat models

### Definitions

- **LLM (in LangChain's sense):** a *general-purpose* text-completion model. You give it **one plain
  string**, and it gives back **one plain string**. It can do any NLP task: generation,
  summarisation, translation, Q&A, code.
- **Chat model:** a language model *specialised for conversation*. It takes a **sequence of
  messages** (each with a role) and returns a **message**.

```mermaid
flowchart LR
    subgraph LLM["LLM (legacy)"]
        direction LR
        S1["'What is the capital of India'"] --> L["BaseLLM"] --> S2["'The capital of India is New Delhi'"]
    end
    subgraph CHAT["Chat model"]
        direction LR
        MS["system: You are a geography tutor<br/>human: What is the capital of India?<br/>ai: New Delhi.<br/>human: And of France?"] --> C["BaseChatModel"] --> AM["AIMessage<br/>content='Paris'<br/>+ metadata"]
    end
```

### Comparison table

| | LLMs | Chat models |
|---|---|---|
| **Purpose** | free-form text generation | multi-turn conversation between a user and an AI |
| **Training** | pre-trained on large general text (books, articles, Wikipedia) | pre-trained the same way, then **fine-tuned on chat datasets** (conversations) |
| **Input / output** | string → string | list of messages → message |
| **Conversation history** | no concept of it | accepts the whole history as input ¹ |
| **Roles** | none | **system**, **human (user)**, **AI (assistant)** |
| **Example models** | GPT-3 (completion), base Llama / Mistral | GPT-4-class models, Claude, Gemini, Llama-chat / Mistral-instruct |
| **Use cases** | text generation, summarisation, translation, code generation | chatbots, virtual assistants, customer support, AI tutors, **agents** |
| **Status in LangChain** | **legacy**: not recommended for new projects | **the standard**: everything new is built on these |

> ¹ **Worth being precise about:** it's common to say chat models "remember" the
> conversation. **The model itself is stateless.** Every API call starts fresh. A chat model
> "remembers" only because **you send the previous messages again with every call**. LangChain's
> *memory* (covered later) is the code that manages and resends that history.

### Role awareness: the system message

A **system message** assigns the AI a role or rules *before* the user speaks:

```
system: You are a very knowledgeable doctor.
human:  Tell me about this disease and its symptoms.
```

A chat model understands *who is speaking*: the system, the user or the AI. An LLM just sees one
blob of text.

### Why the industry moved to chat models

Most AI applications built today (chatbots, assistants, agents, copilots) are conversational. So
providers and LangChain both focus on chat models, and support for plain LLMs is fading. **Rule:
use chat models unless you have a specific reason not to.** This lab runs one LLM demo, then
uses chat models for the rest.

---

## 3. How LangChain structures models (the class tree)

Opening LangChain's source shows *why* `OpenAI` and `ChatOpenAI` behave
differently: **they inherit from different base classes.**

```mermaid
classDiagram
    class Runnable {
        +invoke()
        +batch()
        +stream()
    }
    class BaseLanguageModel
    class BaseLLM {
        string → string
    }
    class BaseChatModel {
        messages → AIMessage
    }
    class Embeddings {
        +embed_query(text)
        +embed_documents(texts)
    }

    Runnable <|-- BaseLanguageModel
    BaseLanguageModel <|-- BaseLLM
    BaseLanguageModel <|-- BaseChatModel

    BaseLLM <|-- OpenAI
    BaseLLM <|-- HuggingFacePipeline
    BaseLLM <|-- HuggingFaceEndpoint

    BaseChatModel <|-- ChatOpenAI
    BaseChatModel <|-- ChatAnthropic
    BaseChatModel <|-- ChatGoogleGenerativeAI
    BaseChatModel <|-- ChatHuggingFace

    Embeddings <|-- OpenAIEmbeddings
    Embeddings <|-- GoogleGenerativeAIEmbeddings
    Embeddings <|-- HuggingFaceEmbeddings
```

Things to notice:

- **Every LLM inherits `BaseLLM`. Every chat model inherits `BaseChatModel`.** That's the real
  difference between them in LangChain.
- Both are **Runnables**, which is why both have `invoke()`. `invoke` appears everywhere in
  LangChain: models, prompts, chains, retrievers. This is explained in the
  **Runnables** notes later.
- **Embedding models are a separate family.** They aren't Runnables and don't use `invoke`. They
  have `embed_query` and `embed_documents`.
- `HuggingFaceEndpoint` and `HuggingFacePipeline` are **LLMs**. `ChatHuggingFace` *wraps* one of
  them to turn it into a chat model (see §8).

> **Tip:** in VS Code, **Cmd+click** a class name (e.g. `ChatGoogleGenerativeAI`) to open its
> source. Reading the class it inherits from is a great way to learn.

---

## 4. Setup: keys, `.env`, packages

### Integration packages

LangChain is split into packages:

| Package | What's in it |
|---|---|
| `langchain-core` | the abstractions: `BaseChatModel`, `Embeddings`, messages, Runnables |
| `langchain` | higher-level pieces (agents, `init_chat_model`, …) |
| `langchain-openai` | `OpenAI`, `ChatOpenAI`, `OpenAIEmbeddings` |
| `langchain-anthropic` | `ChatAnthropic` |
| `langchain-google-genai` | `ChatGoogleGenerativeAI`, `GoogleGenerativeAIEmbeddings` |
| `langchain-huggingface` | `ChatHuggingFace`, `HuggingFaceEndpoint`, `HuggingFacePipeline`, `HuggingFaceEmbeddings` |

**An integration package** is the code that knows how to talk to one provider's API and translates
it into LangChain's common interface.

### API keys and `.env`

Closed-source models live on the company's servers. You reach them over an **API**, and the API
needs a **key**.

```mermaid
flowchart LR
    ENV[".env file<br/>GOOGLE_API_KEY=..."] -->|load_dotenv| OS["process environment variables"]
    OS -->|read automatically| CLS["ChatGoogleGenerativeAI(...)"]
    CLS -->|HTTPS + key| API["Google's API"]
```

- **Never put keys in code.** Keep them in a `.env` file, and keep `.env` in `.gitignore`.
- `load_dotenv()` (from `python-dotenv`) reads `.env` into environment variables.
- **The variable names must be exact.** Each integration looks for its own name:

| Provider | Variable LangChain reads |
|---|---|
| OpenAI | `OPENAI_API_KEY` |
| Anthropic | `ANTHROPIC_API_KEY` |
| Google Gemini | `GOOGLE_API_KEY` |
| Hugging Face | `HUGGINGFACEHUB_API_TOKEN` (or `HF_TOKEN`) ² |

> ² Some guides use `HUGGINGFACEHUB_ACCESS_TOKEN`, but the names LangChain's Hugging Face classes
> look for are `HUGGINGFACEHUB_API_TOKEN` or `HF_TOKEN`. We use `HUGGINGFACEHUB_API_TOKEN`, as in
> our `.env.example`.

**Cost notes:**
- **OpenAI** requires a prepaid balance (about $5 minimum) and no longer gives free credits.
- **Anthropic** is also paid. ⚠️ **A Claude Pro subscription does not include API access.** The
  API is billed separately at console.anthropic.com.
- **Gemini** has a **free tier**, so it's our default.
- **Hugging Face** offers free monthly credits for its API, and local models are free.

---

## 5. Calling a model: `invoke()` and what comes back

### The flow

```mermaid
sequenceDiagram
    participant Code as Your script
    participant Model as ChatGoogleGenerativeAI
    participant API as Provider API

    Code->>Model: model.invoke("What is the capital of India")
    Note over Model: wraps the string as a HumanMessage,<br/>converts it to the provider's format
    Model->>API: HTTPS request + API key
    API-->>Model: provider-specific JSON
    Note over Model: converts it back to LangChain's<br/>standard AIMessage
    Model-->>Code: AIMessage(content="New Delhi ...", metadata)
```

The four steps of every script in this topic:

```python
from langchain_google_genai import ChatGoogleGenerativeAI   # 1. import the integration
from dotenv import load_dotenv

load_dotenv()                                               # 2. load keys from .env

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")   # 3. create the model object
result = model.invoke("What is the capital of India")       # 4. invoke it

print(result.content)
```

### LLM output vs chat-model output

| | LLM (`OpenAI`) | Chat model (`ChatOpenAI`, …) |
|---|---|---|
| `invoke("...")` returns | a plain **string** | an **`AIMessage` object** |
| `print(result)` shows | just the answer | the answer **plus a lot of metadata** |
| To get just the text | `result` | **`result.content`** |

### What's inside an `AIMessage`

```text
AIMessage(
    content="The capital of India is New Delhi.",      ← the answer
    response_metadata={                               ← provider-specific details
        "model_name": "...",
        "finish_reason": "STOP",                      ← why it stopped (STOP vs MAX_TOKENS/length)
        ...
    },
    usage_metadata={                                  ← token counts, same shape for every provider
        "input_tokens": 8,
        "output_tokens": 9,
        "total_tokens": 17,
    },
    id="run-...",
)
```

| Field | What it's for |
|---|---|
| `content` | the answer (a string, or a list of content parts for some models) |
| `text` *(v1)* | always the answer as plain text, even when `content` is a list |
| `usage_metadata` | **tokens used**, which is what you pay for. Same keys across providers |
| `response_metadata` | raw provider details: model name, finish reason, safety ratings, … |
| `content_blocks` *(v1)* | content in a standard typed form (text, reasoning, tool calls, …) across providers |

> **Habit to build:** print the *whole* `result` at least once for each new provider, to see what
> it actually returns. Later topics (output parsers, tool calling) depend on this structure.

---

## 6. Model parameters: temperature and max tokens

### Temperature: how random the output is

**Definition:** temperature controls the **randomness** of a language model's output, so it sets
how creative or deterministic the responses are.

**How it works:** for every next token, the model computes a score for each possible token.
Temperature reshapes those scores before one is picked:

```mermaid
flowchart LR
    A["Model scores<br/>for each next token"] --> B["divide by temperature T"]
    B --> C["softmax →<br/>probabilities"]
    C --> D["sample one token"]
    B -.- L["T low (→0): the top token dominates<br/>→ predictable, repeatable"]
    B -.- H["T high (>1): probabilities flatten<br/>→ varied, creative, can ramble"]
```

**Range:** roughly **0 to 2** for OpenAI and Gemini. **Anthropic's range is 0 to 1.**

**Which value to use:**

| Use case | Temperature |
|---|---|
| Factual answers: maths, code, extraction | **0 – 0.3** |
| General Q&A, explanations | **0.5 – 0.7** |
| Creative writing: stories, poems, jokes | **0.9 – 1.2** |
| Maximum randomness: brainstorming | **1.5+** |

**Experiments to try:**
- "Suggest five Indian male names" at 0 vs 1.8: expect little visible difference. A short, constrained
  task doesn't show temperature well.
- "Write a 5-line poem on cricket" at 0 vs 1.5: the 1.5 version should be noticeably more unusual. Use
  open-ended prompts to *see* temperature.

> **Further notes:**
> - **Temperature 0 is not guaranteed identical every time.** It's close, but providers don't
>   promise it.
> - Some newer reasoning models (including recent Gemini versions) recommend **leaving temperature
>   at its default**. Check the provider's model docs before tuning it.

### Max tokens: a cap on output length

**Definition:** the maximum number of **tokens** the model may *generate* in its reply.

- **Tokens ≈ words, roughly.** A common rule of thumb for English is 1 token ≈ 4 characters ≈ ¾ of
  a word. Tokenisation is its own topic.
- **Why it matters:** paid APIs charge **per token, priced per 1 million tokens**, and input and
  output are priced separately. Capping output caps cost.
- **What happens at the cap:** the reply is **cut off mid-sentence**. The finish reason in
  `response_metadata` changes from "stop" to "length" / `MAX_TOKENS`.

With a limit of 10, the poem stops after about 10 tokens.

**The parameter name varies by provider:**

| Class | Max-output parameter |
|---|---|
| `ChatOpenAI` | `max_completion_tokens` (also accepts `max_tokens`) |
| `ChatAnthropic` | `max_tokens` |
| `ChatGoogleGenerativeAI` | `max_output_tokens` |
| `HuggingFacePipeline` | `max_new_tokens` (inside `pipeline_kwargs`) |

> **A gotcha:** on "thinking" models, internal reasoning tokens can count toward
> the output limit. A very small cap can leave **no tokens for the actual answer**, giving an empty
> `content`. If that happens, check `usage_metadata` and the finish reason.

---

## 7. Closed-source chat models: OpenAI, Anthropic, Google

The point of this section: **three different companies, nearly identical code.**

| | OpenAI | Anthropic | Google |
|---|---|---|---|
| Package | `langchain-openai` | `langchain-anthropic` | `langchain-google-genai` |
| Class | `ChatOpenAI` | `ChatAnthropic` | `ChatGoogleGenerativeAI` |
| Key variable | `OPENAI_API_KEY` | `ANTHROPIC_API_KEY` | `GOOGLE_API_KEY` |
| Get a key | platform.openai.com | console.anthropic.com | aistudio.google.com |
| Free tier | ❌ | ❌ | ✅ |
| Model names | ⚠️ names change often and old ones get retired (e.g. `gpt-4`, `claude-3-5-sonnet-20241022`, `gemini-1.5-pro`). Look up current ones on each provider's models page |

```python
# The only lines that change between providers:
from langchain_openai import ChatOpenAI;                 model = ChatOpenAI(model="...")
from langchain_anthropic import ChatAnthropic;           model = ChatAnthropic(model="...")
from langchain_google_genai import ChatGoogleGenerativeAI; model = ChatGoogleGenerativeAI(model="...")

# Everything else is identical:
result = model.invoke("What is the capital of India")
print(result.content)
```

**Choosing a model:** each provider's models page lists the **context window** (how many tokens of
input it can take) and **max output tokens**. Those two numbers, along with price, are how you
choose.

> **v1 bonus: `init_chat_model`** removes even the import difference:
> ```python
> from langchain.chat_models import init_chat_model
> model = init_chat_model("google_genai:gemini-3.5-flash-lite")   # or "anthropic:...", "openai:..."
> ```
> A provider becomes a configuration string. That's useful for apps that let you switch models
> without changing code.

---

## 8. Open-source models

### Closed vs open source

**Open-source models** are freely available models you can **download, modify, fine-tune and
deploy** with no central provider controlling access.

```mermaid
flowchart LR
    subgraph CLOSED["Closed source (GPT, Claude, Gemini)"]
        direction LR
        U1["You"] -->|"API call + 💰"| S1["Company's server<br/>(model stays there)"]
    end
    subgraph OPEN["Open source (Llama, Mistral, Qwen, …)"]
        direction LR
        HF["Hugging Face Hub"] -->|download once| M2["Your machine<br/>(model is yours)"]
        U2["You"] --> M2
    end
```

| | Open source | Closed source |
|---|---|---|
| **Cost** | free to run locally, no API fees | pay per token |
| **Control** | full: modify, fine-tune, deploy anywhere | none: you use the provider's setup |
| **Data privacy** | data never leaves your machine, so it's safe for confidential documents | your data is sent to their servers |
| **Customisation** | fine-tune on your own data | limited fine-tuning, if offered |
| **Deployment** | your own servers or any cloud | only through their API |

**Disadvantages of open source:**
1. **Hardware.** Large models need expensive GPUs. Even a small model can strain an
   8 GB laptop: minutes per answer, or a frozen machine.
2. **Setup complexity.** Downloads, dependencies, memory management.
3. **Less refined answers.** They often get less **RLHF** (reinforcement learning from human
   feedback), the fine-tuning that makes closed models polished.
4. **Limited multimodality.** Mostly text only *(historically; open multimodal models
   are increasingly common now)*.

**Popular open-source language models:** Llama (Meta), Mistral, Falcon, BLOOM, DeepSeek, Qwen.

**Where to get them: Hugging Face**, the largest repository of open models. Browse
*Models → Tasks → Text Generation*.

### Two ways to use an open-source model

```mermaid
flowchart TD
    Q["Use an open-source model"] --> API["① Through Hugging Face's API<br/>HuggingFaceEndpoint(repo_id, task)"]
    Q --> LOC["② Download and run locally<br/>HuggingFacePipeline.from_model_id(model_id, task, pipeline_kwargs)"]

    API --> W["ChatHuggingFace(llm=...)"]
    LOC --> W
    W --> R["model.invoke(...) → AIMessage"]

    API -.- N1["model runs on HF's servers<br/>needs a token · free credits, then paid<br/>nothing downloaded"]
    LOC -.- N2["model runs on YOUR CPU/GPU<br/>no token, no cost<br/>first run downloads it; later runs use the cache"]
```

**The key pattern:** both `HuggingFaceEndpoint` and `HuggingFacePipeline` are **LLMs**
(string → string). **`ChatHuggingFace` wraps an LLM and turns it into a chat model.** It applies
the model's *chat template*, which formats messages with roles the way that particular model was
trained to expect.

#### ① Hugging Face Inference API

```python
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

llm = HuggingFaceEndpoint(repo_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0", task="text-generation")
model = ChatHuggingFace(llm=llm)
print(model.invoke("What is the capital of India").content)
```

- `repo_id`: the model's ID on Hugging Face (`owner/model-name`), copied from its page.
- `task`: what you want it to do (`"text-generation"`).
- The model runs on Hugging Face's servers, so **nothing is downloaded.**

> **What's changed recently:** Hugging Face's free "Inference API" is now **Inference
> Providers**. Requests are routed to partner providers, and **only models a provider serves will
> work.** Small models like TinyLlama may not be served any more. The model page shows whether
> inference is available. Free accounts get monthly credits.

#### ② Running locally

```python
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

llm = HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
    pipeline_kwargs=dict(temperature=0.5, max_new_tokens=100),
)
model = ChatHuggingFace(llm=llm)
print(model.invoke("What is the capital of India").content)
```

What happens on the first run:

```mermaid
flowchart LR
    A["first run"] --> B["download weights, config,<br/>tokenizer from the HF Hub"] --> C["save to the cache<br/>(~/.cache/huggingface)"] --> D["load into RAM"] --> E["run on CPU/GPU"]
    F["later runs"] --> C
```

- **TinyLlama 1.1B** (1.1 billion parameters; a small fine-tune of Llama) is about **2 GB** of
  weights.
- A GPU is much faster. On a CPU, inference is slow. Apple-silicon Macs can use their GPU through
  PyTorch's MPS backend.
- **`HF_HOME`** moves the cache location. It's useful when the default drive is low on
  space. On a Mac, the default `~/.cache/huggingface` is fine.
- The output shows the chat-formatted conversation (user turn, then assistant turn). That comes
  from the chat template.
- `pipeline_kwargs` is where generation settings go: `temperature`, `max_new_tokens`.

---

## 9. Embedding models

### Purpose

Embedding models turn text into a **vector** that captures its **contextual meaning**. They don't
generate text. They make **semantic search** possible.

### Two methods

```mermaid
flowchart LR
    Q["'Delhi is the capital of India'"] -->|embed_query| V["one vector<br/>[0.12, -0.48, …]"]
    D["['Delhi is the capital of India',<br/>'Kolkata is the capital of West Bengal',<br/>'Paris is the capital of France']"] -->|embed_documents| VS["list of vectors (2D list)<br/>[[…], […], […]]"]
```

| Method | Input | Output | Typical use |
|---|---|---|---|
| `embed_query(text)` | one string | one vector (`list[float]`) | the user's **question** |
| `embed_documents(texts)` | a list of strings | a list of vectors (`list[list[float]]`), one per document, in order | the **documents** you search over |

### Dimensions

- The vector's length is its **dimension**.
- OpenAI's `text-embedding-3-small` defaults to **1536** and `-large` to **3072**. The
  `dimensions=` parameter asks for a shorter vector (e.g. 32 or 300).
- **Bigger vectors capture more meaning; smaller ones are cheaper** to store and search.
- All vectors you compare **must have the same dimension** and come from the **same model**.

### Closed vs open-source embeddings

| | OpenAI `text-embedding-3-large` | `sentence-transformers/all-MiniLM-L6-v2` |
|---|---|---|
| Class | `OpenAIEmbeddings(model=..., dimensions=...)` | `HuggingFaceEmbeddings(model_name=...)` |
| Runs | on OpenAI's servers | locally (a ~90 MB download; ran via API is possible but pointless at this size) |
| Dimensions | up to 3072 (configurable) | **384** (fixed) |
| Cost | very cheap (a few cents per million tokens), because the output is just numbers | free |
| Quality | generally better | good, often somewhat less accurate |

### Google's embeddings (our free closed-source option)

`GoogleGenerativeAIEmbeddings` from `langchain-google-genai` (e.g. `gemini-embedding-001`) works
the same way, with two extras worth knowing:

- **Task type.** You tell the model whether the text is a *document to be found later* or a *query
  searching for something*. Documents and queries are embedded slightly differently so they match
  better.
- **Output dimensionality** (like OpenAI's `dimensions`). **Shortened Gemini vectors aren't
  normalised**, so you normalise them yourself before using them for similarity. RepoLens does
  exactly this.

*(We'll confirm the exact parameter names when we write the script.)*

---

## 10. Mini-app: document similarity

**The problem:** you have 5 documents about cricketers. A user asks a question. Which document is
it about?

```mermaid
flowchart TD
    subgraph ONCE["① Embed the documents (5 vectors)"]
        D1["Virat Kohli …"] & D2["MS Dhoni …"] & D3["Sachin Tendulkar …"] & D4["Rohit Sharma …"] & D5["Jasprit Bumrah …"] --> ED["embed_documents"] --> DV["5 vectors, same dimension"]
    end
    Q["'tell me about bumrah'"] --> EQ["② embed_query"] --> QV["1 vector"]
    DV --> CS["③ cosine_similarity(query, each document)"]
    QV --> CS
    CS --> SC["scores, e.g. [0.21, 0.18, 0.15, 0.19, 0.66]"]
    SC --> P["④ pick the highest"] --> ANS["'Jasprit Bumrah is an Indian fast bowler…' · score 0.66"]
```

### Cosine similarity

It measures the **angle** between two vectors and ignores their length:

- **1.0** means they point the same way (very similar meaning).
- **0** means unrelated.
- **Negative** means pointing apart.

```
                   A · B
cos(θ) = ─────────────────────
             ‖A‖ × ‖B‖
```

### The code's key steps

```python
from sklearn.metrics.pairwise import cosine_similarity

doc_embeddings  = embedding.embed_documents(documents)   # 2D: 5 × dim
query_embedding = embedding.embed_query(query)           # 1D: dim

scores = cosine_similarity([query_embedding], doc_embeddings)[0]
#                          ^ wrap in a list → 2D       ^ result is 2D (1 × 5) → take row 0

index, score = sorted(list(enumerate(scores)), key=lambda x: x[1])[-1]
print(documents[index], score)
```

**Explanation:**

1. **`cosine_similarity` needs two 2D inputs.** The query vector is 1D, so wrap it: `[query_embedding]`.
2. The result is 2D, shape 1 × 5, so `[0]` takes the one row of 5 scores.
3. **`enumerate`** pairs each score with its index (`(0, 0.21), (1, 0.18), …`), so sorting doesn't
   lose track of which document a score belongs to.
4. **`sorted(..., key=lambda x: x[1])`** sorts by score in ascending order, so **`[-1]`** is the
   highest.
5. `documents[index]` is the answer.

> **A simpler version** of steps 3–5: `index = int(np.argmax(scores)); score = scores[index]`.

### Why this matters: it's the core of RAG

The key point:

- Re-embedding the documents on **every run is wasteful** (it costs money and time).
- In real apps you **embed documents once and store the vectors** in a **vector database**.
- Only the new query is embedded at question time, then compared against the stored vectors.
  That's **retrieval**.

```mermaid
flowchart LR
    subgraph INDEX["Once (indexing)"]
        DOCS["documents"] --> E1["embed"] --> VDB[("vector database")]
    end
    subgraph QUERY["Every question (retrieval)"]
        QQ["question"] --> E2["embed"] --> SIM["similarity search"] --> TOP["most similar documents"]
    end
    VDB --> SIM
    TOP -.->|later topics| LLMX["LLM answers using them = RAG"]
```

This is exactly what RepoLens does with Postgres + pgvector.

---

## 11. What changed in LangChain v1 (vs 0.3)

Most tutorials online were written against LangChain 0.3. This lab uses **`langchain` 1.5 / `langchain-core`
1.8**. For *this* topic, the concepts and core API are the same. The differences:

| Area | In 0.3 | Now (v1) | What we do |
|---|---|---|---|
| `invoke()`, `.content`, `embed_query`, `embed_documents` | ✓ | **unchanged** | same as before |
| Model names | `gpt-3.5-turbo-instruct`, `gpt-4`, `gemini-1.5-pro`, `claude-3-5-sonnet-20241022` | **retired** | use current names from each provider's docs |
| Google SDK | `google-generativeai` in requirements | deprecated; `langchain-google-genai` 4.x uses the new **`google-genai`** SDK | don't install the old one |
| LLM classes (`OpenAI`) | demoed | **legacy**; text-completion models are mostly gone | learn the concept; demo it with a local HF model |
| Provider switching | change the import + class | **`init_chat_model("provider:model")`** | extra script `6_init_chat_model.py` |
| Reading the reply | `result.content` | also **`result.text`** (always a string) and **`content_blocks`** (standard typed content) | look at both |
| Token usage | buried in metadata | standardised **`usage_metadata`** | print it |
| HF Inference API | free serverless API | **Inference Providers** (routed, credit-based, only served models work) | pick a model a provider serves |
| Later topics | `LLMChain`, `ConversationBufferMemory`, `AgentExecutor` | moved to **`langchain-classic`**; agents are built with **`create_agent`** | learn the concept, then the v1 way |

```mermaid
flowchart LR
    subgraph V03["LangChain 0.3"]
        A1["langchain<br/>chains, memory, agents, …"]
        A2["langchain-core"]
    end
    subgraph V1["LangChain 1.x (our lab)"]
        B1["langchain<br/>agents (create_agent), init_chat_model"]
        B2["langchain-core<br/>models, messages, Runnables (unchanged ideas)"]
        B3["langchain-classic<br/>old chains, memory, AgentExecutor"]
    end
    A1 -->|"modern parts"| B1
    A1 -->|"legacy parts"| B3
    A2 --> B2
```

---

## 12. How this connects to RepoLens and Issue Navigator

| Concept from this topic | Where you've already used it / will use it |
|---|---|
| Embedding models, `embed_query` vs `embed_documents` | RepoLens embeds code chunks as **documents** and questions as **queries** (`RETRIEVAL_DOCUMENT` vs `CODE_RETRIEVAL_QUERY`) |
| Dimensions | RepoLens uses **768**, because pgvector's HNSW index caps at 2,000 dimensions |
| Normalising vectors | RepoLens normalises shortened Gemini vectors client-side |
| Cosine similarity | RepoLens's `<=>` operator in Postgres is cosine *distance* (= 1 − similarity) |
| "Store embeddings once in a vector DB" | RepoLens's `code_chunks.embedding` column |
| A custom embeddings class | **Issue Navigator** needs one that matches RepoLens's settings *exactly* (same model, dimension, task type, normalisation). Otherwise similarity scores are meaningless |
| Chat models, `usage_metadata` | every Navigator step; token counts feed cost tracking |
| Temperature 0 for factual work | Navigator's analysis and plan steps (RepoLens's answering also uses `temperature=0`) |

---

## 13. Revision: cheat sheet, common errors, self-quiz

### One-page cheat sheet

```text
MODELS COMPONENT = one interface to many AI models
 ├─ Language models (text → text)
 │   ├─ LLMs        string → string        BaseLLM        (legacy — avoid)
 │   └─ Chat models messages → AIMessage   BaseChatModel  (use these)
 └─ Embedding models (text → vector)       Embeddings     embed_query / embed_documents

EVERY SCRIPT:  import integration → load_dotenv() → Model(model="...") → .invoke(...) → .content
KEYS:          .env  +  exact names: OPENAI_API_KEY · ANTHROPIC_API_KEY · GOOGLE_API_KEY · HUGGINGFACEHUB_API_TOKEN
TEMPERATURE:   0–0.3 facts/code · 0.5–0.7 Q&A · 0.9–1.2 creative · 1.5+ brainstorm
MAX TOKENS:    caps output length (and cost); the reply gets cut off when hit
OPEN SOURCE:   HuggingFaceEndpoint (API) or HuggingFacePipeline (local)  → wrap in ChatHuggingFace
SIMILARITY:    embed docs once · embed the query · cosine_similarity([q], docs)[0] · take the max
```

### Common errors

| Symptom | Likely cause | Fix |
|---|---|---|
| Authentication / "API key not found" | wrong variable name in `.env`, or `load_dotenv()` not called | use the exact names in §4; call `load_dotenv()` before creating the model |
| `404` / "model not found" | a retired model name from an old tutorial | use a current model name |
| `429` / "quota exceeded" | free-tier rate limit | wait about a minute; space out calls |
| Printing a giant object instead of the answer | printed the `AIMessage` | print `result.content` (or `result.text`) |
| Reply ends mid-sentence | hit max tokens | raise the limit; check the finish reason |
| Empty reply with a small max-tokens setting | thinking tokens used up the budget | raise the limit; check `usage_metadata` |
| `cosine_similarity` shape error | passed a 1D query vector | wrap it: `[query_embedding]` |
| Local model is extremely slow or freezes the machine | not enough RAM, or running on CPU | use a smaller model, or use the API route |
| HF API error for a model | no inference provider serves that model | pick a model whose page shows inference available |

### Self-quiz

<details>
<summary>1. What two kinds of models does LangChain's Models component support, and what does each output?</summary>

Language models output **text**. Embedding models output **vectors** (lists of numbers that
represent meaning).
</details>

<details>
<summary>2. What is the difference between an LLM and a chat model in LangChain?</summary>

An LLM takes a **string** and returns a **string** (it inherits `BaseLLM`; general purpose;
legacy). A chat model takes a **list of messages with roles** and returns an **`AIMessage`** (it
inherits `BaseChatModel`; fine-tuned for conversation; the recommended choice).
</details>

<details>
<summary>3. Do chat models really remember previous messages?</summary>

No. The model is stateless. It only "remembers" because the application **resends the history**
on every call. That's what LangChain's memory handles.
</details>

<details>
<summary>4. Why does <code>print(result)</code> look different for <code>OpenAI</code> and <code>ChatOpenAI</code>?</summary>

`OpenAI` (an LLM) returns a plain string. `ChatOpenAI` returns an `AIMessage` with `content`,
`response_metadata`, `usage_metadata` and an `id`. Use `.content` to get the text.
</details>

<details>
<summary>5. You're generating SQL from a question. What temperature, and why?</summary>

**0–0.3.** You want deterministic, precise output. Randomness only adds errors.
</details>

<details>
<summary>6. What does max tokens limit, and why would you set it?</summary>

The number of **output** tokens. It controls cost (you pay per token) and response length. When
the limit is hit, the reply is cut off.
</details>

<details>
<summary>7. Give three advantages and three disadvantages of open-source models.</summary>

**Advantages:** no API cost, full control (fine-tune, deploy anywhere), data privacy.
**Disadvantages:** needs strong hardware, complex setup, often less refined (less RLHF).
</details>

<details>
<summary>8. What is the difference between <code>HuggingFaceEndpoint</code> and <code>HuggingFacePipeline</code>? What does <code>ChatHuggingFace</code> add?</summary>

`HuggingFaceEndpoint` calls a model on Hugging Face's servers through the API.
`HuggingFacePipeline` downloads the model and runs it locally. Both are LLMs. `ChatHuggingFace`
wraps either one into a **chat model** by applying the model's chat template.
</details>

<details>
<summary>9. When do you use <code>embed_query</code> vs <code>embed_documents</code>?</summary>

`embed_query` for one string (the user's question), returning one vector. `embed_documents` for a
list (the corpus), returning one vector per document.
</details>

<details>
<summary>10. Why does <code>cosine_similarity</code> need <code>[query_embedding]</code> and <code>[0]</code>?</summary>

It expects **2D** inputs, so the 1D query is wrapped in a list. It returns a **2D** result (1 × N),
so `[0]` takes the single row of N scores.
</details>

<details>
<summary>11. Why shouldn't a real app re-embed its documents on every run?</summary>

It's slow and costs money. Embed them once, store the vectors in a **vector database**, and embed
only the new query at search time. That's the retrieval step of RAG.
</details>

<details>
<summary>12. Why must every vector you compare come from the same embedding model and settings?</summary>

Each model (and dimension and task type) defines its own vector space. Comparing vectors from
different spaces gives meaningless scores. That's why Issue Navigator must embed queries exactly as
RepoLens embedded its chunks.
</details>

---

## Lab files for this topic


| File | Covers | Section |
|---|---|---|
| `1.LLMs/1_llm_demo.py` | the LLM interface: string in, string out | §2, §5 |
| `2.ChatModels/1_chatmodel_openai.py` | `ChatOpenAI`, temperature, max tokens *(needs an OpenAI key)* | §6, §7 |
| `2.ChatModels/2_chatmodel_anthropic.py` | `ChatAnthropic` *(needs Anthropic API credit)* | §7 |
| `2.ChatModels/3_chatmodel_google.py` | `ChatGoogleGenerativeAI`, our main free model | §5–§7 |
| `2.ChatModels/4_chatmodel_hf_api.py` | `HuggingFaceEndpoint` + `ChatHuggingFace` | §8 |
| `2.ChatModels/5_chatmodel_hf_local.py` | `HuggingFacePipeline` + `ChatHuggingFace` | §8 |
| `2.ChatModels/6_init_chat_model.py` | *extra:* switching providers with a string | §7, §11 |
| `3.EmbeddingModels/1_embedding_openai_query.py` | `embed_query` | §9 |
| `3.EmbeddingModels/2_embedding_openai_docs.py` | `embed_documents` | §9 |
| `3.EmbeddingModels/3_embedding_hf_local.py` | `HuggingFaceEmbeddings`, local | §9 |
| `3.EmbeddingModels/4_document_similarity.py` | the mini-app | §10 |
| `3.EmbeddingModels/5_gemini_task_type.py` | *extra:* query vs document task types, normalisation, cosine by hand | §9, §12 |

---

## My notes and questions

*(Add your own observations here as you run the labs.)*

-
