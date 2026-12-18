# LangChain Retrievers — Complete Study Notes

> **Study guide based on the lecture transcript, expanded with current LangChain API guidance.**
>
> The lecture introduces retrievers as the fourth major RAG component after document loaders, text splitters, and vector stores. It then demonstrates Wikipedia retrieval, vector-store retrieval, Maximum Marginal Relevance (MMR), Multi-Query retrieval, and Contextual Compression.
>
> **Documentation and API details checked:** 18 December 2026. LangChain evolves quickly; pin package versions in a real project and verify provider-specific options against the integration documentation linked below.

---

## Table of Contents

- [0. Current Documentation Directory](#0-current-documentation-directory)
- [1. Where Retrievers Fit in RAG](#1-where-retrievers-fit-in-rag)
- [2. What Is a Retriever?](#2-what-is-a-retriever)
- [3. Two Ways to Classify Retrievers](#3-two-ways-to-classify-retrievers)
- [4. Wikipedia Retriever](#4-wikipedia-retriever)
- [5. Vector Store Retriever](#5-vector-store-retriever)
- [6. Maximum Marginal Relevance (MMR)](#6-maximum-marginal-relevance-mmr)
- [7. Multi-Query Retriever](#7-multi-query-retriever)
- [8. Contextual Compression Retriever](#8-contextual-compression-retriever)
- [9. Other Retriever Patterns Mentioned in the Lecture](#9-other-retriever-patterns-mentioned-in-the-lecture)
- [10. Modern Retrieval Techniques Beyond the Lecture](#10-modern-retrieval-techniques-beyond-the-lecture)
- [11. A Practical Retrieval Pipeline](#11-a-practical-retrieval-pipeline)
- [12. Common Pitfalls and Engineering Trade-offs](#12-common-pitfalls-and-engineering-trade-offs)
- [13. Connection to RepoLens and Threadline](#13-connection-to-repolens-and-threadline)
- [14. Revision Sheet](#14-revision-sheet)
- [15. Knowledge Check](#15-knowledge-check)
- [16. Hands-on Exercises](#16-hands-on-exercises)
- [17. Source and Further Reading](#17-source-and-further-reading)

---

## 0. Current Documentation Directory

The original video is approximately two years old. The conceptual foundations remain useful, but some package locations and class imports have changed substantially in LangChain v1.

### Core retriever concepts and interfaces

| Topic / class | Current documentation |
|---|---|
| Retriever integrations overview | [Python retriever integrations](https://docs.langchain.com/oss/python/integrations/retrievers) |
| `BaseRetriever` | [LangChain Core API reference](https://reference.langchain.com/python/langchain-core/retrievers/BaseRetriever) |
| `VectorStoreRetriever` | [LangChain Core API reference](https://reference.langchain.com/python/langchain-core/vectorstores/base/VectorStoreRetriever) |
| `VectorStore.as_retriever()` | [LangChain Core API reference](https://reference.langchain.com/python/langchain-core/vectorstores/base/VectorStore/as_retriever) |
| LangChain v1 migration | [v1 migration guide](https://docs.langchain.com/oss/python/migrate/langchain-v1) |

### Retriever classes discussed in the lecture

| Class / pattern | Current package or API reference |
|---|---|
| `WikipediaRetriever` | [`langchain_community.retrievers.WikipediaRetriever`](https://reference.langchain.com/python/langchain-community/retrievers/wikipedia/WikipediaRetriever) |
| Vector-store retriever | [`VectorStore.as_retriever()`](https://reference.langchain.com/python/langchain-core/vectorstores/base/VectorStore/as_retriever) |
| `MultiQueryRetriever` | [`langchain_classic.retrievers.MultiQueryRetriever`](https://reference.langchain.com/python/langchain-classic/retrievers/multi_query/MultiQueryRetriever) |
| `ContextualCompressionRetriever` | [`langchain_classic.retrievers.ContextualCompressionRetriever`](https://reference.langchain.com/python/langchain-classic/retrievers/contextual_compression/ContextualCompressionRetriever) |
| `LLMChainExtractor` | [`langchain_classic` document compressor reference](https://reference.langchain.com/python/langchain-classic/retrievers/document_compressors/chain_extract/LLMChainExtractor) |

### Other useful retrievers and compressors

| Class / pattern | Documentation |
|---|---|
| `ParentDocumentRetriever` | [API reference](https://reference.langchain.com/python/langchain-classic/retrievers/parent_document_retriever/ParentDocumentRetriever) |
| `MultiVectorRetriever` | [API reference](https://reference.langchain.com/python/langchain-classic/retrievers/multi_vector/MultiVectorRetriever) |
| `SelfQueryRetriever` | [API reference](https://reference.langchain.com/python/langchain-classic/retrievers/self_query/SelfQueryRetriever) |
| `EnsembleRetriever` | [API reference](https://reference.langchain.com/python/langchain-classic/retrievers/ensemble/EnsembleRetriever) |
| `TimeWeightedVectorStoreRetriever` | [API reference](https://reference.langchain.com/python/langchain-classic/retrievers/time_weighted_retriever/TimeWeightedVectorStoreRetriever) |
| `CrossEncoderReranker` | [Document compressors API](https://reference.langchain.com/python/langchain-classic/retrievers/document_compressors) |
| `EmbeddingsFilter` | [Document compressors API](https://reference.langchain.com/python/langchain-classic/retrievers/document_compressors) |
| `LLMListwiseRerank` | [Document compressors API](https://reference.langchain.com/python/langchain-classic/retrievers/document_compressors) |

### Important package-layout update in LangChain v1

The video uses imports such as `from langchain.retrievers import ...`. For current Python LangChain v1 projects, do not copy those imports blindly.

| Responsibility | Current package |
|---|---|
| Retriever base interface and Runnable behavior | `langchain-core` (`langchain_core.retrievers`) |
| Vector-store interface and `as_retriever()` | `langchain-core` (`langchain_core.vectorstores`) |
| Legacy/general-purpose retriever wrappers such as Multi-Query and Contextual Compression | `langchain-classic` (`langchain_classic.retrievers`) |
| Wikipedia integration | `langchain-community` (`langchain_community.retrievers`) |
| Provider/model integrations | Provider-specific packages such as `langchain-openai`, `langchain-google-genai`, etc. |

Typical install commands for the examples in these notes:

```bash
pip install -U langchain-core langchain-classic langchain-community
pip install -U langchain-openai langchain-chroma wikipedia
```

Install only the packages that your own application needs. The `langchain-classic` package is the compatibility home for functionality moved out of the streamlined `langchain` package in v1. It is not a reason to build every new application around every legacy chain; use the small, composable core interfaces where possible.

---

## 1. Where Retrievers Fit in RAG

The lecture recaps the four components that lead into a basic Retrieval-Augmented Generation system:

1. **Document loaders** bring raw information into the application.
2. **Text splitters** divide large documents into manageable chunks.
3. **Vector stores** store embeddings and provide vector-search operations.
4. **Retrievers** select and return relevant documents for a particular query.

A retriever is the query-time component. A loader is generally part of the ingestion/indexing path; a retriever is part of the lookup path.

### High-level RAG pipeline

```mermaid
flowchart TD
    A[Source files, web pages, databases] --> B[Document loaders]
    B --> C[Text splitters]
    C --> D[Chunks + metadata]
    D --> E[Embedding model]
    E --> F[(Vector store / search index)]

    Q[User question] --> R[Retriever]
    F --> R
    R --> G[Relevant Document objects]
    G --> H[Prompt / context assembly]
    Q --> H
    H --> I[LLM]
    I --> J[Answer]
```

The vector store is one possible data source. A retriever can also call an external search API, query a database, search a document service, or combine multiple sources.

### Ingestion time versus query time

| Ingestion / indexing path | Query / retrieval path |
|---|---|
| Load source data | Receive user query |
| Normalize into `Document` objects | Search or query a source |
| Split into chunks | Rank/filter candidates |
| Generate embeddings when needed | Return relevant documents |
| Persist chunks, vectors, metadata | Pass selected context to the answer-generation step |

This distinction matters because you normally do not want to reload, split, and re-embed an entire knowledge base every time a user asks a question.

---

## 2. What Is a Retriever?

A **retriever** is a component that accepts a query and returns the documents considered relevant to that query.

Conceptually:

```text
Input:  user query (string)
Output: list[Document]
```

A LangChain `Document` contains:

- `page_content`: the text to use or inspect.
- `metadata`: associated information such as source URL, file path, title, page, tenant, product ID, date, or permissions-related attributes.
- `id`: an optional identifier in the current `Document` model and in many integrations.

A retriever does **not** have to store documents itself. It is an interface over retrieval behavior. A vector store can be converted into a retriever, but an API-backed Wikipedia searcher can also be a retriever.

### 2.1 The retriever as a search function

```mermaid
flowchart LR
    Q[Query string] --> R[Retriever]
    R <--> S[(Data source / search index)]
    R --> D[Document 1]
    R --> E[Document 2]
    R --> F[Document 3]
```

For example, if a user asks:

> What were the major effects of climate change on coastal cities?

A retriever might return:

- A report about sea-level rise.
- A study about coastal flooding.
- A document about saltwater intrusion.

The retriever is not expected to write the final answer. It returns source material. A later component (usually an LLM in a RAG pipeline) reads the returned documents and generates an answer.

### 2.2 A retriever is more general than a vector store

A vector store has responsibilities related to vector storage and vector search. A retriever only promises the retrieval interface.

| Vector store | Retriever |
|---|---|
| Stores and searches embedded data (depending on implementation). | Returns relevant documents for a query. |
| Often exposes methods such as `add_documents()` and `similarity_search()`. | Exposes the standard retriever invocation interface. |
| Is a particular kind of retrieval backend. | Can wrap a vector store, search API, database, lexical index, or multiple retrievers. |
| Can usually be adapted with `.as_retriever()`. | Does not necessarily support ingestion or storage. |

### 2.3 Retrievers are Runnables

This is an important connection to the Runnable abstraction from the earlier chapters.

LangChain's current `BaseRetriever` extends the Runnable interface. Its standard methods include:

- `invoke(query)` — retrieve documents for one query synchronously.
- `ainvoke(query)` — asynchronous retrieval.
- `batch([...])` — process multiple inputs.
- `abatch([...])` — asynchronous batch processing.

Because a retriever is a Runnable, it can be connected to prompts, models, parsers, and other Runnables using LCEL.

```mermaid
flowchart LR
    A[Question] --> B[Retriever Runnable]
    B --> C[Format documents]
    C --> D[Prompt Runnable]
    D --> E[Chat model Runnable]
    E --> F[Output parser]
    F --> G[Answer]
```

Example:

```python
query = "What is a vector store?"
documents = retriever.invoke(query)

for document in documents:
    print(document.page_content)
    print(document.metadata)
```

### 2.4 Implementing a custom retriever

If you have a data source or retrieval strategy that does not have a ready-made integration, you can implement `BaseRetriever`.

```python
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever


class FirstDocumentsRetriever(BaseRetriever):
    documents: list[Document]
    k: int = 3

    def _get_relevant_documents(self, query: str) -> list[Document]:
        # Replace this simple placeholder selection with real search logic.
        return self.documents[: self.k]
```

This example deliberately returns the first `k` documents; it is not a relevance algorithm. A real implementation would use your search service, database query, ranking function, or domain-specific selection rules.

If your backend has a native asynchronous API, you can also implement `_aget_relevant_documents`. Otherwise, the base interface can provide its default async behavior, which may delegate to synchronous work depending on the implementation.

**Engineering takeaway:** the standardized contract is valuable because downstream code can depend on `invoke()` and a list of `Document` objects instead of knowing the details of each backend.

---

## 3. Two Ways to Classify Retrievers

The lecture presents two independent classification axes. They are useful mental models, not an exhaustive or mutually exclusive taxonomy.

### 3.1 Classification by data source

Ask: **Where does the retriever obtain its documents?**

| Data source | Example | What it does |
|---|---|---|
| Wikipedia | `WikipediaRetriever` | Searches Wikipedia and returns matching article content. |
| Vector store | `VectorStoreRetriever` | Uses an embedding-based vector store to retrieve semantically similar documents. |
| Research-paper index / archive | arXiv or PubMed integrations | Searches a corpus of research publications. |
| Web search service | Tavily, Exa, Perplexity, Apify, and similar integrations | Calls an external search service and converts results to documents or a similar result format. |
| Enterprise search index | Azure AI Search, Amazon Knowledge Bases, Elasticsearch, and similar systems | Queries an organization's indexed content. |
| Custom backend | Your own API, database, or service | Implements application-specific retrieval behavior. |

The exact integration list changes over time. The official [retriever integrations directory](https://docs.langchain.com/oss/python/integrations/retrievers) is the current catalog; it is much larger than the finite list shown in the older video.

### 3.2 Classification by search strategy

Ask: **How does the retriever decide which documents to return?**

| Strategy | Core idea | Problem it helps with |
|---|---|---|
| Similarity search | Rank candidates by similarity to the query. | General semantic lookup. |
| MMR | Balance query relevance with diversity among selected results. | Redundant top results. |
| Multi-query | Generate several query formulations and combine their retrieved results. | Ambiguous, broad, or vocabulary-mismatched queries. |
| Contextual compression | Retrieve candidates, then retain or rerank only query-relevant content. | Long documents containing mixed or irrelevant material. |
| Self-query | Use an LLM to translate a natural-language request into a structured search query and metadata filters. | Queries containing constraints such as year, category, location, or author. |
| Parent-document | Search small child chunks but return larger parent context. | Precise matching where the answer needs surrounding context. |
| Ensemble / hybrid | Combine results from multiple retrieval systems or signals. | Lexical and semantic retrieval complement each other. |

These axes can be combined. For example, MMR is a strategy that can run over a vector store. Multi-query can wrap a vector-store retriever. Contextual compression can wrap a retriever backed by an external search API.

---

## 4. Wikipedia Retriever

### 4.1 What it does

The `WikipediaRetriever` is a source-specific retriever. It takes a query, searches Wikipedia through its API/library integration, and returns relevant article content as LangChain `Document` objects.

The lecture's example query is a question about the geopolitical history of India and Pakistan from a particular perspective. The retriever searches Wikipedia and returns the top matching article content.

### 4.2 Why it is a retriever, not merely a document loader

A document loader typically loads a resource you have already selected, such as a known URL or file.

A retriever accepts a query and performs selection/search to decide **which** resources to return. `WikipediaRetriever` does not simply load every article on Wikipedia. It queries the source, selects matching results, and returns those results.

### 4.3 Current Python example

Install the integration and its Wikipedia dependency:

```bash
pip install -U langchain-community wikipedia
```

```python
from langchain_community.retrievers import WikipediaRetriever

retriever = WikipediaRetriever(
    top_k_results=3,
    lang="en",
    doc_content_chars_max=4_000,
)

documents = retriever.invoke(
    "The geopolitical history of India and Pakistan"
)

for document in documents:
    print(document.metadata)
    print(document.page_content[:500])
```

Useful constructor settings include:

| Setting | Meaning |
|---|---|
| `top_k_results` | Maximum number of article results to retrieve. |
| `lang` | Wikipedia language edition, such as `en`. |
| `doc_content_chars_max` | Maximum article text length exposed by the wrapper. |
| `load_all_available_meta` | Whether to include additional metadata where available. |

Check the current class reference for the complete signature and behavior.

### 4.4 What search strategy does it use?

The lecture characterizes this as keyword-oriented search rather than embedding-based semantic similarity. That is a useful distinction for this example:

- It does not need you to embed all of Wikipedia into your own vector store first.
- The external source/API performs the search.
- The matching behavior is not equivalent to a vector search over your own embeddings.

Do not assume every external search integration is purely keyword-based, though. Different services may use lexical search, semantic ranking, neural retrieval, knowledge graphs, or combinations of these.

### 4.5 When to use it

Use a source-specific retriever when the source itself is the right source of truth and you want to query it at runtime. Examples include public encyclopedias, research indexes, search APIs, or an enterprise search service.

Be mindful of network latency, service limits, source freshness, result quality, and licensing/usage requirements.

---

## 5. Vector Store Retriever

This is the standard retriever pattern for a RAG system whose documents have already been embedded and stored in a vector store.

### 5.1 How it works

Suppose the knowledge base contains documents about LangChain, embeddings, vector stores, and RAG.

At ingestion time:

1. Documents are split into chunks.
2. Each chunk is passed through an embedding model.
3. The resulting vector and associated document metadata are stored in a vector store.

At query time:

1. The user submits a natural-language question.
2. The same compatible embedding model embeds the question.
3. The vector store searches for nearby document vectors.
4. The top matching documents are returned.

```mermaid
flowchart TD
    subgraph Indexing
        A[Text chunks] --> B[Document embedding model]
        B --> C[(Vector store: vectors + text + metadata)]
    end

    subgraph Retrieval
        Q[User query] --> E[Query embedding model]
        E --> F[Vector search]
        C --> F
        F --> G[Top matching Documents]
    end
```

The query embedding model must be compatible with the document embedding model used during indexing. “Compatible” generally means the same embedding space/model configuration, not merely the same vector dimension.

### 5.2 Why use a retriever if the vector store already has `similarity_search()`?

The lecture raises this exact question.

Direct vector-store search:

```python
documents = vector_store.similarity_search(
    query="What is Chroma used for?",
    k=4,
)
```

Retriever interface:

```python
retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4},
)

documents = retriever.invoke("What is Chroma used for?")
```

For this simple case, the results are conceptually equivalent. The retriever's benefit is the standardized Runnable interface and the ability to plug in retrieval strategies behind the same contract.

### 5.3 Current `as_retriever()` options

The core vector-store API documents three common search types:

| `search_type` | Behavior | Useful settings |
|---|---|---|
| `similarity` | Standard similarity search. This is the default. | `k`, metadata `filter` (backend-dependent). |
| `mmr` | Selects relevant but diverse documents using Maximum Marginal Relevance. | `k`, `fetch_k`, `lambda_mult`, filter. |
| `similarity_score_threshold` | Returns results whose relevance score meets the configured threshold. | `score_threshold`, plus backend-specific search options. |

Example:

```python
retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={
        "k": 5,
        "filter": {"department": "engineering"},
    },
)

documents = retriever.invoke("How does our deployment process work?")
```

The metadata filter syntax and supported operators vary by vector-store provider. Do not assume that a filter written for Chroma will work unchanged with every other backend.

### 5.4 Important parameters

| Parameter | Meaning |
|---|---|
| `k` | Number of final documents to return. Common default is 4, though provider wrappers may differ. |
| `fetch_k` | Number of initial candidates passed to the MMR selection step. It is not the final result count. |
| `lambda_mult` | MMR balance between relevance and diversity. `1` favors relevance; `0` favors diversity. |
| `score_threshold` | Minimum relevance threshold for the threshold-based search mode. Score scale/direction depends on the backend's relevance-score implementation. |
| `filter` | Metadata constraint applied by the vector-store search backend. |

### 5.5 A key distinction: similarity score versus distance

The lecture's previous vector-store example noted that a smaller distance can mean a closer vector. That is true for a distance value such as cosine distance. However, not every API returns the same kind of score:

- A **distance** often gets smaller as items become closer.
- A **similarity** or normalized **relevance score** often gets larger as items become more relevant.
- Some integrations expose raw backend scores whose scale is provider-specific.

Always inspect the method's documentation and the returned value's definition. Never assume “lower is always better” or “higher is always better” without checking.

### 5.6 When the vector-store retriever is appropriate

It is a good baseline when:

- Your documents are already indexed in a vector store.
- Queries are primarily natural-language questions.
- You want semantic similarity retrieval.
- You need a standard interface that can be inserted into a Runnable pipeline.

It is not automatically the best strategy for every dataset. Exact identifiers, part numbers, error codes, legal citations, and rare names can be better served by lexical retrieval or hybrid search.

---

## 6. Maximum Marginal Relevance (MMR)

### 6.1 The problem: top results can be repetitive

Imagine a knowledge base with five documents about climate change:

- D1: Arctic glaciers are melting rapidly.
- D2: Arctic glaciers are melting at an alarming rate.
- D3: Deforestation is accelerating climate change.
- D4: Climate-driven wildfires are becoming more severe.
- D5: Sea-level rise threatens coastal cities.

The query is:

> What are the adverse effects of climate change?

A simple similarity search may return D1, D2, and D3. That result set is relevant, but D1 and D2 convey almost the same information. A more useful set might return D1, D3, and D4, providing several distinct effects.

This is the problem MMR addresses: **relevance alone can create redundant results.**

### 6.2 What MMR does

Maximum Marginal Relevance selects documents that are:

1. Relevant to the query.
2. Different from documents already selected.

It first chooses a highly relevant document. For each next selection, it balances the candidate's relevance to the query against its similarity to the documents already selected.

### 6.3 The conceptual formula

A common form of the MMR objective is:

\[
\operatorname*{arg\,max}_{d \in R \setminus S}
\left[
\lambda \cdot \operatorname{Sim}(d,q)
-(1-\lambda)\cdot\max_{s\in S}\operatorname{Sim}(d,s)
\right]
\]

Where:

- `q` is the user query.
- `R` is the initial candidate set.
- `S` is the set of documents already selected.
- `Sim(d, q)` measures relevance of candidate `d` to the query.
- `Sim(d, s)` measures similarity between the candidate and an already-selected result.
- `λ` controls the relevance/diversity trade-off.

The first term rewards query relevance. The second term penalizes redundancy with already-selected documents.

### 6.4 Understanding lambda in LangChain

LangChain exposes this setting as `lambda_mult`.

| `lambda_mult` | Behavior |
|---:|---|
| `1.0` | Maximum emphasis on relevance; MMR behaves much like ordinary similarity ranking. |
| `0.75` | Strong relevance preference with some diversity. |
| `0.5` | Balanced relevance and diversity. |
| `0.25` | Stronger diversity preference. |
| `0.0` | Maximum diversity emphasis among the fetched candidates. |

The video correctly explains the direction of the parameter: moving down from 1 generally increases diversity. Do not confuse `lambda_mult` with `k` or `fetch_k`.

### 6.5 Current LangChain code

The same pattern works with any vector-store integration whose implementation supports the relevant MMR operation.

```python
retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 3,              # final result count
        "fetch_k": 20,       # candidate pool considered by MMR
        "lambda_mult": 0.35,
    },
)

documents = retriever.invoke(
    "What are the adverse effects of climate change?"
)
```

A larger `fetch_k` gives MMR a larger pool from which to choose, but can increase retrieval work. If `fetch_k` is too small, the system may not have a sufficiently diverse candidate set to select from.

### 6.6 When to use MMR

MMR is especially useful when:

- Documents contain repeated explanations or near-duplicates.
- A broad question needs multiple aspects or perspectives.
- A chatbot should gather evidence from different sections of a knowledge base.
- You want to reduce the risk that all retrieved context repeats the same point.

It is less useful when the user specifically wants several highly similar examples, such as “show me five examples of the same API error.” In that scenario, diversity may be undesirable.

### 6.7 Important nuance

MMR does not guarantee factual completeness or perfect topic coverage. It is a selection strategy over an existing candidate pool. It cannot return a relevant document that the initial search never retrieved.

```mermaid
flowchart TD
    Q[Query] --> S[Initial vector similarity search]
    S --> C[Candidate pool: fetch_k]
    C --> M[MMR selection]
    M --> D[Final diverse set: k documents]
```

---

## 7. Multi-Query Retriever

### 7.1 The problem: one query may not express the user's intent clearly

The lecture uses a health-related example:

> How can I stay healthy?

That question could refer to:

- Nutrition: what should I eat?
- Exercise: how often should I work out?
- Mental well-being: how can I manage stress?
- Sleep and lifestyle habits.

A single embedding search may emphasize one interpretation or miss relevant documents because the user's wording differs from the wording in the knowledge base.

### 7.2 Core idea

Multi-Query retrieval uses an LLM to generate several alternative search queries from the original user query.

For example:

```text
Original: How can I stay healthy?

Generated query 1: What foods support a balanced and nutritious diet?
Generated query 2: What exercise routine supports long-term physical health?
Generated query 3: Which daily habits improve mental and physical well-being?
Generated query 4: How much sleep is recommended for general health?
```

Each generated query is passed to a base retriever. The returned document lists are merged, and duplicate documents are removed.

### 7.3 Flow diagram

```mermaid
flowchart TD
    Q[Original user query] --> L[LLM query expansion]
    L --> Q1[Query 1]
    L --> Q2[Query 2]
    L --> Q3[Query 3]
    L --> Q4[Query 4]
    Q1 --> R[Base retriever]
    Q2 --> R
    Q3 --> R
    Q4 --> R
    R --> M[Merge result lists]
    M --> U[Remove duplicate documents]
    U --> O[Combined retrieved documents]
```

### 7.4 Why it can improve retrieval

Different queries can expose different concepts and vocabulary. A query about “energy levels” may be too vague, but an LLM can generate related formulations about nutrition, exercise, sleep, and hydration.

A multi-query approach can therefore improve recall: it may find relevant documents that one query alone would miss.

### 7.5 Current LangChain v1 example

The video uses the older path `langchain.retrievers`. Under LangChain v1, `MultiQueryRetriever` is part of `langchain-classic`.

```bash
pip install -U langchain-classic langchain-openai
```

```python
from langchain_classic.retrievers import MultiQueryRetriever
from langchain_openai import ChatOpenAI

base_retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 5},
)

query_model = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0,
)

multi_query_retriever = MultiQueryRetriever.from_llm(
    retriever=base_retriever,
    llm=query_model,
    include_original=True,
)

documents = multi_query_retriever.invoke(
    "How can I improve my energy levels and maintain balance?"
)
```

The model name is illustrative; select a model supported by your provider account. `include_original=True` ensures the original query also participates in retrieval. The reference documents `from_llm()` and the `include_original` option.

### 7.6 What happens internally?

The wrapper performs approximately these operations:

1. Receives the original query.
2. Calls the LLM to generate query variations.
3. Runs the base retriever for each generated query.
4. Collects the resulting documents.
5. Produces a unique union of the results.

It is a retriever wrapper. The base retriever still performs the actual search. The LLM is responsible for query generation, not for directly selecting the final source documents.

### 7.7 Trade-offs and failure cases

| Benefit | Cost or risk |
|---|---|
| Can improve recall across different phrasings. | Adds an LLM call, latency, and token cost. |
| Can address vocabulary mismatch. | Generated queries can drift away from the original intent. |
| Can retrieve multiple aspects of a broad request. | Duplicate merging may remove useful near-duplicates or fail to identify semantically duplicated content, depending on document identity logic. |
| Can be combined with MMR or another base retriever. | More result lists can create a large candidate pool that needs reranking or filtering. |

**Important correction to the lecture's simplified description:** query expansion can help clarify a query, but it cannot know the user's intended meaning with certainty. “How can I stay healthy?” may require a clarification question in a high-stakes or personalized health context rather than blindly expanding every possible interpretation.

### 7.8 When to use it

Use Multi-Query retrieval when the query is broad, ambiguous, or likely to be expressed differently from the source documents. It is often unnecessary for precise queries containing a unique product ID, code symbol, error code, or exact quoted phrase.

---

## 8. Contextual Compression Retriever

### 8.1 The problem: a relevant document can contain mostly irrelevant text

Imagine a stored document containing:

> The Grand Canyon is a famous natural landmark. Photosynthesis is the process by which plants convert light energy into chemical energy. Many tourists visit the Grand Canyon every year.

The user's query is:

> What is photosynthesis?

A normal retriever may correctly select the document because it contains information about photosynthesis. However, returning the entire paragraph also gives the user unrelated material about the Grand Canyon.

This becomes more significant when chunks are long or contain mixed topics.

### 8.2 Core idea

Contextual Compression wraps a base retriever and a document compressor.

1. The base retriever finds candidate documents.
2. The compressor receives the query and those documents.
3. The compressor extracts, filters, or reranks content according to relevance.
4. The system returns compressed documents or document excerpts.

```mermaid
flowchart TD
    Q[User query] --> R[Base retriever]
    S[(Document store / vector index)] <--> R
    R --> D[Candidate documents]
    Q --> C[Compressor]
    D --> C
    C --> F[Relevant extracts / filtered documents]
    F --> P[Prompt context]
```

### 8.3 The two parts

| Part | Responsibility |
|---|---|
| Base retriever | Finds candidate documents. It may use similarity search, MMR, or another retrieval method. |
| Document compressor | Keeps, extracts, filters, or reranks the parts that matter for the query. |

The lecture demonstrates an LLM-based extractor (`LLMChainExtractor`). Other compressor types can use embeddings, cross-encoders, or listwise LLM ranking.

### 8.4 Current LangChain v1 example

The Contextual Compression wrapper and classic document compressor utilities are currently in `langchain-classic`.

```bash
pip install -U langchain-classic langchain-openai
```

```python
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import LLMChainExtractor
from langchain_openai import ChatOpenAI

base_retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 8},
)

compression_model = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0,
)

compressor = LLMChainExtractor.from_llm(compression_model)

compression_retriever = ContextualCompressionRetriever(
    base_retriever=base_retriever,
    base_compressor=compressor,
)

documents = compression_retriever.invoke(
    "What is photosynthesis?"
)

for document in documents:
    print(document.page_content)
    print(document.metadata)
```

The exact compressor and model options depend on the implementation. The important architecture is the wrapper: a retriever is composed with a compressor, and the result is still a retriever that can be invoked with a query.

### 8.5 Compression is not one single operation

The phrase “contextual compression” can cover different behaviors:

| Compressor behavior | What happens | Example |
|---|---|---|
| Extraction | Returns only relevant text spans. | Keep the sentence defining photosynthesis. |
| Filtering | Removes entire documents judged irrelevant. | Drop the Grand Canyon document if it contains no useful answer content. |
| Reranking | Reorders documents by query relevance, often retaining only the best few. | Move the most useful technical explanation to the top. |
| Embedding-based filtering | Drops candidates whose similarity/relevance falls below a threshold. | Remove clearly unrelated candidate chunks. |
| Cross-encoder reranking | Scores query-document pairs using a model that jointly processes both. | Re-rank an initial candidate set more carefully. |

### 8.6 When to use it

- Retrieved documents are long and contain mixed subjects.
- The context window is limited or expensive.
- A large candidate set needs pruning before being passed to the LLM.
- The RAG prompt includes irrelevant text that distracts the model.

### 8.7 Trade-offs and risks

Contextual compression is not free. LLM-based extraction can add an additional model call per document (or per batch, depending on implementation), and can increase both latency and cost. A compressor can also delete a qualifying sentence, exception, caveat, or citation that the answer actually needs.

For factual applications:

- Preserve source metadata and page/URL references.
- Inspect whether compressed output is traceable to the original source.
- Test whether the compressor retains qualifications, dates, units, and exceptions.
- Compare answer quality and cost before adopting it as a default stage.

### 8.8 Compression versus reranking

These terms are related but not interchangeable:

- **Reranking** usually changes the order of candidate documents based on a stronger relevance model.
- **Filtering** removes documents that do not meet a relevance criterion.
- **Extraction/compression** shortens the content within documents.

A pipeline can combine them, but each solves a different problem.

---

## 9. Other Retriever Patterns Mentioned in the Lecture

The lecture briefly names several additional retrievers. Here is the conceptual overview so the names are not left unexplained.

| Retriever / family | Core idea | When it is useful |
|---|---|---|
| `ParentDocumentRetriever` | Indexes smaller child chunks but returns their larger parent documents. | Precise retrieval needs more surrounding context for generation. |
| `MultiVectorRetriever` | Associates multiple vectors or searchable representations with a parent document. | One document needs to be found through several summaries, chunks, or modalities. |
| `SelfQueryRetriever` | Uses an LLM to turn natural language into a structured query, often including metadata filters. | “Find engineering RFCs from 2025 written by the database team.” |
| `TimeWeightedVectorStoreRetriever` | Combines relevance with recency/time decay. | Recent conversation memories, activity feeds, or evolving notes. |
| `EnsembleRetriever` | Combines results from multiple retrievers using rank fusion, commonly weighted Reciprocal Rank Fusion (RRF). | Combining keyword/BM25 and vector search. |
| `MergerRetriever` | Merges lists returned by multiple retrievers. | Combining sources or retriever outputs without a full rank-fusion strategy. |
| BM25 / TF-IDF retrievers | Use lexical statistics and term matching rather than dense embeddings. | Exact words, names, identifiers, code symbols, and rare terminology. |
| `RePhraseQueryRetriever` | Rewrites a query before passing it to a base retriever. | Improving phrasing or aligning query language to the corpus. |
| `WikipediaRetriever` / arXiv / PubMed | Retrieve from a particular external knowledge source. | When that source is the intended source of truth. |

Many of these wrappers are documented under `langchain-classic` for Python LangChain v1. Provider-backed retrieval integrations may be packaged separately.

### 9.1 Parent-document retrieval: the small-chunk / large-context problem

There is a tension in chunk sizing:

- Small chunks can match a query precisely.
- Large chunks preserve surrounding explanations and context.

A parent-document strategy can index small children while storing a link to a larger parent. The system searches the children, then returns the corresponding parent content (or a configured parent section).

```mermaid
flowchart TD
    A[Large parent document] --> B[Split into child chunks]
    B --> C[Embed and index children]
    Q[User query] --> S[Search child vectors]
    C --> S
    S --> M[Find parent IDs]
    M --> P[Fetch parent documents]
    P --> O[Return parent context]
```

This can give the search step precision while giving the generation step enough context. It introduces storage and identity-management complexity: the child-to-parent relationship must remain consistent when documents are updated or deleted.

### 9.2 Self-query retrieval

A natural-language query can contain both a semantic question and structured constraints.

Example:

> Find design documents about caching written after 2024 by the platform team.

The LLM can translate that into something conceptually like:

```text
semantic query: caching design
metadata filters:
  team = "platform"
  year > 2024
```

This only works safely when the metadata schema is well-defined and the vector store supports the generated filter operations. Validate generated structured queries; do not let an LLM create arbitrary database queries without constraints.

### 9.3 Ensemble retrieval and Reciprocal Rank Fusion

Different retrieval methods have different strengths. For example:

- BM25 is useful when a query contains an exact API name, function name, identifier, or uncommon token.
- Dense vector search is useful when the query and document express the same idea using different words.

Ensemble retrieval combines ranked lists. A common technique is Reciprocal Rank Fusion:

\[
\operatorname{RRF}(d)=\sum_{r \in \text{retrievers}}\frac{w_r}{c+\operatorname{rank}_r(d)}
\]

`w_r` is the weight for a retriever, `c` is a smoothing constant, and `rank_r(d)` is the rank assigned to document `d` by retriever `r`. It combines rank positions rather than assuming all backend scores share the same scale.

---

## 10. Modern Retrieval Techniques Beyond the Lecture

The original lecture is a good introduction to retriever patterns, but modern RAG systems often combine several retrieval stages rather than choosing one retriever and stopping there.

### 10.1 Hybrid search: lexical + dense retrieval

Dense vector search is good at semantic similarity but can struggle with exact identifiers. Lexical retrieval can find exact terms but may miss synonyms and paraphrases.

A hybrid system retrieves candidates from both and merges/reranks them.

```mermaid
flowchart TD
    Q[User query] --> V[Dense vector search]
    Q --> B[BM25 / lexical search]
    V --> M[Candidate merge / rank fusion]
    B --> M
    M --> R[Optional reranker]
    R --> K[Top-k documents]
```

Use hybrid search when the corpus includes natural-language explanations mixed with exact names, SKUs, error codes, API endpoints, code symbols, legal sections, or product identifiers.

### 10.2 Two-stage retrieval and reranking

A common production pattern is:

1. **Candidate retrieval:** cheaply retrieve a wider set (for example, a few dozen candidates).
2. **Reranking:** use a stronger model to score query-document pairs and reorder the candidates.
3. **Context selection:** keep the best small set for the LLM.

Cross-encoder rerankers are useful because they evaluate the query and document together, rather than comparing independently generated embedding vectors alone. They are generally more expensive than the first-stage retrieval, so they are applied to a bounded candidate set.

### 10.3 Query rewriting and decomposition

Multi-Query retrieval is one form of query transformation. Other useful forms include:

- Rewriting conversational follow-ups into standalone queries using chat history.
- Decomposing a complex question into smaller sub-questions.
- Generating hypothetical answers or documents and searching with their embeddings (often called HyDE-style retrieval).
- Expanding abbreviations or domain-specific terminology.

These approaches should preserve the user's intent. Query transformation can introduce errors, so inspect generated queries during development and evaluate their retrieval results.

### 10.4 Metadata and access-control filtering

Modern retrieval is not only about semantic similarity. Production systems also need to respect:

- tenant or organization boundaries;
- document-level permissions;
- data classification;
- time ranges and version status;
- language, source type, project, or department.

Apply access-control constraints inside the trusted retrieval/data layer, not merely as a prompt instruction. Do not retrieve a document and hope the LLM will avoid disclosing it. Treat tenant and permission filters as correctness and security requirements.

### 10.5 Context-aware compression and parent-child retrieval

Contextual compression and parent-document retrieval attack different parts of the same context problem:

- Parent-child retrieval tries to return the right **surrounding source context** after matching a precise child chunk.
- Contextual compression tries to retain only the **query-relevant portions** of returned content.

They can be composed, but test whether compression removes context needed to interpret the parent section correctly.

### 10.6 Retrieval quality is measured, not guessed

Changing retrievers can improve results, but “more advanced” does not automatically mean “better.” Build a representative test set of questions and expected supporting documents.

Useful retrieval metrics include:

| Metric | What it measures |
|---|---|
| Recall@k | Whether relevant documents appear among the top `k` results. |
| Precision@k | How many of the top `k` results are relevant. |
| Mean Reciprocal Rank (MRR) | How highly the first relevant result appears. |
| nDCG@k | Ranking quality when relevance has graded levels. |
| Context precision / relevance | Whether retrieved context is useful rather than distracting. |
| Context recall | Whether the context contains the information needed to answer. |

Also measure operational outcomes: latency, embedding/search cost, LLM query-rewrite cost, reranking cost, number of tokens sent to the final model, and failure rates.

---

## 11. A Practical Retrieval Pipeline

A production retrieval pipeline can be built incrementally. Do not start with every advanced retriever at once.

### 11.1 A reasonable progression

```mermaid
flowchart TD
    A[Baseline vector similarity retriever] --> B[Build an evaluation set]
    B --> C{What is failing?}
    C -->|Repeated results| D[Try MMR]
    C -->|Exact terms missed| E[Add BM25 / hybrid search]
    C -->|Broad or ambiguous query| F[Try query rewriting / Multi-Query]
    C -->|Relevant docs too long| G[Try compression or smaller chunks]
    C -->|Need surrounding context| H[Try parent-child retrieval]
    D --> I[Evaluate retrieval + answer quality]
    E --> I
    F --> I
    G --> I
    H --> I
    I --> J[Keep only measurable improvements]
```

### 11.2 Baseline Runnable composition

This example assumes `retriever` has already been configured and a compatible chat model is available.

```python
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough


def format_documents(documents):
    return "\n\n".join(
        f"Source: {doc.metadata.get('source', 'unknown')}\n{doc.page_content}"
        for doc in documents
    )


prompt = ChatPromptTemplate.from_template(
    """Answer the question using only the supplied context.
If the context does not contain the answer, say that you do not know.

Context:
{context}

Question: {question}
"""
)

rag_chain = (
    {
        "context": retriever | format_documents,
        "question": RunnablePassthrough(),
    }
    | prompt
    | llm
    | StrOutputParser()
)

answer = rag_chain.invoke("How does our caching layer work?")
```

The retriever is a Runnable, which is why it can be placed directly in the LCEL mapping. This is the practical payoff of the common interface introduced earlier in the course.

### 11.3 Keep retrieval observable

During development, log or trace:

- the original user query;
- rewritten or generated queries, if any;
- retriever type and parameters;
- returned document IDs and source metadata;
- scores or ranks when available;
- compressed text and original source references;
- latency and cost for each stage.

Without this information, when a RAG answer is wrong it is difficult to tell whether the issue came from ingestion, chunking, retrieval, reranking, compression, prompt construction, or generation.

---

## 12. Common Pitfalls and Engineering Trade-offs

### 12.1 Thinking a retriever always scans every document

A retriever may call a vector index, a search engine, an external API, a database query, or a custom service. The lecture's “goes into the data source and scans documents” is a conceptual picture, not a promise that a production retriever performs a full linear scan.

### 12.2 Thinking every retriever is semantic

A retriever is defined by its input/output behavior, not by one specific search algorithm. Wikipedia search, BM25, database filters, web search, vector search, and hybrid retrieval can all be exposed through a retriever interface.

### 12.3 Confusing a retriever with a complete RAG system

A retriever returns source documents. A complete RAG pipeline also needs query preparation, prompt/context assembly, an LLM, output handling, and usually source attribution and evaluation.

### 12.4 Choosing a bigger `k` to fix every retrieval issue

Increasing `k` can improve recall but also introduces more irrelevant context, higher token usage, and more distraction. It may lower precision. Diagnose the actual failure before increasing `k`.

### 12.5 Using MMR when diversity is not the goal

MMR is useful when redundant results hurt. It may be counterproductive when the user explicitly wants multiple similar examples or near-duplicate records.

### 12.6 Overusing Multi-Query retrieval

Multiple LLM-generated queries increase cost and latency. Query expansion can drift, create noisy candidates, or repeat the same search in slightly different words. Start with a baseline and enable Multi-Query only when evaluation shows a recall problem that it can address.

### 12.7 Treating compression output as a perfect summary

An extractor can omit qualifications, exceptions, numbers, or source context. Preserve the original document reference and evaluate extraction quality. For high-stakes use cases, do not rely on a single LLM compression pass without validation.

### 12.8 Ignoring duplicate identity

The same content may be returned through several generated queries or different retrieval backends. Deduplication is easier and safer when documents have stable IDs or canonical source identifiers. Deduplicating only by `page_content` can merge separate sources that happen to contain identical text.

### 12.9 Assuming scores are comparable across backends

A cosine distance from one vector store, a relevance score from another, and a BM25 score are not necessarily on the same scale. Rank fusion avoids directly comparing raw scores, but any threshold still needs backend-specific interpretation.

### 12.10 Trusting model-generated search filters blindly

For Self-Query retrieval, constrain allowed metadata fields/operators and validate generated structured queries. Filters should be applied by the trusted backend. This is especially important for tenant isolation and access control.

### 12.11 Copying old imports into a new environment

The most important migration detail in this chapter is the v1 package split. Use `langchain_core` for the core retriever interface, `langchain_classic` for the legacy/general-purpose wrappers covered here, and the provider's integration package for source-specific integrations.

---

## 13. Connection to RepoLens and Threadline

### 13.1 RepoLens: retrieval over a code repository

RepoLens turns a repository into searchable chunks and retrieves source passages for a user's codebase question. The retriever stage is responsible for selecting likely-relevant code and documentation chunks before the answer model generates a response with citations.

Useful retrieval directions:

- **Vector search:** retrieve chunks that explain a concept even when the query uses different wording.
- **Lexical / BM25 search:** find exact symbols, filenames, environment variables, class names, and error strings.
- **Hybrid search:** combine semantic and lexical candidates; this is especially useful for code because exact identifiers matter.
- **MMR:** diversify results across files or modules when the first few matches all come from one repeated pattern.
- **Parent-child retrieval:** retrieve a small code region for matching, then include a larger function/class/file section to preserve context.
- **Metadata filters:** constrain by repository, branch, language, path, or commit SHA.

A code assistant also needs stable source identity. Keep path, line range, repository URL, and commit SHA in metadata so the final answer can link to the exact source revision.

### 13.2 Threadline: retrieval over conversation history

For a conversation assistant, retrieval can support long-term memory or search over older conversations, but retrieval should not replace the canonical recent conversation state.

Potential applications:

- Search older messages for a user-provided preference or prior decision.
- Use time-aware retrieval when recent decisions should outweigh old ones.
- Use metadata filters to restrict retrieval to a particular conversation or user-owned data.
- Use MMR to avoid returning several near-identical messages.
- Use compression to extract only the relevant passage while retaining its message ID and timestamp.

For a single active conversation, recent chronological messages and an explicit summary may remain more reliable than broad semantic retrieval. Treat retrieved conversation memories as evidence with source IDs, not as an unquestionable replacement for the current conversation record.

---

## 14. Revision Sheet

### One-line definitions

| Term | Remember it as |
|---|---|
| Retriever | Query in, relevant `Document` objects out. |
| `BaseRetriever` | Standard LangChain Core retriever interface; also a Runnable. |
| Vector-store retriever | Retriever adapter created from a vector store. |
| Wikipedia retriever | Source-specific retriever that searches Wikipedia. |
| MMR | Select relevant results while reducing redundancy among them. |
| Multi-Query | Generate multiple query formulations, retrieve for each, and merge results. |
| Contextual compression | Retrieve candidates, then filter/extract/rerank the content for the query. |
| Parent-document retrieval | Match small chunks but return larger parent context. |
| Self-query retrieval | Convert natural language into a semantic query plus structured metadata constraints. |
| Ensemble retrieval | Combine several retrievers, often with rank fusion. |
| Hybrid search | Combine lexical search and dense semantic search. |
| Reranking | Re-score/reorder a candidate set using a stronger relevance model. |

### Know the distinction

| Question | Correct mental model |
|---|---|
| Does a retriever have to store data? | No. It only needs to retrieve documents. |
| Is every retriever vector-based? | No. |
| Can a vector store become a retriever? | Yes, with `.as_retriever()`. |
| Does a retriever generate the final answer? | No. It returns documents for downstream components. |
| Why use a retriever instead of a direct vector-store method? | Standardization, Runnable composition, and pluggable search strategy. |
| What does MMR optimize? | Relevance plus diversity. |
| What does Multi-Query change? | It expands/rewrites the query set. |
| What does Contextual Compression change? | The returned document content or candidate set. |
| Which package contains `BaseRetriever`? | `langchain-core`. |
| Which package contains `MultiQueryRetriever` in v1? | `langchain-classic`. |
| Which package contains `WikipediaRetriever`? | `langchain-community`. |

### Parameter memory aid

```text
k             = final number of documents
fetch_k       = candidates considered by MMR
lambda_mult   = 1 -> relevance focus; 0 -> diversity focus
score_threshold = minimum accepted relevance score in threshold mode
```

---

## 15. Knowledge Check

Try to answer these before checking the answer key.

### Questions

1. What does a retriever accept as input, and what does it return?
2. Why is a retriever more general than a vector store?
3. What makes a retriever a Runnable in LangChain?
4. What is the difference between a document loader and a Wikipedia retriever?
5. Can a retriever use a search API instead of a vector database?
6. What is the main problem MMR is designed to reduce?
7. In LangChain, what does `lambda_mult=1` favor? What does `lambda_mult=0` favor?
8. What is the difference between `k` and `fetch_k` in an MMR retriever?
9. How does Multi-Query retrieval process one original query?
10. Why can Multi-Query retrieval improve recall?
11. What are two downsides of Multi-Query retrieval?
12. What are the two main components inside a Contextual Compression Retriever?
13. How is reranking different from extraction-based compression?
14. Why might small child chunks be used with larger parent documents?
15. What is Self-Query retrieval trying to do with metadata?
16. Why can hybrid retrieval outperform vector-only retrieval for code search?
17. Why should you not compare raw scores from unrelated search backends directly?
18. In LangChain v1, where do `BaseRetriever`, `MultiQueryRetriever`, and `WikipediaRetriever` live?

### Answer key

1. It accepts a query (normally a string) and returns a list of `Document` objects.
2. A retriever only promises retrieval behavior; it does not need to own or store the corpus. A vector store is one possible backend.
3. It follows the Runnable interface and supports methods such as `invoke`, `ainvoke`, `batch`, and `abatch`.
4. A loader generally loads a selected resource; a Wikipedia retriever searches for relevant articles in response to a query.
5. Yes. A retriever can query external APIs, search systems, databases, or other sources.
6. Redundant or near-duplicate documents in the top results.
7. `1` favors relevance; `0` favors diversity.
8. `k` is the final number returned; `fetch_k` is the candidate pool considered by MMR.
9. It generates several query variants, retrieves results for each, merges result lists, and removes duplicates.
10. Different formulations may match relevant content that the original wording missed.
11. More LLM cost/latency and the possibility of query drift or noisy candidates.
12. A base retriever and a document compressor.
13. Reranking changes candidate order; extraction compression shortens document content by retaining relevant portions.
14. Small chunks improve matching precision; parent context preserves surrounding information needed to understand the match.
15. It translates natural-language constraints into structured filters/search criteria.
16. BM25 can match exact symbols, identifiers, and rare strings while vector search captures semantic similarity.
17. Their scales and meanings may differ; rank fusion is safer when combining incomparable score systems.
18. `BaseRetriever` is in `langchain-core`; `MultiQueryRetriever` is in `langchain-classic`; `WikipediaRetriever` is in `langchain-community`.

---

## 16. Hands-on Exercises

### Exercise 1 — Build a baseline vector retriever

Use a small corpus of 10–20 documents. Create a vector store and expose it through `.as_retriever()`. Run at least five questions and inspect the returned `page_content` and metadata.

**Goal:** understand the query-to-documents interface without an LLM answer-generation step.

### Exercise 2 — Compare direct search with retriever invocation

Run the same query with `vector_store.similarity_search()` and with `vector_store.as_retriever().invoke()`. Compare results, parameters, and integration ergonomics.

**Goal:** understand why the retriever abstraction exists even when direct vector-store search is available.

### Exercise 3 — Tune MMR

Run the same query with:

- ordinary similarity search;
- MMR with `lambda_mult=0.75`;
- MMR with `lambda_mult=0.35`;
- MMR with `lambda_mult=0.0`.

Inspect whether the results become more diverse and whether relevance drops too far.

**Goal:** develop intuition for relevance/diversity trade-offs.

### Exercise 4 — Tune `fetch_k`

Keep `k=5` and compare `fetch_k=10`, `20`, and `50`.

**Goal:** understand why a larger MMR candidate pool can increase the chance of finding diverse results, while potentially increasing retrieval work.

### Exercise 5 — Implement Multi-Query retrieval

Choose a broad question over your corpus. Compare the baseline retriever with `MultiQueryRetriever`. Print or trace generated queries if your chosen setup exposes them; otherwise create a query-generation Runnable separately for inspection.

**Goal:** verify whether query expansion improves recall rather than simply returning more documents.

### Exercise 6 — Test query drift

Ask a vague or overloaded query. Inspect generated variants and identify whether the LLM introduces assumptions that were not present in the original request.

**Goal:** understand why generated queries need to preserve user intent.

### Exercise 7 — Apply contextual compression

Create documents that contain two or three unrelated topics in the same chunk. Retrieve one mixed-topic document and compare its original content with the compressed output.

**Goal:** inspect whether the compressor keeps enough evidence and removes irrelevant text.

### Exercise 8 — Preserve citations through compression

Attach source URL, document ID, and page/line metadata to each document. Verify that compressed results retain the source identity required to cite the original evidence.

**Goal:** ensure compression does not break traceability.

### Exercise 9 — Compare lexical, vector, and hybrid retrieval

Create a corpus containing both conceptual explanations and exact identifiers (for example, `RunnablePassthrough`, `HTTP 429`, `ERR_CONNECTION_RESET`, or a specific function name). Compare BM25, vector, and hybrid candidate lists.

**Goal:** learn where dense retrieval and lexical retrieval complement each other.

### Exercise 10 — Build a small retrieval evaluation set

Write 15–20 representative questions and label which document IDs should be retrieved for each. Compare Recall@k, Precision@k, and MRR for the baseline and each advanced strategy.

**Goal:** choose retrieval strategies from evidence instead of intuition.

---

## 17. Source and Further Reading

### Current official LangChain references

1. [Retriever integrations — LangChain Python](https://docs.langchain.com/oss/python/integrations/retrievers)
2. [BaseRetriever — LangChain Core API](https://reference.langchain.com/python/langchain-core/retrievers/BaseRetriever)
3. [VectorStoreRetriever — LangChain Core API](https://reference.langchain.com/python/langchain-core/vectorstores/base/VectorStoreRetriever)
4. [VectorStore.as_retriever() — LangChain Core API](https://reference.langchain.com/python/langchain-core/vectorstores/base/VectorStore/as_retriever)
5. [LangChain v1 migration guide](https://docs.langchain.com/oss/python/migrate/langchain-v1)
6. [WikipediaRetriever — langchain-community API](https://reference.langchain.com/python/langchain-community/retrievers/wikipedia/WikipediaRetriever)
7. [MultiQueryRetriever — langchain-classic API](https://reference.langchain.com/python/langchain-classic/retrievers/multi_query/MultiQueryRetriever)
8. [ContextualCompressionRetriever — langchain-classic API](https://reference.langchain.com/python/langchain-classic/retrievers/contextual_compression/ContextualCompressionRetriever)
9. [LLMChainExtractor — langchain-classic API](https://reference.langchain.com/python/langchain-classic/retrievers/document_compressors/chain_extract/LLMChainExtractor)
10. [EnsembleRetriever — langchain-classic API](https://reference.langchain.com/python/langchain-classic/retrievers/ensemble/EnsembleRetriever)

### How to use these notes

The most valuable sequence is:

1. Understand the `BaseRetriever` contract and the `Document` output.
2. Build and inspect a baseline vector-store retriever.
3. Try MMR when results are repetitive.
4. Try Multi-Query when query phrasing limits recall.
5. Try compression or reranking when candidates are noisy or too long.
6. Evaluate every change against a fixed question set.

Do not memorize retriever class names as isolated facts. Understand **which retrieval failure each strategy is designed to address**. That is what lets you choose the right component when building a RAG system.
