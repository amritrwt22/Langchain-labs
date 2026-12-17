# LangChain Study Notes: Vector Stores and Chroma

> **Purpose:** Detailed engineering notes based on the lecture transcript, updated against the current LangChain and Chroma documentation as of **17 December 2026**. The lecture's sequence and examples are preserved; modern API corrections and additional concepts are marked separately.

---

## Table of contents

- [0. Current documentation directory](#0-current-documentation-directory)
- [1. Where vector stores fit in RAG](#1-where-vector-stores-fit-in-rag)
- [2. Why do we need vector stores? The movie recommender example](#2-why-do-we-need-vector-stores-the-movie-recommender-example)
- [3. Embeddings: turning meaning into vectors](#3-embeddings-turning-meaning-into-vectors)
- [4. The three engineering challenges](#4-the-three-engineering-challenges)
- [5. What exactly is a vector store?](#5-what-exactly-is-a-vector-store)
- [6. Similarity metrics: cosine, L2, and inner product](#6-similarity-metrics-cosine-l2-and-inner-product)
- [7. Indexing and Approximate Nearest Neighbour Search](#7-indexing-and-approximate-nearest-neighbour-search)
- [8. Core capabilities of a vector store](#8-core-capabilities-of-a-vector-store)
- [9. Vector store vs vector database](#9-vector-store-vs-vector-database)
- [10. Vector stores in LangChain](#10-vector-stores-in-langchain)
- [11. Chroma: concepts and data model](#11-chroma-concepts-and-data-model)
- [12. Chroma with current LangChain APIs](#12-chroma-with-current-langchain-apis)
- [13. Search, scores, filters, and retrievers](#13-search-scores-filters-and-retrievers)
- [14. CRUD operations and document IDs](#14-crud-operations-and-document-ids)
- [15. What the lecture simplifies or gets outdated](#15-what-the-lecture-simplifies-or-gets-outdated)
- [16. Choosing a vector store](#16-choosing-a-vector-store)
- [17. Applying this to RepoLens and Threadline](#17-applying-this-to-repolens-and-threadline)
- [18. Common mistakes and debugging checklist](#18-common-mistakes-and-debugging-checklist)
- [19. Revision sheet](#19-revision-sheet)
- [20. Knowledge check](#20-knowledge-check)
- [21. Hands-on exercises](#21-hands-on-exercises)
- [22. Official references](#22-official-references)

---

## 0. Current documentation directory

The LangChain ecosystem has a large and changing set of vector-store integrations. The integration catalogue is the most reliable index of what is currently supported; it also records which capabilities differ between adapters.

| Component / integration | What it is useful for | Current documentation |
|---|---|---|
| LangChain `VectorStore` abstraction | Common interface used by vector-store integrations | [Vector store integrations](https://docs.langchain.com/oss/python/integrations/vectorstores) · [Python API reference](https://reference.langchain.com/python/langchain-core/vectorstores/base/VectorStore) |
| Chroma | Local embedded development, self-hosted use, and Chroma Cloud | [LangChain Chroma integration](https://docs.langchain.com/oss/python/integrations/vectorstores/chroma) · [Chroma docs](https://docs.trychroma.com/) |
| InMemoryVectorStore | Small experiments and tests; not a durable database | [LangChain vector-store guide](https://docs.langchain.com/oss/python/integrations/vectorstores) |
| FAISS | Local vector indexing and nearest-neighbour search library | [LangChain vector-store catalogue](https://docs.langchain.com/oss/python/integrations/vectorstores) |
| Pinecone | Managed vector database | [LangChain vector-store catalogue](https://docs.langchain.com/oss/python/integrations/vectorstores) |
| Qdrant | Vector database with local, self-hosted, and managed options | [LangChain vector-store catalogue](https://docs.langchain.com/oss/python/integrations/vectorstores) |
| Weaviate | Vector database with search and data-management features | [LangChain vector-store catalogue](https://docs.langchain.com/oss/python/integrations/vectorstores) |
| Milvus | Vector database designed for large-scale vector workloads | [LangChain vector-store catalogue](https://docs.langchain.com/oss/python/integrations/vectorstores) |
| PostgreSQL + pgvector | Vector search inside an existing PostgreSQL database | [LangChain vector-store catalogue](https://docs.langchain.com/oss/python/integrations/vectorstores) · [pgvector project](https://github.com/pgvector/pgvector) |
| MongoDB Atlas Vector Search | Vector retrieval alongside MongoDB data | [LangChain vector-store catalogue](https://docs.langchain.com/oss/python/integrations/vectorstores) |
| Elasticsearch / OpenSearch | Vector retrieval combined with search-engine capabilities | [LangChain vector-store catalogue](https://docs.langchain.com/oss/python/integrations/vectorstores) |
| Redis | Vector search alongside Redis data structures and search | [LangChain vector-store catalogue](https://docs.langchain.com/oss/python/integrations/vectorstores) |
| Astra DB | Managed database with vector-search integration | [LangChain vector-store catalogue](https://docs.langchain.com/oss/python/integrations/vectorstores) |

**Important:** This is a representative directory, not a complete fixed list. LangChain's catalogue is actively maintained. Do not assume that every backend implements every optional method or behaves identically just because it has a LangChain adapter.

### The modern package split

The lecture's imports are from an older LangChain API layout. Current integrations generally live in separate packages. For this lesson, the main packages are:

```bash
pip install -U langchain-core langchain-chroma langchain-openai
```

```python
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
```

Do not copy the old import below into a new project:

```python
# Legacy import shown in many older tutorials; do not use for new code.
from langchain.vectorstores import Chroma
```

---

## 1. Where vector stores fit in RAG

The lecture introduces vector stores as one of the key RAG components. The important thing is to understand the complete data path rather than memorise a class name.

### Indexing / ingestion path

This happens before a user asks a question. Your application collects source content, prepares it, converts it into vectors, and stores those vectors with the text and metadata needed later.

```mermaid
flowchart TD
    A[Source data: PDFs, websites, code, databases] --> B[Document loaders]
    B --> C[Document objects]
    C --> D[Text splitters]
    D --> E[Chunks]
    E --> F[Embedding model]
    F --> G[Embedding vectors]
    E --> H[Text + metadata]
    G --> I[Vector store]
    H --> I
    I --> J[Vector index]
```

### Query / retrieval path

```mermaid
flowchart TD
    A[User question] --> B[Query embedding model]
    B --> C[Query vector]
    C --> D[Vector-store search]
    D --> E[Nearest chunk IDs]
    E --> F[Text + metadata]
    F --> G[Retriever]
    G --> H[Relevant context]
    H --> I[Prompt + LLM]
    I --> J[Grounded answer]
```

A vector store is therefore not the whole RAG system. It is the storage and retrieval component that helps locate relevant content. The retriever is the higher-level interface that decides how to fetch documents for the rest of the application.

### Roles of the components

| Component | Responsibility |
|---|---|
| Document loader | Gets source content into the application |
| Document | Standard representation containing `page_content` and `metadata` |
| Text splitter | Breaks large content into retrieval-sized chunks |
| Embedding model | Converts text into numerical vectors |
| Vector store | Stores vectors and associated records; searches for nearby vectors |
| Retriever | Exposes a retrieval operation to chains and applications; can add search strategy and configuration |
| LLM | Uses retrieved context to generate an answer |

**Key distinction:** the embedding model creates vectors; the vector store persists and searches them. Some vector-store clients can call an embedding function automatically, but embedding generation and vector storage remain separate responsibilities conceptually.

---

## 2. Why do we need vector stores? The movie recommender example

The lecture builds the motivation with a movie-catalogue website similar to IMDb.

### 2.1 The original catalogue

Imagine a database containing information about every movie:

- Movie ID and title
- Director
- Actors
- Genre
- Release date
- Other structured information, such as box-office outcome

A conventional web application can expose this information through a backend API and render it in a frontend.

```mermaid
flowchart LR
    A[Movie database] --> B[Python backend / API]
    B --> C[Web frontend]
    C --> D[Movie page]
```

That works for ordinary catalogue operations. The next requirement is a movie recommender.

### 2.2 First attempt: keyword matching

Suppose a user opens the page for *Spider-Man*. The application wants to recommend similar movies such as *Iron Man* or *Captain America*.

A simple recommendation algorithm compares structured attributes:

- Same director?
- Same actor?
- Same genre?
- Similar release period?

If many attributes match, the system treats the two movies as similar.

This is easy to implement, but it has two major weaknesses.

**Weakness A — false similarity.** *My Name Is Khan* and *Kabhi Alvida Naa Kehna* share attributes such as director, a lead actor, release period, and broad genre. Yet a user looking for a story like *My Name Is Khan* may not consider *Kabhi Alvida Naa Kehna* a good recommendation. The matching attributes do not necessarily capture the actual story.

**Weakness B — missed similarity.** *Taare Zameen Par* and *A Beautiful Mind* can be considered similar at the level of their central themes: a protagonist faces a major challenge while having a notable ability or strength. Their directors, actors, release dates, and other obvious metadata do not match. A keyword-based system can miss this relationship.

The deeper issue is that structured attribute matching does not directly compare the semantic meaning of the movie plots.

### 2.3 Better idea: compare the plots

The next approach is:

1. Collect a plot summary for every movie.
2. Represent each plot as a numerical vector.
3. Compare the vectors.
4. Recommend movies whose plot vectors are closest to the current movie's plot vector.

The lecture assumes the application has collected the plots and added them to its movie dataset. A plot may contain thousands of words, so this is no longer a simple equality check across a handful of structured fields.

### 2.4 Why direct text comparison is difficult

A computer cannot simply compare two long passages character by character and infer whether their stories are alike. The task is semantic: the wording may differ while the underlying idea is similar.

For example:

- “A gifted child struggles at school because of an undiagnosed learning difficulty.”
- “A young student is misunderstood by teachers, despite having a remarkable artistic ability.”

The exact words differ, but the passages may describe related ideas.

Embeddings provide a way to represent text numerically so that semantic similarity can be approximated using vector-space operations.

---

## 3. Embeddings: turning meaning into vectors

An **embedding** is a numerical representation produced by an embedding model. The model maps an input such as a sentence, paragraph, or document into a fixed-length vector.

A vector might look conceptually like this:

```python
[
    0.018,
    -0.241,
    0.093,
    0.517,
    # ... many more dimensions
]
```

A vector can have hundreds or thousands of dimensions depending on the model. The numbers are not human-readable labels. Their usefulness comes from the geometry learned by the model: related pieces of content often end up closer in the embedding space under a suitable similarity metric.

### 3.1 From plot to vector

```mermaid
flowchart LR
    A[Movie plot text] --> B[Embedding model]
    B --> C[Fixed-length vector]
    C --> D[Vector index]
```

For the movie example, the application embeds every plot:

- `plot_spider_man` → `vector_spider_man`
- `plot_iron_man` → `vector_iron_man`
- `plot_movie_3` → `vector_movie_3`
- `plot_movie_4` → `vector_movie_4`

Once those vectors have been generated, the application can compare a query vector with the indexed vectors.

### 3.2 A simplified geometric picture

A 512-dimensional or 1,536-dimensional vector cannot be visualised directly on a normal screen. A 2D drawing is only an analogy:

```mermaid
flowchart TD
    subgraph Embedding_space[Conceptual vector space]
        A((Movie A)) --- B((Movie B))
        A --- C((Movie C))
        D((Movie D))
    end
```

If two vectors are close according to the selected metric, the system ranks them as similar. In a movie recommender, that can produce candidate movies whose plots are semantically related to the selected movie.

### 3.3 Important limitation

An embedding model does not produce a perfect, objective measurement of meaning. It produces a representation learned from training data and its training objective. Similarity results can still be wrong because of ambiguity, domain mismatch, model limitations, missing context, or an unsuitable chunking strategy.

Treat embeddings as a powerful retrieval signal, not as proof that two texts are truly equivalent.

---

## 4. The three engineering challenges

The lecture identifies three major implementation challenges. These explain why a vector store is useful.

### Challenge 1 — generating the embeddings

If the catalogue contains hundreds of thousands or millions of movies, each plot must be embedded. That raises questions about:

- API cost or local inference compute
- Rate limits and batch sizes
- Retry behaviour and failed batches
- Incremental ingestion when a movie is added or updated
- Avoiding duplicate embedding work
- Re-embedding when the embedding model or preprocessing strategy changes

Embedding generation is usually an ingestion-time operation. It is not necessary to re-embed every stored plot every time a user searches.

### Challenge 2 — storing vectors and their associated data

The application needs to persist more than a bare vector. It also needs to retain information that lets it identify and use the source record.

For a movie, one record might contain:

| Field | Example |
|---|---|
| ID | `movie:tt0133093` |
| Embedding | A fixed-length numerical vector |
| Document | The movie plot or chunk text |
| Metadata | Movie title, genre, release year, source, chunk number |

The vector store keeps the vector associated with the record's ID, text, and metadata. The text and metadata let the application turn a nearest-neighbour result into something useful, such as a movie title and a link to its page.

### Challenge 3 — efficient semantic search

Suppose the database has one million 784-dimensional vectors. A brute-force approach compares the query vector against every stored vector.

That involves work proportional to the number of vectors and their dimensionality: roughly `O(N × d)` for `N` vectors of dimension `d`. The system must then identify the top results.

This may be acceptable for a small dataset, but at larger scale a carefully selected index can reduce query latency.

The vector-store/indexing layer helps with all three challenges:

1. Integrates with embedding functions or accepts precomputed vectors.
2. Persists vector records and metadata.
3. Builds and queries indexes for efficient nearest-neighbour retrieval.

---

## 5. What exactly is a vector store?

A **vector store** is a system or library used to store vector representations and retrieve records based on vector similarity or distance.

A typical stored record contains:

```text
ID
├── Embedding vector
├── Original text / document (optional depending on design)
└── Metadata (optional)
```

The exact schema depends on the backend. Some systems store the text and metadata alongside the vector; others can store references or IDs and leave the original content in another database.

### 5.1 Why metadata matters

The vector is primarily used for similarity calculations. Metadata provides business context and lets the application constrain or interpret retrieval.

Example movie metadata:

```python
{
    "movie_id": "tt0133093",
    "title": "The Matrix",
    "genre": "science fiction",
    "release_year": 1999,
    "language": "English",
}
```

Example RAG metadata:

```python
{
    "source": "employee_handbook.pdf",
    "page": 12,
    "section": "Leave Policy",
    "document_id": "handbook-2026",
    "chunk_index": 4,
}
```

This makes it possible to do more than “find the nearest vectors.” For example:

- Find semantically relevant handbook chunks, but only from the 2026 handbook.
- Search relevant support articles only for a particular product.
- Recommend movies from a chosen language or genre.
- Retrieve chunks from a specific repository or branch.

### 5.2 Persistence: memory vs durable storage

The lecture introduces two broad choices:

| Mode | Meaning | Typical use |
|---|---|---|
| In-memory | Data is held in process memory and generally disappears when that process ends | Tests, demonstrations, temporary experiments |
| Persistent / disk-backed | Data survives normal process restarts | Local development and applications that need retained data |
| Remote / managed service | The application connects to a separate server or hosted database | Shared environments and production deployments |

Do not reduce this to “RAM for small projects, disk for enterprise.” Real systems may combine memory, disk, caches, replication, and object storage. Choose based on durability, deployment, concurrency, scale, operations, and cost requirements.

LangChain's `InMemoryVectorStore` is useful for examples and tests. Chroma can run in memory, persist locally, connect to a server, or connect to Chroma Cloud.

---

## 6. Similarity metrics: cosine, L2, and inner product

A vector store needs a rule for deciding which vectors are closest to a query vector. Common choices include cosine similarity, Euclidean distance (L2), and inner product.

### 6.1 Cosine similarity

Cosine similarity compares the angle between vectors:

\[
\text{cosine\_similarity}(A,B) = \frac{A \cdot B}{\|A\|\,\|B\|}
\]

It focuses on vector direction rather than magnitude. A larger cosine similarity generally indicates greater alignment.

### 6.2 Cosine distance

A common cosine-distance definition is:

\[
\text{cosine\_distance}(A,B) = 1 - \text{cosine\_similarity}(A,B)
\]

Here, a smaller distance means the vectors are closer.

### 6.3 Euclidean distance (L2)

\[
D_{L2}(A,B) = \sqrt{\sum_i (A_i-B_i)^2}
\]

It measures straight-line distance between points. Some implementations use **squared** L2 distance and omit the square root because it preserves the ranking.

### 6.4 Inner product / dot product

\[
A \cdot B = \sum_i A_i B_i
\]

The interpretation depends on whether vectors are normalised and how the backend defines its distance or score. Some systems return a negative inner-product distance so that smaller values still represent closer results.

### 6.5 Similarity vs distance: do not mix them up

| Quantity | Preferred direction |
|---|---|
| Cosine similarity | Higher is more similar |
| Cosine distance | Lower is closer |
| Euclidean / L2 distance | Lower is closer |
| Raw inner product | Often higher is more aligned, but backend conventions matter |
| Backend-specific score | Read the integration documentation before interpreting it |

The lecture describes an angular-distance comparison. That intuition is fine, but remember that cosine similarity and cosine distance are not the same number.

**Chroma-specific note:** Chroma's single-node HNSW index currently defaults to squared L2 distance. Its collection configuration can choose `l2`, `cosine`, or `ip`. Therefore, never assume that every backend's score has the same meaning or direction.

---

## 7. Indexing and Approximate Nearest-Neighbour Search

### 7.1 Exact search: compare against every vector

With `N` stored vectors, an exact scan computes a distance from the query to every candidate. It is conceptually simple and returns the true nearest neighbours under the selected metric, but its cost grows with the dataset size.

```mermaid
flowchart TD
    Q[Query vector] --> A[Compare with vector 1]
    Q --> B[Compare with vector 2]
    Q --> C[Compare with vector 3]
    Q --> D[Compare with every remaining vector]
    A --> E[Rank all distances]
    B --> E
    C --> E
    D --> E
    E --> F[Top-k results]
```

### 7.2 The lecture's clustering / centroid illustration

The lecture describes a simple conceptual index:

1. Divide one million vectors into ten clusters.
2. Calculate one centroid (average vector) for each cluster.
3. Compare the query with those ten centroids.
4. Choose a likely cluster.
5. Compare the query only with vectors inside that cluster.

If the selected cluster contains approximately 100,000 vectors, the system performs around ten centroid comparisons plus 100,000 detailed comparisons instead of one million detailed comparisons.

This illustrates the purpose of an index: avoid scanning every vector for every query.

**Important limitation of the illustration:** this is not a guarantee that the globally closest vector is in the chosen cluster. An approximate method can miss a true nearest neighbour. Practical systems can search multiple clusters or candidates and tune the index to balance recall and latency.

### 7.3 Approximate Nearest Neighbour (ANN)

ANN methods aim to return very close neighbours quickly without guaranteeing that every result is the mathematically exact nearest neighbour.

The central trade-off is:

- Search more candidates → usually better recall, more latency and compute.
- Search fewer candidates → usually lower latency, but a greater chance of missing a relevant result.

This is an engineering trade-off, not a free speed improvement.

### 7.4 HNSW: a current, important example

HNSW stands for **Hierarchical Navigable Small World**. It builds a graph of connections between nearby vectors, arranged in multiple layers.

- Upper layers are sparse and help the search move quickly across the space.
- Lower layers contain more connections and refine the search.
- Querying starts at a high layer and navigates toward promising regions before refining the nearest candidates.

```mermaid
flowchart TD
    A[Upper sparse layer: long-range navigation] --> B[Middle layer: more local connections]
    B --> C[Lower dense layer: fine-grained neighbour search]
    C --> D[Candidate nearest neighbours]
```

Chroma's current single-node collections use HNSW for ANN search. Its index configuration includes parameters that influence the quality, memory use, index-build time, and query-time work.

| HNSW parameter | Broad meaning | Trade-off |
|---|---|---|
| `space` | Distance function: `l2`, `cosine`, or `ip` | Determines what “near” means |
| `ef_construction` | Candidate-list size while building the graph | Higher can improve index quality but costs more build time and memory |
| `ef_search` | Candidate-list size during query | Higher can improve recall but increases query work |
| `max_neighbors` / graph connectivity setting | How many neighbours a node can connect to | More connections can improve navigability but use more memory |

Exact supported parameters and defaults depend on the Chroma version and deployment mode. Check the official configuration page before tuning.

### 7.5 Other index ideas

| Technique | Basic idea |
|---|---|
| Flat / brute-force | Compare against all vectors; exact, simple baseline |
| IVF (Inverted File) | Partition vectors into clusters and search selected partitions |
| HNSW | Navigate a multi-layer proximity graph |
| Product quantization (PQ) | Compress vectors into compact codes to reduce memory and speed distance calculations |

You do not need to implement these algorithms to use a vector store. You do need to understand that index type and configuration affect latency, recall, storage, and memory.

---

## 8. Core capabilities of a vector store

The lecture groups the essential functionality into four categories.

### 8.1 Storage

Persist vector records and their associated content and metadata. This includes decisions about in-memory use, local persistence, or a remote service.

### 8.2 Similarity search

Given a text query or a query vector, find the records closest to it according to a configured metric and return the associated documents/metadata.

### 8.3 Indexing

Maintain a data structure that makes similarity queries practical at scale. Examples include HNSW and IVF-based approaches.

### 8.4 CRUD operations

A vector store commonly supports:

- **Create / add:** insert new vector records.
- **Read / get:** retrieve records by ID or query.
- **Update:** change the document, metadata, and usually the corresponding embedding.
- **Delete:** remove records by ID or supported filters.

Capabilities are backend-specific. LangChain exposes a common interface for many of these operations, but optional features and filter syntax can vary.

### 8.5 Common use cases

The lecture names three broad categories:

1. **Recommendation systems:** find items with similar descriptions, plots, images, or user-interest vectors.
2. **RAG:** retrieve relevant document chunks for a user query.
3. **Multimedia search:** retrieve related images, audio, video frames, or other modalities when the embedding model and vector store support them.

Other examples include semantic code search, duplicate detection, product discovery, and support-ticket retrieval.

---

## 9. Vector store vs vector database

The lecture proposes this useful mental model:

> A vector database can be thought of as a vector store plus additional database capabilities.

A lightweight vector-store library may focus mainly on inserting vectors and finding nearest neighbours. A full database product may additionally provide operational features such as:

- Durable persistence and recovery
- Concurrent client access
- Authentication and authorisation
- Backup and restore
- Replication and distributed deployment
- Resource management and monitoring
- Metadata filtering and richer query capabilities

### A practical comparison

| Dimension | Vector-store library / index | Full vector database product |
|---|---|---|
| Main focus | Vector representation and nearest-neighbour lookup | Managed storage, query, and operational lifecycle around vectors |
| Deployment | Often embedded in the application process | Often a separate server, cluster, or managed service; may also offer embedded mode |
| Persistence | May be optional or the responsibility of the application | Usually a first-class database capability |
| Concurrency / security / operations | May be limited or external | Often more extensive and built in |
| Typical fit | Prototype, local workflow, or a component in a larger system | Shared service or production system with operational requirements |

### Important nuance: the terminology is not a universal formal standard

Different vendors and developers use “vector store,” “vector database,” “vector index,” and “vector search engine” somewhat differently. The lecture's distinction is a useful way to think about capabilities, but do not treat it as a strict industry-wide definition.

For example:

- **FAISS** is primarily a vector-similarity-search library/index, not a full multi-tenant database service by itself.
- **Chroma** describes itself as an open-source AI data infrastructure / vector database, while also offering a lightweight local developer experience.
- **Pinecone, Qdrant, Milvus, and Weaviate** are commonly used as vector database products.
- **pgvector** adds vector types and similarity search to PostgreSQL, so the application can use an existing relational database for vector retrieval too.

The capability set and deployment model matter more than the label.

---

## 10. Vector stores in LangChain

LangChain provides a common `VectorStore` abstraction in `langchain-core`. Integrations adapt different backends to a broadly shared programming interface.

### 10.1 The abstraction

Representative methods include:

| Method | Purpose |
|---|---|
| `add_documents(...)` | Add LangChain `Document` objects |
| `add_texts(...)` | Add plain text with optional metadata |
| `delete(ids=...)` | Delete records by ID |
| `get_by_ids(...)` | Retrieve records by ID where supported |
| `similarity_search(query, k=...)` | Search using a text query |
| `similarity_search_with_score(...)` | Return documents with backend score/distance values |
| `similarity_search_with_relevance_scores(...)` | Return a relevance-oriented score where supported |
| `similarity_search_by_vector(...)` | Search using a vector that has already been computed |
| `as_retriever(...)` | Expose the vector store through the retriever interface |

There are also asynchronous variants for many operations. Consult the actual integration reference because support is not identical for every backend.

### 10.2 Why a common interface is useful

The lecture's key idea is abstraction. The application can use a similar shape for a Chroma vector store, a Qdrant vector store, or a PostgreSQL-backed vector store.

```mermaid
flowchart TD
    A[Application code] --> B[LangChain VectorStore interface]
    B --> C[Chroma adapter]
    B --> D[Qdrant adapter]
    B --> E[Pinecone adapter]
    B --> F[PostgreSQL / pgvector adapter]
```

That reduces coupling to a specific backend.

### 10.3 Do not overinterpret “drop-in replacement”

The common interface does **not** guarantee that any backend can be swapped without changes. Differences may include:

- Connection and authentication configuration
- Index creation and index configuration
- Metadata-filter operators and supported types
- Score/distance interpretation
- Async support
- MMR and other search capabilities
- Deletion and update semantics
- Multi-tenancy and consistency behaviour
- Operational requirements and cost

A migration may preserve your application's high-level calls while still requiring changes to setup, filters, deployment, tests, and performance tuning.

### 10.4 The embedding interface is separate

LangChain also has a common embedding interface. At a high level:

- `embed_documents(texts)` embeds a list of document strings.
- `embed_query(text)` embeds one search query.

A vector store integration can receive an embedding model and use it when adding and searching by text. This is why the lecture's Chroma example passes an embedding object at construction time.

---

## 11. Chroma: concepts and data model

Chroma is an open-source vector database / AI data infrastructure. Its appeal for learning is that it can run locally without requiring a remote managed account, while offering a path to server and cloud deployments.

### 11.1 Current deployment options

Current Chroma documentation describes three broad deployment modes:

| Mode | Description | When it is useful |
|---|---|---|
| Local / embedded | Chroma runs as a library inside the application process | Quick experiments, local development, and prototypes |
| Single-node server | A separately running Chroma server | A shared service for an application or a small/medium workload |
| Distributed / Chroma Cloud | Distributed deployment and managed hosted service | Larger shared workloads and managed operations |

The lecture's local Google Colab example is an embedded/persistent local-development use case, not a complete production deployment architecture.

### 11.2 Chroma's data hierarchy

The lecture describes the hierarchy as:

```text
Tenant
  └── Database
        └── Collection
              └── Records / items
                    ├── ID
                    ├── Embedding vector
                    ├── Document text
                    └── Metadata
```

A **tenant** represents a user, team, or account boundary. A **database** provides a logical namespace for collections. A **collection** is the fundamental unit of storage and querying.

Do not equate the hierarchy too literally with “tenant = one human user” or “collection = SQL table” in every design. Those are analogies, not exact equivalences.

### 11.3 Collection as a table-like mental model

A collection is a useful analogy to a table because it groups records of a similar purpose, such as:

- `movie_plots`
- `cricket_players`
- `employee_handbook_chunks`
- `repository_code_chunks`

But a collection is not a relational table in every respect. It is designed around vector retrieval and the associated document/metadata record.

### 11.4 A record in a Chroma collection

Conceptually:

```json
{
  "id": "player:jasprit-bumrah",
  "embedding": [0.12, -0.04, 0.31],
  "document": "Jasprit Bumrah is an Indian fast bowler...",
  "metadata": {
    "team": "Mumbai Indians",
    "role": "Bowler"
  }
}
```

The actual embedding vector will contain the dimension count required by the embedding model; the three numbers above are only illustrative.

### 11.5 Chroma's capabilities have expanded

Current Chroma documentation describes:

- Dense vector search
- Sparse and hybrid search capabilities
- Metadata filtering
- Full-text and regular-expression search
- Retrieval across text, images, and other modalities, when the relevant representations and APIs are used

The lecture focuses on text embeddings and dense similarity search. That remains a central use case, but it is not the entire Chroma feature set today.

---

## 12. Chroma with current LangChain APIs

The following walkthrough reproduces the lecture's cricket-player example using the current package layout. The code is intended to be run in a Python environment with the packages installed and an OpenAI API key available.

### 12.1 Install the packages

```bash
pip install -U langchain-chroma langchain-openai langchain-core
```

Chroma can be used locally without Chroma Cloud credentials. The example uses OpenAI only as the embedding provider, so it needs `OPENAI_API_KEY`.

### 12.2 Imports and embedding model

```python
import os

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

if not os.environ.get("OPENAI_API_KEY"):
    raise RuntimeError("Set OPENAI_API_KEY before running this example.")

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
```

The embedding model is a replaceable component. You could instead use an embedding integration from Google, Hugging Face, Cohere, Ollama, NVIDIA, Voyage AI, or another provider supported by LangChain.

### 12.3 Create the documents

LangChain's `Document` object contains:

- `page_content`: the actual text to embed and retrieve.
- `metadata`: structured information associated with that text.

The lecture uses five cricket players and stores each player's IPL team in metadata.

```python
documents = [
    Document(
        page_content=(
            "Virat Kohli is a top-order batter known for consistency, "
            "run scoring, and aggressive batting."
        ),
        metadata={"player": "Virat Kohli", "team": "Royal Challengers Bengaluru", "role": "Batter"},
    ),
    Document(
        page_content=(
            "Rohit Sharma is an opening batter known for timing, "
            "six-hitting, and captaincy."
        ),
        metadata={"player": "Rohit Sharma", "team": "Mumbai Indians", "role": "Batter"},
    ),
    Document(
        page_content=(
            "MS Dhoni is a wicketkeeper-batter, former captain, "
            "and an experienced finisher."
        ),
        metadata={"player": "MS Dhoni", "team": "Chennai Super Kings", "role": "Wicketkeeper-batter"},
    ),
    Document(
        page_content=(
            "Jasprit Bumrah is a fast bowler known for accurate yorkers, "
            "pace, and death-over bowling."
        ),
        metadata={"player": "Jasprit Bumrah", "team": "Mumbai Indians", "role": "Bowler"},
    ),
    Document(
        page_content=(
            "Ravindra Jadeja is a spin-bowling all-rounder who contributes "
            "with batting, bowling, and fielding."
        ),
        metadata={"player": "Ravindra Jadeja", "team": "Chennai Super Kings", "role": "All-rounder"},
    ),
]

ids = [
    "player:virat-kohli",
    "player:rohit-sharma",
    "player:ms-dhoni",
    "player:jasprit-bumrah",
    "player:ravindra-jadeja",
]
```

**Why stable IDs are useful:** the application can update or delete a specific player record later without having to guess which generated ID belongs to that player.

### 12.4 Create a persistent Chroma vector store

```python
vector_store = Chroma(
    collection_name="cricket_players",
    embedding_function=embeddings,
    persist_directory="./chroma_db",
)
```

Important arguments:

| Argument | Meaning |
|---|---|
| `collection_name` | The Chroma collection to use |
| `embedding_function` | The embedding model LangChain uses for document and query text |
| `persist_directory` | Local directory used to persist the Chroma data across program runs |

For a temporary in-memory experiment, omit `persist_directory`. For a remote Chroma server or Chroma Cloud, use the documented client/connection configuration instead.

### 12.5 Add the documents

```python
vector_store.add_documents(documents=documents, ids=ids)
```

The high-level LangChain call handles the embedding step through the configured embedding function and stores the documents with the supplied IDs.

A simplified version of the process is:

```mermaid
flowchart TD
    A[Document objects] --> B[Extract page_content]
    B --> C[Embedding model]
    C --> D[Vectors]
    A --> E[Metadata and IDs]
    D --> F[Chroma collection]
    E --> F
```

Do not run the ingestion cell repeatedly with new random IDs unless you intentionally want duplicate records. Stable IDs or a deliberate upsert strategy make ingestion repeatable.

### 12.6 Perform semantic similarity search

```python
results = vector_store.similarity_search(
    query="Which of these players is primarily a fast bowler?",
    k=2,
)

for document in results:
    print(document.page_content)
    print(document.metadata)
```

The vector store embeds the text query using the configured embedding function, searches the collection, and returns the closest documents.

`k` is the number of results requested. The exact results depend on the embedding model, stored text, index configuration, and data. A semantic search should not be taught as if one particular result is guaranteed for every model.

### 12.7 Metadata filtering

Suppose the application wants results only from Chennai Super Kings. A filter can constrain the candidate records by metadata:

```python
results = vector_store.similarity_search(
    query="Which player is a wicketkeeper and a finisher?",
    k=5,
    filter={"team": "Chennai Super Kings"},
)
```

The search now combines two ideas:

1. The metadata filter restricts the eligible records.
2. Semantic similarity ranks the eligible records against the query.

To retrieve records by a metadata condition without a meaningful semantic query, use the backend's direct `get` API or the integration's supported retrieval/filter methods. An empty query is not a universal substitute for a metadata-only database query.

### 12.8 Search with a score

```python
results_with_scores = vector_store.similarity_search_with_score(
    query="Which player is a fast bowler?",
    k=3,
)

for document, score in results_with_scores:
    print(f"Score/distance: {score:.4f}")
    print(document.metadata["player"])
```

For Chroma's distance-oriented result, a smaller distance means the result is closer under the collection's configured metric. Do not interpret the number as a universally calibrated probability that the document is relevant.

### 12.9 Update an existing document

```python
updated_virat_document = Document(
    page_content=(
        "Virat Kohli is a former Royal Challengers Bengaluru captain "
        "known for aggressive leadership and consistent run scoring."
    ),
    metadata={
        "player": "Virat Kohli",
        "team": "Royal Challengers Bengaluru",
        "role": "Batter",
    },
)

vector_store.update_documents(
    ids=["player:virat-kohli"],
    documents=[updated_virat_document],
)
```

When the text changes, its embedding generally needs to be recomputed so that search reflects the new content. The integration performs the embedding work using the configured embedding function.

### 12.10 Delete a document

```python
vector_store.delete(ids=["player:virat-kohli"])
```

The record identified by the ID is removed from the vector store.

### 12.11 Reopen the same persistent collection

A persistent directory is useful because a new Python process can reconnect to the data:

```python
reopened_vector_store = Chroma(
    collection_name="cricket_players",
    embedding_function=embeddings,
    persist_directory="./chroma_db",
)

results = reopened_vector_store.similarity_search(
    "Who is known for spin bowling and all-round contributions?",
    k=2,
)
```

The same embedding model (and compatible embedding dimensions/space) should be used to query the vectors that were stored. If you change to a different embedding model, plan a proper re-embedding and index migration rather than mixing unrelated vector spaces.

---

## 13. Search, scores, filters, and retrievers

The lecture demonstrates `similarity_search` and `similarity_search_with_score`. Current LangChain vector stores provide several related ways to retrieve content.

### 13.1 The main search patterns

| Method | Input | Output / purpose |
|---|---|---|
| `similarity_search(query, k=...)` | Text query | Top matching `Document` objects |
| `similarity_search_with_score(query, k=...)` | Text query | Documents paired with backend score/distance values |
| `similarity_search_with_relevance_scores(query, k=...)` | Text query | Documents paired with relevance-oriented scores where supported |
| `similarity_search_by_vector(embedding, k=...)` | Precomputed query vector | Documents matching that vector |
| `as_retriever(...)` | Search configuration | A retriever object that can be invoked by a chain/application |

### 13.2 Why the score needs interpretation

A raw distance from one backend may not be directly comparable to a score from another backend. Even within one backend, a different metric changes what the value means.

For example:

- A cosine similarity score is generally higher for more aligned vectors.
- A cosine distance or L2 distance is generally lower for closer vectors.
- A relevance-score helper may convert backend values into a convenient scale, but that does not mean the value is a statistically calibrated probability.

Use scores for ranking and thresholding only after understanding the metric and testing the threshold on representative data.

### 13.3 Metadata filters

Filtering is useful when semantic search should run inside a known subset of the corpus. Common fields include:

- `tenant_id`
- `repository_id`
- `branch`
- `document_type`
- `source`
- `created_at` or `published_at`
- `access_scope`

The exact filter operators and supported metadata types vary across vector stores. Validate filtering behaviour against the backend documentation and tests. For multi-tenant systems, filtering is also a security concern: never rely on a model-generated filter as the only access-control boundary.

### 13.4 Turning a vector store into a retriever

A vector store is a storage/search abstraction. A retriever is a more application-facing interface for fetching documents.

```python
retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4},
)

retrieved_documents = retriever.invoke(
    "Explain the role of a fast bowler in cricket."
)
```

This can then be composed with other LangChain components in a RAG pipeline.

### 13.5 MMR: Maximum Marginal Relevance

Ordinary similarity search can return several nearly duplicate chunks. Sometimes we want the results to be relevant while also covering different aspects of the query.

MMR (Maximum Marginal Relevance) tries to balance:

- Relevance to the query.
- Diversity among the selected results.

```python
retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 3,
        "fetch_k": 10,
        "lambda_mult": 0.5,
    },
)

retrieved_documents = retriever.invoke(
    "What makes this player valuable to the team?"
)
```

Conceptually, the retriever first fetches a wider candidate set (`fetch_k`) and then chooses a smaller set (`k`) that balances query similarity and diversity. Exact parameters and support should be checked for the selected integration.

### 13.6 Dense, sparse, and hybrid retrieval

The lecture focuses on dense vector retrieval. Modern retrieval systems can combine multiple signals:

| Retrieval style | Main signal | Example strength |
|---|---|---|
| Dense | Embedding similarity | Finds related meaning even when wording differs |
| Sparse / lexical | Term matching, such as BM25-style matching | Strong for exact names, IDs, rare terms, and precise keywords |
| Hybrid | Combines dense and sparse results | Balances semantic similarity with exact-term matching |

Chroma's current feature set includes dense, sparse, and hybrid search as well as full-text and regex search. A system should choose retrieval strategy based on actual query patterns and evaluation results, not just because embeddings are available.

---

## 14. CRUD operations and document IDs

The lecture's code covers adding, inspecting, searching, updating, and deleting records.

### 14.1 Add

```python
vector_store.add_documents(
    documents=[Document(page_content="A new player profile", metadata={"team": "Example FC"})],
    ids=["player:new-player"],
)
```

### 14.2 Read / inspect

There are two different needs:

- **Semantic retrieval:** find the most relevant records for a query.
- **Record lookup:** fetch a known record by ID or inspect a collection.

The Chroma native SDK exposes `get` for record retrieval without similarity ranking. It supports IDs, filters, and pagination. LangChain's common interface has `get_by_ids` where supported, but the exact lower-level inspection options depend on the adapter.

Example using Chroma's native client for inspection:

```python
import chromadb

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection(name="cricket_players")

records = collection.get(
    ids=["player:jasprit-bumrah"],
    include=["documents", "metadatas", "embeddings"],
)

print(records["ids"])
print(records["documents"])
print(records["metadatas"])
```

Use `get` for known records, not as a substitute for nearest-neighbour search.

### 14.3 Update

Update changes the existing record identified by ID. For text-backed embeddings, the vector should represent the updated text; the integration can regenerate it when the document is updated through the configured embedding function.

### 14.4 Upsert vs update

These terms are related but not identical:

- **Update:** modify an existing record. Depending on the backend, updating a missing ID may fail or be ignored.
- **Upsert:** insert if the ID does not exist; otherwise update the existing record.

When designing an ingestion pipeline, decide whether re-ingestion should replace existing content, append a new version, or preserve historical versions. Do not assume that `add`, `update`, and `upsert` mean the same thing across every SDK.

### 14.5 Delete

Deletion can remove records by ID. Some backends also support deletion by metadata filter. Be careful with broad delete filters in production; test them against a disposable collection first.

### 14.6 Stable IDs and idempotent ingestion

A robust ingestion pipeline should decide how IDs are generated. For example:

```text
repo:<repo_id>:commit:<commit_sha>:file:<path>:chunk:<chunk_index>
```

Stable IDs help with:

- Updating a changed chunk rather than creating duplicate copies.
- Deleting stale chunks after a document is removed.
- Making ingestion jobs repeatable.
- Tracing a retrieved chunk back to its source.

Random UUIDs are useful when every insertion is a new independent record. They are less helpful when you need deterministic replacement of the same logical source chunk.

---

## 15. What the lecture simplifies or gets outdated

This section deliberately separates the lecture's teaching model from current engineering details.

### 15.1 Old import paths have changed

**Lecture:** imports Chroma from `langchain.vectorstores`.

**Current:** install `langchain-chroma` and import `Chroma` from `langchain_chroma`.

```python
from langchain_chroma import Chroma
```

The same package split applies to many other integrations. Do not assume every integration lives inside one monolithic `langchain` package.

### 15.2 Traditional relational databases are not categorically unable to do vector search

The lecture says ordinary relational databases such as MySQL or Oracle are not suitable for vector storage and similarity search. The useful point is that a conventional relational schema alone does not automatically provide a specialised vector index.

But the broader statement is too strong today. PostgreSQL can use the `pgvector` extension to store vectors and run nearest-neighbour queries, including approximate indexing with HNSW and IVFFlat. LangChain provides PostgreSQL integrations through `langchain-postgres`.

So the correct question is not “relational database or vector database?” It is: **does the database and its vector extension/index meet this application's search, scale, latency, consistency, filtering, and operational requirements?**

### 15.3 “Every vector store has the same methods” is an abstraction, not a capability guarantee

LangChain standardises a useful core interface, but the integration catalogue documents differences in filtering, async support, search-by-vector, scores, multi-tenancy, and other capabilities. Application code should rely only on the capabilities it has verified for the chosen backend.

### 15.4 A smaller distance is not always a larger similarity score

The lecture's Chroma example says a smaller score is better because it is a distance. That is appropriate for distance-oriented values such as Chroma's default L2 distance, but it is not a universal rule for every vector store or score-returning method.

Always identify whether the value is a similarity, distance, relevance score, or transformed metric.

### 15.5 Clustering-centroid search is a simplified explanation of indexing

The ten-centroid example is helpful for understanding why an index avoids a full scan. Real indexes are more sophisticated. For example, current single-node Chroma uses HNSW for ANN search. Approximate methods can trade recall for speed; their results should be evaluated.

### 15.6 Chroma is no longer just a local SQLite file example

The lecture's Colab demo shows a local persistent directory. That is a valid learning workflow, but modern Chroma also supports local in-memory use, local persistence, a server, distributed deployment, and Chroma Cloud. Do not assume the internal storage layout of every deployment is simply “one SQLite file containing all vectors.”

### 15.7 The Chroma feature set has expanded

The lecture focuses on dense vector similarity and metadata filtering. Current Chroma documentation also describes sparse and hybrid search, full-text and regex search, and multimodal retrieval. These are separate capabilities; they do not mean every LangChain Chroma method automatically exposes every native Chroma feature.

### 15.8 Embeddings must remain compatible

A collection's vectors must inhabit a compatible embedding space. Query vectors must have the expected dimension and be produced by the matching model/preprocessing strategy. If an application switches embedding model, it generally needs to re-embed its corpus and rebuild or migrate the index.

### 15.9 “Similar plot” is not equivalent to “good recommendation”

A movie-plot embedding can retrieve semantically similar movies, but recommendation quality may also require user preferences, content filters, diversity, freshness, popularity controls, and feedback. Embedding similarity is one feature of a recommender, not the complete recommender system.

---

## 16. Choosing a vector store

Do not choose based only on popularity or a tutorial's default. Start from the application's existing architecture and operational requirements.

| Option | Useful when | Things to evaluate |
|---|---|---|
| `InMemoryVectorStore` | You need a quick local experiment or deterministic test setup | Data is ephemeral; not a durable shared database |
| Chroma | You want a convenient local developer experience and a path to server/cloud modes | Deployment model, persistence, collection config, filtering, scale, operations |
| FAISS | You want a local vector index/library under your own application control | Persistence, metadata storage, filtering, concurrency, and service operations may be your responsibility |
| Qdrant / Milvus / Weaviate | You need a purpose-built vector database with more deployment and indexing options | Operational complexity, feature fit, filtering, index tuning, latency and cost |
| Pinecone | You prefer a managed vector database service | Managed-service cost, data location, quotas, filters, vendor constraints |
| PostgreSQL + pgvector | Your application already uses PostgreSQL and benefits from keeping relational and vector data together | Index/recall/latency at target scale, extension/version, query planning, and database load |
| Elasticsearch / OpenSearch | Your retrieval workload benefits from combining lexical search and vector search in a search engine | Index design, query complexity, operational footprint, and relevance tuning |

A sensible selection process:

1. Define query volume, corpus size, update frequency, and latency target.
2. Identify required filters, tenant isolation, and security constraints.
3. Decide whether an existing database can meet the needs.
4. Prototype with representative data and queries.
5. Evaluate retrieval quality and latency before committing.
6. Test backup, restore, migration, and re-indexing procedures.

### Evaluate retrieval quality, not just speed

For RAG or recommendation systems, a fast index is not useful if it retrieves the wrong records. Test with representative queries and labelled expected results. Useful metrics include Recall@k, Precision@k, MRR, and nDCG. For RAG, also evaluate whether the returned chunks actually contain evidence needed to answer the question.

---

## 17. Applying this to RepoLens and Threadline

These examples connect the lecture's concepts to real application architecture.

### 17.1 RepoLens: codebase Q&A

RepoLens already uses FastAPI, PostgreSQL, and pgvector for codebase retrieval. The vector-store lesson maps directly onto that design:

| Lecture concept | RepoLens equivalent |
|---|---|
| Movie plot | Source-code chunk |
| Movie metadata | Repository, commit SHA, file path, language, chunk index |
| Movie embedding | Embedding of a code chunk |
| Similar movie search | Retrieve code chunks relevant to a natural-language question |
| Movie ID | Stable chunk identifier tied to repository revision and file location |
| Vector store | PostgreSQL + pgvector-backed retrieval layer |

The important design point is that you do not automatically need Chroma just because a project uses embeddings. PostgreSQL plus pgvector can provide vector storage and search while keeping repository metadata and application data in the same database. Whether that is the best choice depends on workload and operational requirements.

A chunk record could conceptually carry:

```python
{
    "repo_id": "owner/repository",
    "commit_sha": "<immutable-commit-sha>",
    "path": "src/search/retriever.py",
    "language": "python",
    "chunk_index": 3,
}
```

That metadata is as important as the vector. It lets RepoLens cite the file and line range rather than returning an anonymous paragraph.

**A practical consistency rule:** tie indexed code to an immutable commit SHA. If the repository changes, make the new revision explicit. Otherwise the retrieved text and the generated source link can point to different versions of the code.

### 17.2 Threadline: future document retrieval

Threadline currently uses PostgreSQL for application persistence. If document retrieval is added, there are two possible architectural directions:

- Keep vector records in PostgreSQL using pgvector.
- Add a separate vector database such as Chroma or another backend.

The decision should be made from actual requirements: corpus size, query load, filtering, access isolation, operational cost, and whether one database is simpler to operate. A separate vector database is not automatically more production-ready.

### 17.3 Keep the retrieval boundary clean

Regardless of backend, a clean application boundary might expose operations such as:

```text
DocumentIngestionService
    ├── receives source documents
    ├── chunks content
    ├── generates embeddings (or delegates embedding to adapter)
    └── writes stable IDs + content + metadata

RetrieverService
    ├── accepts a query and access scope
    ├── embeds the query
    ├── applies authorised metadata filters
    ├── retrieves top-k candidates
    └── returns documents with provenance
```

This keeps provider-specific configuration out of unrelated business logic and makes the storage adapter easier to test or replace.

---

## 18. Common mistakes and debugging checklist

### Embedding and vector-space issues

- [ ] Document and query embeddings are generated by compatible models.
- [ ] Query-vector dimension matches the collection's vector dimension.
- [ ] The model's input-length limits are respected.
- [ ] Long documents are chunked appropriately before embedding.
- [ ] Model changes trigger a controlled re-embedding plan.
- [ ] Text preprocessing is consistent between ingestion and query-time use.

### Storage and indexing issues

- [ ] A persistent directory or remote backend is configured when data must survive restarts.
- [ ] The collection name and tenant/database configuration are intentional.
- [ ] Stable IDs prevent accidental duplicate records during repeated ingestion.
- [ ] Index metric matches the intended similarity definition.
- [ ] ANN recall and latency are measured on representative queries.
- [ ] Backup and re-indexing procedures are understood.

### Retrieval and application issues

- [ ] `k` is appropriate for the context window and downstream processing budget.
- [ ] Metadata filters are supported by the chosen backend and tested.
- [ ] Filters enforce access boundaries server-side.
- [ ] Raw score/distance direction is understood before thresholding.
- [ ] Search results include source metadata needed for citations.
- [ ] Duplicate or highly similar chunks are handled where necessary (for example, with MMR or reranking).
- [ ] Retrieval quality is evaluated, not judged only from a few manual demos.

### LangChain integration issues

- [ ] Use the dedicated integration package and current import path.
- [ ] Do not assume every backend supports all optional methods.
- [ ] Do not assume similarity scores are comparable across backends.
- [ ] Check package and backend versions together when upgrading.
- [ ] Test add/update/delete behaviour with explicit IDs.

---

## 19. Revision sheet

### Core definitions

- **Embedding:** a fixed-length numerical representation of text or another input, produced by an embedding model.
- **Vector store:** a system/library for storing vectors and retrieving associated records using similarity search.
- **Vector database:** a product that combines vector search with database-style storage and operational capabilities; terminology overlaps with “vector store.”
- **Similarity search:** retrieve records whose vectors are close to a query vector under a chosen metric.
- **ANN:** approximate nearest-neighbour search; improves query efficiency by trading some exactness/recall for speed.
- **Metadata:** structured information associated with a vector record, used for filtering, identification, and provenance.
- **Retriever:** an application-facing component that fetches documents, often by wrapping a vector store and a search strategy.

### The three reasons vector stores are useful

1. Help manage the storage of embeddings with their associated records.
2. Provide similarity search over a collection of vectors.
3. Use indexes to make retrieval efficient at scale.

CRUD operations are also usually available, subject to backend capabilities.

### Similarity metrics

- Cosine similarity: higher generally means more aligned.
- Cosine distance: lower generally means closer.
- L2 distance: lower means closer.
- Inner product: interpretation depends on normalisation and backend convention.

### Chroma hierarchy

```text
Tenant → Database → Collection → Record
```

A record contains an ID, embedding, document, and optional metadata.

### Current LangChain Chroma setup

```bash
pip install -U langchain-chroma langchain-openai langchain-core
```

```python
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
```

### Main operations

```python
vector_store.add_documents(documents=docs, ids=ids)
vector_store.similarity_search("query", k=4)
vector_store.similarity_search_with_score("query", k=4)
vector_store.update_documents(ids=["id"], documents=[updated_doc])
vector_store.delete(ids=["id"])
retriever = vector_store.as_retriever(search_type="mmr", search_kwargs={"k": 3, "fetch_k": 10})
```

### One sentence to remember

**The embedding model converts content into vectors; the vector store persists and indexes those vectors; the retriever turns search into a reusable document-retrieval interface for the rest of the RAG application.**

---

## 20. Knowledge check

Try answering before looking at the solutions.

1. Why can keyword matching recommend two movies that share actors and directors but have different stories?
2. What does an embedding model produce, and why is the resulting vector useful?
3. What are the three engineering challenges identified in the lecture?
4. Why is metadata stored with a vector?
5. What is the difference between cosine similarity and cosine distance?
6. Why might exact nearest-neighbour search become expensive at large corpus sizes?
7. What does ANN trade off to improve speed?
8. Explain the lecture's centroid-clustering example and one limitation of it.
9. What does HNSW stand for, and what is its high-level idea?
10. What is the difference between a vector store and a retriever?
11. What does LangChain's common `VectorStore` interface provide?
12. Why is “switching backends requires zero code changes” too strong a claim?
13. What is Chroma's tenant → database → collection hierarchy?
14. Why should a document's stable ID be decided deliberately?
15. Why is it incorrect to say relational databases can never support vector search?
16. In Chroma's default L2 distance setup, is a smaller distance better or worse?
17. What is MMR trying to optimise compared with ordinary similarity search?
18. Why should a corpus generally be re-embedded when its embedding model changes?

### Answers

1. The algorithm compares explicit attributes rather than the story's semantic content. Matching metadata can be a weak proxy for plot similarity.
2. A fixed-length numerical vector. A suitable embedding model places semantically related inputs near each other in the vector space, allowing mathematical similarity search.
3. Generate embeddings at scale, persist the vectors and their associated data, and search efficiently across a large set of vectors.
4. Metadata identifies and filters records, carries provenance, and lets the application turn a vector hit into a meaningful source record.
5. Cosine similarity measures directional alignment; cosine distance is commonly `1 - cosine_similarity`. Higher similarity is better, lower distance is better.
6. It must compare the query with every stored vector. Work grows with the number and dimensionality of vectors.
7. It trades exactness / recall for lower latency and compute.
8. It groups vectors, compares the query to cluster centroids, then searches selected clusters. It can miss a true nearest neighbour if that vector is in an unsearched cluster.
9. Hierarchical Navigable Small World. It uses a multi-layer graph of nearby vectors to navigate quickly toward likely neighbours.
10. A vector store handles storage and vector search; a retriever exposes a document-fetching interface and can package a search strategy for application use.
11. A common set of operations such as adding documents, deleting by ID, similarity search, and conversion to a retriever. Exact optional capabilities still vary.
12. Backend configuration, filters, score semantics, indexing, async support, and deployment requirements can differ.
13. A tenant contains databases; a database groups collections; a collection contains vector records.
14. Stable IDs make updates, deletes, repeatable ingestion, and source tracing predictable.
15. PostgreSQL with pgvector supports vector columns, similarity queries, and approximate indexes such as HNSW and IVFFlat.
16. Smaller is better because it is a distance value.
17. It balances relevance to the query with diversity among returned results.
18. The vectors from different models may not belong to the same embedding space, even if their dimensions happen to match.

---

## 21. Hands-on exercises

### Exercise 1 — reproduce the Chroma demo

Build the cricket-player collection using current imports. Add five documents with explicit IDs, then run similarity search for:

- “Which player is primarily a fast bowler?”
- “Who can contribute with both batting and bowling?”
- “Who is a wicketkeeper and finisher?”

Print the document text and metadata for each result.

### Exercise 2 — metadata filter + semantic search

Return the top three players who are relevant to the query “all-round contribution” but only from `Chennai Super Kings`. Compare the result with an unfiltered search.

### Exercise 3 — test persistence

Create the Chroma store in a persistent directory, insert records, close the Python process, reopen the store in a new process, and query it again. Verify that the records remain available.

### Exercise 4 — update and delete by stable ID

Update one player description without changing its ID. Confirm that retrieval reflects the new description. Then delete the record by ID and verify that it no longer appears.

### Exercise 5 — compare dense and lexical search

Create a small corpus containing exact player names, team names, and descriptions. Compare a semantic query with a lexical query. Identify cases where exact-term search is better and where dense retrieval is better.

### Exercise 6 — try MMR

Create several deliberately similar documents. Compare ordinary similarity search with MMR. Record whether MMR returns a more diverse set and whether it sacrifices any relevant result.

### Exercise 7 — inspect score semantics

Run `similarity_search_with_score`. Verify the configured Chroma distance metric and explain why a smaller distance corresponds to a closer result. Do not assume the same score direction for another vector-store adapter.

### Exercise 8 — compare Chroma with pgvector

Build the same small dataset in Chroma and PostgreSQL with pgvector. Compare:

- Setup and connection management
- Metadata filtering
- Similarity query shape
- Persistence and backup strategy
- Operational complexity

The goal is not to declare a universal winner. The goal is to understand which component fits a particular application.

### Exercise 9 — design stable IDs for a codebase index

Design an ID format for code chunks that includes repository identity, immutable commit SHA, file path, and chunk number. Explain how you would delete chunks for a removed file and how you would handle a changed commit.

### Exercise 10 — measure retrieval quality

Prepare 10–20 test queries and label the documents that should be retrieved. Compare Recall@k for two different embedding models or retrieval configurations. Record both retrieval quality and latency.

---

## 22. Official references

These are the primary references used to verify the current API and the update notes in this guide.

### LangChain

- [Vector store integrations — overview and common interface](https://docs.langchain.com/oss/python/integrations/vectorstores)
- [Chroma integration — current install, initialization, CRUD, search, scores, and retrievers](https://docs.langchain.com/oss/python/integrations/vectorstores/chroma)
- [VectorStore Python API reference](https://reference.langchain.com/python/langchain-core/vectorstores/base/VectorStore)
- [Embedding model integrations](https://docs.langchain.com/oss/python/integrations/embeddings)

### Chroma

- [Chroma introduction and current feature overview](https://docs.trychroma.com/docs/overview/introduction)
- [Architecture overview and tenant/database/collection model](https://docs.trychroma.com/reference/architecture/overview)
- [Configure collections and HNSW index](https://docs.trychroma.com/docs/collections/configure)
- [Add data to collections](https://docs.trychroma.com/docs/collections/add-data)
- [Query and get records](https://docs.trychroma.com/docs/querying-collections/query-and-get)
- [Update data](https://docs.trychroma.com/docs/collections/update-data)
- [Delete data](https://docs.trychroma.com/docs/collections/delete-data)
- [Manage collections](https://docs.trychroma.com/docs/collections/manage-collections)

### PostgreSQL vector search

- [pgvector official project documentation](https://github.com/pgvector/pgvector)
- [LangChain vector-store integrations — PostgreSQL / PGVectorStore](https://docs.langchain.com/oss/python/integrations/vectorstores)
- [langchain-postgres package](https://pypi.org/project/langchain-postgres/)

---

*End of study notes.*
