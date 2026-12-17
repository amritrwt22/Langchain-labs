# LangChain Text Splitters — Complete Study Notes

> **Topic:** Text splitting and chunking for RAG  
> **Source lecture:** Text Splitters (Hindi transcript supplied in this chat)  
> **Documentation/API check:** December 17, 2026  
> **Python package:** `langchain-text-splitters`  
> **Current import namespace:** `langchain_text_splitters`

---

# 0. Text Splitter Documentation Directory

This directory is intentionally placed at the top so that you can quickly find the right splitter and jump to its official API documentation while implementing a project.

## 0.1 Install and main references

| Resource | What it contains | Documentation |
|---|---|---|
| Text Splitter integrations | Current official overview, installation and categories | [LangChain — Text splitter integrations](https://docs.langchain.com/oss/python/integrations/splitters) |
| Chunking documents for retrieval | Current strategy-selection guidance, chunk sizing, token sizing, structure-aware splitting, small-to-big retrieval and evaluation | [LangChain — Chunk documents for retrieval](https://docs.langchain.com/oss/python/langchain/chunking) |
| Python API reference | Current class catalogue and signatures | [langchain-text-splitters API reference](https://reference.langchain.com/python/langchain-text-splitters) |
| Package source | Implementation and release history | [langchain-ai/langchain — text-splitters](https://github.com/langchain-ai/langchain/tree/master/libs/text-splitters) |
| JavaScript/TypeScript | JS/TS text splitter package and reference | [LangChain.js text splitters](https://reference.langchain.com/javascript/langchain-textsplitters) |

### Install

```bash
pip install -U langchain-text-splitters
```

Optional tokenizer dependencies used by some splitters:

```bash
pip install -U tiktoken
pip install -U transformers
pip install -U spacy
pip install -U nltk
pip install -U sentence-transformers
pip install -U konlpy
pip install -U lxml
```

Install only the dependencies required by the splitter you choose. For example, a basic `RecursiveCharacterTextSplitter` does not require all the optional NLP packages.

## 0.2 Core and general-purpose splitters

| Class | Typical use | Official API documentation |
|---|---|---|
| `TextSplitter` | Abstract/base interface shared by many size-based splitters | [TextSplitter](https://reference.langchain.com/python/langchain-text-splitters/base/TextSplitter) |
| `CharacterTextSplitter` | Split on a chosen separator, then merge pieces toward a target size | [CharacterTextSplitter](https://reference.langchain.com/python/langchain-text-splitters/character/CharacterTextSplitter) |
| `RecursiveCharacterTextSplitter` | General-purpose recursive splitting that prefers paragraphs, then smaller boundaries | [RecursiveCharacterTextSplitter](https://reference.langchain.com/python/langchain-text-splitters/character/RecursiveCharacterTextSplitter) |
| `TokenTextSplitter` | Split directly using a tokenizer's token boundaries | [TokenTextSplitter](https://reference.langchain.com/python/langchain-text-splitters/base/TokenTextSplitter) |
| `SentenceTransformersTokenTextSplitter` | Keep chunks within a Sentence Transformers model's token window | [SentenceTransformersTokenTextSplitter](https://reference.langchain.com/python/langchain-text-splitters/sentence_transformers/SentenceTransformersTokenTextSplitter) |
| `SpacyTextSplitter` | Sentence-aware splitting using spaCy | [SpacyTextSplitter](https://reference.langchain.com/python/langchain-text-splitters/spacy/SpacyTextSplitter) |
| `NLTKTextSplitter` | Sentence-aware splitting using NLTK | [NLTKTextSplitter](https://reference.langchain.com/python/langchain-text-splitters/nltk/NLTKTextSplitter) |

## 0.3 Markdown, HTML, JSON, code and document-structure splitters

| Class | Typical use | Official API documentation |
|---|---|---|
| `MarkdownTextSplitter` | Recursive splitting with Markdown-oriented separators | [MarkdownTextSplitter](https://reference.langchain.com/python/langchain-text-splitters/markdown/MarkdownTextSplitter) |
| `MarkdownHeaderTextSplitter` | Split Markdown by selected headings and preserve heading hierarchy in metadata | [MarkdownHeaderTextSplitter](https://reference.langchain.com/python/langchain-text-splitters/markdown/MarkdownHeaderTextSplitter) |
| `ExperimentalMarkdownSyntaxTextSplitter` | Preserve Markdown whitespace and extract headers, code blocks and horizontal rules | [ExperimentalMarkdownSyntaxTextSplitter](https://reference.langchain.com/python/langchain-text-splitters/markdown/ExperimentalMarkdownSyntaxTextSplitter) |
| `RecursiveJsonSplitter` | Split nested JSON while retaining its object hierarchy | [RecursiveJsonSplitter](https://reference.langchain.com/python/langchain-text-splitters/json/RecursiveJsonSplitter) |
| `HTMLHeaderTextSplitter` | Split HTML using heading tags and carry heading context as metadata | [HTMLHeaderTextSplitter](https://reference.langchain.com/python/langchain-text-splitters/html/HTMLHeaderTextSplitter) |
| `HTMLSectionSplitter` | Split HTML using structural tags and font-size information | [HTMLSectionSplitter](https://reference.langchain.com/python/langchain-text-splitters/html/HTMLSectionSplitter) |
| `HTMLSemanticPreservingSplitter` | Preserve HTML elements and semantic structure, including links and media representations | [HTMLSemanticPreservingSplitter](https://reference.langchain.com/python/langchain-text-splitters/html/HTMLSemanticPreservingSplitter) |
| `PythonCodeTextSplitter` | Split Python source around Python syntax | [PythonCodeTextSplitter](https://reference.langchain.com/python/langchain-text-splitters/python/PythonCodeTextSplitter) |
| `JSFrameworkTextSplitter` | Split React/JSX, Vue and Svelte-style source around component and JavaScript boundaries | [JSFrameworkTextSplitter](https://reference.langchain.com/python/langchain-text-splitters/jsx/JSFrameworkTextSplitter) |
| `LatexTextSplitter` | Split LaTeX-oriented documents using layout markers | [LatexTextSplitter](https://reference.langchain.com/python/langchain-text-splitters/latex/LatexTextSplitter) |
| `KonlpyTextSplitter` | Korean-language text processing with KoNLPy | [KonlpyTextSplitter](https://reference.langchain.com/python/langchain-text-splitters/konlpy/KonlpyTextSplitter) |

## 0.4 Supporting classes and types

These are part of the API reference, but they are not all standalone chunking strategies.

| Class/type | Role | Documentation |
|---|---|---|
| `Language` | Enum used by `RecursiveCharacterTextSplitter.from_language(...)` to select language-specific separators | [Language](https://reference.langchain.com/python/langchain-text-splitters/base/Language) |
| `Tokenizer` | Helper type describing tokenizer behavior for token-based splitting | [Tokenizer](https://reference.langchain.com/python/langchain-text-splitters/base/Tokenizer) |
| `ElementType` | HTML element representation used by HTML splitting utilities | [ElementType](https://reference.langchain.com/python/langchain-text-splitters/html/ElementType) |
| `HeaderType` | Typed representation for Markdown header data | [HeaderType](https://reference.langchain.com/python/langchain-text-splitters/markdown/HeaderType) |
| `LineType` | Typed representation for Markdown line data | [LineType](https://reference.langchain.com/python/langchain-text-splitters/markdown/LineType) |

**Important API note:** the current reference explicitly notes that `MarkdownHeaderTextSplitter` and `HTMLHeaderTextSplitter` do not derive from `TextSplitter`. They still return LangChain `Document` objects, but do not assume every splitter inherits the same base class or has precisely the same methods. Check the relevant class reference before relying on a shared interface.

## 0.5 Where should you start?

| Your input | First splitter to investigate |
|---|---|
| Plain prose, articles, transcripts or general text | `RecursiveCharacterTextSplitter` |
| A strict model/token budget | `RecursiveCharacterTextSplitter.from_tiktoken_encoder(...)` or a tokenizer-specific splitter |
| Markdown documentation | `MarkdownHeaderTextSplitter`, followed by `RecursiveCharacterTextSplitter` if sections are too large |
| HTML pages | `HTMLHeaderTextSplitter` or `HTMLSemanticPreservingSplitter` |
| JSON/API payloads | `RecursiveJsonSplitter` |
| Source code | `RecursiveCharacterTextSplitter.from_language(...)`; inspect `PythonCodeTextSplitter` or `JSFrameworkTextSplitter` for specific formats |
| Sentence-focused prose | `SpacyTextSplitter` or `NLTKTextSplitter` |
| Topic shifts inside unstructured prose | Evaluate semantic chunking experimentally; the old `SemanticChunker` should not be the default for new projects |

---

# Part I — Why Text Splitting Exists

## 1. What is text splitting?

Imagine that a RAG application needs to process a 1,000-page PDF, a long technical manual, a collection of meeting transcripts, or a large website.

Sending the entire source to an embedding model or an LLM as one giant input is usually a poor ingestion strategy. The model may have an input limit, the resulting embedding may mix many unrelated topics, and retrieving the whole source is not useful when the user asks a narrow question.

The solution is to divide a large source into smaller units called **chunks**.

**Text splitting** is the process of dividing a large piece of text into smaller, manageable pieces. The component or algorithm that performs this operation is called a **text splitter**.

Examples of possible boundaries include:

- Fixed character or token positions.
- Paragraph boundaries.
- Sentence boundaries.
- Words or other language-specific units.
- Document structures such as Markdown headings, HTML sections, JSON objects, or code functions.
- Changes in semantic meaning or topic.

```mermaid
flowchart TD
    A[Large source document] --> B[Text splitter]
    B --> C[Chunk 1]
    B --> D[Chunk 2]
    B --> E[Chunk 3]
    B --> F[Chunk N]
    C --> G[Embedding model]
    D --> G
    E --> G
    F --> G
    G --> H[Vector index]
```

A crucial point: **splitting does not mean randomly cutting text into equally sized pieces.** A good strategy tries to make chunks small enough to process while preserving enough meaning and context to be useful later.

## 2. Where text splitting fits in a RAG pipeline

The previous Document Loaders lecture covered how data from different sources becomes LangChain `Document` objects. Text splitting is the next ingestion stage.

```mermaid
flowchart LR
    A[Source files / web / database] --> B[Document loader]
    B --> C[Document objects]
    C --> D[Text splitter]
    D --> E[Smaller Document chunks]
    E --> F[Embedding model]
    F --> G[Vector database]
    H[User query] --> I[Query embedding]
    I --> G
    G --> J[Relevant chunks]
    J --> K[LLM with retrieved context]
    K --> L[Grounded answer]
```

A LangChain `Document` generally contains two important fields:

```python
Document(
    page_content="The actual text content...",
    metadata={"source": "handbook.pdf", "page": 4},
)
```

A splitter can produce smaller `Document` objects from a larger `Document`. A good splitter should preserve the useful metadata from the source and, where possible, add information about the chunk's position or structure.

## 3. Why not give the entire document to the model?

There are four major reasons.

### 3.1 Model and embedding input limits

Models have maximum input sizes. A document may exceed the input limit of the embedding model, the LLM, or both.

For example, assume a hypothetical model accepts at most 50,000 tokens, while a PDF contains 100,000 tokens. Passing the complete document to the model in one request will exceed the input budget.

Splitting allows the system to process the document piece by piece.

> A token is not the same thing as a word or a character. The relationship depends on the tokenizer, text, language and symbols. The lecture temporarily treats words and tokens as equivalent for its simple numerical example; real implementations must count tokens with the appropriate tokenizer.

### 3.2 Better embedding representations

An embedding model maps text into a vector. That vector is intended to represent the meaning of the input text.

Suppose one giant document has sections about:

- Chennai Super Kings.
- Mumbai Indians.
- Royal Challengers Bengaluru.
- IPL rules and history.

If the complete document is represented by one vector, the vector has to summarize several topics together. A focused query about one team may not match this broad representation as precisely as it would match a focused chunk.

Splitting the source into topic-coherent pieces gives the embedding model more focused input and gives retrieval a more precise unit to match.

This is not a guarantee that every small chunk produces a better embedding. Chunks that are too small may lose context. The objective is to find a useful balance.

### 3.3 Better semantic retrieval

Semantic retrieval commonly compares a query embedding with stored document/chunk embeddings. If each stored vector represents several unrelated topics, its similarity score may be less discriminative.

Smaller, coherent chunks often help the retriever return the passage that actually answers the question.

### 3.4 Better downstream processing and resource use

Splitting can also help with:

- Processing documents in batches or in parallel.
- Keeping each request within an embedding or generation model's limits.
- Reducing peak memory usage when combined with streaming ingestion.
- Reprocessing only a changed section rather than an entire book.
- Sending only relevant context to the LLM rather than the full source.

However, chunking has costs too. More chunks mean more embeddings, more index entries, potentially more storage, and additional retrieval/reranking work. Splitting everything into tiny fragments is not automatically efficient.

## 4. Four broad approaches from the lecture

The lecture organizes text splitting into four approaches:

| Approach | What determines the boundary? | Example |
|---|---|---|
| Length-based | Character or token count | Every 1,000 characters/tokens |
| Text-structure-based | Natural prose boundaries | Paragraph, sentence, word |
| Document-structure-based | Format-specific structure | Markdown headings, code functions, HTML tags |
| Semantic-meaning-based | Changes in topic or meaning | A similarity drop between adjacent sentence groups |

```mermaid
flowchart TD
    A[Text splitting strategies] --> B[Length-based]
    A --> C[Text-structure-based]
    A --> D[Document-structure-based]
    A --> E[Semantic-meaning-based]
    B --> B1[Characters / tokens]
    C --> C1[Paragraph / sentence / word]
    D --> D1[Markdown / HTML / JSON / code]
    E --> E1[Embedding similarity / topic shifts]
```

The first three categories are useful ways to think about boundary selection. The fourth is more computationally involved because it needs a method for estimating meaning or topic changes.

---

# Part II — Length-Based Splitting

## 5. Character-based splitting

Length-based splitting starts with a target size. The target may be measured in characters or tokens.

For example, assume:

```text
chunk_size = 100 characters
chunk_overlap = 0 characters
```

The splitter walks through the source and creates chunks around the target size. A simple fixed-position approach may cut a word, sentence, or paragraph in the middle.

```mermaid
flowchart TD
    A[Long text] --> B[Count characters]
    B --> C{Reached 100?}
    C -- No --> B
    C -- Yes --> D[Emit chunk]
    D --> E[Continue from next position]
    E --> B
```

### Advantages

- Easy to understand.
- Fast and inexpensive.
- Predictable size when using a strict character slicing algorithm.
- Useful as a simple baseline or when the source has no meaningful separators.

### Disadvantages

- It does not understand grammar or meaning.
- It may split a word, sentence, paragraph, table, or code statement at an arbitrary point.
- A chunk may begin with a continuation of the previous idea.
- The embedding can represent incomplete context.

For example:

```text
Chunk 1: The database transaction should commit only after all
Chunk 2: validation checks have completed successfully.
```

Each chunk is readable enough in this simple example, but other boundaries can be much worse:

```text
Chunk 1: The database transac
Chunk 2: tion should commit only after...
```

## 6. `CharacterTextSplitter`

LangChain provides `CharacterTextSplitter` for separator-based character splitting.

> Important distinction: it is not identical to cutting the source at every exact Nth character. It first separates text using a configured separator and then merges pieces toward the target chunk size. If one separated piece itself exceeds the target, a simple `CharacterTextSplitter` is not a general recursive solution for breaking that piece further.

Current import:

```python
from langchain_text_splitters import CharacterTextSplitter
```

Example:

```python
text = """LangChain helps developers build LLM applications.

Text splitting creates smaller pieces from large documents.

Those pieces can be embedded and retrieved independently."""

splitter = CharacterTextSplitter(
    separator="\n\n",  # Prefer paragraph boundaries.
    chunk_size=100,     # Target size measured in characters by default.
    chunk_overlap=0,    # Do not repeat text between adjacent chunks.
    length_function=len,
)

chunks = splitter.split_text(text)

for index, chunk in enumerate(chunks):
    print(f"Chunk {index}: {chunk!r}")
```

### How it works conceptually

1. Split the source on the configured separator.
2. Accumulate consecutive pieces while the merged text remains within the target size.
3. Emit a chunk when adding another piece would exceed the target.
4. Continue with the next group of pieces.

The exact behavior also depends on separator retention, whitespace stripping and overlap settings. See the [CharacterTextSplitter API](https://reference.langchain.com/python/langchain-text-splitters/character/CharacterTextSplitter).

## 7. Chunk size

`chunk_size` defines the maximum or target size according to the splitter's implementation and length function.

It affects two competing needs:

- **Retrieval precision:** focused chunks can match narrow queries more precisely.
- **Context completeness:** larger chunks are more likely to contain all the information needed to understand an idea.

A chunk that is too large may combine unrelated topics. A chunk that is too small may omit the definition, entity, or surrounding sentence needed to interpret the retrieved text.

There is no universally correct chunk size. It depends on:

- The document type and structure.
- The embedding model's input limit and tokenizer.
- The LLM's context budget.
- The questions users ask.
- How the retriever and reranker behave.

The current LangChain guide recommends starting with `RecursiveCharacterTextSplitter` for generic prose, then evaluating chunk size and overlap against real retrieval examples rather than choosing values by intuition alone.

## 8. Chunk overlap

`chunk_overlap` specifies how much text should be repeated between neighboring chunks.

Imagine a source split into chunks of 100 characters. With no overlap, a boundary may separate a definition from the sentence that explains it.

With 20 characters of overlap, the next chunk starts with a portion of the previous chunk's ending. This can preserve information near the split boundary.

```mermaid
flowchart LR
    A[Chunk 1: characters 1-100] --> B[Chunk 2: characters 81-180]
    B --> C[Chunk 3: characters 161-260]
    A --- X[20 characters repeated]
    B --- Y[20 characters repeated]
```

### Why overlap helps

Suppose the original text says:

```text
A refresh token is used to obtain a new access token after the
current access token expires.
```

If the split happens between the two lines, a chunk might contain only the first half of the definition while the next chunk contains only the continuation. Overlap increases the chance that at least one chunk contains enough surrounding context.

### The trade-off

More overlap means:

- More repeated text in the index.
- More chunks for the same source in many splitting configurations.
- More embedding calls or embedding tokens.
- More storage and potentially more retrieval duplicates.

A common starting point in current LangChain guidance is **10%–20% of the chunk size**, but this is a starting heuristic, not a universal rule. Validate it against your documents and queries.

For a target chunk size of 1,000 characters, an initial overlap experiment might compare 0, 100 and 200 characters.

### Important clarification

Overlap does not magically reconstruct all missing meaning. It only repeats a boundary region. If chunks are consistently cutting through sections or concepts, prefer a better structural splitter before simply increasing overlap.

## 9. Token-based splitting

Characters, words and tokens are different units.

An LLM and an embedding model process tokens, not Python characters. Tokenization depends on the model/tokenizer and can be affected by:

- Language.
- Punctuation.
- Whitespace.
- Code and identifiers.
- Numbers and unusual symbols.
- Unicode text.

If an embedding model accepts a maximum of 8,000 tokens, a chunk containing 8,000 characters is not guaranteed to contain 8,000 tokens or fewer.

For strict model limits, count tokens with a tokenizer suitable for the model being used.

### 9.1 Token counting with `tiktoken`

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    model_name="gpt-4o-mini",  # Use an encoding compatible with the model family.
    chunk_size=500,            # Target measured in tokens.
    chunk_overlap=50,          # Token overlap.
)

chunks = splitter.split_text(long_text)
```

The factory keeps the recursive separator strategy while using the tokenizer to measure chunk length. This is useful when you want natural boundaries and token-aware sizing.

### 9.2 Direct token splitting

```python
from langchain_text_splitters import TokenTextSplitter

splitter = TokenTextSplitter(
    encoding_name="cl100k_base",
    chunk_size=500,
    chunk_overlap=50,
)

chunks = splitter.split_text(long_text)
```

Direct token splitting is useful for precise token windows, but it can split through a multi-byte Unicode character in some languages. LangChain's current token-splitting guide recommends using a recursive or character splitter with a token-based length function when preserving valid Unicode text is important.

### 9.3 Sentence Transformers tokenizer

If you are embedding with a Sentence Transformers model, `SentenceTransformersTokenTextSplitter` can size chunks according to that model's tokenizer/window.

```python
from langchain_text_splitters import SentenceTransformersTokenTextSplitter

splitter = SentenceTransformersTokenTextSplitter(
    model_name="sentence-transformers/all-mpnet-base-v2",
    tokens_per_chunk=200,
    chunk_overlap=20,
)

chunks = splitter.split_text(long_text)
```

Check the model's actual maximum sequence length and leave room for special tokens. Do not blindly fill the complete context window if the model adds classification, separator or other special tokens.

---

# Part III — Text-Structure-Based Splitting

## 10. Why use natural language structure?

Ordinary prose already has a hierarchy:

```mermaid
flowchart TD
    A[Document] --> B[Paragraph]
    B --> C[Sentence]
    C --> D[Word]
    D --> E[Character]
```

Rather than cutting at arbitrary character offsets, a splitter can first try to preserve larger units such as paragraphs. If a paragraph is too large, it can try sentences; if a sentence is still too large, it can try words or characters.

This is the central idea behind **recursive character splitting**.

## 11. `RecursiveCharacterTextSplitter`

The `RecursiveCharacterTextSplitter` is one of the most useful LangChain text splitters and is the recommended default for generic prose in the current LangChain documentation.

Current import:

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter
```

Its default separator hierarchy is designed to preserve larger text units when possible, typically trying:

1. Paragraph boundary: `"\n\n"`
2. Line boundary: `"\n"`
3. Word boundary: `" "`
4. Character boundary: `""`

The algorithm begins with the preferred, larger separator. If a resulting piece is too large, it recursively moves to a smaller separator until the text can be represented in pieces that fit the target size as closely as possible.

```mermaid
flowchart TD
    A[Input text] --> B[Try paragraph separator]
    B --> C{Pieces fit?}
    C -- Yes --> D[Merge into chunks]
    C -- No --> E[Split oversized pieces by lines]
    E --> F{Pieces fit?}
    F -- Yes --> D
    F -- No --> G[Split by spaces / words]
    G --> H{Pieces fit?}
    H -- Yes --> D
    H -- No --> I[Split by characters]
    I --> D
    D --> J[Final chunks]
```

### 11.1 A small walkthrough

Suppose a paragraph contains 34 characters and the target chunk size is 10.

- The paragraph separator is tried first, but the resulting paragraph is too large.
- The algorithm tries the line/sentence-level separator.
- If individual sentences still exceed 10, it tries a smaller boundary such as spaces.
- This creates small word-level pieces.
- During merging, adjacent pieces are combined where possible without exceeding the target size.

The result is more natural than simply taking every tenth character.

### 11.2 Basic code

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

text = """My name is Nitesh. I am 35 years old.

I live in Gurugram. How are you?"""

splitter = RecursiveCharacterTextSplitter(
    chunk_size=25,
    chunk_overlap=0,
)

chunks = splitter.split_text(text)

for index, chunk in enumerate(chunks):
    print(f"Chunk {index}: {chunk!r}")
```

Try changing `chunk_size` to 10, 25 and 50. Observe how the splitter tends to preserve paragraphs at larger sizes and moves to smaller boundaries as the target decreases.

### 11.3 Why it is better than simple character splitting

| Character-based split | Recursive character split |
|---|---|
| Uses a chosen separator or fixed size | Uses a hierarchy of separators |
| Can cut through words and sentences | Tries larger natural boundaries first |
| Does not recursively repair oversized pieces | Recursively breaks down pieces that are too large |
| Useful as a simple baseline | Strong general-purpose default for prose |

It is still a heuristic splitter. It does not truly understand the meaning of a paragraph, and a very small chunk size may force sentence or word boundaries to be broken.

### 11.4 Important parameters

```python
splitter = RecursiveCharacterTextSplitter(
    separators=["\n\n", "\n", " ", ""],
    chunk_size=1000,
    chunk_overlap=150,
    length_function=len,
    keep_separator=True,
    add_start_index=True,
    strip_whitespace=True,
)
```

- `separators`: ordered list of boundaries to try.
- `chunk_size`: target maximum size according to the length function.
- `chunk_overlap`: amount of repeated content intended between adjacent chunks.
- `length_function`: function used to measure chunk size. By default it is `len`, so it counts characters.
- `keep_separator`: whether separators are retained and where they are placed.
- `add_start_index`: adds the chunk's start position to metadata when used with Document creation/splitting methods.
- `strip_whitespace`: strips leading/trailing whitespace from resulting content.

Check the [current API reference](https://reference.langchain.com/python/langchain-text-splitters/character/RecursiveCharacterTextSplitter) for the exact signature of the version installed in your environment.

## 12. Splitting loaded `Document` objects

A text splitter can work with plain strings or with LangChain `Document` objects.

### 12.1 `split_text()`

Accepts a string and returns a list of string chunks.

```python
chunks = splitter.split_text(text)
```

Use this when you only need the text pieces.

### 12.2 `split_documents()`

Accepts a sequence of `Document` objects and returns smaller `Document` objects.

```python
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

loader = PyPDFLoader("deep_learning_curriculum.pdf")
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150,
    add_start_index=True,
)

chunks = splitter.split_documents(docs)

print(f"Loaded pages: {len(docs)}")
print(f"Created chunks: {len(chunks)}")
print(chunks[0].page_content)
print(chunks[0].metadata)
```

The first PDF loader may create one `Document` per page. The splitter then divides each page's text into smaller pieces. Source metadata such as file path and page number is carried forward so that every child chunk can still be traced to its source.

**Package note:** the loader import above follows the older Document Loaders lecture. For new projects, use the current loader integration package recommended by the relevant loader's documentation. The text splitter import shown here is the current namespace.

### 12.3 `create_documents()`

Accepts a list of strings and can attach per-input metadata.

```python
texts = [
    "First source document text...",
    "Second source document text...",
]

metadatas = [
    {"source": "manual-a.md", "section": "installation"},
    {"source": "manual-b.md", "section": "configuration"},
]

chunks = splitter.create_documents(texts, metadatas=metadatas)
```

This is useful when you have text strings but still want each output chunk represented as a LangChain `Document`.

### 12.4 `split_documents()` vs `create_documents()`

| Method | Input | Output | Typical use |
|---|---|---|---|
| `split_text()` | One string | `list[str]` | You only need text chunks |
| `create_documents()` | `list[str]` and optional metadata | `list[Document]` | You want to create Documents from raw strings |
| `split_documents()` | Existing `list[Document]` | `list[Document]` | You loaded Documents and want to preserve their metadata |

## 13. When should you use recursive character splitting?

Use it as the first baseline when:

- Your source is ordinary prose.
- You do not have a reliable document-specific parser.
- You need a simple strategy that respects paragraph/sentence-like boundaries when possible.
- You want to tune chunk size and overlap empirically.

Do not assume it is optimal for every source. If a document has meaningful headings, tables, JSON hierarchy, code syntax or layout, a specialized structural splitter may do a better job.

---

# Part IV — Document-Structure-Based Splitting

## 14. Why document structure requires a different strategy

Not every document is ordinary prose.

A source can be text-like while following a formal structure:

- Python, JavaScript or Java code.
- Markdown documentation.
- HTML pages.
- JSON API responses.
- LaTeX documents.

For example, Python code is organized around classes, functions, loops, imports and blocks. Markdown is organized around headings, lists, tables and code fences. HTML is organized around elements and heading levels.

If we treat all of these formats as plain prose, we may split them at boundaries that destroy their organization.

The solution is to choose separators or parsing rules that understand the format.

## 15. Language-aware code splitting

### 15.1 `RecursiveCharacterTextSplitter.from_language()`

LangChain can configure a `RecursiveCharacterTextSplitter` with separators appropriate for a programming language.

```python
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

source_code = """
class UserService:
    def get_user(self, user_id):
        return user_id

    def delete_user(self, user_id):
        return None

class OrderService:
    def get_order(self, order_id):
        return order_id
"""

splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.PYTHON,
    chunk_size=300,
    chunk_overlap=30,
)

chunks = splitter.create_documents([source_code])

for chunk in chunks:
    print(chunk.page_content)
```

This is still recursive splitting, but the separator hierarchy is tailored to the selected language. It attempts to split around language-specific constructs before falling back to more generic boundaries.

The `Language` enum and `from_language()` method support multiple languages. Check the installed API's `Language` values rather than assuming every language or syntax is supported equally well.

### 15.2 `PythonCodeTextSplitter`

A dedicated Python splitter is also available:

```python
from langchain_text_splitters import PythonCodeTextSplitter

splitter = PythonCodeTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
)

chunks = splitter.split_text(source_code)
```

The general lesson is to preserve code units such as functions, classes or logical blocks whenever possible. However, these text splitters are not a complete substitute for a language server, compiler, or full AST-based code index. Very large functions and deeply nested syntax can still require a fallback strategy or a parser built for code structure.

### 15.3 JavaScript frameworks

The current API also includes `JSFrameworkTextSplitter`, which is described as handling React/JSX, Vue and Svelte code by considering custom component tags and JavaScript syntax boundaries.

That is a newer, more specialized option than the generic language-aware separators discussed in older lectures. Inspect the API reference and test it on the actual framework syntax used by your repository.

## 16. Markdown splitting

Markdown is a lightweight markup format. Its structure is expressed through headings, lists, code blocks, tables, links and other markers.

Consider a knowledge-base Markdown file:

```markdown
# Authentication

General introduction...

## Access Tokens

How access tokens work...

## Refresh Tokens

How refresh tokens work...

# Database

Connection pooling...
```

A plain character splitter may combine the end of the Authentication section with the beginning of the Database section. A header-aware splitter can retain the heading hierarchy.

### 16.1 `MarkdownHeaderTextSplitter`

```python
from langchain_text_splitters import MarkdownHeaderTextSplitter

markdown_text = """# Authentication

General introduction.

## Access Tokens

Access tokens authorize API requests.

## Refresh Tokens

Refresh tokens are used to obtain new access tokens.

# Database

Connection pooling reuses database connections.
"""

headers_to_split_on = [
    ("#", "Header 1"),
    ("##", "Header 2"),
]

splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=headers_to_split_on,
    strip_headers=False,
)

header_documents = splitter.split_text(markdown_text)

for document in header_documents:
    print(document.page_content)
    print(document.metadata)
```

A chunk can contain metadata such as:

```python
{
    "Header 1": "Authentication",
    "Header 2": "Access Tokens",
}
```

This metadata is valuable during retrieval. You can filter by section or include the heading path when constructing citations and prompts.

### 16.2 Header splitting plus size splitting

Header splitting identifies logical sections; it does not guarantee every section is below a token/character budget. A long section may still be too large.

The robust pattern is often:

1. Split by Markdown headers.
2. Apply a size-based recursive splitter to any section that remains too large.
3. Preserve the heading metadata throughout the second split.

```python
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

headers_to_split_on = [
    ("#", "h1"),
    ("##", "h2"),
    ("###", "h3"),
]

header_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=headers_to_split_on,
    strip_headers=False,
)

section_documents = header_splitter.split_text(markdown_text)

size_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150,
    add_start_index=True,
)

final_chunks = size_splitter.split_documents(section_documents)
```

### 16.3 `ExperimentalMarkdownSyntaxTextSplitter`

The current package also exposes `ExperimentalMarkdownSyntaxTextSplitter`. It aims to preserve original whitespace and formatting while extracting structured metadata for headers, code blocks and horizontal rules. Code blocks can carry a language label in metadata.

This is useful when preserving the source's Markdown representation matters, but the class is explicitly experimental and may change. Do not make a production ingestion pipeline depend on it without pinning the package version and testing upgrades.

Official reference: [ExperimentalMarkdownSyntaxTextSplitter](https://reference.langchain.com/python/langchain-text-splitters/markdown/ExperimentalMarkdownSyntaxTextSplitter).

## 17. HTML splitting

HTML has a tree-like structure:

```html
<article>
  <h1>Authentication</h1>
  <section>
    <h2>Access Tokens</h2>
    <p>Access tokens authorize requests...</p>
  </section>
</article>
```

Flattening this into raw text can lose the relationship between a paragraph and its heading. HTML-aware splitters can retain heading hierarchy or preserve full elements.

### Useful HTML splitters

| Class | What it does |
|---|---|
| `HTMLHeaderTextSplitter` | Splits around HTML headings and attaches the heading hierarchy to metadata |
| `HTMLSectionSplitter` | Uses section tags and font-size information to identify sections; requires `lxml` |
| `HTMLSemanticPreservingSplitter` | Preserves semantic HTML structure, full elements and representations of links/media; may allow some chunks to exceed the requested size to avoid breaking important structure |

Official references: [HTML splitters module](https://reference.langchain.com/python/langchain-text-splitters/html) and [HTML splitter integration guide](https://docs.langchain.com/oss/python/integrations/splitters/split_html).

### When this matters

For a public documentation site, product page or technical knowledge base, the heading hierarchy often tells you what the content is about. A paragraph containing “It supports retries” is ambiguous without the heading that identifies the relevant API or feature.

Keep useful structure in the chunk text or metadata instead of throwing it away during extraction.

## 18. JSON splitting

JSON is structured data, not ordinary prose. A deeply nested API response may look like:

```json
{
  "user": {
    "id": 42,
    "profile": {
      "name": "Asha",
      "location": "Delhi"
    }
  },
  "orders": [
    {"id": 101, "status": "shipped"},
    {"id": 102, "status": "pending"}
  ]
}
```

Arbitrarily cutting this string could produce invalid JSON or separate a value from the key that explains it.

`RecursiveJsonSplitter` can split nested JSON into smaller dictionaries or JSON-formatted strings while preserving hierarchy as much as possible.

```python
from langchain_text_splitters import RecursiveJsonSplitter

payload = {
    "user": {
        "id": 42,
        "profile": {
            "name": "Asha",
            "location": "Delhi",
        },
    },
    "orders": [
        {"id": 101, "status": "shipped"},
        {"id": 102, "status": "pending"},
    ],
}

splitter = RecursiveJsonSplitter(max_chunk_size=200)
json_chunks = splitter.split_json(payload)

for chunk in json_chunks:
    print(chunk)
```

The class also provides methods such as `split_text()` and `create_documents()`. See the [RecursiveJsonSplitter reference](https://reference.langchain.com/python/langchain-text-splitters/json/RecursiveJsonSplitter).

### Practical caution

A syntactically valid JSON chunk is not necessarily a semantically self-contained chunk. For example, splitting a product object from a parent object may remove the customer or account context that gives the product meaning. Preserve identifying parent fields or add them to metadata when needed.

## 19. LaTeX and language-specific NLP splitters

The package also provides specialized options:

- `LatexTextSplitter` attempts to split around LaTeX-formatted layout elements.
- `SpacyTextSplitter` uses spaCy sentence segmentation.
- `NLTKTextSplitter` uses NLTK tokenizers.
- `KonlpyTextSplitter` uses KoNLPy for Korean text.
- `SentenceTransformersTokenTextSplitter` measures input using a Sentence Transformers tokenizer.

These can be useful when the language or source format has boundaries that a generic whitespace-based splitter cannot identify reliably.

They may require additional model downloads, tokenizer assets or native dependencies. Check setup requirements and run a representative sample before making one the default for a large ingestion job.

---

# Part V — Semantic-Meaning-Based Splitting

## 20. Why semantic chunking exists

Length-based and structure-based splitting can fail when one structurally continuous region contains several unrelated topics.

Imagine one paragraph containing:

1. Agricultural policy and farmers.
2. An unrelated discussion about the IPL.
3. A separate section about terrorism.

A paragraph-aware splitter may return the complete paragraph as one chunk because it is structurally one paragraph. Yet that paragraph contains multiple semantic topics.

For retrieval, combining these unrelated subjects into one embedding may reduce precision.

Semantic chunking attempts to find boundaries where the meaning changes, rather than relying only on character count, paragraph boundaries or headings.

## 21. The adjacent-sentence similarity idea

A common semantic chunking approach is:

1. Split the source into sentences.
2. Optionally combine each sentence with neighboring sentences to create a context window.
3. Generate an embedding for each sentence or sentence window.
4. Compare the embeddings of consecutive sentence windows.
5. Identify sudden changes in similarity or distance.
6. Start a new chunk at selected topic boundaries.

```mermaid
flowchart TD
    A[Long paragraph] --> B[Sentence segmentation]
    B --> C[Sentence windows]
    C --> D[Embedding model]
    D --> E[Vectors for adjacent windows]
    E --> F[Cosine similarity / distance]
    F --> G[Threshold rule]
    G --> H[Choose topic boundaries]
    H --> I[Semantic chunks]
```

For consecutive sentence windows:

- High similarity suggests that the two windows may be discussing related material.
- A sudden drop in similarity, or corresponding increase in cosine distance, can indicate a topic change.

Cosine similarity is commonly expressed as:

\[
\operatorname{cosine\_similarity}(a,b)=\frac{a\cdot b}{\|a\|\|b\|}
\]

Cosine distance is often defined as:

\[
\operatorname{cosine\_distance}(a,b)=1-\operatorname{cosine\_similarity}(a,b)
\]

The exact thresholding rule matters. A low similarity value is not automatically a topic boundary in every domain or embedding space.

## 22. Threshold methods

The older LangChain `SemanticChunker` implementation exposes multiple breakpoint threshold strategies, including:

- Percentile.
- Standard deviation.
- Interquartile range.
- Gradient.

Conceptually:

- **Percentile:** choose boundaries among the largest distance changes according to a selected percentile.
- **Standard deviation:** compare each distance with the distribution's mean and standard deviation.
- **Interquartile range:** identify unusually large distances relative to the middle half of the distribution.
- **Gradient:** look for sharp changes in the sequence of distances.

These are statistical heuristics. They are not classifiers that know the correct topic labels. Tune them on representative documents and measure retrieval quality.

## 23. `SemanticChunker`: current status and caution

The lecture demonstrates `SemanticChunker` from `langchain_experimental.text_splitter` with an embedding model. It is useful pedagogically because it makes the semantic-boundary idea concrete.

However, the current official LangChain chunking guide now explicitly describes `SemanticChunker` as living in the **unmaintained `langchain-experimental` package** and recommends recursive or structure-aware splitting for new work. It advises treating semantic chunking as experimental and considering it only when fixed-size splitting cuts across ideas and structure-aware splitting is not applicable.

Therefore:

- Understand the algorithm and its trade-offs.
- Do not treat it as the default current LangChain solution.
- Do not introduce an unmaintained dependency into a new production system without checking its maintenance/security status and pinning dependencies.
- If semantic boundary detection is truly useful, evaluate maintained alternatives or implement a small, tested segmentation component around a maintained embeddings client.

The old lecture's example can be understood as a concept demonstration, not a recommendation to build every current RAG pipeline around `SemanticChunker`.

---

# Part VI — Chunking Ideas That Matter in Modern RAG

## 24. Structural chunking first, semantic chunking only when needed

The most useful modern lesson is not “always use a more sophisticated splitter.” It is:

1. Preserve structure when the source has meaningful structure.
2. Use recursive size splitting to control excessively large sections.
3. Use tokenizer-aware limits when a model's input budget requires them.
4. Test semantic chunking only when simpler strategies fail on your corpus.

Current LangChain guidance recommends recursive character splitting as the general-purpose starting point and structure-aware splitting for Markdown, HTML and source code. It also emphasizes that chunking choices are empirical and should be measured on a representative dataset.

## 25. Small-to-big retrieval and parent-child chunking

A common retrieval problem is that the best chunk for matching a query may be too small to provide enough context to answer it.

For example, a small chunk may contain:

```text
It expires after 15 minutes.
```

This might match a query about expiration, but it does not identify what “it” refers to.

A larger parent section may contain the complete explanation:

```text
Access tokens expire after 15 minutes. Clients should use a refresh token to obtain a new access token without asking the user to authenticate again.
```

The **small-to-big** pattern separates two jobs:

- Store and embed smaller child chunks for more precise matching.
- Link each child to a larger parent passage.
- Retrieve the child chunk, then return its parent passage or surrounding context to the LLM.

```mermaid
flowchart TD
    A[Parent document / section] --> B[Create small child chunks]
    B --> C[Embed child chunks]
    C --> D[Vector index]
    E[User query] --> D
    D --> F[Best matching child]
    F --> G[Resolve parent ID]
    G --> H[Fetch parent passage]
    H --> I[LLM receives richer context]
```

The `ParentDocumentRetriever` helper supports this pattern and is currently documented in `langchain-classic`. The design itself does not depend on that specific helper: you can store `parent_id`, `section_id` or another stable reference in child metadata and resolve it after retrieval.

### Example of parent-child metadata

```python
child_metadata = {
    "source": "auth-guide.md",
    "parent_id": "auth-section-03",
    "section": "Refresh tokens",
    "chunk_index": 2,
}
```

Keep the parent passage in a document store or another storage layer keyed by `parent_id`.

## 26. Contextual retrieval: add context to a chunk

A chunk may be understandable inside its original document but ambiguous once retrieved by itself.

Example source context:

```text
Document: Database Operations Handbook
Section: Connection Pooling

The pool reuses open connections instead of creating a new database connection for every request.
```

A naive chunk might contain only:

```text
The pool reuses open connections instead of creating a new database connection for every request.
```

The word “pool” can be ambiguous when separated from the section and document context.

**Contextual retrieval** adds a short description of the chunk's place in the larger document before indexing it. Anthropic's published approach describes contextual embeddings and contextual BM25: contextual information is prepended to chunks so both dense and lexical retrieval have more context.

This is different from overlap:

- Overlap repeats neighboring source text.
- Contextualization adds a concise description of the chunk's document/section context.

It is also different from semantic splitting: it does not primarily decide where to split; it enriches a chunk after or during chunk preparation.

### Example contextualized chunk

```text
[Document: Database Operations Handbook]
[Section: Connection Pooling]

The pool reuses open connections instead of creating a new database connection for every request.
```

The contextual text should be faithful to the source, not invented facts. If an LLM generates context descriptions, validate quality and consider storing the original unmodified chunk separately for citation and display.

## 27. Late chunking: preserve context before pooling embeddings

Traditional chunking usually follows this order:

```mermaid
flowchart LR
    A[Long document] --> B[Split into chunks]
    B --> C[Embed each chunk independently]
    C --> D[Chunk vectors]
```

A chunk's embedding is computed without seeing the surrounding chunks. It may therefore lose a reference or definition that appears earlier in the document.

**Late chunking** changes the order for compatible long-context embedding models:

1. Pass a long document (or a large window) through the embedding model's transformer so token representations are contextualized by the larger input.
2. Apply chunk boundaries to the contextual token representations.
3. Pool token representations within each chunk to produce one vector per chunk.

```mermaid
flowchart LR
    A[Long document] --> B[Long-context embedding model]
    B --> C[Contextual token vectors]
    C --> D[Apply chunk boundaries]
    D --> E[Pool vectors per chunk]
    E --> F[Context-aware chunk embeddings]
```

This is not simply a new text splitter class. It is an embedding procedure that changes when chunks are pooled into vectors. Boundary detection is still needed.

Late chunking was introduced by Jina AI and described in its research/blog material. It requires an embedding model that exposes suitable contextual token-level representations and supports sufficiently long inputs. Do not assume every embedding API supports it.

## 28. Hierarchical chunking

Hierarchical chunking stores more than one level of content:

- Document level.
- Chapter or section level.
- Paragraph level.
- Small retrieval chunk level.

A query may retrieve a small chunk and then expand to its parent paragraph, section or document. This gives the retrieval system a precise matching unit and a way to recover more context.

It is related to parent-child retrieval, but can represent several levels rather than only one parent/child relationship.

## 29. Chunking is not the same as document parsing

A text splitter cannot recover information that was lost during extraction.

For example, if a PDF loader flattened a multi-column page in the wrong reading order, a splitter cannot reliably reconstruct the original layout. If a table was converted into disconnected cell text, a character splitter cannot infer the missing row/column relationships.

A high-quality ingestion pipeline should therefore consider:

1. Correct extraction/parsing for the source (PDF, HTML, Office document, code, etc.).
2. Structure-aware section or layout detection.
3. Size-aware splitting within sections.
4. Metadata and provenance preservation.
5. Embedding and indexing.

For complex PDFs, tables, diagrams, scans or multi-column pages, investigate document parsers/layout-aware extraction before trying to solve everything by changing `chunk_size`.

---

# Part VII — Choosing and Evaluating a Chunking Strategy

## 30. Strategy comparison

| Strategy | Strength | Weakness | Good starting scenario |
|---|---|---|---|
| Fixed character | Simple and fast | Can cut words and ideas | Baseline, simple plain text |
| `CharacterTextSplitter` | Easy separator-based grouping | Does not recursively repair oversized pieces | Text where a reliable separator exists |
| Recursive character | Preserves larger natural boundaries when possible | Heuristic; does not understand meaning | Generic prose and transcripts |
| Token-based | Controls model/embedding token budget | Token boundaries may be unnatural; tokenizer dependency | Strict token limits or cost control |
| Markdown/HTML structure | Preserves headings and hierarchy | A section may still be too large | Documentation and web pages |
| Code-aware | Respects language constructs better than prose splitting | Not a full AST/code dependency graph | Code repository ingestion |
| JSON structure | Preserves nested data hierarchy | Parent context may still need repeating | API payloads and JSON knowledge bases |
| Semantic chunking | Can detect topic shifts inside continuous prose | Embedding cost and threshold sensitivity | Unstructured prose when structural boundaries fail |
| Small-to-big | Precise matching plus parent context | Requires parent storage/reference management | Questions needing both exact match and broad context |
| Contextual retrieval | Makes isolated chunks less ambiguous | Extra preprocessing or generation cost | Chunks with references that depend on document context |
| Late chunking | Chunk vectors can include broader context | Requires compatible long-context embedding model | Long documents with cross-chunk references |

## 31. How to choose chunk size

Do not start by asking “What is the correct chunk size?” Start with:

- What does one retrieved result need to contain to answer a typical user question?
- What is the embedding model's maximum input and preferred input range?
- What is the generation model's context budget after system prompt, history and other retrieved documents?
- Does the corpus contain headings, tables, code or structured fields?
- Are answers usually located in one paragraph or spread across several sections?

Then build a small experiment.

Example experiment grid:

| Variant | Chunk size | Overlap | Strategy |
|---|---:|---:|---|
| A | 500 | 50 | Recursive characters |
| B | 800 | 100 | Recursive characters |
| C | 1,000 | 150 | Recursive characters |
| D | 1,000 tokens | 100 tokens | Token-aware recursive |
| E | Header sections then 800 | 100 | Structure + recursive |

These numbers are only illustrative test values, not recommendations for every dataset.

## 32. Evaluate with a fixed query set

The current LangChain guide explicitly recommends comparing chunking strategies with a fixed dataset rather than guessing.

Create representative queries whose correct source passages are known. For each chunking variant:

1. Re-chunk the same corpus.
2. Recompute the embeddings and index.
3. Run the same query set.
4. Inspect the retrieved chunks.
5. Score retrieval quality and downstream answer quality.

Useful retrieval measures include:

- **Recall@k:** does the correct source appear in the top `k` retrieved results?
- **Precision@k:** how many of the top `k` retrieved results are relevant?
- **MRR (Mean Reciprocal Rank):** how high is the first relevant result ranked, averaged across queries?
- **nDCG:** does the ranking place highly relevant results above less relevant ones?

Also evaluate the generated answer:

- Is it supported by the retrieved context?
- Does it contain the information needed to answer the question?
- Does it cite the correct source/page/section?
- Does it hallucinate because the chunk omitted a qualifier or definition?
- Does the answer include irrelevant material because the retrieved chunk was too large?

Do not optimize a splitter solely by counting how many chunks it produces. The number of chunks is an operational statistic, not a quality metric.

## 33. A practical chunking evaluation loop

```mermaid
flowchart TD
    A[Choose representative corpus] --> B[Create fixed evaluation queries]
    B --> C[Choose chunking configuration]
    C --> D[Split documents]
    D --> E[Embed and index]
    E --> F[Run fixed queries]
    F --> G[Score retrieval and answers]
    G --> H{Quality acceptable?}
    H -- No --> I[Inspect failure cases]
    I --> J[Adjust structure / size / overlap / context]
    J --> C
    H -- Yes --> K[Record configuration and version]
```

Keep evaluation queries, expected source references and score results versioned. This makes chunking changes reproducible and prevents accidental regressions during ingestion pipeline updates.

---

# Part VIII — A Practical RAG Ingestion Example

## 34. A modern baseline pipeline

This example assumes you already have LangChain `Document` objects from a loader.

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(documents):
    """Split loaded Documents while preserving source metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        add_start_index=True,
    )

    # Each output Document keeps its source metadata and receives chunk text.
    chunks = splitter.split_documents(documents)

    return chunks
```

A slightly more complete inspection step:

```python
def inspect_chunks(chunks, limit=5):
    """Print basic diagnostics for the first few chunks."""
    print(f"Total chunks: {len(chunks)}")

    for index, chunk in enumerate(chunks[:limit]):
        print(f"\n--- Chunk {index} ---")
        print(f"Characters: {len(chunk.page_content)}")
        print(f"Metadata: {chunk.metadata}")
        print(chunk.page_content[:300])
```

In a real ingestion job, also record:

- Source document ID and source version.
- Splitter class and configuration.
- Text splitter package version.
- Chunk index within the source.
- Page/section/header metadata.
- Token count using the embedding model's tokenizer where necessary.

## 35. Adding chunk provenance and stable identifiers

For production RAG, every chunk should be traceable to its original source. A conceptual record might look like:

```python
{
    "document_id": "employee-handbook-v4",
    "source": "employee-handbook.pdf",
    "page": 12,
    "section": "Leave Policy",
    "chunk_index": 3,
    "start_index": 1840,
    "splitter": "RecursiveCharacterTextSplitter",
    "chunk_size": 1000,
    "chunk_overlap": 150,
}
```

The exact metadata keys are application-specific. The important idea is to preserve provenance and enough information to reproduce or update the chunk.

A stable chunk identifier can be derived from a document version plus a chunk's structural position or content hash. Be careful: changing chunk size or overlap can change chunk boundaries and therefore chunk IDs. A re-indexing strategy should account for this.

## 36. Avoid losing headings and source context

A common anti-pattern is to store only `page_content` and discard the metadata returned by the loader or splitter.

That can lead to retrieval results that contain a useful sentence but no way to identify:

- Which source file it came from.
- Which PDF page it belongs to.
- Which Markdown heading contains it.
- Whether it belongs to one product, customer, API version or repository.

Preserve metadata through the pipeline. When metadata itself is important to matching, consider including a concise section path in the text that is embedded, while still storing the structured metadata separately.

## 37. Chunking configuration is part of the index schema

Changing chunk size, overlap, tokenizer, separator rules or parsing strategy changes the content represented by vectors. It is not merely a cosmetic setting.

Treat chunking configuration as part of your index-building pipeline version. When it changes materially, you may need to rebuild or migrate the vector index and compare retrieval quality before switching production traffic.

---

# Part IX — Common Mistakes and Engineering Considerations

## 38. Common mistakes

| Mistake | Why it is a problem | Better approach |
|---|---|---|
| Treating tokens and words as identical | Token counts vary by language and tokenizer | Count with the embedding/model tokenizer |
| Using one chunk size for every corpus | Documents and queries differ | Evaluate a few configurations per corpus |
| Setting overlap extremely high | Duplicates inflate index size and retrieval noise | Start with a modest overlap and measure |
| Using fixed character slicing for all inputs | Can break sentences, JSON, tables and code | Use format-aware boundaries |
| Assuming recursive splitting understands meaning | It uses separators and size heuristics | Use structure and evaluate semantic methods where needed |
| Using semantic chunking everywhere | Extra embedding cost and threshold instability | Treat as an experiment, not the default |
| Dropping loader metadata | Retrieval loses source traceability | Preserve and enrich metadata |
| Embedding chunks without checking them | Bad extraction and malformed chunks enter the index | Inspect samples and run ingestion validation |
| Ignoring embedding model limits | Chunks may be truncated or rejected | Apply the correct tokenizer and leave budget margin |
| Optimizing only for chunk count | Number of chunks does not measure retrieval quality | Evaluate with fixed queries and answer scores |
| Changing chunking without re-index planning | Old vectors may no longer align with source/chunk IDs | Version and rebuild the index when needed |

## 39. Overlap is not a substitute for good boundaries

If a chunk splits a Markdown section in the middle of an unrelated heading, adding more overlap may simply repeat the bad boundary in several chunks.

Use this priority:

1. Correct extraction.
2. Structural boundaries.
3. Size constraint.
4. Moderate overlap.
5. Context expansion at retrieval time when needed.

## 40. Very small chunks are not automatically better

Small chunks can improve the precision of vector matching, but they can also:

- Lose definitions and pronoun references.
- Separate code from the explanation of the code.
- Lose table headers.
- Require the retriever to return many adjacent chunks to reconstruct one answer.
- Increase the number of vectors and duplicate candidates.

A useful retrieval unit should be as small as possible **while still retaining the information needed to interpret it**, not as small as possible in absolute terms.

## 41. Very large chunks are not automatically better

Large chunks may contain complete sections, but their embeddings can combine unrelated concepts. They also consume more of the LLM's context window when retrieved.

A common alternative is to embed small chunks and return a larger parent passage after retrieval.

## 42. Be careful with tables

A table may be visually structured, but its extracted text can be ambiguous if the column headers and row labels are separated from the values.

For example:

| Model | Context window |
|---|---:|
| A | 32K |
| B | 128K |

A chunk containing only `B 128K` is much less informative than one that preserves the header `Model` and `Context window`.

For tables, use a parser that extracts table structure where possible. Then serialize each row with its column names or keep the full table with appropriate metadata. A generic text splitter cannot reconstruct table relationships if extraction has already discarded them.

## 43. Beware of source updates and duplicate chunks

If a source document changes, a naive ingestion process can leave old and new chunks in the index at the same time.

A robust ingestion process should define:

- How source versions are identified.
- How old chunks are removed or marked inactive.
- Whether content hashes are used for change detection.
- How child chunks link to parent sections.
- How re-splitting affects chunk IDs.

This is especially important for living documentation, product catalogues, policy documents and code repositories.

---

# Part X — LangChain API and Version Notes

## 44. Modern package and import path

The lecture is approximately two years old. Its imports and package layout should not be copied uncritically into a new project.

For current Python text splitting, install:

```bash
pip install -U langchain-text-splitters
```

Use imports such as:

```python
from langchain_text_splitters import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter,
    MarkdownHeaderTextSplitter,
    TokenTextSplitter,
    RecursiveJsonSplitter,
)
```

Older tutorials may show:

```python
from langchain.text_splitter import RecursiveCharacterTextSplitter
```

For new code, prefer the dedicated `langchain_text_splitters` package and namespace shown in the current official docs.

## 45. Current guidance versus the lecture

| Lecture framing | Current understanding |
|---|---|
| Character splitting is a simple first approach | Still useful as a baseline, but generic prose usually starts with recursive splitting |
| Recursive Character splitting is the strongest general-purpose approach | Still the official general-purpose starting point for generic text |
| SemanticChunker is an experimental option | Still experimental in practice; the current LangChain guide describes its package as unmaintained and recommends recursive/structure-aware alternatives for new work |
| Document structure means Markdown/code separators | The current package includes more specific HTML and JSON splitters, including HTML semantic preservation and recursive JSON splitting |
| Chunk size and overlap can be chosen heuristically | Current guidance says no universal size exists; measure retrieval and answer quality using a fixed dataset |
| Text splitting and embeddings are separate stages | Usually, but late chunking changes the embedding procedure by contextualizing a larger document before pooling chunk vectors |

## 46. What is genuinely newer or more important now?

The most important updates are not that every application needs a new magical splitter. They are changes in the way engineers design and validate chunking:

1. **Dedicated package and current APIs:** use `langchain-text-splitters` and `langchain_text_splitters`.
2. **Structure-aware options:** the current catalogue contains Markdown, HTML, JSON, Python and JavaScript-framework-specific splitters. Newer HTML and Markdown variants can preserve more of the original structure.
3. **Token-aware sizing:** use the tokenizer that matches the embedding model when a hard input budget matters.
4. **Small-to-big retrieval:** embed a small child chunk and fetch its larger parent context after a match.
5. **Contextual retrieval:** add concise source/section context to chunks before dense and/or lexical indexing.
6. **Late chunking:** for compatible long-context embedding models, contextualize the full passage before pooling vectors for individual chunks.
7. **Evaluation-first tuning:** compare chunk sizes, overlap and strategies on a representative query set rather than trusting a generic recommended number.

These techniques solve different problems. They should not be treated as interchangeable implementations of “better chunking.”

---

# Part XI — Applying These Ideas to Real Projects

## 47. RepoLens: codebase ingestion

RepoLens ingests source files for codebase Q&A. A generic prose splitter is not necessarily the best first choice for source code.

A better starting design is:

1. Parse files by language or use language-aware recursive separators.
2. Keep functions, classes and related declarations together when possible.
3. Attach metadata such as repository URL, commit SHA, file path, language, symbol name and line range.
4. Keep references to the source file and exact line range so the answer can link to the original code.
5. If a function is too large, split it further while retaining its parent symbol and file context.

Example metadata:

```python
{
    "repository": "owner/project",
    "commit_sha": "abc123...",
    "file_path": "src/services/user_service.py",
    "language": "python",
    "symbol": "UserService.get_user",
    "start_line": 10,
    "end_line": 42,
}
```

For code search, the chunk should ideally represent a meaningful symbol or coherent code region rather than an arbitrary number of characters. Also remember that text splitting is not a replacement for AST parsing, symbol resolution, imports analysis or a code graph. Those can complement chunking when building deeper code understanding.

## 48. Threadline: conversation and knowledge documents

For Threadline, consider the source type before selecting a splitter:

- General prose: `RecursiveCharacterTextSplitter` as a baseline.
- Markdown technical notes: `MarkdownHeaderTextSplitter` followed by a size-based splitter.
- Long user-provided documents: preserve source/page/section metadata and use token-aware chunk limits for the embedding model.
- Conversation history: do not blindly split in the middle of a user/assistant exchange. Treat complete turns or message groups as structural units first, then apply a size constraint only when necessary.

The last point is important: conversations have structure that ordinary prose splitting does not know about. A chunk should retain who said what and should not detach an answer from the user request that gives it meaning.

## 49. A reusable ingestion pipeline design

A practical design separates responsibilities:

```mermaid
flowchart TD
    A[Source connector / loader] --> B[Document normalization]
    B --> C[Structure detection]
    C --> D[Chunking policy]
    D --> E[Chunk validation]
    E --> F[Metadata enrichment]
    F --> G[Token counting]
    G --> H[Embedding]
    H --> I[Vector index]
    E --> J[Ingestion diagnostics]
    F --> J
    G --> J
```

The `Chunking policy` can select a strategy based on the document type. It should not force every input through the same splitter.

---

# Part XII — Revision Material

## 50. One-page cheat sheet

| Concept | Remember |
|---|---|
| Text splitting | Divide a large source into smaller processable chunks |
| Chunk | A smaller text/document unit that can be embedded and retrieved |
| Chunk size | Target/max size measured by a configured length function |
| Chunk overlap | Repeated text between adjacent chunks to reduce boundary context loss |
| Character splitting | Simple separator/character-oriented strategy; may produce awkward boundaries |
| Token splitting | Measures or divides content according to a tokenizer |
| Recursive splitting | Tries larger separators first and falls back to smaller ones |
| Structure-aware splitting | Uses the format's structure: headings, tags, JSON hierarchy, code constructs |
| Semantic splitting | Uses meaning/topic-change signals to choose boundaries |
| `split_text()` | String to list of strings |
| `split_documents()` | Documents to smaller Documents |
| `create_documents()` | Strings plus optional metadata to Documents |
| Small-to-big retrieval | Match a child chunk; pass a larger parent passage to the LLM |
| Contextual retrieval | Add source/section context to a chunk for retrieval |
| Late chunking | Contextualize a long text before pooling token representations into chunk vectors |
| Evaluation | Compare chunking variants against fixed queries and known relevant sources |

### Recommended decision path

```mermaid
flowchart TD
    A[What kind of source is it?] --> B{Has clear structure?}
    B -- Markdown / HTML / JSON / code --> C[Use structure-aware splitter]
    B -- Ordinary prose --> D[Start with RecursiveCharacterTextSplitter]
    C --> E{Sections exceed size budget?}
    E -- Yes --> F[Apply recursive size splitting]
    E -- No --> G[Keep structural chunks]
    D --> H{Hard token budget?}
    H -- Yes --> I[Use matching tokenizer for size measurement]
    H -- No --> J[Use character size as initial proxy]
    F --> K[Preserve metadata]
    G --> K
    I --> K
    J --> K
    K --> L[Evaluate retrieval and answers]
```

## 51. Common interview questions

### Q1. Why do we split documents before embedding them?

Large documents may exceed model limits and may contain multiple unrelated topics. Smaller, coherent chunks create more focused embeddings, make retrieval more precise and allow the system to process documents in manageable units.

### Q2. What is chunk overlap?

The amount of text repeated between adjacent chunks. It helps preserve information around boundaries but increases storage, embedding work and retrieval duplication.

### Q3. Why is recursive character splitting usually preferred over simple character splitting?

It tries to preserve larger natural boundaries such as paragraphs before falling back to sentences, words or characters. Simple character splitting does not try a hierarchy of progressively smaller boundaries.

### Q4. Does recursive character splitting understand the meaning of text?

No. It uses an ordered list of separators and a size constraint. It is structure-aware at a basic text level, not a semantic reasoning model.

### Q5. Why should chunk size sometimes be measured in tokens rather than characters?

The embedding and language models have token limits and token-based billing. Character count is only a proxy and can differ substantially from the actual model tokenizer's count.

### Q6. Why use `MarkdownHeaderTextSplitter`?

It divides Markdown by selected headings and stores header hierarchy in metadata, which preserves context and enables section-aware retrieval.

### Q7. Why can semantic chunking be expensive?

It typically embeds sentences or sentence windows to determine semantic boundaries, which adds embedding computation before the normal chunk embedding/indexing pipeline.

### Q8. What is small-to-big retrieval?

Embed and retrieve small child chunks for precision, then resolve the matched child's parent ID and provide a larger parent passage to the LLM for context.

### Q9. How is late chunking different from normal chunking?

Normal chunking splits first and embeds each chunk independently. Late chunking encodes a larger document first, then pools contextual token representations inside each chunk boundary.

### Q10. How do you know which chunking strategy is best?

Use representative queries with known relevant passages. Compare retrieval recall/ranking and the quality/grounding of generated answers across strategies and configurations.

---

# Part XIII — Self-Quiz

## 52. Questions

Try answering these without looking at the solutions.

1. What is text splitting, and where does it sit in a RAG ingestion pipeline?
2. Why can one embedding for an entire large document be less useful than embeddings for coherent chunks?
3. What are the four broad splitting approaches covered in the lecture?
4. What is the difference between character count, word count and token count?
5. What does `chunk_size` control?
6. What does `chunk_overlap` control?
7. Why can very high overlap be inefficient?
8. How is `CharacterTextSplitter` conceptually different from `RecursiveCharacterTextSplitter`?
9. Explain the recursive separator fallback order.
10. What is the difference between `split_text()` and `split_documents()`?
11. Why is source metadata important after splitting?
12. When should you use `RecursiveCharacterTextSplitter.from_tiktoken_encoder()`?
13. Why can direct token splitting be risky for some Unicode text?
14. What problem does `MarkdownHeaderTextSplitter` solve?
15. Why might you apply a recursive splitter after Markdown header splitting?
16. What is the benefit of language-aware code splitting?
17. Why is splitting JSON by arbitrary character offsets a bad idea?
18. How does semantic chunking identify possible topic boundaries?
19. What are percentile and standard-deviation thresholds trying to control?
20. What is the current maintenance caveat around LangChain's older `SemanticChunker`?
21. Explain the small-to-big retrieval pattern.
22. How is contextual retrieval different from overlap?
23. How is late chunking different from embedding each pre-split chunk independently?
24. Why is a chunk count not a sufficient evaluation metric?
25. What metadata would you preserve for a PDF page chunk?
26. What should you consider before re-indexing a corpus after changing the chunking strategy?

## 53. Answers

1. It is dividing a large source into smaller pieces. It usually follows loading/normalization and precedes embedding and indexing.
2. A giant embedding may mix many unrelated topics, while coherent chunks represent narrower concepts that are easier to match to focused queries.
3. Length-based, text-structure-based, document-structure-based and semantic-meaning-based.
4. Characters are string units, words are linguistic units, and tokens are tokenizer-specific units processed by models. They are not interchangeable.
5. The target or maximum size according to the splitter's configured length function.
6. The amount of content intended to be repeated between adjacent chunks.
7. It duplicates more text, creates more indexing/embedding work and may increase retrieval noise.
8. Character splitting uses a chosen separator and merges separated pieces; recursive splitting tries a hierarchy of separators and falls back to smaller units if a piece is too large.
9. Usually paragraphs, then lines, then spaces/words, and finally characters.
10. `split_text()` takes a string and returns strings. `split_documents()` takes Documents and returns smaller Documents while carrying metadata forward.
11. It keeps source, page, section and position information so results can be cited, filtered, traced and updated.
12. When chunk size needs to be measured in tokens using a `tiktoken` encoding rather than characters.
13. A token boundary can split a multi-byte character representation. Prefer token-aware recursive/character splitting when valid Unicode output is required.
14. It splits Markdown by selected headings and records the heading hierarchy in metadata.
15. A Markdown section can be larger than the desired embedding/model input budget.
16. It tries to split around constructs such as classes, functions and blocks rather than treating code as ordinary prose.
17. It can break JSON syntax or separate a value from the key and hierarchy that explain it.
18. It embeds adjacent sentence windows and looks for sudden changes in their similarity/distance.
19. They define statistical rules for deciding which distance changes are large enough to count as breakpoints.
20. The current LangChain chunking guide describes `SemanticChunker` as part of an unmaintained `langchain-experimental` package and recommends recursive or structure-aware splitting for new work.
21. Retrieve a small child chunk for precise matching, then fetch its larger parent passage to supply context to the LLM.
22. Overlap repeats source text at boundaries. Contextual retrieval adds a description of the source/section context to the chunk.
23. Late chunking encodes a larger text first and pools contextual token vectors into chunk vectors afterward.
24. It says nothing about whether the right source was retrieved or whether the answer is correct. Retrieval and answer quality must be measured.
25. Source file, page number, section/header, chunk index, start position and document/version ID where available.
26. Chunk boundaries and IDs may change, so plan how old vectors are replaced, how source versions are tracked and how retrieval regressions are tested.

---

# Part XIV — Hands-On Exercises

## 54. Exercise 1 — Compare character and recursive splitters

Use the same 3–4 paragraph passage with:

- `CharacterTextSplitter(separator=" ")`
- `RecursiveCharacterTextSplitter()`

Try chunk sizes of 80, 150 and 300. Compare word boundaries, paragraph boundaries and chunk lengths.

**Goal:** Understand the difference between a simple separator-based approach and recursive fallback.

## 55. Exercise 2 — Tune chunk size and overlap

Use one technical article. Compare:

- Size 400, overlap 40.
- Size 800, overlap 80.
- Size 1,200, overlap 120.

Record the number of chunks, average size and examples of chunks that lose important context.

**Goal:** See why chunk size is a precision/context trade-off.

## 56. Exercise 3 — PDF loader to chunk pipeline

Load a PDF using an appropriate loader. Split its `Document` objects using `split_documents()`.

Inspect:

- Number of source page documents.
- Number of chunks.
- First chunk's `page_content`.
- First chunk's metadata.
- Whether the original page/source metadata survived.

**Goal:** Understand the complete loader-to-splitter handoff.

## 57. Exercise 4 — Markdown hierarchy

Create a Markdown file with `#`, `##` and `###` sections. Use `MarkdownHeaderTextSplitter` and inspect the metadata of each output `Document`.

Then run a recursive size splitter on the resulting documents.

**Goal:** Preserve document structure while enforcing a size budget.

## 58. Exercise 5 — Token-based sizing

Use `RecursiveCharacterTextSplitter.from_tiktoken_encoder()` with a model-compatible tokenizer. Compare the character counts and token counts of the output chunks.

**Goal:** Understand why character size is not a reliable substitute for model token count.

## 59. Exercise 6 — Code-aware chunking

Take a Python file containing multiple classes and functions. Compare generic recursive splitting against `RecursiveCharacterTextSplitter.from_language(language=Language.PYTHON, ...)`.

Inspect whether chunks preserve complete classes/functions more often.

**Goal:** Understand language-aware splitting and its limitations.

## 60. Exercise 7 — JSON hierarchy

Create nested JSON with customer, order and item structures. Use `RecursiveJsonSplitter` and inspect whether each chunk still has enough parent context to be understood.

**Goal:** Learn why format-aware splitting is different from plain string splitting.

## 61. Exercise 8 — Semantic boundary experiment

Create a paragraph with three unrelated topics. Split it into sentences, generate embeddings and compute similarity between consecutive sentence windows. Visualize the distance values and identify possible breakpoints.

You do not need to use the unmaintained LangChain `SemanticChunker` to understand the underlying algorithm.

**Goal:** Understand the mathematics and cost of semantic chunking.

## 62. Exercise 9 — Parent-child retrieval

Create larger parent sections and small child chunks. Store the parent ID in each child's metadata. Retrieve a child, resolve its parent ID and pass the complete parent section to the LLM.

**Goal:** Understand small-to-big retrieval.

## 63. Exercise 10 — Build a chunk evaluation dataset

Write 15–20 questions whose answers are present in your source documents. Record the expected source passage for each question. Compare at least three chunking configurations using the same queries.

Record:

- Whether the correct passage appears in the top 3 or top 5.
- Whether retrieved chunks contain enough context.
- Whether the answer is correct and grounded.
- Which configuration produces the most useful citations.

**Goal:** Make chunking a measurable engineering decision rather than a guess.

---

# Sources and Further Reading

The lecture transcript is the source for the foundational explanation and its four-way taxonomy. The following external material was used to verify current APIs and add the clearly labelled modern updates.

1. [LangChain — Text splitter integrations](https://docs.langchain.com/oss/python/integrations/splitters)
2. [LangChain — Chunk documents for retrieval](https://docs.langchain.com/oss/python/langchain/chunking)
3. [LangChain — Python text-splitters API reference](https://reference.langchain.com/python/langchain-text-splitters)
4. [RecursiveCharacterTextSplitter API](https://reference.langchain.com/python/langchain-text-splitters/character/RecursiveCharacterTextSplitter)
5. [TextSplitter API](https://reference.langchain.com/python/langchain-text-splitters/base/TextSplitter)
6. [Token-based splitting guide](https://docs.langchain.com/oss/python/integrations/splitters/split_by_token)
7. [Markdown header splitting guide](https://docs.langchain.com/oss/python/integrations/splitters/markdown_header_metadata_splitter)
8. [Recursive JSON splitting guide](https://docs.langchain.com/oss/python/integrations/splitters/recursive_json_splitter)
9. [Code splitting guide](https://docs.langchain.com/oss/python/integrations/splitters/code_splitter)
10. [HTML splitting guide](https://docs.langchain.com/oss/python/integrations/splitters/split_html)
11. [Anthropic — Contextual Retrieval](https://www.anthropic.com/research/contextual-retrieval)
12. [Jina AI — Late Chunking in Long-Context Embedding Models](https://jina.ai/news/late-chunking-in-long-context-embedding-models/)
13. [Jina AI — What Late Chunking Really Is and What It’s Not](https://jina.ai/en-US/news/what-late-chunking-really-is-and-what-its-not-part-ii/)

---

**Final takeaway:** a text splitter is not merely a utility that cuts a string into smaller strings. It is part of the retrieval design. Good chunking preserves enough of the document's structure and meaning to make each retrieved unit useful, traceable and appropriately sized for the embedding and generation models. Start with recursive or structure-aware splitting, preserve metadata, and let retrieval evaluation—not intuition—decide the final configuration.
