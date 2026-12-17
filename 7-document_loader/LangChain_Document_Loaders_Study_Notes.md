# LangChain Document Loaders

> Detailed study notes on document loaders: why RAG applications need them, how LangChain standardises data from different sources into `Document` objects, how to load text/PDF/web/CSV data, how to process directories, and how eager and lazy loading differ.
>
> **Lecture scope:** This lecture introduces the RAG pipeline and focuses on document loading. It covers `TextLoader`, `PyPDFLoader`, `WebBaseLoader`, `CSVLoader`, `DirectoryLoader`, eager vs lazy loading, the wider loader ecosystem, and custom loaders. Text splitting, vector stores, and retrievers are introduced as later topics rather than taught in depth here.

> **Important ecosystem note (16 December 2026):** The lecture uses classes from `langchain_community.document_loaders`. LangChain announced the immediate sunset of `langchain-community` on **22 May 2026**, and the repository was archived on **19 June 2026**. The old API references remain useful for understanding this lecture and maintaining existing projects, but new projects should prefer maintained, standalone integration packages shown in the current LangChain integration catalogue. The legacy imports below are explicitly labelled where they appear.

---

# Document Loader Directory — Start Here

This directory is deliberately placed at the beginning so you can return to it when building a project. LangChain does not have one small, permanently fixed list of loaders: integrations are added, moved into standalone packages, deprecated, or maintained by partners. The two catalogues below are therefore the source of truth for the complete and changing inventories.

## 1. Complete official integration catalogue

**[LangChain — Document Loader Integrations (current catalogue)](https://docs.langchain.com/oss/python/integrations/document_loaders)**

This is the primary page to visit when selecting a loader for a new project. Its entries link to the integration-specific setup and API documentation. It groups integrations into categories such as webpages, PDFs, cloud providers, databases, common file types, productivity tools, and other partner integrations.

| Category | What you can load | Examples listed in the current catalogue |
|---|---|---|
| Productivity tools | Work-management, mail, classroom and collaboration content | AgentMail, Google Classroom |
| Webpages and crawling | Static pages, crawled websites, extracted page content | Unstructured, Apify, Diffbot, Docling, Firecrawl, Hyperbrowser, AgentQL, DomPruner, Spidra, CRW, Plasmate |
| PDFs and document parsing | Text PDFs, scanned PDFs, layout-aware and structured extraction | Unstructured, Upstage, Docling, MinerU, OpenDataLoader PDF, ReadAnyDoc, pdfmuse, oxidize-pdf, pdf-inspector |
| Cloud storage | Files stored in object storage and cloud drives | Azure Blob Storage, Google Cloud Storage, Google Drive |
| Databases and data platforms | Rows, records, tables, and platform-specific data | BigQuery, AstraDB, AlloyDB, Cloud SQL, Firestore, Spanner, Bigtable, SingleStore, Kinetica |
| Common file formats | Mixed file types, office formats, specialised documents | Unstructured, Docling, HWP/HWPX, ReadAnyDoc, Polaris AI Data Insight |
| Audio and transcripts | Audio transcription and transcript documents | Google Speech-to-Text, Soniox, EasyTranscriber, TranscriptFetch |
| YouTube and other content sources | Video transcripts, licensed content, and other web sources | YouTube transcript integrations, Opedd, Outline, LangSmith |

The table is a category-level orientation, not a replacement for the live catalogue. The official page contains the current integration names and links to the specific implementation guides. It is the place to check exact package names, imports, installation commands, and supported options.

### Full current integration roster (as listed in the official catalogue)

The following names are transcribed from the official **All document loaders** list. Some are loader class names; others are integration/provider labels whose exact Python class name is shown on the linked integration page. Open the [official catalogue](https://docs.langchain.com/oss/python/integrations/document_loaders) to follow each entry to its own setup and API documentation. This list is a snapshot of the live catalogue, not a promise that every third-party integration has the same maintenance status.

| Area | Current listed loader / integration names |
|---|---|
| Google Cloud and data services | Google BigQuery; Google Cloud Storage Directory; Google Cloud Storage File; Google Drive; Google Speech-to-Text Audio Transcripts; Google AlloyDB for PostgreSQL; Google Cloud SQL for PostgreSQL; Google Firestore (Native Mode); Google Spanner; Google Bigtable; Google Cloud SQL for MySQL; Google Firestore (Datastore Mode); Google Cloud SQL for SQL Server; Google Memorystore for Redis; Google El Carro for Oracle Workloads |
| Other databases and enterprise data | AstraDB; Oracle AI Vector Search Document Processing; Oracle Autonomous Database; SingleStore; Kinetica Document Loader; Airbyte; LangChain Box; MeshArc; XNS Blob; XNS; PowerScale Document Loader |
| PDFs and document parsing | UnstructuredLoader; Docling / DoclingLoader; Upstage; PyMuPDF4LLMLoader; OpenDocKitLoader; OpenDataLoader PDF; PDFParser; Docugami; FlatmarkLoader; PyMuPDFLayoutLoader; ReadAnyDocLoader; SectionAnythingLoader; MinerULoader; PolarisAIDataInsightLoader; FastOCRLoader; HwpHwpxLoader; PaddleOCR-VL; PdfInspectorLoader; SuperPDFLoader; PDFluentLoader; TablewiseLoader; CVFileLoader; PdfmuseLoader; EnconvertLoader; OxidizePdfLoader; AnyToMarkdownLoader |
| Web scraping, browsing, and crawling | ApifyCrawlLoader; ApifyDatasetLoader; FirecrawlLoader; HyperbrowserLoader; SpidraLoader; CrwLoader; DiffbotCrawlLoader; DiffbotExtractLoader; AgentReaderLoader; DomPrunerLoader; WebCrawlerAPILoader; AgentQLLoader; ProxyHatLoader; PlasmateSOMLoader; CommentScraperLoader; HydrafetchLoader; Web2MDLoader |
| Video, audio, transcripts, and content feeds | YoutubeLoaderDL; GetYouTubeTranscriptLoader; TranscriptFetchLoader; Soniox; EasyTranscriberLoader; LyrenthLoader; OpeddFeedLoader; Outline; ReplyLayerLoader; AnakinLoader |
| Productivity, email, learning, and collaboration | Google Classroom; AgentMail; AlfrescoLoader; OpenDMALoader; ImportlyLoader; SecureLangChainLoader; QuanticDataLoader; ProxmintLoader; CapslaneLoader; CellproseLoader; UnDatasIO |

The official page may add, rename, or remove integrations. Treat it as the live source of truth and use the linked provider page for exact imports rather than guessing a class name from an integration label.

## 2. Complete legacy `langchain-community` loader class reference

**[LangChain Community — Document Loaders API Reference](https://reference.langchain.com/python/langchain-community/document_loaders)**

This is the broad class index for the older `langchain_community.document_loaders` ecosystem. It contains a very large number of classes contributed over time. Use it when reading older tutorials, understanding the lecture's imports, or maintaining an existing codebase.

The following class roster is a practical map of the most recognisable legacy loader families. The links lead to the relevant module/class reference pages; the master index above contains the wider and changing class inventory.

### Local files, folders, and structured files

| Loader class | Typical use | API documentation |
|---|---|---|
| `TextLoader` | Plain-text files such as `.txt`, logs, transcripts, and source snippets | [Text/directory loader reference](https://reference.langchain.com/python/langchain-community/document_loaders/directory) |
| `DirectoryLoader` | Load many files from a directory using glob patterns and a selected loader class | [DirectoryLoader API](https://reference.langchain.com/python/langchain-community/document_loaders/directory/DirectoryLoader) |
| `GenericLoader` | Combine a blob loader with a blob parser | [Full community loader index](https://reference.langchain.com/python/langchain-community/document_loaders) |
| `CSVLoader` | One `Document` per CSV row | [CSVLoader API](https://reference.langchain.com/python/langchain-community/document_loaders/csv_loader/CSVLoader) |
| `UnstructuredCSVLoader` | Parse CSV through Unstructured, including table-aware output | [CSV loader module](https://reference.langchain.com/python/langchain-community/document_loaders/csv_loader) |
| `JSONLoader` | Extract records or selected fields from JSON | [JSON loader module](https://reference.langchain.com/python/langchain-community/document_loaders/json_loader) |
| `BSHTMLLoader` | Parse a local HTML file | [Directory/file loader module](https://reference.langchain.com/python/langchain-community/document_loaders/directory) |
| `UnstructuredFileLoader` | General file parsing through Unstructured | [Unstructured loader module](https://reference.langchain.com/python/langchain-community/document_loaders/unstructured) |
| `UnstructuredMarkdownLoader` | Markdown files, optionally separated into semantic elements | [Full community loader index](https://reference.langchain.com/python/langchain-community/document_loaders) |
| `PythonLoader` | Python source files | [PythonLoader API](https://reference.langchain.com/python/langchain-community/document_loaders/python/PythonLoader) |
| `NotebookLoader` | Jupyter notebooks (`.ipynb`) | [Full community loader index](https://reference.langchain.com/python/langchain-community/document_loaders) |
| `Docx2txtLoader` | Word `.docx` files using `docx2txt` | [Word document loader module](https://reference.langchain.com/python/langchain-community/document_loaders/word_document) |
| `UnstructuredWordDocumentLoader` | `.doc` and `.docx` files using Unstructured | [Word document loader module](https://reference.langchain.com/python/langchain-community/document_loaders/word_document) |
| `UnstructuredExcelLoader` | Excel workbooks and sheets | [Excel loader module](https://reference.langchain.com/python/langchain-community/document_loaders/excel) |
| `MHTMLLoader`, `XMLLoader`, `TomlLoader`, `SRTLoader` | MHTML, XML, TOML, and subtitle files | [Full community loader index](https://reference.langchain.com/python/langchain-community/document_loaders) |

### PDF loaders and parsers

| Loader class | Typical use | API documentation |
|---|---|---|
| `PyPDFLoader` | Straightforward text extraction from ordinary PDFs, commonly page by page | [PyPDFLoader API](https://reference.langchain.com/python/langchain-community/document_loaders/pdf/PyPDFLoader) |
| `PyMuPDFLoader` | PDF extraction using PyMuPDF | [PDF loader module](https://reference.langchain.com/python/langchain-community/document_loaders/pdf) |
| `PDFPlumberLoader` | PDF extraction with `pdfplumber`, often useful for tables/layout-sensitive text | [PDFPlumberLoader API](https://reference.langchain.com/python/langchain-community/document_loaders/pdf/PDFPlumberLoader) |
| `PDFMinerLoader` | PDF text extraction using PDFMiner | [PDF loader module](https://reference.langchain.com/python/langchain-community/document_loaders/pdf) |
| `PyPDFium2Loader` | PDF extraction through PDFium | [PDF loader module](https://reference.langchain.com/python/langchain-community/document_loaders/pdf) |
| `PyPDFDirectoryLoader` | Load a directory of PDFs | [PDF loader module](https://reference.langchain.com/python/langchain-community/document_loaders/pdf) |
| `UnstructuredPDFLoader` | Structured or element-based PDF parsing | [PDF loader module](https://reference.langchain.com/python/langchain-community/document_loaders/pdf) |
| `AmazonTextractPDFLoader` | OCR/document extraction through AWS Textract | [PDF loader module](https://reference.langchain.com/python/langchain-community/document_loaders/pdf) |
| `DocumentIntelligenceLoader` | Document extraction through Azure AI Document Intelligence | [PDF loader module](https://reference.langchain.com/python/langchain-community/document_loaders/pdf) |
| `DedocPDFLoader`, `MathpixPDFLoader`, `ZeroxPDFLoader`, `LLMSherpaFileLoader` | Alternative extraction strategies for scanned, mathematical, layout-rich, or vision-assisted PDFs | [PDF loader module](https://reference.langchain.com/python/langchain-community/document_loaders/pdf) |

### Web, HTML, crawling, and search

| Loader class | Typical use | API documentation |
|---|---|---|
| `WebBaseLoader` | Fetch and parse static web pages | [WebBaseLoader API](https://reference.langchain.com/python/langchain-community/document_loaders/web_base/WebBaseLoader) |
| `AsyncHtmlLoader` | Fetch web pages asynchronously | [Async HTML loader module](https://reference.langchain.com/python/langchain-community/document_loaders/async_html) |
| `SeleniumURLLoader` | Load pages rendered by a browser using Selenium | [Full community loader index](https://reference.langchain.com/python/langchain-community/document_loaders) |
| `PlaywrightURLLoader` | Browser-based page loading with Playwright | [Full community loader index](https://reference.langchain.com/python/langchain-community/document_loaders) |
| `UnstructuredURLLoader` | Fetch remote files/pages and parse using Unstructured | [Full community loader index](https://reference.langchain.com/python/langchain-community/document_loaders) |
| `SitemapLoader` | Discover and load URLs listed in a sitemap | [Full community loader index](https://reference.langchain.com/python/langchain-community/document_loaders) |
| `RecursiveUrlLoader` | Crawl pages recursively from a starting URL | [Full community loader index](https://reference.langchain.com/python/langchain-community/document_loaders) |
| `NewsURLLoader`, `WikipediaLoader`, `ArxivLoader`, `HNLoader`, `RedditLoader` | Load specific web/public knowledge sources | [Full community loader index](https://reference.langchain.com/python/langchain-community/document_loaders) |

### Cloud storage, drives, and enterprise tools

| Loader class | Typical use | API documentation |
|---|---|---|
| `S3FileLoader`, `S3DirectoryLoader` | Individual files or directories in Amazon S3 | [Full community loader index](https://reference.langchain.com/python/langchain-community/document_loaders) |
| `GCSFileLoader`, `GCSDirectoryLoader` | Google Cloud Storage objects or directories | [Current integrations catalogue](https://docs.langchain.com/oss/python/integrations/document_loaders) |
| `AzureBlobStorageFileLoader`, `AzureBlobStorageContainerLoader` | Azure Blob Storage files/containers | [Current integrations catalogue](https://docs.langchain.com/oss/python/integrations/document_loaders) |
| `GoogleDriveLoader` | Google Drive documents | [Current integrations catalogue](https://docs.langchain.com/oss/python/integrations/document_loaders) |
| `DropboxLoader`, `OneDriveLoader`, `SharePointLoader`, `OneNoteLoader` | Microsoft/Dropbox productivity content | [Current integrations catalogue](https://docs.langchain.com/oss/python/integrations/document_loaders) |
| `NotionDirectoryLoader`, `NotionDBLoader`, `ConfluenceLoader`, `SlackDirectoryLoader` | Knowledge bases and collaboration tools | [Full community loader index](https://reference.langchain.com/python/langchain-community/document_loaders) |
| `GitLoader`, `GithubRepoLoader`, `GitHubIssuesLoader` | Git repositories, source files, and issue history | [Full community loader index](https://reference.langchain.com/python/langchain-community/document_loaders) |

### Databases, dataframes, datasets, and APIs

| Loader class | Typical use | API documentation |
|---|---|---|
| `SQLDatabaseLoader` | Convert database query results into Documents | [Full community loader index](https://reference.langchain.com/python/langchain-community/document_loaders) |
| `BigQueryLoader`, `AthenaLoader`, `SnowflakeLoader` | Cloud data warehouse query results | [Current integrations catalogue](https://docs.langchain.com/oss/python/integrations/document_loaders) |
| `MongoDBLoader`, `CassandraLoader`, `CouchbaseLoader`, `TiDBLoader`, `FaunaLoader`, `SurrealDBLoader` | NoSQL or specialised database records | [Full community loader index](https://reference.langchain.com/python/langchain-community/document_loaders) |
| `DataFrameLoader`, `PolarsDataFrameLoader`, `GeoDataFrameLoader`, `PySparkDataFrameLoader`, `XorbitsLoader` | Data held in dataframe objects | [Full community loader index](https://reference.langchain.com/python/langchain-community/document_loaders) |
| `HuggingFaceDatasetLoader`, `TensorflowDatasetLoader` | ML datasets | [Full community loader index](https://reference.langchain.com/python/langchain-community/document_loaders) |
| `AirtableLoader`, `StripeLoader`, `TrelloLoader`, `FigmaFileLoader`, `ArcGISLoader` | Product-specific APIs and records | [Full community loader index](https://reference.langchain.com/python/langchain-community/document_loaders) |

### Audio, transcripts, chat exports, and social platforms

| Loader class | Typical use | API documentation |
|---|---|---|
| `YouTubeLoader` | YouTube captions/transcripts | [YouTube loader module](https://reference.langchain.com/python/langchain-community/document_loaders/youtube) |
| `AssemblyAIAudioTranscriptLoader`, `AssemblyAIAudioLoaderById` | Audio transcription or retrieval of existing transcripts | [AssemblyAI loader module](https://reference.langchain.com/python/langchain-community/document_loaders/assemblyai) |
| `GoogleSpeechToTextLoader` | Speech-to-text output | [Full community loader index](https://reference.langchain.com/python/langchain-community/document_loaders) |
| `ChatGPTLoader`, `DiscordChatLoader`, `TelegramChatFileLoader`, `WhatsAppChatLoader`, `FacebookChatLoader` | Chat exports and message histories | [Full community loader index](https://reference.langchain.com/python/langchain-community/document_loaders) |
| `TwitterTweetLoader`, `MastodonTootsLoader` | Social posts | [Full community loader index](https://reference.langchain.com/python/langchain-community/document_loaders) |

> **How to use this directory:** start with the current official integration catalogue for a new project. Use the legacy class reference when following older examples or maintaining an existing codebase. Do not assume that every class in `langchain_community` is still actively maintained just because an API page exists.

## 3. Core document-loading abstractions

| Class / concept | Purpose | Documentation |
|---|---|---|
| `Document` | Standard container for text plus metadata | [Document reference](https://reference.langchain.com/python/langchain-core/documents) |
| `BaseLoader` | Base interface for document loaders | [BaseLoader reference](https://reference.langchain.com/python/langchain-core/document_loaders/base/BaseLoader) |
| `Blob` | Raw file/data abstraction before parsing | [Blob and blob loaders](https://reference.langchain.com/python/langchain-core/document_loaders/blob_loaders) |
| `BlobLoader` | Loads raw blobs from a storage source | [Blob loader reference](https://reference.langchain.com/python/langchain-core/document_loaders/blob_loaders) |
| `BaseBlobParser` | Converts raw blobs into `Document` objects | [Core document loader reference](https://reference.langchain.com/python/langchain-core/document_loaders) |
| `LangSmithLoader` | Loads LangSmith dataset examples as Documents | [LangSmithLoader reference](https://reference.langchain.com/python/langchain-core/document_loaders/langsmith) |

---

## Contents

**[Part 1 — RAG and document loading](#part-1--rag-and-document-loading)**

1. [Why RAG exists](#1-why-rag-exists)
2. [The four core RAG components](#2-the-four-core-rag-components)
3. [What is a document loader?](#3-what-is-a-document-loader)
4. [The LangChain `Document` object](#4-the-langchain-document-object)
5. [The common loader workflow](#5-the-common-loader-workflow)

**[Part 2 — The four loaders in the lecture](#part-2--the-four-loaders-in-the-lecture)**

6. [`TextLoader`](#6-textloader)
7. [`PyPDFLoader`](#7-pypdfloader)
8. [Choosing a PDF parser](#8-choosing-a-pdf-parser)
9. [`WebBaseLoader`](#9-webbaseloader)
10. [`CSVLoader`](#10-csvloader)

**[Part 3 — Directories and loading strategies](#part-3--directories-and-loading-strategies)**

11. [`DirectoryLoader`](#11-directoryloader)
12. [`load()` vs `lazy_load()`](#12-load-vs-lazy_load)
13. [Processing a lazy stream safely](#13-processing-a-lazy-stream-safely)

**[Part 4 — The wider loader ecosystem](#part-4--the-wider-loader-ecosystem)**

14. [Other loader families](#14-other-loader-families)
15. [How to select a loader](#15-how-to-select-a-loader)

**[Part 5 — Engineering reference](#part-5--engineering-reference)**

16. [Custom document loaders](#16-custom-document-loaders)
17. [The modern Blob + parser architecture](#17-the-modern-blob--parser-architecture)
18. [How document loaders fit into a RAG ingestion pipeline](#18-how-document-loaders-fit-into-a-rag-ingestion-pipeline)
19. [Metadata, provenance, and source citations](#19-metadata-provenance-and-source-citations)
20. [Common mistakes and debugging](#20-common-mistakes-and-debugging)
21. [Current API and package notes](#21-current-api-and-package-notes)
22. [How this connects to RepoLens and Threadline](#22-how-this-connects-to-repolens-and-threadline)
23. [Revision cheat sheet](#23-revision-cheat-sheet)
24. [Self-quiz](#24-self-quiz)
25. [Hands-on exercises](#25-hands-on-exercises)

---

## Lecture timeline

| Video time | Topic |
|---|---|
| 0:00 | Introduction and why RAG is the next playlist section |
| 2:21 | Recap of LangChain fundamentals |
| 3:33 | What RAG is and why an external knowledge base is useful |
| 8:34 | Four core RAG components |
| 10:59 | Definition of document loaders and the `Document` format |
| 13:09 | `TextLoader` |
| 22:01 | `PyPDFLoader` |
| 26:51 | Limitations of basic PDF extraction and alternative PDF loaders |
| 29:53 | `DirectoryLoader` |
| 37:24 | Eager loading vs lazy loading |
| 42:18 | `WebBaseLoader` |
| 49:39 | `CSVLoader` |
| 52:23 | Other document-loader integrations |
| 54:38 | Building a custom document loader |

---

# Part 1 — RAG and document loading

> **Sections 1–5.** Understand why RAG applications need external data, where document loaders fit, and why all sources are converted into a common `Document` representation.

## 1. Why RAG exists

### 1.1 The limitation of a model's built-in knowledge

A general-purpose LLM generates responses from information learned during training and from whatever context is included in the current request. Its built-in knowledge is not automatically connected to your private files, internal company systems, or every newly published document.

Consider three questions:

- “What happened in the latest release of our internal product?”
- “What does the design document in our engineering drive say about authentication?”
- “Summarise the customer feedback that arrived in our database this week.”

A general model cannot reliably answer these questions unless the relevant information is provided to it or made accessible through a connected system.

### 1.2 Give the application access to an external knowledge base

Retrieval-Augmented Generation (RAG) combines information retrieval with language generation:

1. Store or index external information in a knowledge source.
2. Receive a user's question.
3. Retrieve relevant pieces of that information.
4. Add the retrieved information to the LLM's context.
5. Ask the LLM to generate an answer grounded in that context.

```mermaid
flowchart TD
    U["User question"] --> R["Retrieve relevant information"]
    KB[("External knowledge base")] --> R
    R --> C["Relevant context"]
    U --> P["Build grounded prompt"]
    C --> P
    P --> M["LLM"]
    M --> A["Answer"]
```

RAG does not permanently teach the model the contents of your files. It retrieves useful evidence at query time and includes that evidence in the model request.

### 1.3 Why RAG is useful

**Private or organisation-specific knowledge.** The application can retrieve internal documentation, support tickets, product manuals, or other controlled data instead of expecting a public model to know it already.

**Information that changes over time.** When the indexed knowledge source is updated, later retrievals can use the updated information without retraining the LLM. The ingestion/indexing process still needs to run so the new content becomes searchable.

**Large collections.** A large corpus does not need to be inserted into every prompt. The application retrieves a smaller set of relevant chunks for each question.

**Traceability.** If source metadata is preserved, the application can show which file, page, URL, or record supported an answer.

> RAG is not a guarantee of correctness. Retrieval may return irrelevant or incomplete evidence, and the model may still misinterpret the context. Good ingestion, chunking, retrieval, prompting, and evaluation all matter.

## 2. The four core RAG components

The lecture introduces four major components that commonly appear in a RAG ingestion and query pipeline:

| Component | Responsibility | Main question it answers |
|---|---|---|
| Document loaders | Read content from original data sources and convert it into `Document` objects | “How do I get the source data into the application?” |
| Text splitters | Divide long documents into smaller, useful chunks | “How should the content be divided?” |
| Vector stores | Store embeddings and associated document data for similarity search | “Where do I index the chunks?” |
| Retrievers | Find relevant documents/chunks for a query | “Which content is most relevant to this question?” |

```mermaid
flowchart LR
    S["Files / websites / databases"] --> DL["Document loader"]
    DL --> D["Document objects"]
    D --> TS["Text splitter"]
    TS --> C["Chunks"]
    C --> E["Embedding model"]
    E --> VS[("Vector store")]
    Q["User query"] --> RET["Retriever"]
    VS --> RET
    RET --> CTX["Retrieved context"]
    CTX --> LLM["LLM"]
    Q --> LLM
    LLM --> A["Grounded answer"]
```

This lecture focuses on the first component: document loaders. The other components will build on the output that loaders produce.

## 3. What is a document loader?

A **document loader** is a component that reads information from a source and converts it into LangChain's standard `Document` representation.

The original source can be very different from one project to another:

- a local `.txt` file;
- a PDF stored on disk;
- a web page;
- a CSV spreadsheet;
- a directory containing hundreds of files;
- an object in cloud storage;
- a row from a database;
- a page from a knowledge-management tool.

Without a common representation, every later component would need to understand every original source format. That would make the ingestion pipeline difficult to compose.

The loader acts as an adapter:

```mermaid
flowchart TD
    A["Text file"] --> T["Text loader"]
    B["PDF"] --> P["PDF loader"]
    C["Web page"] --> W["Web loader"]
    D["CSV"] --> V["CSV loader"]
    T --> O["Common Document format"]
    P --> O
    W --> O
    V --> O
    O --> N["Splitter / embeddings / retrieval"]
```

The important idea is that downstream code should not have to care whether a piece of text originally came from a PDF, a web page, or a CSV row. It should receive a consistent object with content and metadata.

## 4. The LangChain `Document` object

A LangChain `Document` is a structured container for a piece of text and the metadata associated with it.

It has two fields you will use constantly:

| Field | Type | Meaning |
|---|---|---|
| `page_content` | `str` | The actual text content that downstream components will process |
| `metadata` | `dict` | Additional information about the content, such as its source, page number, title, author, or row identifier |

A simplified example:

```python
from langchain_core.documents import Document

# Represent a small piece of source content using LangChain's standard format.
document = Document(
    page_content="LangChain provides components for building LLM applications.",
    metadata={
        "source": "langchain-notes.txt",
        "topic": "LangChain",
        "page": 1,
    },
)

# Read the actual text stored inside the Document.
print(document.page_content)

# Read its source and other descriptive information.
print(document.metadata)
```

Conceptually, the object looks like this:

```mermaid
flowchart TB
    D["Document"]
    D --> PC["page_content: actual text"]
    D --> MD["metadata: source, page, title, etc."]
```

### Why separate content and metadata?

The content is what you generally split, embed, retrieve, and place in a prompt. Metadata describes where that content came from and how to interpret it.

For example, a PDF page may produce:

```python
Document(
    page_content="Chapter 1: Introduction ...",
    metadata={
        "source": "deep-learning-curriculum.pdf",
        "page": 0,
        "total_pages": 23,
    },
)
```

The application can use `page_content` to answer a question and use `metadata` to display a citation such as “deep-learning-curriculum.pdf, page 1”.

> **Important:** `Document` is intended for retrieval and document-processing workflows. It is not a chat message. A chat model conversation uses message objects such as system, human, and AI messages.

## 5. The common loader workflow

Most loaders follow a familiar pattern:

1. Import the loader class from its integration package.
2. Construct the loader with source-specific configuration.
3. Call a loading method.
4. Receive one or more `Document` objects.
5. Inspect or pass those objects into the next ingestion step.

```mermaid
sequenceDiagram
    participant App as Application
    participant Loader as Document loader
    participant Source as File / API / storage
    participant Docs as Document objects

    App->>Loader: Construct with source configuration
    App->>Loader: load()
    Loader->>Source: Read or fetch source data
    Source-->>Loader: Raw source content
    Loader->>Loader: Parse and extract text
    Loader->>Docs: Create Document objects
    Loader-->>App: List of Documents
```

The exact constructor arguments differ by loader. A PDF loader needs a PDF path or URL; a web loader needs a URL; a CSV loader needs a CSV path; a cloud loader may need credentials, a bucket/container, and an object path.

### The output is generally a collection

The lecture repeatedly demonstrates that `load()` returns a list of `Document` objects, even when you pass a single source file. The list may contain one document or many, depending on how the specific loader divides the source.

Examples:

| Loader | Example output granularity |
|---|---|
| `TextLoader` | Usually one Document for one text file |
| `PyPDFLoader` | Usually one Document per PDF page |
| `WebBaseLoader` | One Document per URL |
| `CSVLoader` | One Document per CSV row |
| `DirectoryLoader` | All Documents produced by the selected loader for every matched file |

Do not assume that one source file always equals one `Document`. The loader's parsing strategy decides the granularity.

---

# Part 2 — The four loaders in the lecture

> **Sections 6–10.** The lecture demonstrates text, PDF, web, and CSV loaders. The code follows the historical package used in the video so the examples match the lesson. Package-status notes explain what to use for new projects.

## 6. `TextLoader`

### 6.1 What it does

`TextLoader` reads a plain-text file and returns its content as a LangChain `Document`.

It is suitable for simple text-based sources such as:

- `.txt` files;
- application logs;
- source-code snippets;
- notes and documentation;
- video transcripts;
- text exports from other tools.

For a single plain-text file, the common behaviour is one `Document` containing the file text and metadata identifying its source.

### 6.2 Historical lecture example

The video imports the class from the legacy `langchain_community` package:

```python
# LEGACY lecture import: langchain-community was sunset in May 2026.
from langchain_community.document_loaders import TextLoader

# Point the loader at the text file to ingest.
loader = TextLoader(
    file_path="cricket.txt",
    encoding="utf-8",
)

# Load the file into a list of LangChain Document objects.
documents = loader.load()

# Inspect how many Document objects were created.
print(len(documents))

# Inspect the first Document's content.
print(documents[0].page_content)

# Inspect the source metadata.
print(documents[0].metadata)
```

`encoding="utf-8"` specifies how the file bytes should be decoded into text. If the file uses another encoding and it is decoded incorrectly, you may see unreadable characters or a `UnicodeDecodeError`.

### 6.3 Understand the result

```python
# The loader returns a list, even when one file is loaded.
print(type(documents))

# The first list item is a Document instance.
print(type(documents[0]))

# The two main Document fields can be accessed separately.
text = documents[0].page_content
metadata = documents[0].metadata
```

The data flow is:

```mermaid
flowchart LR
    F["cricket.txt"] --> TL["TextLoader"]
    TL --> D["List[Document]"]
    D --> D0["documents[0]"]
    D0 --> PC["page_content"]
    D0 --> MD["metadata"]
```

### 6.4 Pass the loaded text into an LLM chain

A loader does not automatically summarise the text or call an LLM. Its responsibility is ingestion. You decide what to do with the produced content.

```python
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

# Create a model for the downstream summarisation task.
model = ChatOpenAI(model="YOUR_OPENAI_MODEL")

# Define the prompt that expects the document text in the {poem} variable.
prompt = PromptTemplate.from_template(
    "Write a concise summary of the following poem:\n\n{poem}"
)

# Build a sequence that formats the prompt, calls the model, and extracts text.
chain = prompt | model | StrOutputParser()

# Supply the loaded document's page_content as the chain input.
summary = chain.invoke({"poem": documents[0].page_content})

print(summary)
```

This is a clean separation of responsibilities:

- `TextLoader` reads the source file.
- `Document` stores the extracted text and metadata.
- The chain performs the summarisation task.

### 6.5 Practical note for new projects

Because the legacy `TextLoader` is part of the sunset `langchain-community` package, a simple `.txt` file usually does not need a framework-specific adapter at all. You can read it with Python and wrap it in the core `Document` type:

```python
from pathlib import Path
from langchain_core.documents import Document

# Read the source file as UTF-8 text.
file_path = Path("cricket.txt")
text = file_path.read_text(encoding="utf-8")

# Build the same standard Document representation yourself.
document = Document(
    page_content=text,
    metadata={"source": str(file_path)},
)
```

The important concept is the output contract (`Document`), not the fact that a particular helper class performed the file read.

## 7. `PyPDFLoader`

### 7.1 What it does

`PyPDFLoader` extracts text from PDF files and converts the result into LangChain `Document` objects.

The key behaviour highlighted in the lecture is **page-level loading**. A PDF with 23 pages typically produces 23 Documents—one for each page.

```mermaid
flowchart TD
    PDF["23-page PDF"] --> L["PyPDFLoader"]
    L --> D["List of 23 Documents"]
    D --> P1["Document for page 1"]
    D --> P2["Document for page 2"]
    D --> P3["..."]
    D --> P23["Document for page 23"]
```

This is useful because the page number can be stored in metadata and later used to cite the source.

### 7.2 Historical lecture example

```python
# LEGACY lecture import: this class remains in the archived community reference.
from langchain_community.document_loaders import PyPDFLoader

# Point the PDF loader to the file to parse.
loader = PyPDFLoader("deep-learning-curriculum.pdf")

# Load the PDF into page-level Document objects.
documents = loader.load()

# The number of Documents is commonly equal to the number of PDF pages.
print(len(documents))

# Inspect the text extracted from the first page.
print(documents[0].page_content)

# Inspect file metadata, including the source and page information.
print(documents[0].metadata)
```

The metadata can contain information such as:

- source file path;
- page number;
- PDF title;
- producer/creator fields;
- creation or modification dates;
- total page count.

The exact keys depend on the loader, its version, and the source PDF metadata.

### 7.3 Page indexing: zero-based vs human page numbering

Python list indexing starts at zero. This can differ from the way a PDF viewer labels pages.

| Python index | Human-readable page position |
|---:|---:|
| `documents[0]` | First page |
| `documents[1]` | Second page |
| `documents[22]` | Twenty-third page |

The metadata page value may also be zero-based. When displaying citations to users, convert it to the human-facing convention only after checking how the loader records the value.

### 7.4 What if the PDF has no extractable text?

A basic PDF text extractor reads the text layer embedded in the PDF. It does not automatically understand every image on every page.

For example, imagine a PDF created by scanning paper pages. Each page may just be an image. There may be no selectable text for a basic parser to extract.

```mermaid
flowchart TD
    PDF["PDF input"] --> Q{"Does it contain a usable text layer?"}
    Q -->|"Yes"| TXT["Text extraction may work"]
    Q -->|"No: scanned images"| OCR["OCR / vision-based extraction needed"]
    TXT --> D["Document objects"]
    OCR --> D
```

A loader can successfully open a PDF while extracting little or no meaningful text. File readability and text extractability are different concerns.

## 8. Choosing a PDF parser

The lecture names several alternatives to `PyPDFLoader`. The correct choice depends on the PDF's layout and the information you need to preserve.

| Loader / parser | When it may be useful | Important consideration |
|---|---|---|
| `PyPDFLoader` | Ordinary text-based PDFs and simple page-level text extraction | Not an OCR solution for image-only scans |
| `PDFPlumberLoader` | PDFs where tables, word positions, or layout-sensitive text matter | Verify the extracted table structure on representative pages |
| `PyMuPDFLoader` | General PDF text extraction using PyMuPDF | Compare output against the original for multi-column layouts |
| `PDFMinerLoader` | Alternative text extraction through PDFMiner | Text ordering may still be imperfect for complex layouts |
| `UnstructuredPDFLoader` | Element-aware extraction and different parsing strategies | More dependencies and configuration; output granularity can change by mode |
| `AmazonTextractPDFLoader` | OCR/document extraction through AWS Textract | Requires AWS configuration and may incur service costs |
| `DocumentIntelligenceLoader` | Structured extraction through Azure AI Document Intelligence | Requires Azure service configuration |
| `LLMSherpaFileLoader` | Layout-aware PDF parsing with layout information retained | Depends on the LLMSherpa service/library setup |
| `DedocPDFLoader` | Documents where text, tables, or attached files need specialised extraction | Validate the result against the document structure |

### A practical decision guide

```mermaid
flowchart TD
    A["Need to ingest a PDF"] --> B{"Scanned / image-only?"}
    B -->|"Yes"| C["OCR or vision-capable parser"]
    B -->|"No"| D{"Tables and layout are important?"}
    D -->|"Yes"| E["Layout/table-aware parser"]
    D -->|"No"| F["Basic text PDF parser"]
    C --> G["Inspect extraction quality"]
    E --> G
    F --> G
    G --> H["Choose chunking after parsing"]
```

### Current-package recommendation

The current LangChain integration guide warns that classic loaders such as `PyPDFLoader`, `PyMuPDFLoader`, `PDFMinerLoader`, and `PDFPlumberLoader` live in the sunset `langchain-community` package and should not be the default choice for new work. The current partner catalogue lists supported alternatives such as Docling, Unstructured, and Upstage. The right choice still depends on your extraction requirements.

For example, current Docling integration documentation demonstrates:

```python
# Current standalone integration package, rather than the old community package.
from langchain_docling.loader import DoclingLoader

# Configure Docling to load a local file or a supported remote source.
loader = DoclingLoader(file_path="deep-learning-curriculum.pdf")

# Materialise all parsed Documents for a small input.
documents = loader.load()
```

Check the [Docling integration guide](https://docs.langchain.com/oss/python/integrations/document_loaders/docling) for installation and configuration details before using this example in a project.

## 9. `WebBaseLoader`

### 9.1 What it does

`WebBaseLoader` fetches a web page and extracts its textual content into a LangChain `Document`.

The lecture explains the simplified internal process using two Python libraries:

1. `requests` fetches the HTML from a URL.
2. `BeautifulSoup` parses the HTML and extracts readable text.

```mermaid
sequenceDiagram
    participant App as Application
    participant W as WebBaseLoader
    participant R as Requests
    participant B as BeautifulSoup

    App->>W: load()
    W->>R: HTTP GET page URL
    R-->>W: HTML response
    W->>B: Parse HTML
    B-->>W: Extracted text
    W-->>App: List[Document]
```

This works best for accessible pages whose content is present in the returned HTML.

### 9.2 Historical lecture example

```python
# LEGACY lecture import: this class belongs to langchain-community.
from langchain_community.document_loaders import WebBaseLoader

# Configure the URL that should be fetched and parsed.
loader = WebBaseLoader(
    web_path="https://example.com/article"
)

# Fetch the page and convert the extracted text into Documents.
documents = loader.load()

# Inspect the number of Documents produced for the URL list.
print(len(documents))

# Inspect the extracted page text.
print(documents[0].page_content)

# Inspect metadata such as the source URL.
print(documents[0].metadata)
```

### 9.3 One URL vs multiple URLs

The loader can accept one URL or a sequence of URLs.

```python
# Load several pages in one loader configuration.
loader = WebBaseLoader(
    web_path=[
        "https://example.com/article-one",
        "https://example.com/article-two",
    ]
)

documents = loader.load()

# Inspect the number of page-level Documents returned.
print(len(documents))
```

For a simple URL list, the common expectation is one Document per successfully loaded page. Failures, redirects, and parser behaviour can affect the final result.

### 9.4 Static HTML vs JavaScript-rendered pages

A normal HTTP fetch receives the HTML response from the server. But some modern websites render much of their content after JavaScript runs in a browser.

In that situation, a simple request may receive only a shell page containing JavaScript rather than the content a human sees after the page finishes loading.

| Page type | Likely approach |
|---|---|
| Blog/news page with server-rendered HTML | Basic web loader may be sufficient |
| Static public documentation | Basic web loader may be sufficient |
| JavaScript-heavy app where content appears after browser execution | Browser-based loader or crawling service |
| Site with structured content API | Prefer the API when permitted and available |
| Large website that needs crawling and URL discovery | Sitemap/crawler integration, with scope and rate limits |

The lecture mentions Selenium as an alternative for JavaScript-heavy pages. Browser-based tools such as Selenium or Playwright can render pages before extracting content. Current LangChain integrations also list specialised web crawling and extraction services.

### 9.5 Limitations and responsible fetching

A web loader is not a universal web scraper. Consider:

- the site may block automated requests;
- content may require authentication;
- JavaScript may be required;
- the page may be personalised or dynamically generated;
- rate limits and terms of service may apply;
- the fetched HTML may contain navigation, advertisements, or irrelevant boilerplate.

Use official APIs when possible, respect access controls and robots policies, and avoid sending credentials or private data to a third-party scraping service without reviewing its security and privacy properties.

## 10. `CSVLoader`

### 10.1 What it does

`CSVLoader` converts rows from a CSV file into LangChain `Document` objects.

The lecture's example contains a social-network advertising dataset with 400 rows and columns such as:

- `User ID`;
- `Gender`;
- `Age`;
- `EstimatedSalary`;
- `Purchased`.

The key behaviour is **one Document per row**. A CSV containing 400 rows therefore produces 400 row-level Documents.

```mermaid
flowchart TD
    CSV["social_network_ads.csv"] --> L["CSVLoader"]
    L --> D["List of 400 Documents"]
    D --> R1["Document for row 1"]
    D --> R2["Document for row 2"]
    D --> R3["..."]
    D --> R400["Document for row 400"]
```

### 10.2 Historical lecture example

```python
# LEGACY lecture import: CSVLoader is in the sunset community package.
from langchain_community.document_loaders import CSVLoader

# Configure the CSV file to ingest.
loader = CSVLoader(
    file_path="social_network_ads.csv",
)

# Load each CSV row as a separate Document.
documents = loader.load()

# The result count commonly matches the number of data rows.
print(len(documents))

# Inspect the first row's textual representation.
print(documents[0].page_content)

# Inspect its source and row metadata.
print(documents[0].metadata)
```

### 10.3 What does one row look like?

The `page_content` is typically formatted as a string of column/value pairs, for example:

```text
User ID: 15624510
Gender: Male
Age: 19
EstimatedSalary: 19000
Purchased: 0
```

The metadata typically includes the source file and a row identifier. The exact metadata keys should be inspected rather than assumed.

```python
# Inspect the first row's values separately.
first_row = documents[0]

print(first_row.page_content)
print(first_row.metadata)
```

### 10.4 Why make one Document per row?

It allows an application to retrieve individual records rather than treating the entire CSV as one giant text block.

For example, an LLM-assisted system might retrieve rows describing customers with similar characteristics, or answer a question that depends on a small set of records.

However, CSV-to-Document conversion does not turn the LLM into a reliable analytical database. Exact questions such as “What is the maximum salary?” or “How many customers purchased?” are usually better answered by SQL, Pandas, or another deterministic computation. RAG can retrieve relevant records, but it is not a substitute for exact aggregation.

### 10.5 Lazy loading a large CSV

A large CSV can also be consumed lazily when the loader supports it:

```python
# Iterate over the row Documents without first materialising the entire collection.
for document in loader.lazy_load():
    # Process the current row Document.
    print(document.page_content)
```

This is useful when the CSV is too large to hold every generated Document in memory at once.

---

# Part 3 — Directories and loading strategies

> **Sections 11–13.** Load multiple files from a folder and understand the difference between loading every Document immediately and streaming them lazily.

## 11. `DirectoryLoader`

### 11.1 The problem it solves

So far, the examples loaded one source at a time: one text file, one PDF, one URL, or one CSV.

In a real project, the source may be a directory containing hundreds of files. You do not want to manually construct and run one loader for each file.

`DirectoryLoader` can:

1. inspect a directory;
2. select files using one or more glob patterns;
3. pass each matched file to a configured loader class;
4. combine the Documents produced by those file loaders.

```mermaid
flowchart TD
    F["books/"] --> A["book_1.pdf"]
    F --> B["book_2.pdf"]
    F --> C["book_3.pdf"]
    A --> DL["DirectoryLoader"]
    B --> DL
    C --> DL
    DL --> PDF["PDF loader for each file"]
    PDF --> DOCS["Combined list/stream of page Documents"]
```

### 11.2 Historical lecture example

```python
# LEGACY lecture imports from langchain-community.
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader

# Load only PDF files from the books directory.
loader = DirectoryLoader(
    path="books/",
    glob="*.pdf",
    loader_cls=PyPDFLoader,
)

# Eagerly load all matching PDF pages into a list of Documents.
documents = loader.load()

# Count the page-level Documents produced across every matched PDF.
print(len(documents))

# Inspect content and metadata from the first loaded page.
print(documents[0].page_content)
print(documents[0].metadata)
```

The lecture has three PDFs with 326, 392, and 468 pages. The total number of page Documents is:

\[
326 + 392 + 468 = 1186
\]

That is why the loader returns 1,186 Documents—not three. `DirectoryLoader` found three files, but the selected PDF loader expanded each file into page-level Documents.

### 11.3 Understanding glob patterns

A glob pattern specifies which paths to match.

| Pattern | Meaning |
|---|---|
| `*.pdf` | PDF files directly inside the selected directory (not necessarily nested folders) |
| `**/*.txt` | Text files recursively inside the directory and its subdirectories |
| `*.csv` | CSV files directly inside the selected directory |
| `**/*` | All files recursively, subject to loader/file filtering behaviour |
| `**/*.pdf` | PDFs in the directory and all nested directories |

For example:

```python
# Match all PDF files in the books folder and its subfolders.
loader = DirectoryLoader(
    path="books/",
    glob="**/*.pdf",
    loader_cls=PyPDFLoader,
)
```

### 11.4 The loader class is configurable

`DirectoryLoader` is an orchestration layer. It does not itself need to understand every file format. You provide a `loader_cls` responsible for parsing each matched file.

Examples:

- use `TextLoader` for a directory of text files;
- use `PyPDFLoader` for a directory of PDFs;
- use `CSVLoader` for CSV files;
- use another compatible loader for a supported format.

Conceptually:

```mermaid
flowchart LR
    DIR["DirectoryLoader"] -->|"matched .txt files"| TL["Text loader"]
    DIR -->|"matched .pdf files"| PL["PDF loader"]
    DIR -->|"matched .csv files"| CL["CSV loader"]
```

In the legacy `DirectoryLoader` API, one `loader_cls` is configured for the file selection. To mix different file types robustly, use multiple loader configurations or a format-dispatching ingestion function.

### 11.5 Useful configuration options

The legacy `DirectoryLoader` API supports options such as:

- `path`: directory to scan;
- `glob`: file-selection pattern;
- `loader_cls`: loader class for each file;
- `recursive`: whether to traverse subdirectories;
- `exclude`: patterns to ignore;
- `show_progress`: display a progress bar;
- `use_multithreading`: load files concurrently;
- `max_concurrency`: cap the worker count;
- `silent_errors`: whether to continue past certain file-loading errors.

Avoid enabling silent error handling without logging failures somewhere. Otherwise, ingestion can appear successful while quietly skipping important files.

## 12. `load()` vs `lazy_load()`

This is one of the most important engineering distinctions in the lecture.

### 12.1 Eager loading with `load()`

`load()` materialises the Documents into a list before returning.

```python
# Read all matching files and collect every produced Document in memory.
documents = loader.load()

# Processing starts after the full list has been created.
for document in documents:
    print(document.metadata)
```

The timeline is:

```mermaid
sequenceDiagram
    participant App as Application
    participant L as Loader
    participant M as Memory

    App->>L: load()
    L->>L: Read all files/pages/rows
    L->>M: Accumulate all Documents
    L-->>App: Return complete list
    App->>App: Start processing list
```

This is convenient when the input is small and the application needs the complete collection immediately.

### 12.2 Lazy loading with `lazy_load()`

`lazy_load()` returns an iterator that yields Documents as they are produced. It allows the application to start processing before every Document has been materialised.

```python
# Ask the loader for a lazy iterator rather than a complete list.
document_iterator = loader.lazy_load()

# Consume and process each yielded Document.
for document in document_iterator:
    print(document.metadata)
```

The conceptual flow is:

```mermaid
sequenceDiagram
    participant App as Application
    participant L as Loader
    participant M as Memory

    App->>L: lazy_load()
    loop For each Document
        L->>M: Materialise current Document
        L-->>App: Yield current Document
        App->>App: Process current Document
        Note over App,M: If not retained, the application can release references
    end
```

The application does not need to wait for all documents before beginning processing.

### 12.3 Comparison

| Dimension | `load()` | `lazy_load()` |
|---|---|---|
| Loading style | Eager | Lazy / iterator-based |
| Return value | `list[Document]` | Iterator of Documents |
| When processing can begin | After the list has been created | As soon as the first Document is yielded |
| Memory profile | Can be high for large corpora | Can be bounded when consumed incrementally and not accumulated |
| Convenient for | Small datasets and whole-list operations | Large datasets and streaming-style ingestion |
| Typical usage | `documents = loader.load()` | `for document in loader.lazy_load(): ...` |

### 12.4 Important nuance: lazy does not automatically mean constant memory

Lazy loading helps, but it does not guarantee low memory usage by itself.

This still accumulates all Documents in memory:

```python
# This consumes the iterator but stores every yielded Document in a list.
documents = list(loader.lazy_load())
```

This also retains everything:

```python
# The list keeps references to every Document produced by the iterator.
all_documents = []

for document in loader.lazy_load():
    all_documents.append(document)
```

To benefit from lazy loading, process each item and avoid retaining every Document unless that is genuinely required.

```python
# Process each Document and keep only aggregate information.
processed_count = 0

for document in loader.lazy_load():
    # Run the current Document through the next ingestion operation.
    process_document(document)
    processed_count += 1

print(f"Processed {processed_count} Documents")
```

Also remember that a loader may still perform buffering internally, and downstream operations may accumulate content. Measure actual memory use for your specific pipeline.

## 13. Processing a lazy stream safely

### 13.1 Why the video sees output earlier

With eager loading, the program spends time building the complete list before the loop begins. With lazy loading, each yielded Document can be printed or processed as soon as it is available.

This can improve perceived responsiveness and reduce peak memory when the pipeline is designed to consume each item independently.

### 13.2 Process in batches when downstream operations need batches

Some downstream systems, such as embedding APIs or vector stores, are more efficient when given small batches. You can still load lazily and build bounded batches:

```python
from itertools import islice

# Obtain a lazy stream from the loader.
document_stream = loader.lazy_load()

# Process the stream in batches of at most 64 Documents.
batch_size = 64

while True:
    # Materialise only the next bounded batch.
    batch = list(islice(document_stream, batch_size))

    # Stop after the iterator is exhausted.
    if not batch:
        break

    # Send the current batch to the next ingestion stage.
    process_batch(batch)
```

The key is to keep batches bounded instead of converting the entire stream into a list.

### 13.3 Async loading

The modern `BaseLoader` interface also provides asynchronous counterparts where implemented:

- `aload()` for asynchronous eager loading;
- `alazy_load()` for asynchronous lazy iteration.

For `alazy_load()`, consume with `async for`:

```python
# Consume Documents from an asynchronous lazy loader.
async for document in loader.alazy_load():
    await process_document_async(document)
```

Not every third-party loader has identical async support. Check the class reference rather than assuming that every method works for every integration.

---

# Part 4 — The wider loader ecosystem

> **Sections 14–15.** There are far more loaders than the four demonstrated in the lecture. Learn the common interface and choose the specific integration required by the source in your project.

## 14. Other loader families

### 14.1 Web and crawling loaders

Examples include:

- `WebBaseLoader` for straightforward web-page fetching;
- `AsyncHtmlLoader` for asynchronous HTML fetching;
- `SitemapLoader` for following URLs discovered from a sitemap;
- `RecursiveUrlLoader` for recursively traversing linked pages;
- browser-based loaders for JavaScript-rendered pages;
- specialised integrations such as Firecrawl, Apify, Diffbot, and Docling.

A loader that extracts one page is not necessarily a crawler. A crawler also needs to discover and traverse URLs, decide which pages are in scope, manage rate limits, and avoid loops or duplicate content.

### 14.2 PDF and document-understanding loaders

Examples include:

- basic text extractors;
- layout-aware PDF parsers;
- table-aware parsers;
- OCR services for scanned documents;
- document-intelligence services that extract fields, tables, and structure;
- multimodal or vision-assisted parsers.

The main choice is not merely “which PDF loader is fastest?” It is “what information must survive extraction?” If a table's row/column relationships matter, plain flattened text may be insufficient.

### 14.3 Cloud and productivity loaders

Documents can live in platforms such as:

- Amazon S3;
- Google Cloud Storage;
- Google Drive;
- Azure Blob Storage;
- Dropbox;
- OneDrive and SharePoint;
- Notion and Confluence;
- Slack and other collaboration tools.

These loaders often require authentication, scopes/permissions, pagination, and source-specific filtering. A working loader does not automatically mean that the application has the right authorisation model for every end user.

### 14.4 Database and data warehouse loaders

Examples include loaders for SQL databases, MongoDB, Cassandra, BigQuery, Athena, Snowflake, and other data platforms.

Database loaders often map rows or query results into Documents. Decide carefully which columns belong in `page_content` and which belong in metadata. Avoid placing sensitive columns into an embedding/indexing pipeline unless there is a clear and approved reason.

### 14.5 Dataframe and dataset loaders

A dataframe loader converts in-memory tabular data into Documents. Dataset loaders can ingest datasets from platforms such as Hugging Face.

These are useful when data is already available in a Python process. For precise analytical questions, however, keep structured data in its native analytical representation rather than forcing every task through text retrieval.

### 14.6 Audio, transcripts, and chat exports

Loaders also exist for transcripts, subtitles, audio transcription providers, chat exports, and social content.

For example, a video transcript can be ingested as a Document, split into chunks, embedded, and searched just like text from a PDF. Metadata such as video URL and timestamp ranges can make the retrieved content traceable.

### 14.7 The practical rule from the lecture

Do not memorise every loader class. Understand:

1. the standard output format;
2. how to choose the loader based on the source;
3. where to find the loader's installation and API documentation;
4. how to inspect the Documents it produces.

When a future project needs a new source, search the current [document-loader integration catalogue](https://docs.langchain.com/oss/python/integrations/document_loaders) for that source rather than reading every loader in advance.

## 15. How to select a loader

A useful decision sequence:

```mermaid
flowchart TD
    A["What is the data source?"] --> B{"Local file?"}
    B -->|"Yes"| C{"Which format?"}
    C -->|"Plain text"| T["Text reader / text loader"]
    C -->|"PDF"| P["Choose PDF parser based on text, scans, tables, layout"]
    C -->|"CSV"| CSV["CSV loader or dataframe ingestion"]
    C -->|"Other office/document format"| U["Docling / Unstructured / format-specific loader"]
    B -->|"No"| D{"Remote source?"}
    D -->|"Website"| W["Web loader / crawler / browser"]
    D -->|"Cloud drive / object store"| S["Provider-specific integration"]
    D -->|"Database"| DB["Database connector / query"]
    D -->|"Audio / video"| AV["Transcription / transcript loader"]
    T --> V["Inspect Documents and metadata"]
    P --> V
    CSV --> V
    U --> V
    W --> V
    S --> V
    DB --> V
    AV --> V
```

Ask these questions before selecting the class:

| Question | Why it matters |
|---|---|
| What source format am I reading? | Determines the parser/integration family |
| Is the content static or dynamically rendered? | Determines whether a basic HTTP fetch is enough |
| Is the PDF scanned or text-based? | Determines whether OCR/vision extraction is required |
| Must tables or layout be preserved? | Determines whether a layout-aware parser is needed |
| How large is the dataset? | Determines eager vs lazy loading and batch size |
| Does the source require authentication? | Determines credentials, scopes, and permission handling |
| What metadata is needed later? | Determines whether citations, filtering, and access control can work |

---

# Part 5 — Engineering reference

## 16. Custom document loaders

### 16.1 Why build a custom loader?

LangChain cannot provide a maintained integration for every private company system, internal API, file format, or data source.

Imagine your company stores documents in an internal service exposed through an API. There is no existing integration for that service. You can write application code that fetches the content and converts it into `Document` objects, or implement a custom loader around the standard loader interface.

The lecture's key idea is:

- create a class;
- inherit from `BaseLoader`;
- implement the lazy-loading method;
- yield standard `Document` objects.

### 16.2 The modern `BaseLoader` contract

The current core reference describes `BaseLoader` as an abstract interface. Implementations should implement lazy loading with a generator. The convenience `load()` method is provided by the base class and should not be overridden.

The important methods are:

| Method | Purpose |
|---|---|
| `lazy_load()` | Yield Documents incrementally |
| `load()` | Convenience method that collects the loaded Documents |
| `alazy_load()` | Asynchronous lazy iteration, where supported/implemented |
| `aload()` | Asynchronous eager loading, where supported/implemented |

### 16.3 Build a custom Markdown directory loader

This example is intentionally small. It scans a directory for Markdown files and yields one Document per file.

```python
from collections.abc import Iterator
from pathlib import Path

from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document


class MarkdownDirectoryLoader(BaseLoader):
    """Load Markdown files from a directory as LangChain Documents."""

    def __init__(self, directory: str | Path) -> None:
        # Store the root directory that contains the Markdown files.
        self.directory = Path(directory)

        # Fail early if the configured directory does not exist.
        if not self.directory.is_dir():
            raise NotADirectoryError(self.directory)

    def lazy_load(self) -> Iterator[Document]:
        """Yield one Document for each Markdown file in the directory."""
        # Traverse Markdown files recursively instead of reading the full corpus at once.
        for file_path in self.directory.rglob("*.md"):
            # Read the current Markdown file as UTF-8 text.
            text = file_path.read_text(encoding="utf-8")

            # Yield the current file as a standard LangChain Document.
            yield Document(
                page_content=text,
                metadata={
                    "source": str(file_path),
                    "file_name": file_path.name,
                    "file_type": "markdown",
                },
            )


# Create the custom loader for the documentation directory.
loader = MarkdownDirectoryLoader("./docs")

# Load all Documents when the entire collection is small enough to materialise.
documents = loader.load()

# Inspect the number of Markdown files that were loaded.
print(len(documents))
```

### 16.4 Why implement `lazy_load()` instead of `load()`?

The base class can implement `load()` by consuming the iterator returned by `lazy_load()`. That gives both eager and lazy interfaces without duplicating the extraction logic.

```mermaid
flowchart TD
    C["Custom loader"] --> LL["Implement lazy_load()"]
    LL --> Y["Yield Document objects"]
    Y --> E["load() consumes iterator into a list"]
    Y --> L["lazy_load() exposes the stream"]
```

This is a useful design pattern: implement the streaming primitive once, then provide eager convenience on top of it.

### 16.5 Production considerations

A production custom loader should also think about:

- **Encoding:** files may not all be UTF-8.
- **Errors:** one corrupt file should not unexpectedly terminate an entire batch unless that is the intended policy.
- **Metadata:** preserve stable source identifiers, timestamps, and relevant access-control fields.
- **Duplicate detection:** avoid indexing the same content repeatedly without an explicit update policy.
- **Pagination:** APIs may return data in pages and may have continuation tokens.
- **Retries and timeouts:** remote sources can fail transiently.
- **Incremental ingestion:** avoid re-reading an entire corpus when only a few records have changed.
- **Security:** validate paths, restrict access, redact secrets, and avoid indexing unauthorised content.

## 17. The modern Blob + parser architecture

The lecture focuses on the `BaseLoader` abstraction. Modern LangChain core also exposes lower-level abstractions that separate **retrieving raw data** from **parsing that data into Documents**.

### 17.1 The roles

| Abstraction | Responsibility |
|---|---|
| `Blob` | Represents raw data, such as bytes or text, plus metadata and source information |
| `BlobLoader` | Retrieves raw Blobs from a source |
| `BaseBlobParser` | Parses a Blob into one or more Documents |
| `Document` | Stores extracted text and metadata for downstream retrieval workflows |

```mermaid
flowchart LR
    S["File system / object store / API"] --> BL["BlobLoader"]
    BL --> B["Blob: raw bytes + metadata"]
    B --> BP["BaseBlobParser"]
    BP --> D["Document objects"]
    D --> N["Split / embed / index"]
```

Why separate these responsibilities? The same parser can potentially process blobs from different storage systems, and the same blob source can be paired with different parsers.

For example, the retrieval of a PDF blob from local disk should not need to be tightly coupled to the PDF parser implementation.

### 17.2 When should you use it?

For a straightforward integration, a ready-made document loader is often enough. The Blob + parser design becomes useful when you need to build reusable ingestion infrastructure or separate storage access from content extraction.

It is another expression of the compositional idea studied in Runnables: keep responsibilities clear, standardise interfaces, and make implementations replaceable.

## 18. How document loaders fit into a RAG ingestion pipeline

A loader is only the beginning of ingestion. The complete pipeline commonly looks like this:

```mermaid
flowchart TD
    S["Source: files / web / database"] --> L["Document loader"]
    L --> D["Document objects"]
    D --> N["Normalise metadata and clean content"]
    N --> SPL["Text splitter"]
    SPL --> CH["Document chunks"]
    CH --> EMB["Embedding model"]
    EMB --> VS[("Vector store")]
```

The query-time flow is separate:

```mermaid
flowchart TD
    Q["User query"] --> RET["Retriever"]
    VS[("Vector store")] --> RET
    RET --> C["Relevant chunks + metadata"]
    C --> P["Prompt with evidence"]
    Q --> P
    P --> LLM["LLM"]
    LLM --> A["Grounded answer"]
```

### Why keep ingestion and query-time retrieval separate?

Loading, splitting, embedding, and indexing are generally performed when data is first ingested or updated. Retrieval and generation happen when users ask questions.

If these responsibilities are mixed into one large function, it becomes harder to update a source, re-index documents, retry failed files, or debug retrieval quality.

## 19. Metadata, provenance, and source citations

### 19.1 Metadata is not decorative

Metadata is what allows an application to explain where retrieved content came from.

Useful metadata fields may include:

- `source`: file path, URL, database table, or source identifier;
- `page`: page number for a PDF;
- `row`: row number or record identifier for tabular data;
- `title`: document/page title;
- `created_at` and `modified_at`: source timestamps;
- `tenant_id` or access-control fields, where required by the application's security model.

Do not assume every loader provides all these fields. Inspect the output and add the metadata your application requires.

### 19.2 Preserve source identity through splitting

When a text splitter creates chunks, the chunk metadata should retain enough source information to trace each chunk back to its original document.

```mermaid
flowchart TD
    D["PDF page Document\nsource + page metadata"] --> S["Text splitter"]
    S --> C1["Chunk 1\nsource + page + chunk index"]
    S --> C2["Chunk 2\nsource + page + chunk index"]
    S --> C3["Chunk 3\nsource + page + chunk index"]
```

Without provenance, retrieval may return useful text but the UI cannot reliably show the user where it came from.

### 19.3 Metadata can support filtering and permissions

A multi-tenant application might need to retrieve only documents belonging to the current tenant or user. That requires trustworthy metadata and enforcement at retrieval time.

Do not treat metadata supplied by an untrusted user as proof of authorisation. Access control must be validated against the authoritative system.

## 20. Common mistakes and debugging

### Mistake 1: assuming every loader returns one Document

Different loaders use different granularities. A PDF loader may produce one Document per page; a CSV loader may produce one per row; a text loader may produce one for the entire file.

**Fix:** inspect `len(documents)`, `type(documents[0])`, `page_content`, and `metadata` for a representative input.

### Mistake 2: confusing a Document with a list of Documents

`loader.load()` returns a collection. The first Document is `documents[0]`; its content is `documents[0].page_content`.

### Mistake 3: sending a Document object where a prompt expects a string

A prompt variable generally expects text or a message-compatible value. If you need the extracted text, pass `document.page_content`, not the entire object.

### Mistake 4: discarding metadata

Keeping only `page_content` removes the source, page number, URL, or row identifier that may be needed for citations and debugging.

### Mistake 5: assuming a PDF parser performs OCR

A parser may open a scanned PDF but return little text if the pages contain only images.

**Fix:** inspect extraction quality; choose OCR, layout-aware, or vision-based parsing where necessary.

### Mistake 6: assuming WebBaseLoader executes JavaScript

A basic HTTP/HTML loader does not behave like a full browser.

**Fix:** inspect the actual returned HTML/text. Use an appropriate browser-based loader, crawler, or official data API when the page is client-rendered.

### Mistake 7: choosing `load()` for an enormous corpus

Eager loading can materialise a very large list in memory.

**Fix:** use `lazy_load()` and process incrementally, or use bounded batches.

### Mistake 8: converting a lazy iterator straight into a list

`list(loader.lazy_load())` removes the memory advantage.

**Fix:** process each yielded Document and discard references when no longer needed.

### Mistake 9: treating DirectoryLoader's file count as the Document count

If each PDF page creates a Document, three files may produce thousands of Documents.

**Fix:** understand the selected loader's output granularity and inspect the total result count.

### Mistake 10: ignoring failed or skipped files

Directory ingestion can encounter corrupt PDFs, unreadable encodings, unsupported formats, missing permissions, or network failures.

**Fix:** record per-file success/failure, source identifiers, and error reasons. Avoid silently swallowing errors without observability.

### Mistake 11: using a legacy community loader in a new project without checking its status

The course's import paths reflect an older ecosystem. `langchain-community` was sunset in May 2026 and archived in June 2026.

**Fix:** use the current integrations catalogue to find the maintained package for the source. Use legacy classes only when maintaining or intentionally reproducing older code.

### Mistake 12: using RAG for exact tabular aggregation

Converting every CSV row into text does not guarantee an exact answer to a numerical aggregation question.

**Fix:** use SQL/Pandas for exact calculations; use RAG when semantic retrieval over text descriptions is appropriate.

### Debugging checklist

When a loader fails or returns unexpected output, inspect:

1. Is the path or URL correct?
2. Does the application have permission to read the source?
3. Is the optional parser/dependency installed?
4. Is the encoding correct?
5. Does the file contain extractable text, or is OCR needed?
6. What is the exact number of Documents returned?
7. What do the first and last Document objects contain?
8. Does metadata include the source identity needed downstream?
9. Is loading eager or lazy, and is the caller accidentally accumulating everything?
10. Is the loader/integration still maintained and supported?

## 21. Current API and package notes

### 21.1 The lecture's package vs the current ecosystem

The lecture teaches imports from:

```python
from langchain_community.document_loaders import TextLoader
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.document_loaders import CSVLoader
from langchain_community.document_loaders import DirectoryLoader
```

These imports are useful when reproducing the lecture or reading older projects. However, LangChain announced the sunset of `langchain-community` on 22 May 2026, explaining that integrations had moved toward dedicated standalone packages. The GitHub repository was archived on 19 June 2026.

Do not infer that a class is a recommended choice for a new project merely because its reference page remains online. Check the current official integration catalogue for maintained integrations.

### 21.2 Current core imports

The core document abstractions are available separately from the legacy community loaders:

```python
from langchain_core.documents import Document
from langchain_core.document_loaders import BaseLoader
```

The current base loader interface provides eager and lazy loading methods. The base class expects implementations to provide lazy loading; its `load()` convenience method should not be overridden.

### 21.3 `load_and_split()`

The current `BaseLoader` reference marks `load_and_split()` as deprecated and warns that it should not be overridden. Keep loading and text splitting as separate pipeline stages so each can be configured and tested independently.

### 21.4 Installation and dependencies

Loader dependencies vary. A PDF integration may need a PDF library, a web loader may require HTTP/HTML dependencies, and a cloud integration may need its provider SDK and credentials.

Install only the packages required by the selected integration. Follow that integration's current documentation for the exact install command rather than copying an old all-in-one requirements list.

### 21.5 Documentation links

- [Current LangChain document loader integrations](https://docs.langchain.com/oss/python/integrations/document_loaders)
- [Core `BaseLoader` API reference](https://reference.langchain.com/python/langchain-core/document_loaders/base/BaseLoader)
- [Core document loader module](https://reference.langchain.com/python/langchain-core/document_loaders)
- [Core `Blob` and blob loader reference](https://reference.langchain.com/python/langchain-core/document_loaders/blob_loaders)
- [Legacy `langchain-community` loader class index](https://reference.langchain.com/python/langchain-community/document_loaders)
- [LangChain notice: sunsetting `langchain-community`](https://github.com/langchain-ai/langchain-community/issues/674)

## 22. How document loaders connect to RepoLens and Threadline

### 22.1 RepoLens

RepoLens ingests repository content and needs to preserve file paths and source references. A document-loading layer can standardise source files into Documents before chunking and indexing.

For a repository, useful metadata could include:

- repository URL;
- branch or commit SHA;
- file path;
- language;
- file type;
- source line range, if the chunking stage can preserve it.

The important lesson is that source metadata must survive the ingestion process. Without it, the system may retrieve a relevant code chunk but fail to link the user back to the correct GitHub file and line range.

```mermaid
flowchart LR
    G["GitHub repository"] --> F["Fetch source files"]
    F --> D["Documents with repo + path metadata"]
    D --> C["Split into code chunks"]
    C --> V["Embed and index"]
    Q["User question"] --> R["Retrieve relevant code chunks"]
    V --> R
    R --> A["Answer with file citations"]
```

### 22.2 Threadline

Threadline is a conversational application with PostgreSQL-backed conversation history and a context builder. Its normal message history is not automatically a document-loader use case: chat messages are application data and have their own role, ordering, and persistence semantics.

However, document loaders become useful if Threadline later supports knowledge attachments, imported PDFs, user-provided Markdown files, or a searchable external knowledge base. Each source could be converted into Documents with metadata such as conversation ID, attachment ID, and source file.

The architectural boundary matters: the loader should ingest source material; the context builder/retriever should decide which material belongs in a particular model request.

## 23. Revision cheat sheet

### One-line definitions

| Term | Meaning |
|---|---|
| RAG | Retrieval-Augmented Generation: retrieve external evidence and use it as context for an LLM response |
| Document loader | Reads a source and converts it into LangChain `Document` objects |
| `Document` | Container with `page_content` and `metadata` |
| `page_content` | Actual extracted text |
| `metadata` | Source details and descriptive fields associated with the text |
| `TextLoader` | Legacy loader for plain-text files |
| `PyPDFLoader` | Legacy loader that commonly creates page-level Documents from PDFs |
| `WebBaseLoader` | Legacy HTTP/HTML page loader for web content |
| `CSVLoader` | Legacy CSV loader that creates a Document per row |
| `DirectoryLoader` | Legacy directory orchestrator that delegates to a configured file loader |
| `load()` | Eagerly materialises a list of Documents |
| `lazy_load()` | Yields Documents incrementally through an iterator |
| `BaseLoader` | Core interface for document loaders |
| `Blob` | Abstraction for raw content before it is parsed into Documents |
| `BaseBlobParser` | Interface for parsing a Blob into Documents |

### Loader output granularity

| Source | Common granularity |
|---|---|
| Text file | One Document per file |
| PDF | One Document per page, for page-oriented loaders |
| Web URLs | One Document per URL |
| CSV | One Document per row |
| Directory | Combined Documents from every matched file, based on its configured loader |

### Mental models

```text
Document loader = source format -> standard Document representation

Document = page_content + metadata

load()      = create the full list now
lazy_load() = yield one Document at a time

DirectoryLoader = find files + delegate parsing to loader_cls
```

## 24. Self-quiz

Try answering these questions before checking the answers.

### Questions

1. What problem does RAG solve that a standalone LLM may not solve reliably?
2. What are the four core RAG components introduced in the lecture?
3. What is the responsibility of a document loader?
4. Why does LangChain convert data from different sources into a common `Document` format?
5. What are the two primary fields of a `Document`?
6. What type of information belongs in `page_content`?
7. What type of information belongs in `metadata`?
8. Does `loader.load()` return a single Document or a collection?
9. Why can a single PDF create many Documents?
10. What does `TextLoader` do?
11. Why might you specify the encoding when loading a text file?
12. What is the typical output granularity of `PyPDFLoader`?
13. Why can a basic PDF text loader fail to extract useful content from a scanned PDF?
14. When might `PDFPlumberLoader` or another layout-aware parser be more appropriate?
15. What two libraries does the lecture associate with `WebBaseLoader`?
16. Why can a basic web loader struggle with a JavaScript-heavy page?
17. What does `CSVLoader` typically create for each data row?
18. Why should exact numeric aggregations generally be performed using SQL or Pandas rather than relying on an LLM over row Documents?
19. What does `DirectoryLoader` do?
20. What is the purpose of the `glob` argument?
21. In the lecture's three-PDF example, why are there 1,186 Documents rather than three?
22. What is the difference between `load()` and `lazy_load()`?
23. Does calling `list(loader.lazy_load())` preserve the memory benefit of lazy loading?
24. What should a custom `BaseLoader` implementation provide?
25. Why should a custom loader usually implement `lazy_load()` rather than overriding `load()`?
26. What problem does the Blob + parser architecture help separate?
27. Why is source metadata important in a RAG application?
28. What package change should you be aware of when following this lecture in December 2026?

### Answers

1. It gives the application a way to retrieve private, recent, or domain-specific information that is not reliably present in the model's built-in knowledge.
2. Document loaders, text splitters, vector stores, and retrievers.
3. Read information from a source and convert it into LangChain's standard Document representation.
4. So downstream components can work with a consistent interface instead of implementing separate handling for every source format.
5. `page_content` and `metadata`.
6. The actual extracted text.
7. Source identifiers, page numbers, URLs, timestamps, titles, row identifiers, and other descriptive context.
8. A collection, usually a Python list of Documents.
9. Page-oriented PDF loaders commonly create one Document for each page.
10. Read a plain-text file into a Document.
11. To decode the file bytes correctly into text and avoid encoding errors or corrupted characters.
12. Commonly one Document per PDF page.
13. A scanned PDF may contain page images but no embedded selectable text layer; OCR or vision extraction is needed.
14. When tables, positions, columns, or document layout are important to the downstream application.
15. `requests` for HTTP fetching and `BeautifulSoup` for HTML parsing.
16. The HTML response may not contain the final content because the browser normally executes JavaScript to render it.
17. One Document per row, with the column names and values represented in its text.
18. Deterministic tools are more reliable for exact calculations and aggregation than free-form generation from retrieved text.
19. Find files in a directory using path patterns and delegate parsing to a configured file loader.
20. It selects which files should be loaded.
21. The PDF loader creates a Document for every page, and the three PDFs have 326 + 392 + 468 = 1,186 pages.
22. `load()` eagerly returns a complete list; `lazy_load()` yields Documents incrementally through an iterator.
23. No. Converting the iterator to a list materialises and retains all Documents.
24. A lazy-loading implementation that yields standard Document objects.
25. The base class can build the eager `load()` convenience method by collecting the lazy iterator, avoiding duplicated loading logic.
26. Retrieving raw bytes/content from a source versus parsing that raw content into Documents.
27. It allows retrieved content to be traced back to its source and supports citations, filtering, and access-control decisions.
28. `langchain-community` was sunset in May 2026 and archived in June 2026; use the current official integration catalogue for maintained standalone integrations.

## 25. Hands-on exercises

### Exercise 1 — Inspect a text Document

Load a `.txt` file and print:

- the result type;
- number of Documents;
- the first Document's `page_content`;
- the first Document's `metadata`.

Then read the same file with `Path.read_text()` and manually create a `Document` object. Compare the two outputs.

### Exercise 2 — Inspect a PDF page by page

Load a text-based PDF with a PDF parser. Print the total Document count and inspect the first, middle, and final Documents.

Check whether metadata contains a page index and whether that index is zero-based or one-based.

### Exercise 3 — Compare two PDF extraction strategies

Choose a PDF containing tables or multiple columns. Compare at least two parsers. Check:

- whether reading order is preserved;
- whether table rows remain meaningful;
- whether page metadata survives;
- whether scanned/image-only pages produce text.

### Exercise 4 — Load several files from a directory

Create a directory containing multiple text files. Use a directory loader with a glob pattern to load only `.txt` files.

Then change the glob to include nested subdirectories. Record how the resulting Document count changes.

### Exercise 5 — Compare eager and lazy loading

Use the same directory loader twice:

1. call `load()` and measure elapsed time and memory;
2. call `lazy_load()` and process each Document without storing all of them.

Do not use `list()` on the lazy iterator during the second test, because that would materialise everything.

### Exercise 6 — Load a web page

Use an accessible static article page. Load it and inspect the extracted text and metadata.

Then compare the result with a JavaScript-rendered page. Identify what content is missing and decide whether you need a browser-based loader or an API.

### Exercise 7 — Ingest a CSV

Load a CSV and inspect three different row Documents. Identify which columns appear in `page_content` and which source/row fields are recorded in metadata.

Then answer an exact aggregate question with Pandas or SQL and compare it with an LLM-generated answer from row text.

### Exercise 8 — Build a custom loader

Implement a `MarkdownDirectoryLoader` that:

- accepts a directory path;
- recursively finds Markdown files;
- yields one Document per file;
- includes each file path in metadata;
- raises a clear error if the directory does not exist.

### Exercise 9 — Preserve citations through chunking

Load a multi-page PDF, split its Documents into chunks, and confirm that each chunk retains the original source and page information.

### Exercise 10 — Design an ingestion plan

Design a RAG ingestion pipeline for a knowledge base containing:

- PDF manuals;
- internal Markdown documentation;
- CSV exports;
- public help-centre pages.

For each source, choose a loader, output granularity, metadata fields, and eager/lazy strategy. Explain how you would handle updates and duplicate sources.

---

## Further reading

1. [LangChain document loader integrations — current catalogue](https://docs.langchain.com/oss/python/integrations/document_loaders)
2. [LangChain Core — `BaseLoader`](https://reference.langchain.com/python/langchain-core/document_loaders/base/BaseLoader)
3. [LangChain Core — document loader abstractions](https://reference.langchain.com/python/langchain-core/document_loaders)
4. [LangChain Core — Blob and BlobLoader](https://reference.langchain.com/python/langchain-core/document_loaders/blob_loaders)
5. [Legacy `langchain-community` document loader class index](https://reference.langchain.com/python/langchain-community/document_loaders)
6. [Legacy PDF loader reference](https://reference.langchain.com/python/langchain-community/document_loaders/pdf)
7. [LangChain notice about sunsetting `langchain-community`](https://github.com/langchain-ai/langchain-community/issues/674)

---

*End of study notes.*
