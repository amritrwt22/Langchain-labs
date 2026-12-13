# ════════════════════════════════════════════════════════════════════════════
#  1_embedding_google_query.py — one text in, one vector out
# ════════════════════════════════════════════════════════════════════════════
#
#  Topic   : LangChain — Models
#  Run     : python 01-langchain-models/3.embeddingModels/1_embedding_google_query.py   (from the lab root)
#  Needs   : GOOGLE_API_KEY in .env (free tier)
#
#  Contents
#    1. What an embedding model does
#    2. The third interface: Embeddings
#    3. Which model: gemini-embedding-001
#    4. The OpenAI version
#    ── the code ──
#       A. One text, full size
#       B. A shorter vector: output_dimensionality
#       C. How shortening works, and why the short vector isn't normalised


# ────────────────────────────────────────────────────────────────────────────
#  1. WHAT AN EMBEDDING MODEL DOES
# ────────────────────────────────────────────────────────────────────────────
#
#  ▸ The problem
#
#    A chat model turns text into text. But many apps first need to know
#    which of their documents is about the user's question, and you can't
#    compare texts by meaning by comparing their words:
#
#      "Delhi is the capital of India"
#      "India's government sits in Delhi"
#
#    These share almost no words, yet they say nearly the same thing.
#
#  ▸ The solution
#
#    An embedding model turns a text into a VECTOR: a fixed-length list of
#    numbers that captures what the text MEANS.
#
#      "Delhi is the capital of India"  ->  [-0.018, -0.027, -0.011, ...]   (3072 numbers)
#
#    Texts with similar meaning get vectors that point in similar
#    directions, even when they share no words. So "do these two texts mean
#    the same thing?" becomes "do these two vectors point the same way?",
#    which is plain arithmetic. That's SEMANTIC SEARCH, the retrieval half
#    of RAG.
#
#  ▸ Dimension
#
#    The number of numbers in the vector is its DIMENSION. Each number is
#    one coordinate: (x, y) is a point in 2 dimensions, (x, y, z) in 3, and
#    this vector is a point in 3072. You can't picture 3072 axes, but the
#    maths is the same as in 2D.
#
#  ▸ A single number means nothing on its own
#
#    It's tempting to think number 17 stands for "is about a city". It
#    doesn't. The meaning is spread across all the numbers together, and
#    only the vector as a whole (its direction) carries it.


# ────────────────────────────────────────────────────────────────────────────
#  2. THE THIRD INTERFACE: Embeddings
# ────────────────────────────────────────────────────────────────────────────
#
#  LangChain has three model interfaces. This folder uses the third:
#
#    LLM              str        ->  str            BaseLLM         (1.LLMs)
#    Chat model       messages   ->  AIMessage      BaseChatModel   (2.chatModels)
#    Embedding model  str        ->  list[float]    Embeddings      (this folder)
#
#  Embeddings has just two methods:
#
#    embed_query(text)         one str           ->  one vector          (this file)
#    embed_documents(texts)    a list of str     ->  a list of vectors   (file 2)
#
#  ▸ No invoke() here
#
#    Embedding models are NOT Runnables, so there's no invoke(), batch() or
#    stream(), and you don't chain them with |. They plug into vector stores
#    and retrievers instead (later topics).


# ────────────────────────────────────────────────────────────────────────────
#  3. WHICH MODEL: gemini-embedding-001
# ────────────────────────────────────────────────────────────────────────────
#
#  Our key can use two embedding models (checked with the API's model list).
#  We tested both:
#
#                         gemini-embedding-001         gemini-embedding-2
#    input limit          2,048 tokens                 8,192 tokens
#    default size         3072 numbers                 3072 numbers
#    task types (file 2)  used: a question and a       no effect: same vector
#                         document get different       either way
#                         vectors
#    shortened vectors    not normalised               normalised
#
#  We use gemini-embedding-001:
#    - file 2's query-vs-document experiment only shows something with it
#    - it's the model RepoLens uses (at 768 numbers), so everything here
#      carries straight over
#
#  model= is required: GoogleGenerativeAIEmbeddings has no default model.
#  The key comes from GOOGLE_API_KEY, the same as ChatGoogleGenerativeAI.


# ────────────────────────────────────────────────────────────────────────────
#  4. THE OPENAI VERSION
# ────────────────────────────────────────────────────────────────────────────
#
#                      OpenAI                            Google (this file)
#    package           langchain-openai                  langchain-google-genai
#    class             OpenAIEmbeddings                  GoogleGenerativeAIEmbeddings
#    key               OPENAI_API_KEY                    GOOGLE_API_KEY
#    models            text-embedding-3-small / -large   gemini-embedding-001
#    default size      1536 / 3072                       3072
#    choosing a size   dimensions=32                     output_dimensionality=32
#    no model= given   silently uses the old             error: model is required
#                      text-embedding-ada-002
#
#    from langchain_openai import OpenAIEmbeddings
#    embedding = OpenAIEmbeddings(model="text-embedding-3-large", dimensions=32)
#
#  embed_query and embed_documents work the same on both. Swapping providers
#  changes the import and the constructor line, nothing else.
#
#  ▸ Cost
#
#    Paid embedding models cost a few cents per million tokens, far less
#    than chat models. The model reads the text once and returns numbers;
#    it doesn't generate a reply token by token. Gemini's free tier covers
#    everything in this folder.


# ════════════════════════════════════════════════════════════════════════════
#  THE CODE
# ════════════════════════════════════════════════════════════════════════════


# ── A. One text, full size ──────────────────────────────────────────────────
#
# ▸ The experiment
#
#   Embed one sentence, "Delhi is the capital of India", without choosing a
#   size, so the model uses its default. Then print three things:
#
#     type      what embed_query returns
#     length    how many numbers: the vector's dimension
#     first 5   a peek at the numbers themselves
#
# ▸ What to expect
#
#   A plain Python list of floats, not a message object like a chat model's
#   AIMessage: there's nothing to unwrap, no .text, no metadata. The length
#   should be 3072, the default for gemini-embedding-001. The numbers are
#   small, between -1 and 1, and none of them is readable on its own
#   (section 1).
#
#   One API call.

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

MODEL = "gemini-embedding-001"
text = "Delhi is the capital of India"

embedding_model = GoogleGenerativeAIEmbeddings(model=MODEL)

vector = embedding_model.embed_query(text)

print("A. full size")
print("   type    :", type(vector), "of", type(vector[0]))
print("   length  :", len(vector))
print("   first 5 :", vector[:5])


# ── B. A shorter vector: output_dimensionality ──────────────────────────────
#
# ▸ The experiment
#
#   The same sentence, but this time WE choose the size: 32 numbers instead
#   of 3072. Then print the length and the whole vector (32 numbers fit on
#   screen; 3072 wouldn't).
#
# ▸ Where the size goes
#
#   On the constructor, so every call from that object uses it:
#
#     GoogleGenerativeAIEmbeddings(model=..., output_dimensionality=32)
#
#   OpenAI calls the same setting dimensions=32 (section 4). Google also
#   accepts it on a single call, embed_query(text, output_dimensionality=32),
#   but setting it once on the object is the usual way.
#
# ▸ Why choose a size
#
#   More numbers capture finer differences in meaning. Fewer numbers are
#   cheaper to store and faster to compare. Each number is a 4-byte float
#   in a vector database:
#
#     size    one vector    1 million vectors
#     3072    12 KB         12 GB
#      768     3 KB          3 GB      (RepoLens's choice)
#       32   128 bytes      128 MB
#
#   Google suggests 768, 1536 or 3072. 32 is far too small for real use:
#   here it only makes the whole vector short enough to print.
#
# ▸ The rule that matters
#
#   You can only compare vectors from the SAME model at the SAME size. A
#   32-number vector and a 3072-number one can't be compared at all, and
#   vectors from two different models live in unrelated spaces even when
#   their sizes match.
#
# ▸ What to expect
#
#   Length 32, and the whole vector printed. Then compare its first 5
#   numbers with A's first 5. Do they look familiar? That's what
#   experiment C is about.
#
#   One API call.

embedding_model_32 = GoogleGenerativeAIEmbeddings(model=MODEL, output_dimensionality=32)
vector_32 = embedding_model_32.embed_query(text)

print("\nB. output_dimensionality=32")
print("   length  :", len(vector_32))
print("   vector  :", vector_32)


# ── C. How shortening works, and why the short vector isn't normalised ──────
#
# ▸ The experiment
#
#   No new API calls: we reuse A's vector (3072 numbers) and B's (32).
#   Three checks:
#
#     1. Do ALL 32 of B's numbers equal the first 32 of A's? (B showed only
#        that the first 5 match.)
#     2. How long is each vector? (its norm, below)
#     3. Divide B's vector by its norm: is its length 1 afterwards?
#
# ▸ Shortening = keeping the first N numbers
#
#   gemini-embedding-001 is trained so that the START of its vector is
#   already a usable embedding on its own. The technique is called
#   Matryoshka Representation Learning, after the nesting dolls:
#
#     full vector   [ n1 ... n32 | n33 ... n768 | n769 ... n3072 ]
#                     └─ 32 ────┘
#                     └─ 768 ──────────────────┘
#                     └─ 3072 ─────────────────────────────────────┘
#
#   The early numbers carry the most important information about meaning;
#   the later ones add finer detail. Asking for 32 just keeps the first 32.
#
# ▸ Norm: a vector's length
#
#   The length of the arrow, worked out with Pythagoras in any number of
#   dimensions:
#
#     norm = sqrt(x1² + x2² + ... + xn²)
#
#     (3, 4)  ->  sqrt(9 + 16)  =  5
#
#   A vector whose norm is exactly 1 is NORMALISED. To normalise one,
#   divide every number by its norm:
#
#     (3, 4) / 5  =  (0.6, 0.8)  ->  sqrt(0.36 + 0.64) = 1
#
#   That changes only the length, never the direction. The direction is
#   what carries the meaning (section 1), so the meaning stays the same.
#
# ▸ Why the short vector isn't normalised
#
#   The full 3072-number vector comes back normalised: its squares add up
#   to exactly 1. The first 32 numbers hold only part of that sum, so their
#   norm is well below 1. Google doesn't fix this for you: below 3072,
#   gemini-embedding-001 returns the slice as it is.
#
# ▸ Why you'd care
#
#   Comparing two vectors by COSINE similarity (file 4) ignores length, so
#   there it makes no difference. But vector databases can also compare
#   with the plain DOT PRODUCT, which is faster, and the dot product equals
#   cosine only when both vectors are normalised. With unnormalised vectors
#   it silently favours the longer ones.
#
#   So normalise shortened vectors before you store them. RepoLens does
#   exactly this: its 768-number vectors come back with a norm of about
#   0.58, and its embedder normalises each one before saving it to pgvector.
#
# ▸ The tools: numpy
#
#   Plain Python lists can't do vector maths, so this part needs numpy
#   (already installed: it's in requirements.txt). Three functions:
#
#     np.array(list)          a list -> a numpy array, which supports maths
#     np.linalg.norm(v)       the norm of v
#     np.allclose(a, b)       True if every number in a matches b
#                             (allowing for tiny float rounding)
#
#   And dividing an array by a number divides every element: v / 5.
#
# ▸ What to expect
#
#     1. True: the whole 32-number vector is the start of A's
#     2. A's norm about 1.0, B's about 0.16
#     3. 1.0 after dividing
#
#   No API calls.

import numpy as np

full = np.array(vector)
short = np.array(vector_32)

print("\nC. shortening and norms")
print("   first 32 of full == the 32-number vector? :", np.allclose(full[:32], short))
print("   norm of the full vector                   :", np.linalg.norm(full))
print("   norm of the 32-number vector              :", np.linalg.norm(short))

normalised = short / np.linalg.norm(short)
print("   norm after dividing by it                 :", np.linalg.norm(normalised))