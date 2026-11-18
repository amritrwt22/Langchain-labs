# ════════════════════════════════════════════════════════════════════════════
#  llm_demo.py — the LLM interface: a plain string in, a plain string out
# ════════════════════════════════════════════════════════════════════════════
#
#  Topic   : LangChain — Models
#  Run     : python 01-langchain-models/1.LLMs/llm_demo.py   (from the lab root)
#
#  Contents
#    1. Why this file exists
#    2. LangChain, SDKs and integration packages
#    3. Why Gemini instead of OpenAI
#    ── the code ──
#    4. Outside it's an LLM, inside it's a chat model   (read after running)


# ────────────────────────────────────────────────────────────────────────────
#  1. WHY THIS FILE EXISTS
# ────────────────────────────────────────────────────────────────────────────
#
#  LangChain has two kinds of language model:
#
#    LLM          string   ->  string        inherits BaseLLM         (legacy)
#    Chat model   messages ->  AIMessage     inherits BaseChatModel   (use these)
#
#  LLMs are legacy now: providers only build chat models, and LangChain
#  recommends chat models for anything new.
#
#  We still run this once, so the next file (a chat model) has something to be
#  compared against. The difference is in what invoke() gives back:
#
#    this file   ->  "The capital of India is New Delhi."           a plain str
#    next file   ->  AIMessage(content="...", usage_metadata=...)   an object
#
#  What to learn here:
#
#    1. Every LangChain model has the same method to run it: invoke().
#    2. An LLM's invoke() returns a plain str: no roles, no token counts,
#       no metadata.
#    3. In LangChain, "LLM" and "chat model" are names for two INTERFACES
#       (what goes in, what comes out). They do not describe how the model
#       is built.


# ────────────────────────────────────────────────────────────────────────────
#  2. LANGCHAIN, SDKs AND INTEGRATION PACKAGES
# ────────────────────────────────────────────────────────────────────────────
#
#  ▸ What an SDK is
#
#    SDK (Software Development Kit): the library a company ships so you can
#    call its API from a language, without writing HTTP requests by hand.
#    It handles the URL, authentication, request/response formats, errors,
#    retries and types.
#
#      OpenAI      ships   `openai`         from openai import OpenAI
#      Google      ships   `google-genai`   from google import genai   <- used in RepoLens
#      Anthropic   ships   `anthropic`
#
#    The problem: every SDK is different, so code written for one provider
#    does not run on another.
#
#  ▸ What LangChain adds
#
#    LangChain is not itself an SDK. It is a FRAMEWORK that puts one common
#    interface on top of all of them. For each provider there is an
#    INTEGRATION PACKAGE: a thin adapter that uses that provider's SDK
#    internally and exposes LangChain's standard classes and methods.
#
#      your code
#         │   invoke("...")             same call, whichever provider
#         ▼
#      langchain-google-genai           integration package (adapter)
#         │   translates to Google's format
#         ▼
#      google-genai                     Google's SDK (installed as a dependency,
#         │                             never imported by our code)
#         ▼
#      Gemini API                       Google's servers
#
#  ▸ The packages side by side
#
#      Integration package      Provider SDK    LLM class            Chat model class
#      ───────────────────────  ──────────────  ───────────────────  ──────────────────────
#      langchain-openai         openai          OpenAI               ChatOpenAI
#      langchain-google-genai   google-genai    GoogleGenerativeAI   ChatGoogleGenerativeAI
#      langchain-anthropic      anthropic       (none)               ChatAnthropic
#
#    Swap the import and the class, and the rest of the code stays the same.
#    That consistency is the whole point of the Models component.


# ────────────────────────────────────────────────────────────────────────────
#  3. WHY GEMINI INSTEAD OF OPENAI
# ────────────────────────────────────────────────────────────────────────────
#
#  The classic version of this demo uses OpenAI:
#
#      from langchain_openai import OpenAI
#      llm = OpenAI(model='gpt-3.5-turbo-instruct')
#
#  That needs paid OpenAI credits, and that model is retired.
#  GoogleGenerativeAI offers the same LLM interface (it inherits BaseLLM) and
#  runs on Gemini's free tier.


# ════════════════════════════════════════════════════════════════════════════
#  THE CODE
# ════════════════════════════════════════════════════════════════════════════

from langchain_google_genai import GoogleGenerativeAI  # LLM interface (BaseLLM: str in, str out); calls a chat model internally
from dotenv import load_dotenv                          # python-dotenv: reads .env into environment variables

# ── Load the API key ──
# Reads .env and puts GOOGLE_API_KEY into the process's environment variables.
# We never pass the key in code: GoogleGenerativeAI looks up GOOGLE_API_KEY by
# itself, so the variable name in .env must be exactly that.
load_dotenv()

# ── Create the model ──
# Nothing is sent to Google yet. This only stores the settings (which model,
# which key) and builds the internal chat client (see section 4).
llm = GoogleGenerativeAI(model="gemini-3.5-flash-lite")

# ── Invoke it ──
# invoke() is LangChain's standard "run this" method. Models, prompts, chains
# and retrievers all have it (the Runnable interface, covered later, explains why).
# This is the moment the request goes to Gemini: str in ...
result = llm.invoke("who is aizen sosuke ?")

# ── Look at the result ──
# ... str out. Just the answer text: no token counts, no metadata.
print(result)
print(type(result))  # <class 'str'>


# ════════════════════════════════════════════════════════════════════════════
#  AFTER RUNNING
# ════════════════════════════════════════════════════════════════════════════

# ────────────────────────────────────────────────────────────────────────────
#  4. OUTSIDE IT'S AN LLM, INSIDE IT'S A CHAT MODEL
# ────────────────────────────────────────────────────────────────────────────
#
#  ▸ Two views of the same class
#
#      INTERFACE        (what our code sees)     an LLM: invoke() takes a str, returns a str
#      IMPLEMENTATION   (what happens inside)    a chat model: it calls Gemini's chat API
#
#  ▸ Why it is built this way
#
#    Gemini has no plain text-completion API any more, only a chat API. So the
#    class keeps the old LLM shape on the outside, for compatibility with code
#    written that way, and uses a chat model on the inside:
#
#      our code ──"who is ...?"──►  GoogleGenerativeAI          outside: BaseLLM
#                                      │ 1. wrap the str as HumanMessage("who is ...?")
#                                      ▼
#                                   ChatGoogleGenerativeAI      inside: chat model
#                                      │ 2. call Gemini's chat API
#                                      ▼
#                                   AIMessage(content, usage_metadata, ...)
#                                      │ 3. take only message.text
#      our code ◄──"Aizen is ..."──    ┘  invoke() returns that plain str
#
#  ▸ See it in the source  (Cmd+click GoogleGenerativeAI)
#
#      - the docstring calls it "text completion ... (legacy LLMs)"
#      - validate_environment() creates   self.client = ChatGoogleGenerativeAI(...)
#      - _generate() wraps each prompt in HumanMessage(content=prompt), calls
#        the chat client, and keeps g.message.text as the result
#
#  ▸ The trade-off
#
#    The chat model's reply carries token counts and metadata, but invoke()
#    hands us only the text. (The counts are kept inside the lower-level
#    LLMResult that llm.generate() returns, but invoke() does not expose them.)
#    A chat model's invoke() returns all of it, which is why the next file uses
#    one directly.
#
#  ▸ In one line
#
#    "LLMs are legacy" means the LLM interface survives as a compatibility
#    layer on top of a chat model.
