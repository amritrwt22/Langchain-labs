# ════════════════════════════════════════════════════════════════════════════
#  2_chatmodel_openai.py — the same chat model interface, a different company
# ════════════════════════════════════════════════════════════════════════════
#
#  Topic   : LangChain — Models
#  Run     : python 01-langchain-models/2.chatModels/2_chatmodel_openai.py   (from the lab root)
#  Status  : does NOT run: no OpenAI key in .env (OpenAI's API is paid).
#            Written to compare with the Google file. Section 3 shows the error.
#
#  Contents
#    1. Why this file exists
#    2. What changes from the Google file, and what doesn't
#    ── the code ──
#    3. Running it without a key   (read after running)


# ────────────────────────────────────────────────────────────────────────────
#  1. WHY THIS FILE EXISTS
# ────────────────────────────────────────────────────────────────────────────
#
#  The Models component promises ONE interface for every provider. This file
#  checks that promise: it is the Google file's code, pointed at OpenAI.
#
#  The four steps are the same as in every model script:
#
#    import the class  ->  load_dotenv()  ->  create the model  ->  invoke()
#
#  ChatOpenAI is an adapter, like ChatGoogleGenerativeAI (NOTES.md §4):
#
#    ChatOpenAI   is a   BaseChatModel       same invoke(), same AIMessage back
#                 uses   openai              OpenAI's SDK, installed with
#                                            langchain-openai, never imported by us


# ────────────────────────────────────────────────────────────────────────────
#  2. WHAT CHANGES FROM THE GOOGLE FILE, AND WHAT DOESN'T
# ────────────────────────────────────────────────────────────────────────────
#
#  ▸ What changes
#
#                    1_chatmode_google.py         this file
#                    ───────────────────────────  ─────────────────────────
#    package         langchain_google_genai       langchain_openai
#    class           ChatGoogleGenerativeAI       ChatOpenAI
#    key in .env     GOOGLE_API_KEY               OPENAI_API_KEY
#    model           gemini-3.1-flash-lite        gpt-4.1-mini
#    output cap      max_output_tokens            max_completion_tokens
#
#    The last row is the same setting under a different name. Each provider
#    named it differently (see the table in the Google file, section 2).
#
#  ▸ What does NOT change
#
#    invoke(), the AIMessage it returns, .text, the usage_metadata keys
#    (input_tokens, output_tokens, total_tokens), and temperature (0 to 2,
#    the same range as Gemini).
#
#  ▸ Why gpt-4.1-mini, and not a GPT-5 model
#
#    The classic version of this demo uses gpt-4, which is now deprecated.
#
#    GPT-5.x models are REASONING models (they think, like part D of the
#    Google file). For those, LangChain silently REMOVES temperature unless
#    you also pass reasoning_effort="none". There is no warning: the 1.5
#    would just never reach OpenAI.
#    (Source: validate_temperature() in langchain_openai/chat_models/base.py)
#
#    gpt-4.1-mini is current and does not reason, so temperature=1.5 is sent
#    exactly as written. The Google file avoided the same kind of trap: see
#    the comment above MODEL there (gemini-3.5-flash-lite ignores temperature).
#    One difference: Google's adapter warns when it drops temperature, and
#    OpenAI's drops it silently.


# ════════════════════════════════════════════════════════════════════════════
#  THE CODE
# ════════════════════════════════════════════════════════════════════════════

from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

model = ChatOpenAI(model="gpt-4.1-mini", temperature=1.5, max_completion_tokens=10)
result = model.invoke("Write a 5 line poem on football")
print(result.text)


# ════════════════════════════════════════════════════════════════════════════
#  AFTER RUNNING
# ════════════════════════════════════════════════════════════════════════════

# ────────────────────────────────────────────────────────────────────────────
#  3. RUNNING IT WITHOUT A KEY
# ────────────────────────────────────────────────────────────────────────────
#
#  ▸ What you get
#
#    openai.OpenAIError: Missing credentials. Please pass an `api_key`, ...
#    or set the `OPENAI_API_KEY` or `OPENAI_ADMIN_KEY` environment variable.
#
#  ▸ Where it fails: when the model is created, not at invoke()
#
#    ChatOpenAI builds the openai SDK client as soon as the model is created,
#    and the SDK refuses to build one without a key. So it crashes on the
#    `model = ChatOpenAI(...)` line, and nothing is ever sent to OpenAI.
#
#    Our .env has the line `OPENAI_API_KEY=` with no value. An empty key
#    counts as missing.
#
#  ▸ Who raised it: the SDK, not LangChain
#
#    The error's module is `openai`, OpenAI's SDK (layer 1 in NOTES.md §4),
#    not langchain_openai. The adapter passed the (empty) key down, and the
#    SDK is what complained.
#
#  ▸ To make it run
#
#    Add a key with credit from platform.openai.com to .env. Nothing in the
#    code changes.
