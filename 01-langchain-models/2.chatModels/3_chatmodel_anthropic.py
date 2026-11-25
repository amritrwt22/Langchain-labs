# ════════════════════════════════════════════════════════════════════════════
#  3_chatmodel_anthropic.py — the same chat model interface, a third company
# ════════════════════════════════════════════════════════════════════════════
#
#  Topic   : LangChain — Models
#  Run     : python 01-langchain-models/2.chatModels/3_chatmodel_anthropic.py   (from the lab root)
#  Status  : does NOT run: no Anthropic key in .env (the API is paid, and a
#            Claude Pro subscription does not include API access).
#            Section 2 shows the error.
#
#  Contents
#    1. What changes this time
#    ── the code ──
#    2. Running it without a key   (read after running)


# ────────────────────────────────────────────────────────────────────────────
#  1. WHAT CHANGES THIS TIME
# ────────────────────────────────────────────────────────────────────────────
#
#  Same four steps as the Google and OpenAI files. Only these change:
#
#                  Google                   OpenAI                  Anthropic
#                  ───────────────────────  ──────────────────────  ───────────────────
#    package       langchain_google_genai   langchain_openai        langchain_anthropic
#    class         ChatGoogleGenerativeAI   ChatOpenAI              ChatAnthropic
#    key in .env   GOOGLE_API_KEY           OPENAI_API_KEY          ANTHROPIC_API_KEY
#    output cap    max_output_tokens        max_completion_tokens   max_tokens
#
#  ▸ The model
#
#    claude-haiku-5-5: Anthropic's smallest, cheapest current model. The
#    classic version of this demo uses claude-3-5-sonnet-20241022, which no
#    longer exists.
#
#  ▸ max_tokens is required, but we don't pass it
#
#    Anthropic's API rejects a request without max_tokens. ChatAnthropic
#    fills it in for you with the model's maximum (128,000 for this model).
#    (Source: set_default_max_tokens() in langchain_anthropic/chat_models.py)
#
#  ▸ When a model doesn't accept temperature, each adapter reacts differently
#
#      Google      drops it, with a warning   gemini-3.5-flash-lite
#      OpenAI      drops it, silently         GPT-5.x reasoning models
#      Anthropic   raises a ValueError        claude-sonnet-5-5, claude-fable-5


# ════════════════════════════════════════════════════════════════════════════
#  THE CODE
# ════════════════════════════════════════════════════════════════════════════

from langchain_anthropic import ChatAnthropic
from dotenv import load_dotenv

load_dotenv()

model = ChatAnthropic(model="claude-haiku-5-5")
result = model.invoke("What is the capital of India")
print(result.text)


# ════════════════════════════════════════════════════════════════════════════
#  AFTER RUNNING
# ════════════════════════════════════════════════════════════════════════════

# ────────────────────────────────────────────────────────────────────────────
#  2. RUNNING IT WITHOUT A KEY
# ────────────────────────────────────────────────────────────────────────────
#
#  ▸ What you get (after a few seconds of retries)
#
#    langchain_anthropic.chat_models.AnthropicConnectionError: Connection error.
#
#  ▸ It's not the network: scroll up the traceback
#
#    The real cause is at the top of the chain:
#
#      h11._util.LocalProtocolError: Illegal header value b'Bearer '
#
#    The empty key became an auth header with nothing after "Bearer", and
#    the HTTP library refused to send it. The request never left the machine.
#
#  ▸ Compare with OpenAI
#
#      OpenAI      fails when the model is CREATED   clear: "Missing credentials"
#      Anthropic   fails at INVOKE                    misleading: "Connection error"
#
#    The same mistake (no key) gives a different error with each SDK. Lesson:
#    when an error looks odd, read the whole chain ("The above exception was
#    the direct cause of ...") before trusting the last line.
#
#  ▸ To make it run
#
#    Add a key from console.anthropic.com to .env. Nothing in the code changes.
