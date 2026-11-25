# ════════════════════════════════════════════════════════════════════════════
#  4_chatmodel_hf_api.py — an open-source model, through Hugging Face's API
# ════════════════════════════════════════════════════════════════════════════
#
#  Topic   : LangChain — Models
#  Run     : python 01-langchain-models/2.chatModels/4_chatmodel_hf_api.py   (from the lab root)
#  Needs   : a free Hugging Face token in .env as HUGGINGFACEHUB_API_TOKEN
#            (section 2), and langchain-huggingface (in requirements.txt)
#
#  Contents
#    1. What's new: two steps instead of one
#    2. Before running: get a token
#    ── the code ──
#    3. What to look for   (read after running)


# ────────────────────────────────────────────────────────────────────────────
#  1. WHAT'S NEW: TWO STEPS INSTEAD OF ONE
# ────────────────────────────────────────────────────────────────────────────
#
#  Our first open-source model. It runs on Hugging Face's side, so nothing
#  is downloaded to this Mac. (File 5 runs the same model locally.)
#
#  ▸ The one real difference from files 1–3
#
#    There, one class did everything (ChatOpenAI, ChatAnthropic, ...).
#    Here it takes two:
#
#      HuggingFaceEndpoint(repo_id=...)    an LLM (BaseLLM): str -> str
#                │  passed in as llm=...
#                ▼
#      ChatHuggingFace(llm=...)            a chat model (BaseChatModel):
#                                          messages -> AIMessage
#
#    After that it's the usual invoke() and AIMessage.
#
#  ▸ What changes
#
#                    closed-source files      this file
#                    ───────────────────────  ─────────────────────────────
#    package         langchain_openai, ...    langchain_huggingface
#    class           ChatOpenAI, ...          ChatHuggingFace(llm=HuggingFaceEndpoint(...))
#    key in .env     OPENAI_API_KEY, ...      HUGGINGFACEHUB_API_TOKEN
#    model param     model="..."              repo_id="owner/model-name"
#    output cap      max_completion_tokens..  max_new_tokens (on the endpoint)
#
#  ▸ The model
#
#    TinyLlama/TinyLlama-1.1B-Chat-v1.0: 1.1 billion parameters, built on
#    the Llama architecture. That's tiny next to GPT or Gemini, which makes
#    it good for demos, but don't expect polished answers.
#
#  ▸ Who actually runs it: Inference Providers
#
#    Hugging Face forwards the request to a partner company ("provider")
#    that serves the model. Only models some provider serves will work, and
#    the model page's "Inference Providers" panel lists them. TinyLlama is
#    served by one, featherless-ai (checked 2026-11-24).
#
#    We don't pass provider=, which means "auto": the first provider that
#    serves the model. Free accounts get monthly credits.
#
#  ▸ What task="text-generation" does here
#
#    It's what the endpoint does as a plain LLM. Wrapped in ChatHuggingFace,
#    the call becomes a chat-completion request (messages with roles), and
#    the provider formats them with TinyLlama's chat template.
#    (Source: ChatHuggingFace._generate -> client.chat_completion, in
#    langchain_huggingface/chat_models/huggingface.py)
#
#  ▸ Defaults we don't pass
#
#    HuggingFaceEndpoint has temperature=0.8 and max_new_tokens=512, and
#    ChatHuggingFace copies them from the llm it wraps.
#    (Source: _inherit_llm_properties() in the same file)


# ────────────────────────────────────────────────────────────────────────────
#  2. BEFORE RUNNING: GET A TOKEN
# ────────────────────────────────────────────────────────────────────────────
#
#    1. Log in at huggingface.co.
#    2. Settings -> Access Tokens -> Create new token.
#    3. Token type: Read. That's enough to call models.
#    4. Name it (e.g. langchain_token), create it, copy it.
#    5. In .env:  HUGGINGFACEHUB_API_TOKEN=hf_...
#
#    The name matters. HuggingFaceEndpoint reads HUGGINGFACEHUB_API_TOKEN,
#    or HF_TOKEN. It does NOT read HUGGINGFACEHUB_ACCESS_TOKEN, a name some
#    guides use. (Source: validate_environment() in
#    langchain_huggingface/llms/huggingface_endpoint.py)


# ════════════════════════════════════════════════════════════════════════════
#  THE CODE
# ════════════════════════════════════════════════════════════════════════════

from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
)
model = ChatHuggingFace(llm=llm)

result = model.invoke("What is the capital of India")
print(result.text)


# ════════════════════════════════════════════════════════════════════════════
#  AFTER RUNNING
# ════════════════════════════════════════════════════════════════════════════

# ────────────────────────────────────────────────────────────────────────────
#  3. WHAT TO LOOK FOR
# ────────────────────────────────────────────────────────────────────────────
#
#  ▸ The result has the same shape as Gemini's
#
#    Change the last line to print(result). It's the same AIMessage as in
#    the Google file: content, response_metadata, usage_metadata. An
#    open-source model behind the same interface.
#
#  ▸ The answer quality
#
#    A 1.1B model can ramble, repeat itself or get facts wrong. That's the
#    "less refined" disadvantage of small open models (NOTES.md §9).
#
#  ▸ What we got
#
#    (to fill in after the first run)
