# ════════════════════════════════════════════════════════════════════════════
#  5_chatmodel_hf_local.py — the same open-source model, running on this Mac
# ════════════════════════════════════════════════════════════════════════════
#
#  Topic   : LangChain — Models
#  Run     : python 01-langchain-models/2.chatModels/5_chatmodel_hf_local.py   (from the lab root)
#  Needs   : no key, no token. transformers + torch (in requirements.txt),
#            ~2.2 GB of disk for the first run's download, and some free RAM.
#
#  Contents
#    1. What changes from file 4
#    2. What happens on the first run
#    ── the code ──
#    3. What to look for   (read after running)


# ────────────────────────────────────────────────────────────────────────────
#  1. WHAT CHANGES FROM FILE 4
# ────────────────────────────────────────────────────────────────────────────
#
#  Same model, same two-step pattern. Only the LLM in step one changes:
#
#                    4_chatmodel_hf_api.py        this file
#                    ───────────────────────────  ───────────────────────────────
#    LLM class       HuggingFaceEndpoint          HuggingFacePipeline.from_model_id
#    model param     repo_id=                     model_id=     (same "owner/name")
#    runs on         a provider's server          this Mac (Apple GPU via MPS)
#    needs           a token, an internet call    the downloaded weights
#    cost            free credits, then paid      free
#    chat template   applied by the provider      applied HERE, by the tokenizer
#
#  ChatHuggingFace(llm=...) stays exactly the same. That's why the wrapper
#  exists: one chat class over any kind of Hugging Face LLM.
#
#  No load_dotenv() this time: a public model needs no key to download.
#
#  ▸ pipeline_kwargs: the generation settings
#
#    A dict passed to Hugging Face's pipeline. max_new_tokens is HF's name
#    for the output cap (the fourth name, after max_output_tokens,
#    max_completion_tokens and max_tokens).
#
#  ▸ The temperature trap, Hugging Face edition
#
#    Hugging Face generates GREEDILY by default: it always picks the top
#    token, so temperature has nothing to change. TinyLlama's
#    generation_config.json doesn't turn sampling on. So temperature=0.5
#    on its own is ignored, and transformers only logs a warning:
#
#      `do_sample` is not set to `True`. However, `temperature` is set to
#      `0.5` -- this flag is only used in sample-based generation modes.
#
#    do_sample=True turns sampling on, so the 0.5 actually counts.
#    (Source: GenerationConfig.validate() in
#    transformers/generation/configuration_utils.py)
#
#    That completes the set. Every provider handles a temperature it won't
#    use differently:
#      Google      drops it, with a warning
#      OpenAI      drops it, silently            (GPT-5.x reasoning models)
#      Anthropic   raises a ValueError           (some Claude models)
#      HF local    ignores it, with a warning    (unless do_sample=True)


# ────────────────────────────────────────────────────────────────────────────
#  2. WHAT HAPPENS ON THE FIRST RUN
# ────────────────────────────────────────────────────────────────────────────
#
#    first run:   download from the HF Hub  ->  save to the cache  ->  load  ->  generate
#    later runs:                                read the cache     ->  load  ->  generate
#
#  ▸ The download: about 2.2 GB
#
#    model.safetensors alone is 2.2 GB (1.1 billion parameters x 2 bytes
#    each, stored as bfloat16), plus small config and tokenizer files.
#    You'll see progress bars. Later runs skip this step.
#
#  ▸ Where it goes: ~/.cache/huggingface/hub
#
#    The HF_HOME environment variable moves this cache, e.g. to another
#    drive when the main disk is full. The default is fine here.
#
#  ▸ Where it runs: memory and device
#
#    transformers 5 loads the weights in the dtype they were saved in
#    (bfloat16), so the model takes about 2.2 GB of memory. With no device
#    given, the pipeline uses the first accelerator it finds: on this Mac,
#    the Apple GPU through PyTorch's MPS backend.
#    (Source: Pipeline docstring in transformers/pipelines/base.py)
#
#    On an 8 GB Mac that's a big share of memory. Close heavy apps first.
#    The first run is the slow one.


# ════════════════════════════════════════════════════════════════════════════
#  THE CODE
# ════════════════════════════════════════════════════════════════════════════

from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

llm = HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
    pipeline_kwargs=dict(
        temperature=0.5,
        max_new_tokens=100,
        do_sample=True,        # without this, temperature is ignored (section 1)
    ),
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
#  ▸ The output includes your own question
#
#    You get the whole formatted conversation back, not just the answer.
#    It should look like:
#
#      <|user|>
#      What is the capital of India</s>
#      <|assistant|>
#      The capital of India is New Delhi. ...
#
#    Two things are going on:
#
#    1. ChatHuggingFace turned the message into TinyLlama's CHAT TEMPLATE,
#       its role markers (<|user|>, <|assistant|>, </s>), using the model's
#       tokenizer. (Source: _to_chat_prompt() -> apply_chat_template, in
#       langchain_huggingface/chat_models/huggingface.py)
#    2. A text-generation pipeline returns the prompt AND the continuation,
#       and LangChain passes it all on as the AIMessage content.
#
#    To get only the answer, add return_full_text=False to pipeline_kwargs.
#
#  ▸ Run it twice
#
#    The second run starts much faster: no download. With do_sample=True,
#    the wording can also change from run to run. That's temperature at
#    work.
#
#  ▸ What we got
#
#    (to fill in after the first run)
