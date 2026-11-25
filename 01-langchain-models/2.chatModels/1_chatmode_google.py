# ════════════════════════════════════════════════════════════════════════════
#  1_chatmode_google.py — the chat model interface: messages in, AIMessage out
# ════════════════════════════════════════════════════════════════════════════
#
#  Topic   : LangChain — Models
#  Run     : python 01-langchain-models/2.chatModels/1_chatmode_google.py   (from the lab root)
#
#  Contents
#    1. What we experiment with in this file
#    2. Words you need: tokens and token limits
#    3. What a chat model returns: the AIMessage
#    ── the code ──
#       A.  One call: the AIMessage object
#       B.  Temperature on a short answer
#       B2. Temperature on a long, open-ended answer
#       C.  Max output tokens: cutting the reply short
#       D.  Thinking: getting the model's reasoning back


# ────────────────────────────────────────────────────────────────────────────
#  1. WHAT WE EXPERIMENT WITH IN THIS FILE
# ────────────────────────────────────────────────────────────────────────────
#
#  llm_demo.py used the LLM interface: a str went in, a str came out, and
#  everything else (token counts, model details) was thrown away.
#
#  This file uses the CHAT MODEL interface, which is what you use for anything
#  new:
#
#    LLM          str        ->  str          inherits BaseLLM         (legacy)
#    Chat model   messages   ->  AIMessage    inherits BaseChatModel   (this file)
#
#  ChatGoogleGenerativeAI is the class GoogleGenerativeAI was using inside.
#  Here we use it directly, so nothing is thrown away.
#
#  The experiments:
#
#    A.  invoke() returns an AIMessage OBJECT, not a str. What is inside it?
#    B.  temperature on a short answer: why a 2-3 word reply hides its effect
#    B2. temperature on a long answer: where its effect is clear
#    C.  max_output_tokens: capping the reply's length, and how to tell that a
#        reply was cut off
#    D.  thinking: ask the model to return its reasoning, and see the
#        reasoning tokens show up in usage_metadata
#
#  ▸ "Messages in", but we pass a str?
#
#    A chat model takes a list of messages. Pass a plain str and LangChain
#    wraps it for you:
#
#      model.invoke("hi")    is the same as    model.invoke([HumanMessage("hi")])
#
#    Building message lists yourself (system instructions, chat history) is
#    covered in the Prompts topic.


# ────────────────────────────────────────────────────────────────────────────
#  2. WORDS YOU NEED: TOKENS AND TOKEN LIMITS
# ────────────────────────────────────────────────────────────────────────────
#
#  ▸ Token
#
#    Models do not read letters or whole words. They read TOKENS: chunks of
#    text, usually a word or part of a word. A tokenizer splits the text:
#
#      "Purrcolate"  ->  "P" "urr" "col" "ate"    (about 4 tokens, roughly)
#      "the"         ->  "the"                    (1 token)
#
#    Rule of thumb for English: 1 token is about 4 characters, or 3/4 of a word.
#    100 tokens is about 75 words. (Hindi and code use more tokens per word.)
#
#    The model also WRITES one token at a time: pick the next token, append
#    it, pick the next ... until it decides it is done or hits a limit.
#
#  ▸ The counts you get back with every reply
#
#      input tokens      tokens in what you SENT (your prompt + any history)
#      output tokens     tokens the model WROTE (its reply + any thinking)
#      total tokens      input + output
#
#    Why you care:
#      - billing: providers charge per token, and output usually costs more
#      - rate limits: the free tier limits requests AND tokens per minute
#      - speed: more output tokens means a longer wait
#
#  ▸ Thinking (reasoning) tokens
#
#    Newer models can "think" privately before answering. That thinking is
#    also made of tokens: you do not see it, but it is counted in output
#    tokens and you pay for it. gemini-3.1-flash-lite thinks at "minimal"
#    by default, so in this file it stays small.
#
#  ▸ The limits
#
#      context window       how many tokens the model can read in one request
#                           (input). gemini-3.1-flash-lite: about 1 million
#      model's output max   the most it can ever write in one reply.
#                           gemini-3.1-flash-lite: 65,536
#      max_output_tokens    YOUR cap for this request, set in code. It must be
#                           at or below the model's output max. Part C uses it.
#
#    max_output_tokens has a different name in each provider's class:
#
#      ChatOpenAI               max_completion_tokens   (older code: max_tokens)
#      ChatAnthropic            max_tokens              (required by Anthropic)
#      ChatGoogleGenerativeAI   max_output_tokens       (max_tokens also accepted)
#      Hugging Face             max_new_tokens


# ────────────────────────────────────────────────────────────────────────────
#  3. WHAT A CHAT MODEL RETURNS: THE AIMessage
# ────────────────────────────────────────────────────────────────────────────
#
#  invoke() on a chat model does NOT return a str. It returns an AIMessage
#  object, which holds the reply plus everything known about it:
#
#    AIMessage(
#        content           = ...     the reply, in the shape the provider sent it
#        text              = "..."   the reply as one plain str         <- use this
#        response_metadata = {...}   provider details: model version, why it stopped
#        usage_metadata    = {...}   token counts (section 2), standard keys
#        id                = "..."   a unique id for this reply
#    )
#
#  ▸ content vs text
#
#    content can be a plain str OR a list of blocks (text, reasoning,
#    signatures ...). Newer Gemini models often send the list form.
#    .text joins only the text parts into one str, whatever the shape.
#    So read response.text, not response.content.
#
#    (LangChain 0.3 had a method, response.text(). In v1 it is a property,
#    response.text. The old call still works but warns.)
#
#  ▸ usage_metadata uses the same keys for every provider
#
#    Each provider's API names its token counts differently. The adapter
#    (NOTES.md §4) translates them into one standard set:
#
#      Gemini's API says          OpenAI's API says      LangChain gives you
#      ─────────────────────────  ─────────────────────  ───────────────────
#      prompt_token_count         prompt_tokens          input_tokens
#      candidates_token_count     completion_tokens      output_tokens
#        (+ thoughts_token_count)
#      total_token_count          total_tokens           total_tokens
#
#    So usage_metadata["output_tokens"] works the same whichever provider
#    answered.


# ════════════════════════════════════════════════════════════════════════════
#  THE CODE
# ════════════════════════════════════════════════════════════════════════════

from langchain_google_genai import ChatGoogleGenerativeAI  # chat model interface (BaseChatModel): messages in, AIMessage out
from dotenv import load_dotenv                              # reads .env into environment variables

load_dotenv()  # puts GOOGLE_API_KEY into the environment; the class finds it by itself

# Not the gemini-3.5-flash-lite from llm_demo.py: that model uses FIXED
# sampling, so Google ignores temperature for it (LangChain drops the value
# and warns), and parts B / B2 would show nothing. This one accepts it.
MODEL = "gemini-3.1-flash-lite"


# ── A. One call: the AIMessage object ───────────────────────────────────────
# Default settings, one request. Nothing is sent until invoke() runs.

model = ChatGoogleGenerativeAI(model=MODEL)

response = model.invoke("who is dr. tenma, answer in one sentence")

# response is an AIMessage object, not a str. print() shows the whole object:
# the answer AND its metadata (see section 3).
print(response)

# The same object, one field per line, easier to read. Uncomment to use.
# print("type              :", type(response))
# print("type(content)     :", type(response.content))
# print("content           :", response.content)
# print("text              :", response.text)
# print("response_metadata :", response.response_metadata)
# print("usage_metadata    :", response.usage_metadata)


# ── B. Temperature on a short answer ────────────────────────────────────────
#
# ▸ What temperature is
#
#   At every step the model has a probability for each possible next token.
#   temperature decides how strictly it follows those probabilities:
#
#     low  (0 - 0.3)    almost always pick the top token  ->  same answer each run
#     mid  (0.5 - 0.7)  some variety                      ->  normal Q&A
#     high (0.9 - 1.2)  pick less likely tokens more      ->  creative writing
#     very high (1.5+)  very random                       ->  brainstorming, can ramble
#
#   Range: Gemini and OpenAI accept 0 to 2, Anthropic 0 to 1.
#
# ▸ The experiment
#
#   Same prompt, 3 runs at each temperature. If temperature works, low
#   should repeat itself and high should vary.
#
#   (0.0, 1.5) is a tuple of two values, not a range: the outer loop runs
#   twice. range(1, 4) gives 1, 2, 3. So 2 x 3 = 6 API calls.

prompt = "Suggest one name for a coffee shop run by a cat. Reply with only the name."

# for temperature in (0.0, 1.5):
#     model = ChatGoogleGenerativeAI(model=MODEL, temperature=temperature)
#     print(f"\ntemperature = {temperature}")
#     for run in range(1, 4):
#         print(f"  run {run}: {model.invoke(prompt).text}")


# ── B2. Temperature on a long, open-ended answer ────────────────────────────
#
# A 2-3 word answer does not show temperature well. The model makes only a
# few token choices, so even at high temperature it often lands on the same
# strong candidate again (at 1.5 we got "Purrfect Brew" twice, then
# "Pawffee House" twice).
#
# A longer answer shows it much better. Every token is a separate random pick,
# and once one word differs, everything after it goes a different way, so the
# answers drift further apart. The more valid answers a prompt has, the more
# temperature matters.
#
# 0.0 = most likely token each time, 1.0 = normal default, 2.0 = Gemini's maximum
# 3 temperatures x 3 runs = 9 API calls.

prompt = "Write the opening sentence of a horror story set in a library."

# for temperature in (0.0, 1.0, 2.0):
#     model = ChatGoogleGenerativeAI(model=MODEL, temperature=temperature)
#     print(f"\ntemperature = {temperature}")
#     for run in range(1, 4):
#         print(f"  run {run}: {model.invoke(prompt).text}\n")


# ── C. Max output tokens: cutting the reply short ───────────────────────────
#
# ▸ What max_output_tokens does
#
#   A hard cap on how many tokens the model may write in this reply (see
#   section 2). The model writes one token at a time; when it reaches the cap
#   it simply stops, even mid-sentence. It does NOT plan a shorter answer to
#   fit; it just gets cut off.
#
# ▸ The experiment
#
#   Ask for something long ("in detail") but allow only 20 tokens, about 15
#   words. Then print three things:
#
#     text            the reply: expect a few words ending mid-sentence
#     finish_reason   WHY the model stopped:
#                       "STOP"        it finished on its own (part A)
#                       "MAX_TOKENS"  our cap cut it off    (expected here)
#     output_tokens   how many tokens it wrote: expect about 20
#
# ▸ Why finish_reason matters
#
#   A cut-off reply still looks like a normal str. The only way your code
#   can tell it is incomplete is finish_reason. In an app: if it is not
#   "STOP", warn the user, retry with a higher cap, or ask for a shorter
#   answer.
#
# ▸ Thinking counts toward the cap
#
#   Thinking tokens are output tokens too. With a tiny cap, a model that
#   thinks a lot could spend the whole budget thinking and return EMPTY text.
#   This model thinks at "minimal" by default, so 20 is enough to see words.
#
# ▸ Why cap at all
#
#   Cost (you pay per output token), speed, and a guard against a model that
#   rambles or loops. In real apps set it to fit the answer you expect plus
#   room for thinking, not 20.
#
# finish_reason lives in response_metadata (provider-specific), so we use
# .get(): it returns None instead of crashing if a provider leaves it out.

model = ChatGoogleGenerativeAI(model=MODEL, max_output_tokens=20)

response = model.invoke("Explain how the internet works in detail.")

print("\ntext          :", response.text)
print("finish_reason :", response.response_metadata.get("finish_reason"))
print("output_tokens :", response.usage_metadata["output_tokens"])
print("usage         :", response.usage_metadata)


# ── D. Thinking: getting the model's reasoning back ─────────────────────────
#
# ▸ What thinking is
#
#   Thinking (reasoning) models work through the problem privately before
#   writing the answer (see section 2). By default you get only the answer;
#   the thinking stays hidden, but its tokens are still billed as output.
#
# ▸ The two settings
#
#     thinking_level="high"   how hard to think: "minimal" | "low" | "medium" | "high"
#                             This model defaults to "minimal", which is why
#                             parts A and C showed no reasoning tokens.
#     include_thoughts=True   send the thinking back in the response.
#                             It does NOT switch thinking on or off; it only
#                             decides whether we get to see it.
#
# ▸ What we get back is a SUMMARY
#
#   The returned thinking is a summary written for us, not the raw reasoning.
#   The raw reasoning is the encrypted "signature" we saw in part A: it
#   cannot be read and exists only to be sent back on the next turn of a chat,
#   so the model can continue from its own reasoning.
#
#   Providers keep the raw trace hidden partly because it is valuable training
#   data. Training a smaller model on a bigger model's answers and reasoning
#   is called DISTILLATION. It is a normal technique with open models, but the
#   OpenAI, Anthropic and Google terms forbid using their outputs to train a
#   competing model.
#
# ▸ Reading the blocks
#
#   With thinking included, the reply has two kinds of block. Gemini's own
#   format (response.content) calls the thinking block "thinking";
#   response.content_blocks converts every provider's format into LangChain's
#   standard one, where it is always "reasoning":
#
#     {"type": "reasoning", "reasoning": "...the summary..."}
#     {"type": "text",      "text":      "...the answer..."}
#
#   So looping over content_blocks works the same for Gemini, Claude or
#   OpenAI. (response.text still gives only the answer.)
#
# ▸ The experiment
#
#   A classic trick question: the intuitive answer (0.10) is wrong, and the
#   right one (0.05) takes a step of reasoning. Then check usage_metadata:
#   output_token_details["reasoning"] is how many output tokens were
#   thinking, and you pay for those even though they are not in the answer.

model = ChatGoogleGenerativeAI(
    model=MODEL,
    thinking_level="high",
    include_thoughts=True,
)

response = model.invoke(
    "A bat and a ball cost 1.10 in total. The bat costs 1.00 more than the ball. "
    "How much is the ball?"
)

for block in response.content_blocks:
    if block["type"] == "reasoning":
        print("\nTHINKING:\n", block["reasoning"])
    elif block["type"] == "text":
        print("\nANSWER:\n", block["text"])

print("\nusage :", response.usage_metadata)


