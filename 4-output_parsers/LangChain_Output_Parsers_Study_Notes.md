# LangChain Output Parsers

> Detailed study notes on LangChain output parsers: why they exist, how they fit into chains, and how to use `StrOutputParser`, `JsonOutputParser`, `StructuredOutputParser`, and `PydanticOutputParser`.

---

## Contents

**[Part 1 — Foundations](#part-1--foundations)**

1. [Where output parsers fit in the LangChain workflow](#1-where-output-parsers-fit-in-the-langchain-workflow)
2. [What output parsers do](#2-what-output-parsers-do)
3. [The four parsers covered in this lecture](#3-the-four-parsers-covered-in-this-lecture)

**[Part 2 — String output](#part-2--string-output)**

4. [The problem: model responses are more than text](#4-the-problem-model-responses-are-more-than-text)
5. [`StrOutputParser`](#5-stroutputparser)
6. [A two-stage LLM workflow without and with a parser](#6-a-two-stage-llm-workflow-without-and-with-a-parser)

**[Part 3 — JSON output](#part-3--json-output)**

7. [`JsonOutputParser`](#7-jsonoutputparser)
8. [Supplying format instructions with `partial_variables`](#8-supplying-format-instructions-with-partial_variables)
9. [Parsing manually vs composing a chain](#9-parsing-manually-vs-composing-a-chain)
10. [The limitation: JSON is not the same as a schema](#10-the-limitation-json-is-not-the-same-as-a-schema)

**[Part 4 — Schema-based output](#part-4--schema-based-output)**

11. [`StructuredOutputParser`](#11-structuredoutputparser)
12. [Building a schema with `ResponseSchema`](#12-building-a-schema-with-responseschema)
13. [Format instructions and parsing](#13-format-instructions-and-parsing)
14. [What it validates — and what it does not](#14-what-it-validates--and-what-it-does-not)

**[Part 5 — Pydantic output](#part-5--pydantic-output)**

15. [`PydanticOutputParser`](#15-pydanticoutputparser)
16. [Defining a Pydantic schema](#16-defining-a-pydantic-schema)
17. [The complete prompt → model → parser flow](#17-the-complete-prompt--model--parser-flow)
18. [How Pydantic validation changes the result](#18-how-pydantic-validation-changes-the-result)

**[Part 6 — Reference and revision](#part-6--reference-and-revision)**

19. [Comparing all four parsers](#19-comparing-all-four-parsers)
20. [How to choose the right parser](#20-how-to-choose-the-right-parser)
21. [Other parsers worth knowing](#21-other-parsers-worth-knowing)
22. [What changed in LangChain v1](#22-what-changed-in-langchain-v1)
23. [Common mistakes and debugging](#23-common-mistakes-and-debugging)
24. [How this connects to RepoLens and Threadline](#24-how-this-connects-to-repolens-and-threadline)
25. [Revision cheat sheet](#25-revision-cheat-sheet)
26. [Self-quiz](#26-self-quiz)

---

## Video roadmap

| Timestamp | Topic |
|---|---|
| 0:00 | Introduction and connection with structured output |
| 1:14 | Recap: structured output |
| 4:02 | What output parsers are |
| 6:30 | `StrOutputParser` |
| 8:08 | Two-stage report → summary use case |
| 10:50 | Building the first prompt and model flow |
| 16:31 | Using `StrOutputParser` inside a chain |
| 21:37 | `JsonOutputParser` |
| 23:42 | `get_format_instructions()` and partial variables |
| 27:38 | Parsing JSON into a Python dictionary |
| 30:34 | The limitation of `JsonOutputParser` |
| 32:51 | `StructuredOutputParser` |
| 35:36 | `ResponseSchema` and schema construction |
| 40:29 | Limitation: no Pydantic-style data validation |
| 42:02 | `PydanticOutputParser` |
| 44:21 | Person schema: name, age, city |
| 48:29 | Inspecting the complete prompt |
| 49:42 | Building the chain |
| 50:36 | Final comparison and additional parsers |

---

# Part 1 — Foundations

> **Sections 1–3.** The previous lecture covered structured output using models that can produce structured responses natively. This lecture focuses on output parsers: a way to transform model responses into useful application-level values, including when the model does not provide a native structured-output mechanism.

## 1. Where output parsers fit in the LangChain workflow

### The connection with the previous lecture

In the previous video, we learned why an application often needs more than a paragraph of natural language from an LLM.

Consider a review-analysis application. We may want the model to return:

```json
{
  "summary": "The phone has a good display and battery life.",
  "sentiment": "positive"
}
```

This is much easier for Python code to consume than a paragraph such as:

> The reviewer generally likes the phone. They particularly appreciate the display and battery life.

With a dictionary, application code can directly access:

```python
result["summary"]
result["sentiment"]
```

The previous lecture introduced `with_structured_output()` for models/providers that support structured output. But not every model supports that feature.

That is the problem this lecture addresses.

### Two model situations

| Model capability | What happens | Possible approach |
|---|---|---|
| The model/provider supports native structured output | It can be instructed through its supported structured-output mechanism to return a schema-shaped result | `model.with_structured_output(...)` |
| The model/provider does not support native structured output | It normally returns text, even when the application needs structured data | Prompt instructions + an output parser |

Output parsers are not restricted to models that lack native structured output. They can also be used after other model calls when an application needs a specific transformation or validation step.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    APP["Your application"] --> MODEL["Language model"]
    MODEL --> CAP{"Native structured-output support?"}

    CAP -->|"Yes"| NATIVE["Native structured-output method<br/>e.g. with_structured_output()"]
    CAP -->|"No / need post-processing"| TEXT["Text or message response"]
    TEXT --> PARSER["Output parser"]
    PARSER --> DATA["Python value<br/>str / dict / Pydantic object"]

    NATIVE --> DATA
    DATA --> NEXT["Database / API / downstream code"]
```

**Central idea:** the model generates a response; the parser converts that response into the type your next application step expects.

### Why this matters for agents

The previous structured-output lecture connected structured data to tools and agents.

A user might say:

> Find the square root of 144.

A calculator function does not expect a natural-language sentence. It expects a numeric argument such as `144`.

An LLM can interpret the request, while application code can extract or validate the relevant value and pass it to the calculator.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart LR
    U["User request<br/>Find square root of 144"] --> LLM["LLM"]
    LLM --> RAW["Model response"]
    RAW --> P["Output parser"]
    P --> ARG["Structured value<br/>number = 144"]
    ARG --> TOOL["Calculator tool"]
    TOOL --> R["Square root = 12"]
```

This is why output parsers are useful in application workflows: they create a predictable boundary between probabilistic model output and ordinary program logic.

---

## 2. What output parsers do

### Definition

**Output parsers are LangChain components that take a model's raw response and convert it into a more useful representation.**

Depending on the parser, the result can be:

- A plain Python string.
- A Python dictionary parsed from JSON.
- A dictionary following a predefined set of response fields.
- A validated Pydantic model instance.
- Other representations such as lists, CSV data, dates, or XML structures.

The exact output type depends on the parser being used.

### The basic flow

A chat model commonly returns an `AIMessage`, not just a raw Python string. That message can contain:

- `content`: the generated text.
- `usage_metadata`: token usage information, when supplied by the provider.
- `response_metadata`: provider/model-specific metadata.
- Other message-level information.

An output parser processes the relevant model result and returns the value needed by the next step.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart LR
    INPUT["Prompt"] --> MODEL["Chat model"]
    MODEL --> MSG["AIMessage<br/>content + metadata"]
    MSG --> PARSER["Output parser"]
    PARSER --> RESULT["Parsed application value"]
```

### Important distinction: generation vs parsing

An output parser does not necessarily make the model generate a perfect answer.

There are two separate operations:

1. **Generation:** the model produces a response, ideally following the supplied instructions.
2. **Parsing:** LangChain interprets that response and converts it into a Python value.

For example, `JsonOutputParser` can parse valid JSON into a dictionary. If the model returns malformed JSON, parsing can fail. A Pydantic parser adds a further validation step after JSON parsing.

```text
Model generation
    "{"name": "Asha", "age": 24}"
                 │
                 ▼
JSON parsing
    {"name": "Asha", "age": 24}
                 │
                 ▼
Pydantic validation (if using PydanticOutputParser)
    Person(name="Asha", age=24)
```

### Common interface ideas

The traditional output-parser interface revolves around a few methods:

| Method | Purpose |
|---|---|
| `get_format_instructions()` | Returns instructions that can be inserted into a prompt to guide the model's output format. |
| `parse(text)` | Takes generated text and converts it into the parser's output type. |
| `parse_with_prompt(text, prompt)` | An optional method that parses a response with access to the prompt that produced it; useful for parser implementations that need prompt context. |

Not every parser uses every method in exactly the same way. For example, `StrOutputParser` simply extracts text; JSON-oriented parsers provide format instructions and parse JSON.

### The four parsers covered in the lecture

The instructor focuses on these four:

| Parser | Main job | Typical output |
|---|---|---|
| `StrOutputParser` | Extract plain text from a model response | `str` |
| `JsonOutputParser` | Parse JSON generated by the model | `dict` / JSON-compatible Python value |
| `StructuredOutputParser` | Guide the model toward a predefined set of JSON fields and parse the response | `dict` |
| `PydanticOutputParser` | Parse against a Pydantic model and validate the resulting data | Pydantic model instance |

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    RAW["Raw model response"] --> S["StrOutputParser"]
    RAW --> J["JsonOutputParser"]
    RAW --> ST["StructuredOutputParser"]
    RAW --> PY["PydanticOutputParser"]

    S --> SO["Plain string"]
    J --> JO["JSON / Python dictionary"]
    ST --> STO["Dictionary with expected keys"]
    PY --> PYO["Validated Pydantic object"]
```

The parsers solve different problems. They are not four interchangeable ways to do exactly the same thing.

---

## 3. The four parsers covered in this lecture

### A quick mental model

Think of the parsers as progressively adding structure and application-level checks:

```text
AIMessage
   │
   ├── StrOutputParser
   │      └── "Here is the generated text..."
   │
   ├── JsonOutputParser
   │      └── {"name": "Asha", "age": 24}
   │
   ├── StructuredOutputParser
   │      └── {"fact_1": "...", "fact_2": "..."}
   │
   └── PydanticOutputParser
          └── Person(name="Asha", age=24)
              + field/type/constraint validation
```

A useful way to remember the progression:

- `StrOutputParser`: **extract the text**.
- `JsonOutputParser`: **parse JSON**.
- `StructuredOutputParser`: **describe the expected fields**.
- `PydanticOutputParser`: **describe the fields and validate the parsed values**.

---

# Part 2 — String output

> **Sections 4–6.** The first parser is the simplest one. Its value becomes clear when a workflow has multiple LLM calls and the output of one call must become the input to another.

## 4. The problem: model responses are more than text

### What a chat model returns

In earlier videos, we commonly wrote code similar to this:

```python
result = model.invoke("What is the capital of India?")

print(result)
```

The returned object is usually an `AIMessage`. Printing the complete object may show more than the answer itself:

```text
content='New Delhi is the capital of India.'
additional_kwargs={}
response_metadata={...}
usage_metadata={...}
```

The exact metadata depends on the model/provider.

To display only the generated text, we used:

```python
print(result.content)
```

That works perfectly well when we simply want to show the answer to a user.

### Why does this become inconvenient in a pipeline?

Imagine a two-stage application:

1. Ask the LLM to write a detailed report about a topic.
2. Send that report to the LLM again and ask for a five-line summary.

The second prompt needs the **report text**, not the entire `AIMessage` object with metadata.

Without a parser, we manually extract `.content`:

```python
report_result = model.invoke(report_prompt)

# Extract only the generated report text.
report_text = report_result.content

summary_result = model.invoke(
    f"Write a five-line summary of this report:\n{report_text}"
)

print(summary_result.content)
```

This is manageable for one or two calls. But in a larger pipeline, repeatedly extracting `.content` makes the code more repetitive and less composable.

---

## 5. `StrOutputParser`

### What it does

`StrOutputParser` is the simplest output parser in LangChain.

Its job is to extract the text content from a model response and return it as a normal Python string.

In the chat-model case:

```text
AIMessage
    ├── content = "The report on black holes..."
    ├── usage_metadata = {...}
    └── response_metadata = {...}
                │
                ▼
       StrOutputParser
                │
                ▼
"The report on black holes..."
```

The parser is useful when the next step only needs text.

### Basic usage

```python
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

# Create the chat model.
model = ChatOpenAI(model="YOUR_MODEL_NAME")

# Create the parser that extracts the message content.
parser = StrOutputParser()

# Get the model's response as an AIMessage.
message = model.invoke("Explain black holes in simple terms.")

# Convert the AIMessage into a plain string.
text = parser.invoke(message)

print(type(text))  # <class 'str'>
print(text)
```

Notice the two calls:

```python
message = model.invoke("...")
text = parser.invoke(message)
```

The model generates the message. The parser transforms that message into a string.

### What is the difference from `.content`?

| Approach | Result | What you do |
|---|---|---|
| `result.content` | Text content | Manually access the content field |
| `StrOutputParser` | Plain string | Pass the model response through a reusable parser |

For one isolated model call, `.content` is perfectly reasonable. The parser becomes especially useful when it is composed into a chain.

### Import

```python
from langchain_core.output_parsers import StrOutputParser
```

`StrOutputParser` belongs to `langchain-core` in current LangChain Python APIs.

---

## 6. A two-stage LLM workflow without and with a parser

### The use case

Build a small workflow that:

1. Accepts a topic.
2. Generates a detailed report about that topic.
3. Passes the report to the same model.
4. Generates a five-line summary.
5. Returns the final summary.

The instructor uses **black holes** as the example topic.

### Step 1: create two prompt templates

```python
from langchain_core.prompts import PromptTemplate

# First prompt: ask the model to create a detailed report.
report_prompt = PromptTemplate(
    template="Write a detailed report on {topic}.",
    input_variables=["topic"],
)

# Second prompt: ask the model to summarise the supplied report.
summary_prompt = PromptTemplate(
    template="Write a five-line summary of the following text:\n{text}",
    input_variables=["text"],
)
```

The first template has one variable: `topic`.

The second template has one variable: `text`. The second variable will receive the output of the first model call.

### Step 2: execute the workflow manually

```python
# Generate a prompt using the requested topic.
report_input = report_prompt.invoke({"topic": "Black holes"})

# Ask the model to generate the detailed report.
report_message = model.invoke(report_input)

# Extract only the report text from the AIMessage.
report_text = report_message.content

# Insert the report into the second prompt.
summary_input = summary_prompt.invoke({"text": report_text})

# Ask the model to summarise the report.
summary_message = model.invoke(summary_input)

# Print the final summary text.
print(summary_message.content)
```

This works, but look at the manual steps:

```text
Prompt 1
   │
   ▼
Model call 1
   │
   ▼
AIMessage
   │
   ▼
Manually extract .content
   │
   ▼
Prompt 2
   │
   ▼
Model call 2
   │
   ▼
AIMessage
   │
   ▼
Manually extract .content
```

Every model response that needs to become plain text requires another manual extraction.

### Step 3: introduce a string parser

```python
from langchain_core.output_parsers import StrOutputParser

# Create one reusable parser instance.
parser = StrOutputParser()

# Connect the first prompt, model, and parser.
report_chain = report_prompt | model | parser

# The chain now returns a string instead of an AIMessage.
report_text = report_chain.invoke({"topic": "Black holes"})

# Pass the generated string to the second prompt and model.
summary_chain = summary_prompt | model | parser

# Generate the final summary.
summary = summary_chain.invoke({"text": report_text})

print(summary)
```

This is already cleaner. The parser has become a step in the pipeline.

### Step 4: connect both stages into one chain

LangChain's Runnable composition allows us to join the two stages:

```python
from langchain_core.output_parsers import StrOutputParser

# Create a reusable text parser.
parser = StrOutputParser()

# Connect the first prompt -> model -> text parser -> second prompt -> model -> text parser.
chain = (
    report_prompt
    | model
    | parser
    | summary_prompt
    | model
    | parser
)

# Invoke the complete pipeline with the first prompt's input.
summary = chain.invoke({"topic": "Black holes"})

print(summary)
```

### How the chain executes

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart LR
    A["Input<br/>topic = Black holes"] --> P1["Report Prompt"]
    P1 --> M1["Model call 1"]
    M1 --> S1["StrOutputParser<br/>AIMessage → str"]
    S1 --> P2["Summary Prompt<br/>{text} = report"]
    P2 --> M2["Model call 2"]
    M2 --> S2["StrOutputParser<br/>AIMessage → str"]
    S2 --> OUT["Final summary<br/>Python str"]
```

The first parser is particularly important: it converts the first model's `AIMessage` into a string. That string can then be passed into the second prompt.

The second parser converts the final model response into a string for the caller.

### Why does this matter?

Without the parser, the developer has to manually:

- Call the first prompt.
- Call the model.
- Extract `.content`.
- Construct the second prompt.
- Call the model again.
- Extract `.content` again.

With the parser, the complete workflow can be expressed as a pipeline.

**The key benefit is composability:** each component receives the type it expects and produces a type the next component can consume.

### When should you use `StrOutputParser`?

Use it when:

- The next stage needs only the generated text.
- You are building multi-step LLM pipelines.
- You want to display, store, or pass model text to another component.
- You want to avoid manually extracting `.content` after every model call.

It does not create JSON or validate data. It simply converts the model response into text.

---

# Part 3 — JSON output

> **Sections 7–10.** `JsonOutputParser` is useful when the model should return JSON and the application wants to work with a Python dictionary rather than a string.

## 7. `JsonOutputParser`

### What it does

`JsonOutputParser` parses a JSON-formatted model response into a Python object, typically a dictionary when the JSON root is an object.

For example, the model may generate:

```json
{
  "name": "Asha",
  "age": 24,
  "city": "Delhi"
}
```

After parsing, Python can work with it as:

```python
{
    "name": "Asha",
    "age": 24,
    "city": "Delhi",
}
```

You can then access fields normally:

```python
result["name"]
result["age"]
result["city"]
```

### Basic flow

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart LR
    P["Prompt asks for JSON"] --> M["LLM"]
    M --> T["Raw text containing JSON"]
    T --> J["JsonOutputParser.parse()"]
    J --> D["Python dictionary"]
    D --> APP["Application code"]
```

### Basic usage

```python
from langchain_core.output_parsers import JsonOutputParser
from langchain_openai import ChatOpenAI

# Create the model.
model = ChatOpenAI(model="YOUR_MODEL_NAME")

# Create the JSON parser.
parser = JsonOutputParser()

# Ask the model to return a JSON object.
message = model.invoke(
    "Give me the name, age, and city of a fictional person. "
    "Return the result as JSON."
)

# Parse the generated text into a Python value.
result = parser.parse(message.content)

print(result)
print(type(result))

# Access individual fields.
print(result["name"])
print(result["age"])
print(result["city"])
```

This basic example relies on the prompt's wording to request JSON. The more reusable LangChain approach is to include the parser's own format instructions in the prompt.

---

## 8. Supplying format instructions with `partial_variables`

### Why do we need format instructions?

A model may return JSON when asked, but we should not rely only on a vague instruction such as:

> Return JSON.

The model needs to know the exact format expected.

`JsonOutputParser` provides:

```python
parser.get_format_instructions()
```

This returns a string containing formatting instructions that can be added to the prompt.

### Step 1: create the parser

```python
from langchain_core.output_parsers import JsonOutputParser

# Create the parser.
parser = JsonOutputParser()

# Obtain the formatting instructions generated by the parser.
format_instructions = parser.get_format_instructions()

print(format_instructions)
```

The generated instructions tell the model to return a JSON object. The exact wording is implementation-dependent and can change across LangChain versions.

### Step 2: insert the instructions into the prompt

The lecture uses `partial_variables`:

```python
from langchain_core.prompts import PromptTemplate

# Create the prompt template with the parser's instructions pre-filled.
prompt = PromptTemplate(
    template=(
        "Give me the name, age, and city of a fictional person.\n"
        "{format_instructions}"
    ),
    input_variables=[],
    partial_variables={
        "format_instructions": parser.get_format_instructions()
    },
)
```

The key concept is that `format_instructions` is not something the end user must supply every time.

It is already known when the prompt template is created, because the parser can generate it.

### What are partial variables?

A prompt template can contain two categories of variables:

| Variable type | Filled when? | Example |
|---|---|---|
| Normal input variable | At invocation/runtime | `{topic}`, `{question}`, `{text}` |
| Partial variable | Before invocation, when the template is configured | `{format_instructions}` |

The model should receive the format instructions on every call, but the application does not need to ask the user to provide those instructions.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    PARSER["JsonOutputParser"] --> FMT["get_format_instructions()"]
    FMT --> PART["partial_variables<br/>format_instructions"]
    USER["Runtime inputs"] --> INPUT["Prompt input variables"]
    PART --> PROMPT["PromptTemplate"]
    INPUT --> PROMPT
    PROMPT --> FINAL["Complete prompt sent to model"]
```

### Step 3: format the prompt and inspect it

```python
# Format the prompt. No runtime inputs are required in this example.
prompt_value = prompt.invoke({})

# Convert the PromptValue to a string so we can inspect the final prompt.
print(prompt_value.to_string())
```

Conceptually, the final prompt contains:

```text
Give me the name, age, and city of a fictional person.

Return a JSON object.
...
```

The actual formatting instructions are generated by the parser rather than manually hardcoded.

### Step 4: generate and parse

```python
# Send the formatted prompt to the model.
message = model.invoke(prompt_value)

# Convert the model's text response into a Python dictionary.
result = parser.parse(message.content)

print(result)
print(type(result))

# Access the returned fields.
print(result["name"])
```

### Why `partial_variables` is useful

It separates the prompt configuration from the user's runtime input.

The prompt template knows the formatting rules. The user supplies only the information relevant to the current request.

This pattern is reused with other parsers in the lecture.

---

## 9. Parsing manually vs composing a chain

The previous example has separate operations:

```python
prompt_value = prompt.invoke({})
message = model.invoke(prompt_value)
result = parser.parse(message.content)
```

All three operations are valid, but we can compose them into a single chain.

### Chain composition

```python
# Connect the prompt, model, and parser into one pipeline.
chain = prompt | model | parser

# Invoke the chain. The prompt has no runtime variables, so pass an empty dictionary.
result = chain.invoke({})

print(result)
print(type(result))
```

### What happens behind the scenes?

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
sequenceDiagram
    participant APP as Application
    participant PT as PromptTemplate
    participant M as Model
    participant P as JsonOutputParser

    APP->>PT: invoke({})
    PT-->>APP: Formatted prompt
    APP->>M: invoke(prompt)
    M-->>APP: AIMessage
    APP->>P: parse response content
    P-->>APP: Python dictionary
```

The chain hides the manual intermediate calls. LangChain passes each component's output to the next component.

The parser receives the model response and converts it into the final dictionary.

**Important:** in a composed chain, the parser is not merely an object you call at the end. It is itself a Runnable step in the pipeline.

### General chain pattern

```python
chain = prompt | model | parser

result = chain.invoke(inputs)
```

Remember the roles:

- `prompt`: prepares the model input.
- `model`: generates the response.
- `parser`: converts the response to the required output type.

---

## 10. The limitation: JSON is not the same as a schema

This is the most important limitation of `JsonOutputParser` in the lecture.

### What it can do

It can ask the model to produce JSON and parse the result.

For example:

```json
{
  "facts_about_black_holes": [
    "They have extremely strong gravity.",
    "Their event horizon marks the point of no return.",
    "They can form from collapsing massive stars."
  ]
}
```

The result is a dictionary containing a key named `facts_about_black_holes`.

### What if the application expects a different structure?

Suppose the application expects exactly three named fields:

```json
{
  "fact_1": "Black holes have an event horizon.",
  "fact_2": "Their gravity is extremely strong.",
  "fact_3": "They can form from massive stars."
}
```

But the model returns a list under a single key instead.

Both responses are valid JSON, but their structures differ.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    P["Give me 3 facts about black holes"] --> M["LLM"]
    M --> A["Valid JSON shape A<br/>facts: [fact1, fact2, fact3]"]
    M --> B["Valid JSON shape B<br/>fact_1, fact_2, fact_3"]
    A --> J["JsonOutputParser"]
    B --> J
    J --> OUT["Both can parse as JSON"]
    OUT --> ISSUE["Application still needs to know<br/>which structure it received"]
```

The parser can parse both structures. It does not define the application's desired field layout simply by being a JSON parser. It also does not prove that the content is correct; it only parses the JSON representation.

### The key limitation

`JsonOutputParser` does not, by itself, impose a custom schema such as:

- A fixed set of required field names.
- A specific type for every field.
- Numeric constraints.
- Enumerated allowed values.

You can describe the structure in the prompt yourself, but that is still a prompt instruction rather than schema validation.

### JSON vs schema

| Requirement | `JsonOutputParser` |
|---|---|
| Parse valid JSON | Yes |
| Return Python dictionary for a JSON object | Yes |
| Ask the model to return JSON | Yes, through its format instructions |
| Define a fixed set of application-specific keys | Not by itself |
| Validate each field's data type against a custom schema | No |
| Validate numeric ranges or other constraints | No |

If the application needs a predefined structure, use a parser that includes a schema description. If it also needs field-level validation, use Pydantic.

This leads to the next parser: `StructuredOutputParser`.

---

# Part 4 — Schema-based output

> **Sections 11–14.** `StructuredOutputParser` adds a predefined set of response fields. It is useful when the application needs a predictable JSON object shape, but it should not be confused with full data validation.

## 11. `StructuredOutputParser`

### What it does

`StructuredOutputParser` uses a list of response-schema definitions to describe the keys expected in the model's JSON response.

For example, suppose we need three facts about a topic. Instead of accepting any JSON structure, we define three keys:

- `fact_1`
- `fact_2`
- `fact_3`

The parser uses these definitions to generate formatting instructions for the model. It can then parse the response and check for the expected keys.

### Difference from `JsonOutputParser`

| | `JsonOutputParser` | `StructuredOutputParser` |
|---|---|---|
| Main purpose | Parse JSON | Parse JSON with named expected fields |
| Format instructions | Request JSON | Describe the expected field structure |
| Custom field names | Not defined by the parser | Defined through `ResponseSchema` |
| Checks expected keys | No custom expected-key schema | Yes, checks the expected keys |
| Full type/range validation | No | No |
| Output | Python value, commonly dict | Dictionary |

### Important precision

The lecture describes this as schema enforcement. That is a useful mental model for the prompt-building workflow, but it is not equivalent to provider-enforced JSON Schema decoding.

`StructuredOutputParser` gives the model instructions and checks the parsed JSON for expected keys. It does not perform the full type/range validation that Pydantic can perform.

---

## 12. Building a schema with `ResponseSchema`

### The use case

Ask the model to provide three facts about a topic.

We want the result to have this exact set of keys:

```json
{
  "fact_1": "First fact about the topic.",
  "fact_2": "Second fact about the topic.",
  "fact_3": "Third fact about the topic."
}
```

### Step 1: import the parser and response schema

For the course-era package layout:

```python
from langchain.output_parsers import (
    StructuredOutputParser,
    ResponseSchema,
)
```

For current LangChain v1, the compatibility package is `langchain-classic`:

```python
from langchain_classic.output_parsers.structured import (
    StructuredOutputParser,
    ResponseSchema,
)
```

The current reference places `StructuredOutputParser` in `langchain_classic`, not `langchain_core`. See the version note in §22.

### Step 2: define the response schemas

```python
# Define the first expected response field.
fact_1_schema = ResponseSchema(
    name="fact_1",
    description="The first fact about the topic.",
)

# Define the second expected response field.
fact_2_schema = ResponseSchema(
    name="fact_2",
    description="The second fact about the topic.",
)

# Define the third expected response field.
fact_3_schema = ResponseSchema(
    name="fact_3",
    description="The third fact about the topic.",
)
```

Each `ResponseSchema` describes one field.

| Attribute | Meaning |
|---|---|
| `name` | The expected JSON key |
| `description` | A natural-language description of the value |
| `type` | A descriptive type string used in format instructions |

The `type` string is guidance for the model; it is not a Pydantic field validator.

The three schemas are collected into a list:

```python
# Collect all expected fields into one schema list.
response_schemas = [
    fact_1_schema,
    fact_2_schema,
    fact_3_schema,
]
```

### Step 3: create the parser

```python
# Create a parser from the response-field definitions.
parser = StructuredOutputParser.from_response_schemas(response_schemas)
```

The parser now knows which keys the response should contain.

### Step 4: inspect the generated formatting instructions

```python
# Generate instructions describing the required JSON fields.
format_instructions = parser.get_format_instructions()

print(format_instructions)
```

The generated instructions will describe the expected JSON shape, conceptually:

```json
{
  "fact_1": "string",
  "fact_2": "string",
  "fact_3": "string"
}
```

The parser creates these instructions from the response schemas. You do not have to write the whole JSON-format description manually.

---

## 13. Format instructions and parsing

### Step 1: create the prompt

```python
from langchain_core.prompts import PromptTemplate

# Create a prompt that asks for three facts and includes parser-generated instructions.
prompt = PromptTemplate(
    template=(
        "Give three facts about {topic}.\n"
        "{format_instructions}"
    ),
    input_variables=["topic"],
    partial_variables={
        "format_instructions": parser.get_format_instructions()
    },
)
```

There are two kinds of values here:

- `topic` is a runtime input. It changes with each request.
- `format_instructions` is a partial variable. It is generated once from the parser configuration.

### Step 2: invoke the model and parse manually

```python
# Create the complete prompt for the selected topic.
prompt_value = prompt.invoke({"topic": "Black holes"})

# Ask the model to generate the response.
message = model.invoke(prompt_value)

# Parse the generated JSON text and check the expected keys.
result = parser.parse(message.content)

print(result)
print(type(result))

# Access each expected fact.
print(result["fact_1"])
print(result["fact_2"])
print(result["fact_3"])
```

The output is a Python dictionary.

### Step 3: compose the complete chain

```python
# Connect prompt -> model -> structured output parser.
chain = prompt | model | parser

# Invoke the pipeline with the runtime topic.
result = chain.invoke({"topic": "Black holes"})

print(result)
print(result["fact_1"])
```

The parser automatically receives the model's response and parses it.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart LR
    RS["ResponseSchema list<br/>fact_1, fact_2, fact_3"] --> P["StructuredOutputParser"]
    P --> F["get_format_instructions()"]
    F --> PT["PromptTemplate<br/>topic + format instructions"]
    PT --> M["LLM"]
    M --> RAW["JSON text"]
    RAW --> PARSE["parser.parse()"]
    PARSE --> D["Dictionary<br/>fact_1 / fact_2 / fact_3"]
```

### What is happening behind the scenes?

The parser generates formatting instructions from the response schemas. Those instructions are inserted into the prompt and sent to the model.

The model is asked to return the expected field layout. The parser then parses the generated JSON and checks that the expected keys are present.

This is the benefit over a generic JSON parser: the application has a known set of field names to work with.

---

## 14. What it validates — and what it does not

This distinction is important.

### What it checks

`StructuredOutputParser` parses the JSON and checks that the expected keys are present.

For example, if the expected keys are:

```text
fact_1
fact_2
fact_3
```

and the generated JSON contains all three, the parser can return the dictionary.

### What it does not check

It does not perform Pydantic-style validation for:

- Whether `fact_1` is actually a string.
- Whether `age` is an integer.
- Whether a number lies within a range.
- Whether an unexpected extra key should be rejected.
- Whether a field follows a regular expression.
- Whether a value belongs to a strict allowed set.

For example, this JSON is syntactically valid:

```json
{
  "name": "Asha",
  "age": "35 years",
  "city": "Delhi"
}
```

But an application may require `age` to be an integer.

`StructuredOutputParser` does not provide that kind of type enforcement. It primarily checks the expected keys.

### The correct mental model

```text
StructuredOutputParser
    ├── Describes expected keys to the model
    ├── Generates format instructions
    ├── Parses the JSON text
    └── Checks that expected keys are present

It does not:
    ├── Validate each value against a Python type
    ├── Enforce numeric ranges
    └── Apply Pydantic field validators
```

### Why do we need another parser?

Because real applications often need both:

1. A predictable structure.
2. Validation of the values inside that structure.

For example, a user profile API might require:

- `name`: string.
- `age`: integer.
- `age`: greater than 18.
- `city`: string.

This is where `PydanticOutputParser` becomes useful.

---

# Part 5 — Pydantic output

> **Sections 15–18.** The final parser in the lecture uses a Pydantic model as the schema. It can validate the model-generated data after parsing it.

## 15. `PydanticOutputParser`

### What it does

`PydanticOutputParser` uses a Pydantic `BaseModel` to:

1. Describe the expected fields and their types.
2. Generate formatting instructions for the LLM.
3. Parse the model's JSON response.
4. Validate the parsed data using the Pydantic model.
5. Return a Pydantic model instance.

The big benefit is that the validation rules live in normal Python code.

### The flow

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    SCHEMA["Pydantic BaseModel<br/>name: str<br/>age: int, gt=18<br/>city: str"]
    SCHEMA --> PARSER["PydanticOutputParser"]
    PARSER --> FMT["Generated format instructions"]
    FMT --> PROMPT["PromptTemplate"]
    PROMPT --> MODEL["LLM"]
    MODEL --> TEXT["JSON text"]
    TEXT --> JSON["JSON parsing"]
    JSON --> VALIDATE["Pydantic validation"]
    VALIDATE --> OUT["Person object"]
    VALIDATE --> ERROR["Validation error"]
```

### What type does it return?

Unlike `JsonOutputParser` and `StructuredOutputParser`, which typically return Python dictionaries for JSON objects, `PydanticOutputParser` returns an instance of the Pydantic model supplied to it.

Example:

```python
Person(
    name="Asha",
    age=24,
    city="Delhi"
)
```

You can access fields using object attributes:

```python
result.name
result.age
result.city
```

---

## 16. Defining a Pydantic schema

### The use case

Generate details about a fictional person:

- Name.
- Age.
- City.

We will impose this constraint:

> Age must be an integer greater than 18.

### Step 1: install and import Pydantic

```bash
pip install pydantic
```

```python
from pydantic import BaseModel, Field
```

### Step 2: create the Pydantic model

```python
class Person(BaseModel):
    # The person's name must be a string.
    name: str = Field(description="Name of the person")

    # The person's age must be an integer greater than 18.
    age: int = Field(
        gt=18,
        description="Age of the person",
    )

    # The city must be a string.
    city: str = Field(description="City the person belongs to")
```

This class defines the expected structure and the rules that values must satisfy.

### Understanding `Field`

`Field` lets us add information and constraints to a Pydantic field.

| Argument | Purpose | Example |
|---|---|---|
| `description` | Explains what the field represents | `"Age of the person"` |
| `gt` | Must be greater than a value | `gt=18` |
| `ge` | Must be greater than or equal to a value | `ge=18` |
| `lt` | Must be less than a value | `lt=100` |
| `le` | Must be less than or equal to a value | `le=100` |
| `default` | Provides a default value | `default=0` |

In our example:

```python
age: int = Field(gt=18)
```

The two parts have different responsibilities:

- `int` says the value must be an integer (Pydantic's default validation may coerce compatible inputs).
- `gt=18` adds a numerical constraint: the value must be greater than 18.

### Step 3: create a parser

```python
from langchain_core.output_parsers import PydanticOutputParser

# Create a parser that will parse and validate responses using the Person model.
parser = PydanticOutputParser(pydantic_object=Person)
```

The parser receives the Pydantic class as its schema.

### Step 4: generate format instructions

```python
# Generate instructions from the Person schema.
format_instructions = parser.get_format_instructions()

print(format_instructions)
```

The instructions tell the model to return an output conforming to the JSON representation of the Pydantic schema.

This includes the field descriptions and constraints represented in the generated schema instructions.

---

## 17. The complete prompt → model → parser flow

### Step 1: define the prompt template

```python
from langchain_core.prompts import PromptTemplate

# Create a prompt for a fictional person from a specified place.
prompt = PromptTemplate(
    template=(
        "Generate the name, age, and city of a fictional {place} person.\n"
        "{format_instructions}"
    ),
    input_variables=["place"],
    partial_variables={
        "format_instructions": parser.get_format_instructions()
    },
)
```

The runtime variable is `place`. The parser-generated instructions are supplied as a partial variable.

### Step 2: invoke the model and parse manually

```python
# Format the prompt for an Indian fictional person.
prompt_value = prompt.invoke({"place": "Indian"})

# Generate a model response.
message = model.invoke(prompt_value)

# Parse the response content into a validated Person object.
result = parser.parse(message.content)

print(result)

# Access fields using Pydantic object attributes.
print(result.name)
print(result.age)
print(result.city)
```

The returned object is a `Person` instance, not a plain dictionary.

### Step 3: inspect the actual prompt

The lecture prints the fully formatted prompt to show what is sent to the model.

```python
# Inspect the complete prompt, including parser-generated instructions.
print(prompt.invoke({"place": "Indian"}).to_string())
```

Conceptually, it contains:

```text
Generate the name, age, and city of a fictional Indian person.

The output should be formatted as a JSON instance that conforms
to the provided schema.

The schema describes:
- name: string
- age: integer greater than 18
- city: string
```

The actual instructions are longer and are generated by LangChain from the Pydantic model.

### Step 4: compose the chain

```python
# Connect prompt -> model -> Pydantic parser.
chain = prompt | model | parser

# Invoke the complete pipeline.
result = chain.invoke({"place": "Sri Lankan"})

# The result is a validated Pydantic object.
print(result)
print(result.name)
print(result.age)
print(result.city)
```

The complete chain looks like this:

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart LR
    INPUT["place = Sri Lankan"] --> PT["PromptTemplate"]
    PT --> MODEL["LLM"]
    MODEL --> RAW["Generated JSON text"]
    RAW --> PARSER["PydanticOutputParser"]
    PARSER --> VALID["Pydantic validation"]
    VALID --> OBJ["Person object<br/>name / age / city"]
```

The chain handles the handoff between components automatically.

---

## 18. How Pydantic validation changes the result

### Case 1: valid data

Suppose the model returns:

```json
{
  "name": "Kavindu Perera",
  "age": 24,
  "city": "Colombo"
}
```

This satisfies the schema:

- `name` is a string.
- `age` is an integer.
- `age` is greater than 18.
- `city` is a string.

The parser returns:

```python
Person(
    name="Kavindu Perera",
    age=24,
    city="Colombo",
)
```

### Case 2: age is too small

Suppose the model returns:

```json
{
  "name": "Kavindu Perera",
  "age": 16,
  "city": "Colombo"
}
```

The JSON is syntactically valid. But Pydantic rejects it because `16` does not satisfy `gt=18`.

Conceptually:

```text
JSON parsing succeeds
        │
        ▼
Pydantic validation starts
        │
        ▼
age = 16
        │
        ▼
16 > 18 ?  No
        │
        ▼
ValidationError
```

### Case 3: incompatible type

Suppose the model returns:

```json
{
  "name": "Kavindu Perera",
  "age": "twenty four",
  "city": "Colombo"
}
```

Pydantic cannot convert `"twenty four"` into an integer, so validation fails.

**Important nuance:** Pydantic is not automatically strict about every type conversion. In its default mode, it may coerce compatible values such as `"24"` into the integer `24`. When an application requires strict types, configure strict validation explicitly.

### Handling a validation or parsing error

A production application should not assume the model will always return valid data.

```python
from pydantic import ValidationError
from langchain_core.exceptions import OutputParserException

try:
    # Invoke the complete prompt -> model -> parser pipeline.
    result = chain.invoke({"place": "Indian"})

    print(result.name)
    print(result.age)
    print(result.city)

except (ValidationError, OutputParserException) as exc:
    # Handle invalid model output or a parser validation failure.
    print(f"Could not parse a valid Person response: {exc}")
```

Depending on the LangChain/Pydantic versions and where the failure occurs, a parser validation failure may be wrapped as an `OutputParserException`. The application should handle the exception type actually raised by its installed version.

### Very important: validation is not factual verification

Pydantic can validate:

- Data types.
- Required fields.
- Numeric boundaries.
- String constraints.
- Other declared validation rules.

It cannot prove that the generated city or person's identity is factually real.

A response can satisfy every schema rule and still contain made-up information.

```text
Schema-valid output ≠ Factually correct output
```

This distinction is essential when using LLMs to extract data from resumes, financial documents, customer records, or other important sources.

---

# Part 6 — Reference and revision

## 19. Comparing all four parsers

This is the most useful comparison table from the lecture.

| Feature | `StrOutputParser` | `JsonOutputParser` | `StructuredOutputParser` | `PydanticOutputParser` |
|---|---|---|---|---|
| Primary goal | Extract text | Parse JSON | Parse JSON with expected keys | Parse and validate against Pydantic |
| Expected response | Text | JSON | JSON with described fields | JSON matching Pydantic model |
| Output type | `str` | Python JSON value, commonly `dict` | `dict` | Pydantic model instance |
| Format instructions | Not needed | Yes | Yes | Yes |
| Defines expected field names | No | No | Yes | Yes |
| Checks expected keys | Not applicable | No custom key schema | Yes | Yes, through model validation |
| Validates field types | No | No | No | Yes |
| Validates constraints | No | No | No | Yes, if declared |
| Typical use | Text-to-text chain | Simple JSON extraction | Fixed keys, lightweight schema | Application data requiring validation |

### Input and output types at a glance

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    A["AIMessage / model output"] --> S["StrOutputParser"]
    A --> J["JsonOutputParser"]
    A --> ST["StructuredOutputParser"]
    A --> PY["PydanticOutputParser"]

    S --> S1["str"]
    J --> J1["dict / JSON-compatible value"]
    ST --> S2["dict with expected keys"]
    PY --> P1["Pydantic model instance"]
```

---

## 20. How to choose the right parser

### Decision guide

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    START["What should the next step receive?"] --> TEXT{"Just plain text?"}
    TEXT -->|"Yes"| STR["StrOutputParser"]

    TEXT -->|"No"| JSON{"Need JSON data?"}
    JSON -->|"No"| OTHER["Consider another specialised parser"]
    JSON -->|"Yes"| SCHEMA{"Need fixed expected fields?"}

    SCHEMA -->|"No"| JSONP["JsonOutputParser"]
    SCHEMA -->|"Yes"| VALIDATE{"Need value/type/constraint validation?"}

    VALIDATE -->|"No"| STRUCT["StructuredOutputParser"]
    VALIDATE -->|"Yes"| PYD["PydanticOutputParser"]
```

### Practical rules

**Use `StrOutputParser`** when the output is simply text and the next component needs a string.

Example: generate a report and then send that report into a summarisation prompt.

**Use `JsonOutputParser`** when you need a JSON response but do not need a fixed custom schema.

Example: extract a flexible set of key-value insights from a short piece of text.

**Use `StructuredOutputParser`** when the application expects a known set of keys and you want those fields described in the prompt.

Example: always request `fact_1`, `fact_2`, and `fact_3`.

**Use `PydanticOutputParser`** when the application needs a schema plus validation.

Example: extract a person's name, age and city, with age constrained to a valid range.

### A practical recommendation

For a Python backend, Pydantic is often the natural choice when the parsed result will cross an application boundary, such as:

- An API request/response model.
- A database insertion workflow.
- A business-rule evaluation.
- A tool/function argument object.

But the simplest parser that satisfies the requirement is usually preferable. Do not add validation complexity when all you need is a string.

---

## 21. Other parsers worth knowing

The instructor mentions that LangChain has more output parsers than the four covered in detail.

| Parser | Purpose |
|---|---|
| `CommaSeparatedListOutputParser` | Parse comma-separated values into a list |
| `ListOutputParser` | Parse model output into a list |
| `MarkdownListOutputParser` | Parse a Markdown list |
| `NumberedListOutputParser` | Parse numbered list output |
| `XMLOutputParser` | Parse XML-like output |
| `DatetimeOutputParser` | Parse date/time values |
| `EnumOutputParser` | Parse one of a predefined set of enum-like values |
| `OutputFixingParser` | Use another LLM call to repair output when parsing fails |
| `RetryOutputParser` | Retry parsing/generation using prompt context after a parsing problem |

### Output-fixing and retry parsers

The lecture briefly mentions parsers that help recover from malformed output.

The idea is:

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    M["LLM generates response"] --> P["Parser"]
    P --> OK{"Parsing successful?"}
    OK -->|"Yes"| OUT["Return parsed result"]
    OK -->|"No"| FIX["Fix / retry strategy"]
    FIX --> M2["Correction or retry model call"]
    M2 --> P
```

These approaches can be useful, but they may introduce additional model calls, latency and cost. They should be configured deliberately rather than used as a substitute for a good schema and prompt.

---

## 22. What changed in LangChain v1

The lecture's code reflects an older LangChain package layout. The concepts remain useful, but import paths and the recommended approach have evolved.

### Current import paths

For current LangChain v1-style Python code, the four parser imports are generally:

```python
from langchain_core.output_parsers import (
    StrOutputParser,
    JsonOutputParser,
    PydanticOutputParser,
)
```

`StructuredOutputParser` is now in the `langchain_classic` compatibility package:

```python
from langchain_classic.output_parsers.structured import (
    StructuredOutputParser,
    ResponseSchema,
)
```

For an environment that follows the older course layout, you may see:

```python
from langchain.output_parsers import (
    StructuredOutputParser,
    ResponseSchema,
)
```

Do not assume that old import path exists in a fresh LangChain v1 environment.

Install the compatibility package when using `StructuredOutputParser` in the current package layout:

```bash
pip install langchain-classic
```

### What should you use for native structured output?

Modern LangChain supports structured output directly through model/provider capabilities. When a provider supports native structured output, `with_structured_output()` is often preferable to asking the model for JSON and parsing the text manually.

Output parsers remain useful when:

- The model does not support native structured output.
- You need to transform a model response into another type.
- You need additional parsing or validation after generation.
- You are working with existing chains or model integrations that return text.

### Current API summary

| Component | Current package |
|---|---|
| `StrOutputParser` | `langchain_core.output_parsers` |
| `JsonOutputParser` | `langchain_core.output_parsers` |
| `PydanticOutputParser` | `langchain_core.output_parsers` |
| `StructuredOutputParser` | `langchain_classic.output_parsers` |

This is a package-layout/version note, not a change to the underlying concepts taught in the lecture.

---

## 23. Common mistakes and debugging

### Mistake 1: passing the entire `AIMessage` where a string is expected

Incorrect manual flow:

```python
message = model.invoke("Write a report.")

# A downstream text-only step may not expect the entire AIMessage.
next_result = another_component.invoke(message)
```

Better:

```python
message = model.invoke("Write a report.")

# Extract the generated text before passing it to a text-only step.
report_text = message.content
```

Or compose the model with `StrOutputParser`.

### Mistake 2: forgetting to parse JSON

```python
message = model.invoke(prompt)

# This is still a message object, not a dictionary.
print(message.content)
```

Correct:

```python
result = parser.parse(message.content)

# Now access JSON fields as dictionary keys.
print(result["name"])
```

When the parser is part of a chain, the parsing happens automatically.

### Mistake 3: forgetting `format_instructions`

You created a JSON parser but did not include its formatting instructions in the prompt.

The model may still return JSON, but the prompt is not taking advantage of the parser's generated guidance.

Better:

```python
prompt = PromptTemplate(
    template="Return a JSON object.\n{format_instructions}",
    input_variables=[],
    partial_variables={
        "format_instructions": parser.get_format_instructions()
    },
)
```

### Mistake 4: treating valid JSON as validated application data

Valid JSON can still contain:

- Missing fields.
- Unexpected fields.
- Incorrect value types.
- Values outside the allowed range.

Use Pydantic when these rules matter.

### Mistake 5: using dictionary access on a Pydantic result

For `JsonOutputParser` and `StructuredOutputParser`, a JSON object is generally returned as a dictionary:

```python
result["name"]
```

For `PydanticOutputParser`, the result is a model instance:

```python
result.name
```

If dictionary output is needed, convert it explicitly.

With Pydantic v2:

```python
# Convert the Pydantic model instance to a Python dictionary.
result_dict = result.model_dump()

# Convert it to a JSON string.
result_json = result.model_dump_json()
```

### Mistake 6: assuming a parser can make the model's content true

A parser checks format and, depending on its type, schema constraints. It does not establish that the model's claims are correct.

For example, this is perfectly possible:

```python
Person(
    name="Invented Person",
    age=28,
    city="Delhi",
)
```

It may satisfy the schema even if the person is fictional or the source never contained that information.

### Mistake 7: assuming every parser returns the same type

Always check the parser's output type before writing downstream code.

```python
print(type(result))
```

A string, dictionary and Pydantic instance need different access patterns.

---

## 24. How this connects to RepoLens and Threadline

These examples show where output parsers fit into real backend applications.

### RepoLens: repository Q&A

RepoLens returns answers with citations to source files. A model response may contain:

- Answer text.
- Source paths.
- Relevant line ranges.
- Evidence snippets.

A structured response model can make it easier to separate those pieces:

```python
from pydantic import BaseModel, Field


class SourceCitation(BaseModel):
    # Path to the repository file.
    file_path: str

    # First cited line.
    start_line: int = Field(ge=1)

    # Last cited line.
    end_line: int = Field(ge=1)

    # Relevant source excerpt.
    excerpt: str


class RepositoryAnswer(BaseModel):
    # The response shown to the user.
    answer: str

    # Sources that support the answer.
    citations: list[SourceCitation]
```

A Pydantic-based parser can turn a model-generated JSON response into a validated object.

However, the application must still verify that the cited files and line ranges actually exist in the repository. Pydantic can validate the shape, not the truth of the citation.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart LR
    Q["User question"] --> RET["Retrieve repository evidence"]
    RET --> PROMPT["Prompt + evidence"]
    PROMPT --> LLM["LLM"]
    LLM --> PARSER["Pydantic parser"]
    PARSER --> OBJ["RepositoryAnswer"]
    OBJ --> VERIFY["Verify file paths and line ranges"]
    VERIFY --> UI["Answer with citations"]
```

### Threadline: conversation response

Threadline can use structured values internally for tasks such as:

- A response plus token-usage information.
- A summary with a checkpoint.
- A classification or routing decision.
- A structured error or refusal state.

A simple Pydantic response model could look like:

```python
from pydantic import BaseModel, Field


class ConversationSummary(BaseModel):
    # Condensed representation of the conversation.
    summary: str

    # The message through which the summary is valid.
    through_message_id: int = Field(ge=1)

    # Number of tokens in the summary, when calculated.
    token_count: int = Field(ge=0)
```

The important design idea is to keep model-generated content separate from application-owned metadata.

For example, the model may generate the summary text, while the backend itself should determine the authoritative checkpoint ID and token count. Do not blindly trust an LLM to supply values that the application can calculate or already knows.

---

## 25. Revision cheat sheet

### The four parsers in one table

| Parser | Remember it as | Output |
|---|---|---|
| `StrOutputParser` | Extract only the generated text | `str` |
| `JsonOutputParser` | Convert JSON text into a Python value | `dict` for a JSON object |
| `StructuredOutputParser` | Parse JSON with expected named keys | `dict` |
| `PydanticOutputParser` | Parse JSON into a validated model | Pydantic object |

### Common code pattern

```python
# Create the parser.
parser = ...

# Add parser-generated instructions to the prompt when required.
prompt = PromptTemplate(
    template="Your task...\n{format_instructions}",
    input_variables=[...],
    partial_variables={
        "format_instructions": parser.get_format_instructions()
    },
)

# Compose the pipeline.
chain = prompt | model | parser

# Invoke the pipeline.
result = chain.invoke({...})
```

`StrOutputParser` does not need format instructions. The JSON/schema/Pydantic parsers use them to guide the model.

### Key methods

| Method | Meaning |
|---|---|
| `model.invoke(...)` | Get the model response |
| `result.content` | Extract text from a chat-model message |
| `parser.parse(text)` | Parse text manually |
| `parser.invoke(message)` | Run the parser as a Runnable |
| `parser.get_format_instructions()` | Get parser-generated prompt instructions |
| `prompt \| model \| parser` | Compose all three steps into one chain |
| `chain.invoke(inputs)` | Execute the complete pipeline |

### The most important distinctions

1. **JSON parsing is not schema validation.** Valid JSON can still have the wrong structure or wrong values.
2. **A field schema is not necessarily a validation engine.** `StructuredOutputParser` checks expected keys; Pydantic validates declared fields and constraints.
3. **A parser is a pipeline component.** It makes downstream composition cleaner.
4. **Use the correct access syntax.** Dictionaries use `result["key"]`; Pydantic instances use `result.key`.
5. **Schema validity does not guarantee factual accuracy.** Verify important extracted claims against the source.

### One-line memory aid

```text
String → StrOutputParser
JSON → JsonOutputParser
Expected keys → StructuredOutputParser
Expected keys + validation → PydanticOutputParser
```

---

## 26. Self-quiz

Try answering these without looking at the notes.

### Conceptual questions

1. What problem do output parsers solve in LangChain?
2. What does a chat model usually return when you call `invoke()`?
3. What is the main job of `StrOutputParser`?
4. Why is `StrOutputParser` useful in a multi-stage pipeline?
5. What is the difference between `JsonOutputParser` and `StructuredOutputParser`?
6. What does `get_format_instructions()` return?
7. Why is `format_instructions` commonly passed through `partial_variables`?
8. What does `ResponseSchema` describe?
9. Does `StructuredOutputParser` validate that an age is an integer greater than 18?
10. What additional capability does `PydanticOutputParser` provide?
11. What type of object does `PydanticOutputParser` return?
12. Does Pydantic validation prove that model-generated facts are true?
13. Why can the same parser chain work with different model providers?
14. What is the benefit of composing `prompt | model | parser`?
15. Why might a parser fail even when the model's response looks reasonable to a human?

### Practical questions

16. You want to generate a detailed report and pass it to another prompt as plain text. Which parser should you use?
17. You want a Python dictionary from a model response, but do not care about fixed key names. Which parser is suitable?
18. Your response must contain exactly `fact_1`, `fact_2`, and `fact_3`, but no complex validation is required. Which parser from this lecture fits?
19. Your API expects an integer age greater than 18. Which parser should you use?
20. What is the difference between `result["age"]` and `result.age`?
21. What is the purpose of `partial_variables` in a prompt template?
22. In a chain, what value does the parser receive from the model?
23. If the model returns `"24"` for an integer field, will Pydantic always reject it?
24. What should the backend do before trusting an LLM-generated repository citation?

<details>
<summary><strong>Show answers</strong></summary>

1. They convert raw model responses into values that application code can use.
2. Usually an `AIMessage` containing text and possibly metadata.
3. It extracts the message's text content as a plain string.
4. It turns the model response into the exact string input expected by the next prompt.
5. `JsonOutputParser` parses JSON; `StructuredOutputParser` also describes and checks a set of expected keys.
6. A string containing instructions that tell the model how to format its response.
7. The instructions are known when the template is configured; users should not have to provide them each time.
8. The name, description and type description of an expected response field.
9. No. It does not perform Pydantic-style value/type/range validation.
10. It validates parsed data against a Pydantic model.
11. An instance of the supplied Pydantic model.
12. No. It checks data structure and constraints, not truth.
13. Because the prompt, model and parser can be composed behind LangChain's common Runnable interface, subject to provider/model compatibility.
14. It passes each component's output to the next without manual intermediate handling.
15. The JSON may be malformed, expected keys may be missing, or values may violate the declared schema.
16. `StrOutputParser`.
17. `JsonOutputParser`.
18. `StructuredOutputParser`.
19. `PydanticOutputParser`.
20. The first is dictionary-key access; the second is attribute access on an object.
21. It pre-fills known template variables before runtime invocation.
22. The model's generated response, commonly an `AIMessage` for a chat model.
23. Not necessarily. Pydantic's default validation can coerce compatible string values to integers; strict mode is needed when coercion is not acceptable.
24. Verify that the file exists and the cited lines actually support the answer.

</details>

---

## Further reading

These references are useful for checking current APIs and package locations:

- [LangChain Python — Output parser reference](https://reference.langchain.com/python/langchain-core/output_parsers)
- [LangChain Python — `StrOutputParser`](https://reference.langchain.com/python/langchain-core/output_parsers/string/StrOutputParser)
- [LangChain Python — `JsonOutputParser`](https://reference.langchain.com/python/langchain-core/output_parsers/json/JsonOutputParser)
- [LangChain Python — `PydanticOutputParser`](https://reference.langchain.com/python/langchain-core/output_parsers/pydantic/PydanticOutputParser)
- [LangChain Python — `StructuredOutputParser` (`langchain-classic`)](https://reference.langchain.com/python/langchain-classic/output_parsers/structured/StructuredOutputParser)
- [Pydantic documentation](https://docs.pydantic.dev/latest/)

---

## Final takeaway

Output parsers sit between model generation and application logic. They turn a model response into the representation the next step expects.

- Use `StrOutputParser` for plain text.
- Use `JsonOutputParser` for JSON parsing.
- Use `StructuredOutputParser` when you need a named set of expected keys.
- Use `PydanticOutputParser` when you need a Pydantic schema and validation.

The broader engineering lesson is that **LLM output should be treated as external, untrusted input**. Parse it, validate it, and verify important claims before allowing it to affect databases, APIs, tools, or business decisions.
