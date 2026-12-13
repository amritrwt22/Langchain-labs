# LangChain Structured Output

> Detailed study notes on `with_structured_output()`, `TypedDict`, Pydantic, JSON Schema, and choosing the right schema for an LLM application.
>
> **Source:** CampusX LangChain playlist — Structured Output lecture (approximately 1:08:08). These notes follow the lecture's sequence and examples, with clearly marked technical clarifications for modern Python, Pydantic v2, and current LangChain APIs.

---

## Contents

**[Part 1 — Foundations](#part-1--foundations)**

1. [The big picture: from text to structured data](#1-the-big-picture-from-text-to-structured-data)
2. [Unstructured output vs structured output](#2-unstructured-output-vs-structured-output)
3. [Why structured output matters](#3-why-structured-output-matters)

**[Part 2 — LangChain's structured-output workflow](#part-2--langchains-structured-output-workflow)**

4. [Two ways to obtain structured output](#4-two-ways-to-obtain-structured-output)
5. [`with_structured_output()`](#5-with_structured_output)
6. [What happens behind the scenes](#6-what-happens-behind-the-scenes)

**[Part 3 — TypedDict](#part-3--typeddict)**

7. [What is `TypedDict`?](#7-what-is-typeddict)
8. [Using `TypedDict` with `with_structured_output()`](#8-using-typeddict-with-with_structured_output)
9. [Descriptions, `Literal`, and optional keys](#9-descriptions-literal-and-optional-keys)
10. [The limitation of `TypedDict`](#10-the-limitation-of-typeddict)

**[Part 4 — Pydantic](#part-4--pydantic)**

11. [What is Pydantic?](#11-what-is-pydantic)
12. [Pydantic `BaseModel`: the basic idea](#12-pydantic-basemodel-the-basic-idea)
13. [Defaults, nullable fields, and optional fields](#13-defaults-nullable-fields-and-optional-fields)
14. [Type coercion and strict validation](#14-type-coercion-and-strict-validation)
15. [Built-in types: `EmailStr`](#15-built-in-types-emailstr)
16. [Field constraints and descriptions](#16-field-constraints-and-descriptions)
17. [Converting Pydantic objects to dictionaries and JSON](#17-converting-pydantic-objects-to-dictionaries-and-json)
18. [Using a Pydantic schema with LangChain](#18-using-a-pydantic-schema-with-langchain)

**[Part 5 — JSON Schema](#part-5--json-schema)**

19. [What is JSON Schema?](#19-what-is-json-schema)
20. [The important JSON Schema fields](#20-the-important-json-schema-fields)
21. [Representing the review-analysis schema](#21-representing-the-review-analysis-schema)
22. [Using JSON Schema with LangChain](#22-using-json-schema-with-langchain)

**[Part 6 — Choosing a schema and a generation method](#part-6--choosing-a-schema-and-a-generation-method)**

23. [TypedDict vs Pydantic vs JSON Schema](#23-typeddict-vs-pydantic-vs-json-schema)
24. [The `method` parameter: JSON mode vs function calling](#24-the-method-parameter-json-mode-vs-function-calling)
25. [Model capability and the TinyLlama example](#25-model-capability-and-the-tinyllama-example)

**[Part 7 — Engineering reference](#part-7--engineering-reference)**

26. [A production-minded extraction pipeline](#26-a-production-minded-extraction-pipeline)
27. [Common mistakes and debugging](#27-common-mistakes-and-debugging)
28. [Quick reference](#28-quick-reference)
29. [Self-quiz and answers](#29-self-quiz-and-answers)
30. [How this connects to RepoLens and Threadline](#30-how-this-connects-to-repolens-and-threadline)
31. [References and version notes](#31-references-and-version-notes)

---

## Video timeline

| Timestamp | Topic |
|---|---|
| 1:14 | Recap: prompts were the input; this lecture focuses on model output |
| 2:07 | What structured output means |
| 5:24 | Why we need it: data extraction, APIs, agents |
| 11:38 | Two ways to get structured output |
| 14:00 | `with_structured_output()` |
| 15:28 | `TypedDict` fundamentals |
| 20:23 | Product-review extraction with `TypedDict` |
| 26:29 | Adding annotations and descriptions |
| 28:45 | Lists, optional fields, and `Literal` values |
| 35:56 | What Pydantic is |
| 38:09 | `BaseModel` and basic validation |
| 41:15 | Default values |
| 42:09 | Optional / nullable fields |
| 43:57 | Type coercion |
| 45:00 | Email validation with `EmailStr` |
| 46:13 | `Field`: constraints, defaults, descriptions, regex patterns |
| 49:22 | Pydantic object → dictionary / JSON |
| 51:22 | Using Pydantic with `with_structured_output()` |
| 56:37 | Why JSON Schema is useful across programming languages |
| 57:11 | JSON Schema structure: title, description, type, properties, required |
| 1:02:48 | When to use TypedDict, Pydantic, or JSON Schema |
| 1:04:55 | `method`: JSON mode vs function calling |
| 1:06:35 | Models without structured-output support; TinyLlama example |
| 1:07:48 | Conclusion and transition to output parsers |

---

# Part 1 — Foundations

> **Sections 1–3.** Understand the problem first: an LLM naturally produces language, but applications often need predictable data they can process.

## 1. The big picture: from text to structured data

### What we already know

In the previous lecture, the focus was on **prompts**: the input sent to an LLM. A prompt contains the question, instruction, or context that guides the model's response.

This lecture moves to the other side of the interaction: **what the model returns**.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart LR
    U["Application / user"] -->|"Prompt"| LLM["Language model"]
    LLM -->|"Generated response"| APP["Application processes response"]
```

A normal LLM call often gives us a natural-language response. That is excellent for communicating with a human, but inconvenient when another part of our program needs to consume the result.

For example, consider this request:

```text
Extract the product-review sentiment and give me a short summary.
```

The model might answer:

```text
The review is mostly positive. The reviewer likes the battery life and display,
but thinks the phone is slightly expensive.
```

A person can understand this easily. A program, however, cannot safely assume that every response will use the same wording or sentence order.

The next response might be:

```text
Overall, the customer seems happy with the phone. The main complaints concern price.
```

Both responses may communicate the same meaning, but they do not follow a consistent machine-readable layout.

### The central idea

**Structured output** means asking the model to return its response in a predefined data format, such as:

- A JSON object with known keys.
- A Python dictionary with known fields.
- A Pydantic model instance that has passed validation.

The goal is not merely to make the response *look* organised. The goal is to make the result predictable enough for application code to inspect and process.

> **Mental model:** a normal LLM response is written primarily for a human reader; structured output gives the application a predictable data contract to work with.

---

## 2. Unstructured output vs structured output

### 2.1 Unstructured output

Suppose we ask:

```text
What is the capital of India?
```

The model may return:

```text
New Delhi is the capital of India.
```

This response is text. There is no explicit field called `answer`, no declared data type, and no formal contract that our code can depend on.

That is what the lecture calls **unstructured output**.

It does not mean the response is meaningless or badly written. It simply means that the response is not represented in a fixed data structure.

### 2.2 Structured output

Now consider a travel-planning request:

```text
Create a one-day travel itinerary for Paris.
```

A natural-language answer might look like this:

```text
Morning: Visit the Eiffel Tower.
Afternoon: Explore the Louvre Museum.
Evening: Have dinner near the Seine.
```

The same information can be represented as JSON:

```json
{
  "itinerary": [
    {
      "time": "morning",
      "activity": "Visit the Eiffel Tower"
    },
    {
      "time": "afternoon",
      "activity": "Explore the Louvre Museum"
    },
    {
      "time": "evening",
      "activity": "Have dinner near the Seine"
    }
  ]
}
```

Notice the difference:

- There is a predictable top-level key: `itinerary`.
- The itinerary is an array, so the program can iterate over it.
- Every item is an object with the same fields: `time` and `activity`.
- The application can read a particular value without trying to interpret a sentence.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    Q["User asks for a Paris itinerary"] --> M["LLM"]
    M --> U["Unstructured text"]
    M --> S["Structured JSON"]
    U --> H["Easy for a human to read"]
    S --> P["Easy for code to parse and process"]
```

### 2.3 Definition

In LangChain, structured output refers to the practice of having language models return responses in a **well-defined data format**.

That makes model output easier to:

- Parse.
- Validate.
- Store.
- Pass to another function.
- Send to an API or another system.

### 2.4 Why JSON is commonly used

JSON is widely supported across programming languages and systems. Python, JavaScript, Java, Go, and many other languages can read and write JSON.

That makes it a convenient exchange format between components that may not share the same programming language.

However, structured output is not limited to JSON text. LangChain can parse a response into a Python dictionary or a Pydantic object, depending on the schema supplied.

---

## 3. Why structured output matters

The lecture explains three important use cases: data extraction, API development, and agents.

### 3.1 Use case 1 — Data extraction

Imagine building a job portal where candidates upload their resumes.

The resume may contain information such as:

- Candidate name.
- Current or previous company.
- Class 10 marks.
- Class 12 marks.
- College or university marks.

The application wants to save these details in a database. It does not want to store only a paragraph written by the LLM.

A useful pipeline would be:

1. The candidate uploads a resume.
2. The application extracts text from the document.
3. The application sends that text to the LLM.
4. The LLM returns the requested fields in a structured format.
5. The backend reads the fields and inserts the values into the database.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    R["Resume uploaded"] --> E["Extract text from resume"]
    E --> L["Send text to LLM"]
    L --> J["Structured candidate data"]
    J --> V["Validate and normalise fields"]
    V --> DB[("Candidates database")]
```

Example output:

```json
{
  "candidate_name": "Aarav Sharma",
  "last_company": "Example Technologies",
  "class_10_percentage": 92.4,
  "class_12_percentage": 89.2,
  "college_cgpa": 8.6
}
```

The example values are illustrative. The important point is the **data-extraction pattern**: unstructured document text becomes fields that application code can handle.

### 3.2 Use case 2 — Building APIs from unstructured text

Consider a product-review platform. A customer review may be several paragraphs long and discuss multiple aspects of a product.

For example, a phone review could mention:

- Battery life.
- Display quality.
- Processor performance.
- Charging speed.
- Price.

The application can ask the LLM to extract:

- Topics discussed in the review.
- Pros.
- Cons.
- Overall sentiment.
- A short summary.

The result can be returned from a backend API built with Flask or FastAPI.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart LR
    REV["Long customer review"] --> LLM["LLM extracts review details"]
    LLM --> OBJ["Structured review object"]
    OBJ --> API["Flask / FastAPI endpoint"]
    API --> CLIENT["Web app / mobile app / other service"]
```

A client consuming the API can read fields such as `sentiment`, `pros`, and `cons`, rather than trying to interpret a paragraph.

### 3.3 Use case 3 — Building agents and using tools

This is especially important because an agent can do more than respond with text: it can select and use tools to perform work.

For example, imagine a maths agent with a calculator tool.

The user asks:

```text
Find the square root of 2.
```

The calculator does not need the complete natural-language sentence. It needs a numeric input such as:

```json
{
  "operation": "square_root",
  "number": 2
}
```

The agent can extract the relevant information and pass the arguments to the calculator tool.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
sequenceDiagram
    participant U as User
    participant A as Agent / LLM
    participant T as Calculator tool
    U->>A: Find the square root of 2
    Note over A: Identify operation and number
    A-->>A: Structured arguments: operation=square_root, number=2
    A->>T: Execute calculator(square_root, 2)
    T-->>A: 1.4142...
    A-->>U: The square root of 2 is approximately 1.4142
```

The model's structured result gives the application or agent the arguments needed to invoke the tool.

**Important distinction:** structured output by itself does not execute a database query, call an API, or run a calculator. It provides structured data. The surrounding application or agent orchestration decides what to do with that data. Tool calling can combine model-generated arguments with a tool-execution step.

### 3.4 The big picture

Before structured output, the common interaction was:

```text
Human  <---- natural-language messages ---->  LLM
```

Structured output makes it easier to add machine-to-machine processing:

```text
LLM  ---- structured data ---->  application code  ---->  database / API / tool
```

This is why structured output is a foundational concept for extraction pipelines, workflow automation, and agents.

---

# Part 2 — LangChain's structured-output workflow

> **Sections 4–6.** LangChain provides a convenient method for models that can produce structured responses, and output parsers for a different class of models.

## 4. Two ways to obtain structured output

The lecture divides models into two broad categories.

### Category A — Models that support structured output

Some model/provider APIs support mechanisms that guide the model to return a response matching a schema.

For example, a provider may support:

- JSON-schema-constrained output.
- Tool/function calling, where the model returns arguments matching a defined schema.

LangChain exposes a convenient model method called:

```python
with_structured_output()
```

The method accepts a schema describing the shape of the response.

### Category B — Models without a suitable structured-output capability

Some models do not support the provider-level mechanism needed by a particular structured-output method.

For these cases, LangChain also has **output parsers**. An output parser processes the model's normal response and attempts to convert it into a structured representation.

The next lecture in the playlist covers output parsers in more detail.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    M["Choose a chat model"] --> C{"Can this model / integration use a structured-output method?"}
    C -->|"Yes"| W["with_structured_output(schema)"]
    C -->|"No suitable native or tool method"| P["Prompt + output parser"]
    W --> S["Parsed structured result"]
    P --> S
```

> **Precision:** support is not just a property of a model's marketing label. It depends on the actual model, provider API, LangChain integration package, and the structured-output method being requested. A model may support one method but not another.

---

## 5. `with_structured_output()`

### 5.1 The basic change to the normal flow

A normal call might look like this:

```python
result = model.invoke(review_text)
print(result.content)
```

The result is normally an `AIMessage`, and its `.content` contains the generated text.

With structured output, we first create a wrapped model by supplying a schema:

```python
structured_model = model.with_structured_output(ReviewSchema)
```

Then we invoke the wrapped model:

```python
result = structured_model.invoke(review_text)
```

The returned object is already parsed according to the supplied schema (the exact Python type depends on the schema type).

### 5.2 The complete flow

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    A["Create chat model"] --> B["Define output schema"]
    A --> C["model.with_structured_output(schema)"]
    B --> C
    C --> D["Structured model wrapper"]
    D --> E["structured_model.invoke(input)"]
    E --> F["Provider generates structured response"]
    F --> G["LangChain parses response"]
    G --> H["Dictionary or Pydantic object"]
```

The main difference from an ordinary model call is that the application gives LangChain a **schema before invoking the model**.

### 5.3 The three schema styles taught in this lecture

The lecture demonstrates three ways to define the expected structure:

| Schema style | What you define | Typical result from LangChain |
|---|---|---|
| `TypedDict` | A Python dictionary shape with type hints | Python `dict` |
| Pydantic `BaseModel` | A Python data model with validation rules | Pydantic model instance |
| JSON Schema | A language-independent schema dictionary | Python `dict` |

All three can describe a similar response. They differ in how they are written, where they are useful, and what validation happens after generation.

---

## 6. What happens behind the scenes

The lecture points out that the model can return keys such as `summary` and `sentiment` even though the application may not have written those exact instructions in the visible user prompt.

Why?

When the application calls:

```python
structured_model = model.with_structured_output(ReviewSchema)
```

LangChain and the provider integration use the schema to configure the model request. Depending on the provider and method, this can involve:

- Converting the schema into a provider-compatible representation.
- Sending schema information through a structured-output or tool-calling API feature.
- Receiving a structured response or tool-call arguments.
- Parsing the response into the requested Python result type.

A simplified conceptual instruction might be:

```text
You are an assistant that extracts structured insights from product reviews.

Return:
- summary: a brief overview of the main points
- sentiment: the overall tone of the review

Follow the supplied output schema.
```

This is a mental model, **not a promise that LangChain sends this exact system prompt**. The actual mechanism and request payload depend on the integration and method.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
sequenceDiagram
    participant App as Application
    participant LC as LangChain wrapper
    participant Provider as Model provider
    App->>LC: with_structured_output(schema)
    Note over LC: Prepare provider-specific schema / method
    App->>LC: invoke(review_text)
    LC->>Provider: Request + schema instructions
    Provider-->>LC: Structured response / tool arguments
    Note over LC: Parse; validate if schema type supports it
    LC-->>App: dict or Pydantic instance
```

### What the schema contributes

A schema does more than list field names. It can communicate:

- Field names.
- Expected types.
- Which fields are required.
- Allowed values, such as `positive` or `negative`.
- Field descriptions that explain what should be extracted.
- Constraints, when supported by the schema and provider method.

This helps the model produce a more predictable response.

### Important limitation

A response can have the correct structure and still contain incorrect information.

For example, this JSON may perfectly match the schema:

```json
{
  "summary": "The phone has excellent battery life.",
  "sentiment": "positive"
}
```

But the original review may actually have criticised the battery. Structural correctness is not factual correctness.

For production systems, treat schema adherence and factual correctness as separate concerns. Validate the structure, and also consider evidence checks, business rules, confidence handling, or human review where mistakes are costly.

---

# Part 3 — TypedDict

> **Sections 7–10.** `TypedDict` describes the expected shape of a dictionary. It improves type hints and communicates a contract, but it does not validate dictionary values at runtime.

## 7. What is `TypedDict`?

### 7.1 The problem with creating dictionaries freely

In normal Python, we can create a dictionary directly:

```python
person = {
    "name": "Nitesh",
    "age": 24,
}
```

Python does not automatically enforce that:

- `name` must always be a string.
- `age` must always be an integer.
- Every developer using the dictionary follows the same key names.

In a shared codebase, one programmer may assume `age` is an integer while another may accidentally pass it as a string.

### 7.2 Define the dictionary's shape first

`TypedDict` lets us describe the expected keys and value types of a dictionary.

```python
from typing import TypedDict


class Person(TypedDict):
    name: str
    age: int
```

This declaration says:

- The dictionary is expected to contain a `name` key with a string value.
- The dictionary is expected to contain an `age` key with an integer value.

We can then annotate a dictionary using this type:

```python
new_person: Person = {
    "name": "Nitesh",
    "age": 24,
}
```

An editor or static type checker can now provide useful hints when a developer accesses or constructs a `Person` dictionary.

### 7.3 What happens if we provide the wrong type?

For example:

```python
new_person: Person = {
    "name": "Nitesh",
    "age": "24",  # Incorrect according to the declared type
}
```

A static type checker such as Pyright or mypy should report a type error. An editor may also display a warning.

However, Python will still execute this code at runtime unless some separate validation system checks it.

> **Very important:** `TypedDict` is primarily a static typing feature. A `TypedDict` instance is an ordinary Python dictionary at runtime. `TypedDict` does not automatically reject incorrect values when the program runs.

### 7.4 How to read the declaration

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    T["class Person(TypedDict)"] --> N["name: str"]
    T --> A["age: int"]
    N --> D1["Dictionary key: name<br/>Expected value: string"]
    A --> D2["Dictionary key: age<br/>Expected value: integer"]
    D1 --> O["Ordinary Python dict at runtime"]
    D2 --> O
```

---

## 8. Using `TypedDict` with `with_structured_output()`

The lecture uses a product-review extraction task.

### 8.1 Problem statement

We have a phone review. We want the model to return a dictionary containing:

- `summary`: a short summary of the review.
- `sentiment`: the overall sentiment, such as positive, negative, or neutral.

Instead of receiving a paragraph and trying to extract the values manually, we define the expected structure.

### 8.2 Define the schema

```python
from typing import TypedDict


class Review(TypedDict):
    summary: str
    sentiment: str
```

This defines the shape of the dictionary that we expect.

### 8.3 Pass the schema to the model

```python
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from typing import TypedDict

load_dotenv()

model = ChatOpenAI(model="YOUR_SUPPORTED_MODEL")


class Review(TypedDict):
    summary: str
    sentiment: str


structured_model = model.with_structured_output(Review)

review_text = """
The phone has a bright display and excellent battery life. The camera is good,
but the device is expensive and takes a long time to charge.
"""

result = structured_model.invoke(review_text)

print(result)
print(result["summary"])
print(result["sentiment"])
```

The model is instructed to return data matching the `Review` schema. With a compatible integration and method, the result is a Python dictionary.

Illustrative output:

```python
{
    "summary": "The phone has a bright display and good battery life, but it is expensive and charges slowly.",
    "sentiment": "mixed"
}
```

The output is illustrative; actual wording and sentiment classification depend on the review and model.

### 8.4 Why this is useful

We can now access fields systematically:

```python
summary = result["summary"]
sentiment = result["sentiment"]

print(summary)
print(sentiment)
```

We no longer need to search a paragraph for a phrase like "mostly positive" or "mixed feelings".

### 8.5 The three-step mental model

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    A["Define TypedDict schema"] --> B["model.with_structured_output(Review)"]
    B --> C["Invoke wrapped model with review text"]
    C --> D["Receive a Python dictionary"]
    D --> E["Access result['summary']"]
    D --> F["Access result['sentiment']"]
```

---

## 9. Descriptions, `Literal`, and optional keys

The lecture progressively makes the review schema more expressive.

### 9.1 Add field descriptions with `Annotated`

Sometimes a field name is not enough to explain the information we want.

For example, `summary` is a broad word. We can describe exactly what kind of summary we expect.

Python's `Annotated` allows metadata to be attached to a type. LangChain can use supported annotation metadata as a field description when converting the schema for a model provider.

```python
from typing import Annotated, TypedDict


class Review(TypedDict):
    summary: Annotated[
        str,
        "A brief summary of the main points in the product review.",
    ]
    sentiment: Annotated[
        str,
        "The overall sentiment expressed by the reviewer.",
    ]
```

Conceptually, the model receives more than the instruction "produce a string". It also receives the purpose of that string.

**Note:** exact annotation syntax and metadata handling can vary by LangChain version. Current LangChain examples commonly use `typing_extensions.Annotated` and may include the ellipsis marker for required fields:

```python
from typing_extensions import Annotated, TypedDict


class Review(TypedDict):
    summary: Annotated[
        str,
        ...,
        "A brief summary of the main points in the review.",
    ]
```

Use the syntax supported by the versions installed in your project.

### 9.2 Use `Literal` for a restricted set of values

Suppose sentiment must be exactly one of:

- `positive`
- `negative`
- `neutral`

A normal `str` annotation permits any string from the perspective of Python's type system. `Literal` communicates a closed set of allowed values.

```python
from typing import Literal, TypedDict


class Review(TypedDict):
    summary: str
    sentiment: Literal["positive", "negative", "neutral"]
```

For the shorter labels used in the lecture's example, we could define:

```python
sentiment: Literal["pos", "neg"]
```

This is useful when the downstream system expects a controlled vocabulary, such as database enum values or API categories.

> `Literal` describes the intended allowed values. With `TypedDict`, it still does not perform Python runtime validation of the resulting dictionary. The provider may use the generated schema to constrain generation, but do not confuse that with local runtime validation.

### 9.3 Represent multiple themes, pros, and cons

A review can mention several themes. Therefore, the field should be a list of strings rather than one string.

```python
from typing import Annotated, Literal, NotRequired, TypedDict


class Review(TypedDict):
    key_themes: Annotated[
        list[str],
        "Important product topics discussed in the review.",
    ]
    summary: Annotated[
        str,
        "A concise summary of the review.",
    ]
    sentiment: Annotated[
        Literal["pos", "neg"],
        "Overall sentiment: pos for positive or neg for negative.",
    ]
    pros: NotRequired[list[str]]
    cons: NotRequired[list[str]]
```

A result could look like:

```python
{
    "key_themes": [
        "battery",
        "processor",
        "fast charging",
    ],
    "summary": "The phone offers strong performance and battery life but is expensive.",
    "sentiment": "pos",
    "pros": [
        "long battery life",
        "fast processor",
    ],
    "cons": [
        "high price",
    ],
}
```

### 9.4 Optional keys are not the same as nullable values

The lecture's idea is that `pros`, `cons`, or `reviewer_name` may not exist in every review.

Modern Python typing gives us a precise way to express this for `TypedDict`:

```python
from typing import NotRequired, TypedDict


class Review(TypedDict):
    summary: str
    pros: NotRequired[list[str]]
    reviewer_name: NotRequired[str]
```

`NotRequired[T]` means that the key may be omitted entirely.

There is a related but different annotation:

```python
reviewer_name: str | None
```

That means the key is present but its value may be either a string or `None`.

| Annotation | Meaning |
|---|---|
| `NotRequired[str]` | The key may be absent; if present, its value is a string |
| `str \| None` | The key is required, but the value may be a string or `None` |
| `NotRequired[str \| None]` | The key may be absent; if present, it may be a string or `None` |

This distinction is useful when designing schemas for APIs and databases.

### 9.5 A practical issue: an optional field can still be inferred

Suppose the input has no explicit `cons` heading. The model may still infer a possible disadvantage from the text and return it.

This is not necessarily a schema error. The model may believe it found a con.

To prevent unwanted inference, the field description should define the extraction rule precisely:

```python
cons: NotRequired[list[str]]
```

A stronger field description would be:

```text
List only disadvantages explicitly stated in the review. Do not infer a con.
Omit this field when the review does not explicitly mention any disadvantages.
```

The schema controls shape; the description and prompt clarify extraction semantics.

---

## 10. The limitation of `TypedDict`

This is the main weakness identified in the lecture.

A `TypedDict` can describe the intended structure, but Python does not validate the returned values at runtime.

For example:

```python
from typing import TypedDict


class Review(TypedDict):
    summary: str
    sentiment: str


# This is a normal dictionary at runtime.
invalid_review: Review = {
    "summary": 123,       # Wrong type
    "sentiment": ["pos"], # Wrong type
}
```

A static type checker can report these errors. But Python itself does not automatically reject this dictionary when it is created.

For LLM output, this matters because the model may return:

- A value with the wrong type.
- A missing field.
- A value outside the intended allowed set.
- A value that is structurally valid but fails a business rule.

### Summary

| Capability | `TypedDict` |
|---|---|
| Defines dictionary keys | Yes |
| Communicates expected types to editors / type checkers | Yes |
| Can communicate field descriptions to LangChain | Yes, with supported metadata |
| Performs Python runtime validation automatically | **No** |
| Coerces or normalises values | No |
| Suitable for simple schema descriptions | Yes |

If runtime validation is important, the lecture moves to Pydantic.

---

# Part 4 — Pydantic

> **Sections 11–18.** Pydantic defines Python data models and validates data at runtime. It is especially useful when an LLM response will enter a backend, database, or API workflow.

## 11. What is Pydantic?

Pydantic is a Python library for **data validation and parsing**.

In a backend application, data can arrive from many sources:

- An HTTP request.
- A database record.
- A third-party API.
- A file upload.
- An LLM response.

The application should not blindly trust that the incoming value has the expected type or format.

For example, an API endpoint may expect:

```json
{
  "name": "Nitesh",
  "age": 24
}
```

But a client might send:

```json
{
  "name": "Nitesh",
  "age": "twenty-four"
}
```

Pydantic can validate incoming data against a model definition and raise a validation error when the data cannot be accepted.

### Why it is common with FastAPI

FastAPI uses Pydantic models to describe request and response data. This gives the application a way to validate incoming payloads and to produce API documentation from the declared schemas.

The same idea is useful for LLM applications: define the shape we expect, then validate the data returned by the model.

---

## 12. Pydantic `BaseModel`: the basic idea

### 12.1 Define a model

First install Pydantic if it is not already installed:

```bash
pip install pydantic
```

Then define a class that inherits from `BaseModel`:

```python
from pydantic import BaseModel


class Student(BaseModel):
    name: str
```

The field `name` is expected to be a string.

### 12.2 Create an object

```python
new_student = {
    "name": "Nitesh",
}

student = Student(**new_student)

print(student)
print(type(student))
```

The `**` operator unpacks the dictionary into keyword arguments. This is equivalent to:

```python
student = Student(name="Nitesh")
```

The result is a Pydantic model instance, not an ordinary dictionary.

### 12.3 Runtime validation

Now pass an integer where a string is expected:

```python
student = Student(name=32)
```

Depending on the Pydantic version and configuration, this may produce a validation error. In Pydantic v2's default configuration, a number is not automatically converted to a string by default. Do not assume every possible type conversion will happen.

A clear example of a value that cannot be parsed as an integer is:

```python
from pydantic import BaseModel


class Student(BaseModel):
    age: int


student = Student(age="twenty-four")
```

Pydantic raises a `ValidationError` because the supplied value cannot be parsed as an integer.

### 12.4 How the process works

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    I["Incoming Python data"] --> V["Pydantic validation / parsing"]
    V -->|"Valid or parseable"| O["Create BaseModel instance"]
    V -->|"Invalid"| E["Raise ValidationError"]
    O --> A["Access validated fields as attributes"]
```

### 12.5 Access fields using attributes

```python
print(student.name)
```

This is the normal object-oriented way to access a Pydantic model's fields.

---

## 13. Defaults, nullable fields, and optional fields

Pydantic lets us define what should happen when a value is not supplied.

### 13.1 Default values

Suppose a student has a name, and we want the name to default to `"Nitesh"` when it is omitted.

```python
from pydantic import BaseModel


class Student(BaseModel):
    name: str = "Nitesh"


student = Student()
print(student.name)  # Nitesh
```

The caller does not need to provide `name`; Pydantic uses the default.

### 13.2 Optional / nullable fields

A student's age may be unknown. We can allow it to be absent and default to `None`:

```python
from pydantic import BaseModel


class Student(BaseModel):
    name: str
    age: int | None = None


student = Student(name="Nitesh")
print(student.age)  # None
```

The field can now contain an integer or `None`, and it has a default value of `None`.

### 13.3 Required-but-nullable vs optional

This is an important Python/Pydantic distinction:

```python
class Example(BaseModel):
    required_nullable: int | None
    optional_nullable: int | None = None
```

- `required_nullable` must be supplied, but its value may be `None`.
- `optional_nullable` may be omitted; if omitted, it defaults to `None`.

| Declaration | Must caller provide the key? | Can the value be `None`? |
|---|---:|---:|
| `age: int` | Yes | No |
| `age: int \| None` | Yes | Yes |
| `age: int = 18` | No | No |
| `age: int \| None = None` | No | Yes |

This matters when the model may not find a particular field in a source document.

### 13.4 A practical extraction schema

```python
from pydantic import BaseModel, Field


class Candidate(BaseModel):
    name: str
    age: int | None = None
    last_company: str | None = None
    college_cgpa: float | None = None
```

If a resume does not mention a candidate's age, the extraction result can represent that unknown value as `None`.

> **Do not confuse unknown with zero or an empty string.** `None` means the value is unavailable or not supplied. `0` and `""` are actual values with different meanings.

---

## 14. Type coercion and strict validation

### 14.1 What is type coercion?

Pydantic can convert some inputs into the declared type when the conversion is well-defined and permitted by its validation mode.

For example:

```python
from pydantic import BaseModel


class Student(BaseModel):
    age: int


student = Student(age="32")

print(student.age)        # 32
print(type(student.age))  # <class 'int'>
```

The input was a string containing digits. Pydantic parsed it into an integer.

This is useful when data arrives in a representation different from the type the application wants to use.

### 14.2 Coercion is not unlimited

Pydantic does not convert every invalid value into every requested type. For example, `"thirty-two"` cannot be parsed as an integer.

Coercion behaviour also depends on strictness and the target type. Pydantic v2 provides strict validation options when the application wants to reject values that would otherwise be coerced.

```python
from pydantic import BaseModel, ConfigDict


class Student(BaseModel):
    model_config = ConfigDict(strict=True)

    age: int
```

With strict validation, a string such as `"32"` is not accepted as an integer.

### 14.3 When is coercion useful?

Consider an LLM extracting a value from a document. It may represent a number as text. The application ultimately wants a numeric value for a calculation or database column.

Pydantic can parse compatible representations, but the application should still decide whether such coercion is acceptable for the field.

> **Engineering rule:** enable coercion when it is genuinely useful; use stricter validation when silently converting input could hide a data-quality problem.

---

## 15. Built-in types: `EmailStr`

Pydantic provides types that validate more than a basic Python type.

For example, `EmailStr` validates that a value has an email-address-like format.

Install the optional dependency:

```bash
pip install "pydantic[email]"
```

Alternatively, install the dependency directly:

```bash
pip install email-validator
```

Then use it in a model:

```python
from pydantic import BaseModel, EmailStr


class Student(BaseModel):
    name: str
    email: EmailStr


student = Student(
    name="Nitesh",
    email="nitesh@example.com",
)

print(student)
```

An invalid value such as `"abc"` will cause a validation error.

### Why this matters

A field may be represented as a string in Python but still have a more specific format requirement.

Examples include:

- Email addresses: `EmailStr`.
- URLs: `AnyUrl` / `HttpUrl`, depending on the requirement.
- Numeric ranges: `Field` constraints.
- Enumerated categories: `Literal` or `Enum`.

Pydantic lets us put these rules into the schema instead of scattering checks throughout the application.

---

## 16. Field constraints and descriptions

Pydantic's `Field` function adds metadata and validation constraints to model fields.

### 16.1 Numeric constraints

Suppose a student's CGPA must be between 0 and 10.

```python
from pydantic import BaseModel, Field


class Student(BaseModel):
    cgpa: float = Field(ge=0, le=10)
```

- `ge=0`: greater than or equal to 0.
- `le=10`: less than or equal to 10.

Other useful numeric constraints include:

| Constraint | Meaning |
|---|---|
| `gt=0` | Greater than 0 |
| `ge=0` | Greater than or equal to 0 |
| `lt=10` | Less than 10 |
| `le=10` | Less than or equal to 10 |

If we try:

```python
student = Student(cgpa=12)
```

Pydantic raises a validation error because the value is outside the declared range.

### 16.2 Default values with `Field`

We can define the default through `Field`:

```python
class Student(BaseModel):
    cgpa: float = Field(default=5.0, ge=0, le=10)
```

If the caller does not provide `cgpa`, the default is used.

### 16.3 Add a description

A description explains what a field represents:

```python
class Student(BaseModel):
    cgpa: float = Field(
        default=5.0,
        ge=0,
        le=10,
        description="A decimal value representing the student's CGPA on a 0–10 scale.",
    )
```

This description is useful in two places:

1. It documents the model for developers.
2. When LangChain converts a Pydantic schema for a supported structured-output method, field descriptions can be included in the schema sent to the model.

The description helps the model understand what it should extract.

### 16.4 String constraints and regular expressions

We can also constrain string fields:

```python
from pydantic import BaseModel, Field


class UserContact(BaseModel):
    phone_number: str = Field(
        pattern=r"^\+?[0-9]{10,15}$",
        description="A phone number containing 10 to 15 digits, optionally preceded by +.",
    )
```

The `pattern` constraint applies a regular expression to the value.

Other useful field constraints include:

```python
class Product(BaseModel):
    name: str = Field(min_length=2, max_length=100)
    tags: list[str] = Field(min_length=1, max_length=10)
```

### 16.5 Why descriptions matter for LLM extraction

Compare these two field definitions:

```python
sentiment: str
```

and:

```python
sentiment: str = Field(
    description="The overall sentiment of the review: positive, negative, or neutral."
)
```

The second definition communicates the field's intended meaning more clearly.

For LLM extraction, descriptive schemas are generally better than relying on short field names alone.

### 16.6 Validation constraints vs model guidance

A description tells the model what a field means. A constraint tells Pydantic what values are acceptable when it validates the object.

For example:

```python
rating: int = Field(ge=1, le=5)
```

The range constraint is a validation rule. The model can also receive that constraint through supported schema-generation mechanisms, but the exact strength of provider-side enforcement depends on the method and provider.

---

## 17. Converting Pydantic objects to dictionaries and JSON

A Pydantic model instance is not the same thing as a normal dictionary.

```python
from pydantic import BaseModel


class Student(BaseModel):
    name: str
    age: int


student = Student(name="Nitesh", age=24)
```

### 17.1 Access a field as an attribute

```python
print(student.name)
```

### 17.2 Convert to a Python dictionary

In Pydantic v2, use `model_dump()`:

```python
student_dict = student.model_dump()

print(student_dict)
print(student_dict["name"])
```

The result is a normal Python dictionary.

### 17.3 Convert to a JSON string

Use `model_dump_json()`:

```python
student_json = student.model_dump_json()

print(student_json)
```

The return value is a JSON-formatted string.

### 17.4 Difference between the three representations

| Representation | Example access | What it is |
|---|---|---|
| Pydantic object | `student.name` | Validated model instance |
| Python dictionary | `student_dict["name"]` | Python `dict` |
| JSON string | Serialized text | String suitable for JSON transport/storage |

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    P["Pydantic model instance"] -->|"model_dump()"| D["Python dictionary"]
    P -->|"model_dump_json()"| J["JSON string"]
    D --> K["Access with dictionary keys"]
    P --> A["Access with attributes"]
```

> **Version note:** the lecture uses older-style dictionary conversion terminology. In Pydantic v2, prefer `model_dump()` and `model_dump_json()`. The older `.dict()` / `.json()` methods are deprecated in v2 in favour of the newer names.

### 17.5 Excluding missing values

If optional fields default to `None`, the default dump includes those fields with `None` values:

```python
student.model_dump()
```

To omit fields whose values are `None`:

```python
student.model_dump(exclude_none=True)
```

This can be useful when building an API payload or database insert that should include only known values.

---

## 18. Using a Pydantic schema with LangChain

Now replace the `TypedDict` schema with a Pydantic model.

### 18.1 Define the schema

```python
from typing import Literal

from pydantic import BaseModel, Field


class Review(BaseModel):
    key_themes: list[str] = Field(
        description="Important product topics discussed in the review."
    )
    summary: str = Field(
        description="A concise summary of the main points in the review."
    )
    sentiment: Literal["positive", "negative"] = Field(
        description="Overall sentiment of the review."
    )
    pros: list[str] | None = Field(
        default=None,
        description="Advantages explicitly mentioned in the review, if any.",
    )
    cons: list[str] | None = Field(
        default=None,
        description="Disadvantages explicitly mentioned in the review, if any.",
    )
    reviewer_name: str | None = Field(
        default=None,
        description="Name of the reviewer, if it appears in the source text.",
    )
```

This schema describes:

- A list of key themes.
- A summary.
- A restricted sentiment value.
- Optional pros and cons.
- An optional reviewer name.

### 18.2 Wrap the model

```python
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

model = ChatOpenAI(model="YOUR_SUPPORTED_MODEL")
structured_model = model.with_structured_output(Review)
```

### 18.3 Invoke the structured model

```python
review_text = """
The phone has a bright display, a fast processor, and a long-lasting battery.
The camera is reliable in daylight. However, the phone is expensive and the
charging speed is disappointing. Review by Nitesh Singh.
"""

result = structured_model.invoke(review_text)

print(result)
print(result.summary)
print(result.sentiment)
print(result.key_themes)
```

Because the schema is a Pydantic class, the parsed result is a `Review` instance. Access fields using attribute syntax:

```python
print(result.summary)
```

If you want dictionary access:

```python
review_dict = result.model_dump()
print(review_dict["summary"])
```

### 18.4 What is the benefit over TypedDict?

LangChain can validate the parsed response against the Pydantic model. If the model returns a value that violates the Pydantic schema, parsing/validation can fail rather than silently handing the application a wrongly typed object.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    A["Review text"] --> B["LLM with structured-output schema"]
    B --> C["Structured response"]
    C --> D["Pydantic validation"]
    D -->|"Valid"| E["Review object"]
    D -->|"Invalid"| F["Validation / parsing error"]
    E --> G["Application uses typed fields"]
```

### 18.5 Important: what exactly is being validated?

Pydantic validates the **shape and rules that we declared**. It cannot automatically determine whether the LLM's interpretation of the source text is factually correct.

For instance, if the review says the battery is poor but the LLM returns:

```python
sentiment="positive"
```

that value may still satisfy the type constraint if the only allowed values are `positive` and `negative`. Pydantic cannot infer the correct sentiment from the source text by itself.

For a robust extraction pipeline, separate:

- **Structural validation:** does the data match the schema?
- **Semantic validation:** does the extracted information accurately represent the source?
- **Business validation:** is the value acceptable for the application's rules?

---

# Part 5 — JSON Schema

> **Sections 19–22.** JSON Schema describes the structure of JSON data in a language-independent format. It is useful when multiple programming languages need to share the same contract.

## 19. What is JSON Schema?

So far, the schema definitions have been Python-specific:

- `TypedDict` is a Python typing construct.
- Pydantic `BaseModel` is a Python library feature.

Imagine a project with:

- A Python backend.
- A JavaScript frontend.

Both components need to understand the same data structure. A Python class is not directly a shared schema definition for the JavaScript code.

JSON Schema solves this by describing the expected structure in JSON itself.

The schema is language-independent, so different languages can interpret it.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    S["One JSON Schema contract"] --> PY["Python backend"]
    S --> JS["JavaScript frontend"]
    S --> GO["Go service"]
    S --> JAVA["Java service"]
```

### Key idea

JSON Schema describes what a valid JSON document should look like. It can declare:

- The overall data type.
- Object properties.
- The data type of each property.
- Required properties.
- Allowed values.
- Nested arrays and objects.
- Constraints such as minimum and maximum values.

It is a schema **about JSON data**, not the data itself.

---

## 20. The important JSON Schema fields

The lecture introduces these top-level properties:

| Field | Purpose |
|---|---|
| `title` | Name of the schema |
| `description` | Human-readable explanation of the schema |
| `type` | Overall JSON data type, commonly `object` |
| `properties` | Declares the available object fields and their types |
| `required` | Lists the fields that must be present |

### 20.1 A simple Student schema

```json
{
  "title": "Student",
  "description": "Schema describing a student.",
  "type": "object",
  "properties": {
    "name": {
      "type": "string",
      "description": "The student's full name."
    },
    "age": {
      "type": "integer",
      "description": "The student's age in years."
    }
  },
  "required": ["name"]
}
```

Read it carefully:

- The overall value must be a JSON object.
- It can contain `name` and `age`.
- `name` must be present.
- `age` can be omitted because it is not included in `required`.

### 20.2 Common JSON data types

| JSON Schema type | Meaning | Example |
|---|---|---|
| `string` | Text | `"Nitesh"` |
| `integer` | Whole number | `24` |
| `number` | Integer or decimal number | `8.5` |
| `boolean` | True / false | `true` |
| `object` | Key-value structure | `{ "name": "Nitesh" }` |
| `array` | Ordered collection | `["battery", "display"]` |
| `null` | No value | `null` |

### 20.3 Arrays

For a list of strings:

```json
{
  "type": "array",
  "items": {
    "type": "string"
  }
}
```

This means the value must be an array, and every item must be a string.

For example:

```json
["battery", "processor", "display"]
```

### 20.4 Restricted values with `enum`

JSON Schema uses `enum` to restrict a field to a finite set of values:

```json
{
  "type": "string",
  "enum": ["positive", "negative", "neutral"]
}
```

This is conceptually similar to Python's `Literal` type.

### 20.5 Optional fields vs nullable fields

A property is optional when it is not listed in the top-level `required` array.

A property is nullable when its schema allows `null` as a value.

For example:

```json
{
  "type": "object",
  "properties": {
    "reviewer_name": {
      "type": ["string", "null"]
    }
  },
  "required": []
}
```

Here, `reviewer_name` may be omitted, or it may be present with a string or `null` value.

This mirrors the distinction between optional and nullable fields discussed in the TypedDict and Pydantic sections.

---

## 21. Representing the review-analysis schema

The lecture uses the same product-review problem for each schema style. The JSON Schema version has these properties:

1. `key_themes`: an array of strings.
2. `summary`: a string.
3. `sentiment`: a restricted set of values.
4. `pros`: an optional array of strings.
5. `cons`: an optional array of strings.
6. `reviewer_name`: an optional string.

A schema can represent this as:

```json
{
  "title": "ReviewAnalysis",
  "description": "Structured analysis of a smartphone product review.",
  "type": "object",
  "properties": {
    "key_themes": {
      "type": "array",
      "items": { "type": "string" },
      "description": "Important product topics explicitly discussed in the review."
    },
    "summary": {
      "type": "string",
      "description": "A concise summary of the review."
    },
    "sentiment": {
      "type": "string",
      "enum": ["positive", "negative"],
      "description": "Overall sentiment of the review."
    },
    "pros": {
      "type": ["array", "null"],
      "items": { "type": "string" },
      "description": "Advantages explicitly mentioned in the review, if any."
    },
    "cons": {
      "type": ["array", "null"],
      "items": { "type": "string" },
      "description": "Disadvantages explicitly mentioned in the review, if any."
    },
    "reviewer_name": {
      "type": ["string", "null"],
      "description": "The reviewer's name, if present in the source text."
    }
  },
  "required": ["key_themes", "summary", "sentiment"]
}
```

This is a standard JSON Schema-style representation of the intended object. Provider APIs can impose additional restrictions on which JSON Schema features they accept, especially when strict structured output is enabled.

---

## 22. Using JSON Schema with LangChain

Once the JSON Schema dictionary is defined, pass it to `with_structured_output()`.

```python
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

model = ChatOpenAI(model="YOUR_SUPPORTED_MODEL")

review_schema = {
    "title": "ReviewAnalysis",
    "description": "Structured analysis of a product review.",
    "type": "object",
    "properties": {
        "summary": {
            "type": "string",
            "description": "A concise summary of the review."
        },
        "sentiment": {
            "type": "string",
            "enum": ["positive", "negative"],
            "description": "Overall sentiment of the review."
        }
    },
    "required": ["summary", "sentiment"]
}

structured_model = model.with_structured_output(
    review_schema,
    method="json_schema",
)

review_text = "The phone has a good display, but the battery drains quickly."
result = structured_model.invoke(review_text)

print(result)
print(result["summary"])
print(result["sentiment"])
```

The result is a Python dictionary.

### 22.1 Why does JSON Schema return a dictionary?

LangChain receives the structured response and parses it into ordinary Python data. For a raw JSON Schema dictionary, the parsed result is normally a dictionary rather than a Pydantic class instance.

This differs from the Pydantic version:

```python
result.summary          # Pydantic model attribute
```

versus:

```python
result["summary"]       # Dictionary key
```

### 22.2 JSON Schema and validation

A JSON Schema definition describes valid data, but passing a dictionary schema to LangChain does not turn the returned Python dictionary into a Pydantic object.

If the application needs independent local validation, it can use a JSON Schema validator (such as the `jsonschema` Python package) or validate the parsed data with a Pydantic model.

Also remember that provider-side schema enforcement varies by method and provider. Always check the model integration's supported schema subset.

---

# Part 6 — Choosing a schema and a generation method

> **Sections 23–25.** The three schema formats solve similar problems, but they are not interchangeable in every project. The method used to guide generation is a separate decision from the schema format.

## 23. TypedDict vs Pydantic vs JSON Schema

### 23.1 Comparison

| Criteria | TypedDict | Pydantic | JSON Schema |
|---|---|---|---|
| Definition style | Python class | Python class inheriting `BaseModel` | JSON-compatible dictionary |
| Language-specific? | Yes, Python | Yes, Python | No, language-independent |
| Editor / static type hints | Yes | Yes | Not directly in the same way |
| Runtime validation by the schema type itself | No | **Yes** | Not by itself in Python; use a validator/provider enforcement |
| Type coercion | No | Supported, depending on type and strictness | No built-in Python coercion |
| Defaults | Not a runtime-default mechanism | Yes | Schema documents constraints; defaults are annotations, not automatic Python object population |
| Field descriptions | Supported through typing metadata | Yes, through `Field` | Yes, through `description` |
| Best fit | Simple Python typing contract | Python applications needing validation | Cross-language contracts and interoperability |

### 23.2 When to use TypedDict

Use `TypedDict` when:

- The application is Python-only.
- You mainly want a clear dictionary shape and useful type hints.
- Runtime validation is not required at that point, or is handled elsewhere.
- You want a lightweight schema declaration.

This is often useful for internal functions where the data is already trusted or validated in another layer.

### 23.3 When to use Pydantic

Use Pydantic when:

- Runtime validation is important.
- Fields need defaults.
- Some fields may be missing or nullable.
- You need constraints such as numeric ranges, lengths, or patterns.
- You want clear model objects and predictable serialisation.
- You are building Python backend services or extraction pipelines.

For most Python backend workflows that consume model-generated data, Pydantic is a strong default choice.

### 23.4 When to use JSON Schema

Use JSON Schema when:

- Multiple programming languages need to share one schema.
- A frontend and backend are written in different languages.
- A schema needs to be exchanged independently of Python classes.
- The project uses JSON Schema as a common contract between services.

### 23.5 A decision tree

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    A["Need a structured-output schema"] --> B{"Must multiple languages share the schema?"}
    B -->|"Yes"| J["Use JSON Schema"]
    B -->|"No"| C{"Need runtime validation / defaults / constraints?"}
    C -->|"Yes"| P["Use Pydantic"]
    C -->|"No"| T["TypedDict may be enough"]
```

### 23.6 Why the lecture favours Pydantic for Python projects

The lecture's recommendation is that, in a Python-heavy project, Pydantic is often the most useful option because it provides more than editor hints:

- Validation.
- Defaults.
- Optional fields.
- Type parsing/coercion.
- Built-in types.
- Field constraints.
- Field descriptions.

That makes it a practical default when model output will flow into a backend system.

---

## 24. The `method` parameter: JSON mode vs function calling

The schema answers:

> **What should the output look like?**

The `method` parameter answers:

> **How should the model/provider be guided to produce that output?**

The lecture introduces two approaches: JSON mode and function calling. Current LangChain integrations may expose a third explicit option called `json_schema`.

### 24.1 `json_mode`

JSON mode asks the provider/model to return valid JSON.

However, JSON mode alone may not enforce every detail of the desired schema. The prompt should still explain the expected keys and structure.

Conceptually:

```python
structured_model = model.with_structured_output(
    method="json_mode",
)

result = structured_model.invoke(
    "Return a JSON object with keys 'summary' and 'sentiment'. "
    "Analyse this review: The phone is fast but expensive."
)
```

Use it only when the selected provider/model supports it, and provide the schema instructions in the prompt as required by the integration.

### 24.2 `function_calling`

Function calling uses the model provider's tool/function-calling interface to obtain structured arguments.

The schema is represented as a function or tool definition. The model responds with arguments matching that definition.

For example, a schema may look conceptually like:

```json
{
  "name": "extract_review",
  "description": "Extract structured details from a product review.",
  "parameters": {
    "type": "object",
    "properties": {
      "summary": { "type": "string" },
      "sentiment": {
        "type": "string",
        "enum": ["positive", "negative"]
      }
    },
    "required": ["summary", "sentiment"]
  }
}
```

The model returns arguments for that schema. LangChain parses those arguments and provides the structured result.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
sequenceDiagram
    participant App as Application
    participant LC as LangChain
    participant LLM as Model provider
    App->>LC: with_structured_output(schema, method="function_calling")
    App->>LC: invoke(input)
    LC->>LLM: Request + tool/function schema
    LLM-->>LC: Tool call with structured arguments
    LC-->>App: Parsed structured result
```

### 24.3 `json_schema`

Some providers offer a dedicated structured-output API that accepts a JSON Schema-like definition and constrains generation against it.

In LangChain integrations that support the method:

```python
structured_model = model.with_structured_output(
    Review,
    method="json_schema",
)
```

This uses the provider's structured-output feature rather than relying only on a generic JSON response or a tool call.

### 24.4 Comparing the methods

| Method | How it works | Main consideration |
|---|---|---|
| `json_mode` | Requests valid JSON | The prompt generally needs to describe the required structure; JSON validity is not the same as exact schema adherence |
| `function_calling` | Uses tool/function-call arguments | Useful when the provider's tool-calling interface is supported; often used in tool/agent workflows |
| `json_schema` | Uses a dedicated provider structured-output feature | Strong option where supported, but provider/model schema restrictions still apply |

### 24.5 What should we choose?

The lecture's high-level rule is:

- For OpenAI models, function calling was presented as the recommended approach in the video.
- For providers such as Claude or Gemini, JSON-mode-style structured output may be available.
- If a model supports neither method, an output parser may be needed.

**Current API clarification:** do not hard-code that rule for every model or package version. Provider integrations evolve. For example, the current `ChatOpenAI.with_structured_output()` reference lists `json_schema`, `function_calling`, and `json_mode`; its default method is now `json_schema`, whereas older versions used `function_calling`. Always check the installed integration's reference and the chosen model's capabilities.

### 24.6 The `strict` option

Some integrations expose a `strict` parameter. When supported, it asks the provider to enforce the schema more strictly.

For example, current `ChatOpenAI` supports `strict=True` for supported methods and schemas. There are restrictions on the schema features accepted in strict mode; not every Pydantic field option can necessarily be sent unchanged.

Do not assume `strict=True` is supported by every provider or model. Treat it as provider-specific.

---

## 25. Model capability and the TinyLlama example

The lecture demonstrates replacing `ChatOpenAI` with a Hugging Face chat model backed by TinyLlama.

The intent is to show that a model that works for ordinary text generation may not support the structured-output method being used.

A simplified example:

```python
# Conceptual example: exact package setup and model support must be checked.
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

llm = HuggingFaceEndpoint(
    repo_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
)

model = ChatHuggingFace(llm=llm)
```

The video reports that its TinyLlama setup did not support the structured-output modes used in that demonstration, so calling `with_structured_output()` produced an error.

### What should we learn from this?

A model may support:

- Basic text generation.

But it may not support:

- Tool calling.
- Provider-native JSON Schema output.
- The specific structured-output implementation used by a LangChain integration.

These are separate capabilities.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    M["A chat model can generate text"] --> T{"Does it support tool calling?"}
    T -->|"Yes"| F["Function-calling structured output may be available"]
    T -->|"No"| J{"Does it support provider JSON / schema mode?"}
    J -->|"Yes"| S["Use the supported JSON / schema method"]
    J -->|"No"| O["Use prompting + an output parser, if appropriate"]
```

### Important clarification

Do not generalise the video’s TinyLlama result to every current model or every LangChain version. Support changes across model checkpoints, inference providers, and integration packages. The correct procedure is:

1. Check the model provider's feature support.
2. Check the LangChain integration reference.
3. Select a method that the exact model/integration supports.
4. Test the behaviour with representative inputs and failure cases.

A model being available through Hugging Face does not automatically mean it supports function calling or schema-constrained generation.

---

# Part 7 — Engineering reference

> **Sections 26–31.** Translate the lecture into a backend-friendly way of thinking, then review the concepts and common mistakes.

## 26. A production-minded extraction pipeline

The product-review example from the lecture is a good foundation for a real backend workflow.

Suppose an API endpoint receives a review and must store its summary, sentiment, themes, pros, and cons.

A robust flow is:

1. Receive the source review.
2. Ask the model for structured output using a Pydantic schema.
3. Validate the response.
4. Apply business rules and normalisation.
5. Persist the validated values.
6. Return a stable API response.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    A["HTTP request: raw review text"] --> B["Validate request payload"]
    B --> C["LLM + Pydantic schema"]
    C --> D{"Pydantic parse successful?"}
    D -->|"No"| E["Handle / log structured-output failure"]
    D -->|"Yes"| F["Apply business rules"]
    F --> G["Persist structured fields"]
    G --> H["Return API response"]
```

### Example Pydantic model

```python
from typing import Literal

from pydantic import BaseModel, Field


class ReviewAnalysis(BaseModel):
    key_themes: list[str] = Field(
        description="Important topics explicitly discussed in the review."
    )
    summary: str = Field(
        description="A concise and factually grounded summary of the review."
    )
    sentiment: Literal["positive", "negative", "neutral"] = Field(
        description="Overall sentiment expressed by the reviewer."
    )
    pros: list[str] = Field(default_factory=list)
    cons: list[str] = Field(default_factory=list)
```

### Example service function

```python
from langchain_openai import ChatOpenAI


model = ChatOpenAI(
    model="YOUR_SUPPORTED_MODEL",
    temperature=0,
)

structured_model = model.with_structured_output(ReviewAnalysis)


def analyse_review(review_text: str) -> ReviewAnalysis:
    """Extract and validate structured information from a product review."""
    if not review_text.strip():
        raise ValueError("review_text must not be empty")

    # The result is a Pydantic object validated against ReviewAnalysis.
    analysis = structured_model.invoke(review_text)

    # Apply application-specific checks after structural validation.
    if not analysis.summary.strip():
        raise ValueError("The generated summary is empty")

    return analysis
```

This function is illustrative. A production service should also consider model-call timeouts, retries, rate limits, API error handling, observability, and whether the model output is sufficiently grounded in the input.

### Why structured output is only one layer of reliability

| Layer | Question it answers | Example |
|---|---|---|
| Schema | What shape should the result have? | `sentiment` is a string / literal |
| Parsing and validation | Does the result match the declared fields and constraints? | Sentiment is one of the allowed values |
| Semantic checking | Does the result reflect the source accurately? | The review really is positive |
| Business logic | Can the application safely use the value? | Do not store a duplicate review |
| Persistence | Can the database accept the record? | Foreign keys and database constraints pass |

A Pydantic model is not a replacement for database constraints or business logic. Each layer has a different job.

---

## 27. Common mistakes and debugging

### Mistake 1 — Treating unstructured text like a stable API contract

**Problem:** code searches an LLM paragraph for phrases such as `positive` or `negative`.

**Why it fails:** the model may express the same idea in many different ways.

**Better approach:** use a structured schema with an explicit sentiment field.

### Mistake 2 — Assuming TypedDict validates at runtime

**Problem:** a developer believes `age: int` prevents a string from entering the dictionary.

**Why it fails:** `TypedDict` is a static typing construct. It does not perform runtime validation.

**Better approach:** use Pydantic or a separate runtime validator when the data must be checked.

### Mistake 3 — Confusing `Optional` with an optional TypedDict key

**Problem:** using `Optional[str]` and assuming the key may be omitted.

**Why it fails:** `Optional[str]` means `str | None`; it describes allowed values, not whether the key is required.

**Better approach:** use `NotRequired[str]` to allow a TypedDict key to be omitted. Use `str | None` when the key is required but nullable.

### Mistake 4 — Assuming Pydantic accepts every conversion

**Problem:** expecting every input to be converted to the declared type.

**Why it fails:** coercion is limited and depends on Pydantic's type rules and strictness settings.

**Better approach:** test realistic inputs and configure strictness deliberately.

### Mistake 5 — Using an optional Pydantic field without a default

**Problem:** writing:

```python
age: int | None
```

and assuming the field can be omitted.

**Why it fails:** in Pydantic v2, the field is required but accepts `None`.

**Better approach:** write:

```python
age: int | None = None
```

when it should be omittable and default to `None`.

### Mistake 6 — Using dictionary syntax on a Pydantic object

**Problem:** writing:

```python
result["summary"]
```

when `result` is a Pydantic instance.

**Why it fails:** the normal access style is attribute access.

**Better approach:**

```python
result.summary
```

Or explicitly convert:

```python
result_dict = result.model_dump()
result_dict["summary"]
```

### Mistake 7 — Assuming JSON Schema is automatically a Pydantic validator

**Problem:** expecting a returned dictionary from a JSON Schema call to have Pydantic-style validation.

**Why it fails:** the parsed result is generally a dictionary. Local validation must be added separately if needed.

**Better approach:** use a Pydantic schema, a JSON Schema validation library, or another explicit validation layer.

### Mistake 8 — Assuming every model supports every structured-output method

**Problem:** calling `with_structured_output()` on an integration/model combination that does not support the requested method.

**Why it fails:** model capabilities and provider APIs differ.

**Better approach:** check the exact provider integration's documentation and select a supported method.

### Mistake 9 — Assuming schema compliance means the answer is true

**Problem:** trusting a structurally valid response without checking whether it reflects the source.

**Why it fails:** schema validation checks format and declared constraints, not the truth of the extracted facts.

**Better approach:** add evidence checks, source references, domain rules, or human review when necessary.

### Mistake 10 — Assuming an optional field will always be omitted when information is absent

**Problem:** expecting the model never to return a field when the source does not explicitly contain it.

**Why it fails:** the model may infer an answer unless the extraction instruction clearly prohibits inference.

**Better approach:** describe whether a field should be extracted only from explicit evidence, and specify whether to omit it or use `None` when missing.

---

## 28. Quick reference

### 28.1 The basic LangChain pattern

```python
structured_model = model.with_structured_output(Schema)
result = structured_model.invoke(input_text)
```

### 28.2 TypedDict pattern

```python
from typing import Literal, NotRequired, TypedDict


class Review(TypedDict):
    summary: str
    sentiment: Literal["positive", "negative"]
    pros: NotRequired[list[str]]
```

- Output: dictionary.
- Best for simple Python typing contracts.
- No automatic runtime validation from TypedDict itself.

### 28.3 Pydantic pattern

```python
from typing import Literal
from pydantic import BaseModel, Field


class Review(BaseModel):
    summary: str = Field(description="A short summary of the review.")
    sentiment: Literal["positive", "negative"]
    pros: list[str] = Field(default_factory=list)
```

- Output: Pydantic object.
- Access values with attributes.
- Supports validation, defaults, constraints, and serialisation.

### 28.4 JSON Schema pattern

```python
review_schema = {
    "title": "Review",
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "sentiment": {
            "type": "string",
            "enum": ["positive", "negative"]
        }
    },
    "required": ["summary", "sentiment"]
}

structured_model = model.with_structured_output(
    review_schema,
    method="json_schema",
)
```

- Output: dictionary.
- Useful for language-independent contracts.
- Add local validation when application correctness requires it.

### 28.5 Pydantic field patterns

| Requirement | Pydantic declaration |
|---|---|
| Required string | `name: str` |
| Nullable but required integer | `age: int \| None` |
| Optional integer defaulting to None | `age: int \| None = None` |
| Integer with range | `rating: int = Field(ge=1, le=5)` |
| String with length limits | `name: str = Field(min_length=2, max_length=100)` |
| Field description | `name: str = Field(description="...")` |
| Default value | `name: str = "Unknown"` |
| Restricted values | `sentiment: Literal["positive", "negative"]` |
| Email | `email: EmailStr` |

### 28.6 Pydantic serialisation

```python
model_instance.field_name      # attribute access
model_instance.model_dump()    # Python dictionary
model_instance.model_dump_json()  # JSON string
```

### 28.7 Choosing the schema

| Requirement | Choice |
|---|---|
| Simple Python dictionary type hints | TypedDict |
| Runtime validation and defaults in Python | Pydantic |
| Shared contract across languages | JSON Schema |

### 28.8 Choosing the method

| Need | Consider |
|---|---|
| Dedicated provider schema enforcement | `json_schema` |
| Structured arguments through tool-calling interface | `function_calling` |
| Valid JSON response where provider JSON mode is supported | `json_mode` |
| Model lacks a compatible structured-output method | Prompting + output parser |

Always verify the actual provider/model support.

---

## 29. Self-quiz and answers

Try answering these without looking at the notes first.

### Questions

1. What is the difference between unstructured and structured output?
2. Why is structured output useful when extracting information from resumes?
3. How does structured output help an agent use a calculator tool?
4. What is the purpose of `with_structured_output()`?
5. What are the three schema styles covered in the lecture?
6. What is `TypedDict` used for?
7. Does `TypedDict` validate values at runtime?
8. What does `Literal["positive", "negative"]` communicate?
9. What is the difference between `NotRequired[str]` and `str | None` in a TypedDict?
10. What problem does Pydantic solve?
11. What is the purpose of inheriting from `BaseModel`?
12. In Pydantic v2, what is the difference between `age: int | None` and `age: int | None = None`?
13. What is type coercion?
14. Why might an application use `EmailStr` instead of `str`?
15. What does `Field(ge=0, le=10)` enforce?
16. What is the purpose of a field description in a Pydantic schema?
17. How do you convert a Pydantic object into a dictionary in Pydantic v2?
18. What is the difference between Pydantic output and JSON Schema output in LangChain?
19. Why might a project with a Python backend and JavaScript frontend prefer JSON Schema?
20. What is the difference between `json_mode`, `function_calling`, and `json_schema`?
21. Does structured output automatically execute a database query or an API call?
22. Does a valid Pydantic object prove that the LLM extracted the facts correctly?
23. Why might `with_structured_output()` fail for a particular model?
24. When would you choose Pydantic over TypedDict?

### Answers

1. Unstructured output is free-form language; structured output follows a defined data format with predictable fields and types.
2. The application can access candidate fields reliably and store them in a database instead of parsing a paragraph.
3. The model can extract the operation and number into arguments, which the agent/application can pass to the calculator.
4. It wraps a chat model so the model response is requested and parsed according to a supplied schema.
5. TypedDict, Pydantic BaseModel, and JSON Schema.
6. It describes the expected keys and value types of a Python dictionary for static typing and editor support.
7. No. TypedDict itself does not perform Python runtime validation.
8. The field should contain one of the specified literal values.
9. `NotRequired[str]` means the key may be absent. `str | None` means the key is required but its value can be a string or None.
10. Runtime data validation and parsing.
11. It creates a Pydantic model whose fields can be validated and accessed as attributes.
12. The first is required but nullable. The second may be omitted and defaults to None.
13. Parsing a compatible input representation into the declared target type, such as converting the string `"32"` into integer `32` when allowed.
14. It validates the value as an email address rather than accepting any arbitrary string.
15. The value must be greater than or equal to 0 and less than or equal to 10.
16. It explains the meaning of the field to developers and can also guide the model through the generated schema.
17. `model_dump()`.
18. A Pydantic schema returns a validated Pydantic instance; a JSON Schema dictionary normally returns a Python dictionary.
19. JSON Schema is language-independent and can be shared between services written in different languages.
20. JSON mode requests JSON; function calling uses tool-call arguments; json_schema uses a dedicated provider schema-constrained output feature. Support varies by provider and model.
21. No. It returns structured data. Application or agent code must execute the action.
22. No. It proves only that the output passed the declared structural rules; factual correctness is a separate concern.
23. The exact model/integration may not support the requested tool-calling or provider-native structured-output method.
24. When Python runtime validation, defaults, type parsing, and field constraints are important.

---

## 30. How this connects to RepoLens and Threadline

Structured output is not just a LangChain feature to memorise. It is a useful pattern for the kinds of backend/GenAI systems you build.

### 30.1 RepoLens — structured repository answers

RepoLens answers questions about a codebase and provides source-file citations. A structured response schema could separate the answer from its evidence:

```python
from pydantic import BaseModel, Field


class SourceEvidence(BaseModel):
    file_path: str = Field(description="Path of the source file in the repository.")
    explanation: str = Field(description="How this file supports the answer.")


class RepositoryAnswer(BaseModel):
    answer: str = Field(description="Direct answer to the user's repository question.")
    evidence: list[SourceEvidence] = Field(
        description="Relevant source files and why each is relevant."
    )
    limitations: list[str] = Field(
        default_factory=list,
        description="Important gaps or uncertainties in the retrieved evidence."
    )
```

The application can then render the answer and evidence separately, rather than trying to extract file paths from free-form prose.

The schema does not prove that the cited file actually supports the answer. RepoLens still needs to check the evidence against retrieved chunks and preserve valid source URLs.

### 30.2 Threadline — predictable intermediate results

In a chatbot workflow, structured output can be useful for tasks around the main conversational response, such as:

- Classifying an incoming message.
- Detecting whether a request needs clarification.
- Extracting a title from an initial user message.
- Producing a summary with known fields.
- Recording token or summarisation metadata in a consistent internal shape.

For example:

```python
from typing import Literal
from pydantic import BaseModel, Field


class MessageClassification(BaseModel):
    intent: Literal["question", "debugging", "planning", "other"]
    needs_clarification: bool
    short_reason: str = Field(
        description="A brief explanation for the classification."
    )
```

This can make downstream branching easier because the application can inspect `intent` and `needs_clarification` directly.

Again, the LLM output should be treated as an input to application logic, not as an unquestionable decision. For important actions, the backend should enforce its own rules.

---

## 31. References and version notes

These notes primarily follow the CampusX lecture. The following official references were used to clarify current APIs and technical details.

### LangChain

- [LangChain Models — Structured output](https://docs.langchain.com/oss/python/langchain/models#structured-output) — current overview of Pydantic, TypedDict, JSON Schema, methods, raw responses, and validation.
- [LangChain `BaseChatModel.with_structured_output()` reference](https://reference.langchain.com/python/langchain-core/language_models/chat_models/BaseChatModel/with_structured_output) — schema inputs, return types, and `include_raw` behaviour.
- [LangChain `ChatOpenAI.with_structured_output()` reference](https://reference.langchain.com/python/langchain-openai/chat_models/base/ChatOpenAI/with_structured_output) — provider-specific `method`, `strict`, schema and version behaviour.
- [LangChain Structured Output guide](https://docs.langchain.com/oss/python/langchain/structured-output) — structured response strategies and tool/provider approaches in agent workflows.

### Python

- [Python `typing.TypedDict` documentation](https://docs.python.org/3/library/typing.html#typing.TypedDict) — TypedDict is a typing construct; required and non-required keys can be declared.
- [Python `typing.NotRequired`](https://docs.python.org/3/library/typing.html#typing.NotRequired) — marks a TypedDict key as potentially absent.

### Pydantic

- [Pydantic Models](https://docs.pydantic.dev/latest/concepts/models/) — model construction, validation, model methods, and serialisation.
- [Pydantic Fields](https://docs.pydantic.dev/latest/concepts/fields/) — defaults, descriptions, and field constraints.
- [Pydantic Network Types](https://docs.pydantic.dev/latest/api/networks/) — `EmailStr` and its optional dependency.

### Version and accuracy notes

1. **Pydantic examples use v2 terminology.** Prefer `model_dump()` and `model_dump_json()` rather than the deprecated `.dict()` and `.json()` methods.
2. **Optional fields need careful definitions.** In Pydantic v2, `field: str | None` is required but nullable; `field: str | None = None` is omittable and defaults to `None`.
3. **TypedDict is not runtime validation.** Static type checkers can flag incorrect assignments, but a TypedDict instance is an ordinary Python dictionary at runtime.
4. **TypedDict optional keys:** use `NotRequired[T]` (or a compatible `total=False` design) to express that a key may be absent. `Optional[T]` means `T | None`, not “the key may be absent”.
5. **LangChain integration behaviour changes over time.** The current `ChatOpenAI` reference documents `json_schema`, `function_calling`, and `json_mode`. The documented default has changed between package versions, so specify the method intentionally when reproducibility matters.
6. **Provider support differs.** A model/integration may support one method but not another. Check the exact provider and model documentation rather than assuming all chat models support every structured-output mode.
7. **Structured output is not factual verification.** Schema adherence guarantees neither accurate extraction nor safe business decisions. Add the checks your application requires.
8. **The lecture's TinyLlama failure is specific to its demonstration setup.** It should not be treated as a timeless statement about every model or every provider wrapper.

---

> **Final takeaway:** structured output gives an LLM response a predictable shape. `TypedDict` describes a Python dictionary contract, Pydantic adds runtime validation and parsing, and JSON Schema provides a language-independent contract. `with_structured_output()` connects a supported chat model to that schema; application code then decides how to validate further, store the result, or use it to perform work.
