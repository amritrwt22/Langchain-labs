# LangChain Runnables — Part 2

> Detailed study notes on Runnable primitives, how they orchestrate task-specific Runnables, and how LCEL makes composition readable and declarative.
>
> **Lecture scope:** This lecture builds on the previous Runnables lesson. It covers five Runnable primitives — `RunnableSequence`, `RunnableParallel`, `RunnablePassthrough`, `RunnableLambda`, and `RunnableBranch` — and introduces the LangChain Expression Language (LCEL).
>
> **Important distinction:** The lecture uses a simplified, scratch-built Runnable system to explain the abstraction. These notes preserve that mental model while using current LangChain imports and APIs in the examples. Historical API details are called out where relevant.

---

## Contents

**[Part 1 — The bigger picture](#part-1--the-bigger-picture)**

1. [Where Part 2 picks up](#1-where-part-2-picks-up)
2. [Two categories of Runnables](#2-two-categories-of-runnables)
3. [Task-specific Runnables vs Runnable primitives](#3-task-specific-runnables-vs-runnable-primitives)
4. [Choose the primitive based on the workflow](#4-choose-the-primitive-based-on-the-workflow)

**[Part 2 — Sequential composition](#part-2--sequential-composition)**

5. [`RunnableSequence`](#5-runnablesequence)
6. [Build a joke-generation chain](#6-build-a-joke-generation-chain)
7. [Extend it into a longer sequence](#7-extend-it-into-a-longer-sequence)

**[Part 3 — Parallel composition](#part-3--parallel-composition)**

8. [`RunnableParallel`](#8-runnableparallel)
9. [Build independent social-media branches](#9-build-independent-social-media-branches)
10. [Understand parallel inputs and outputs](#10-understand-parallel-inputs-and-outputs)

**[Part 4 — Passing data through](#part-4--passing-data-through)**

11. [`RunnablePassthrough`](#11-runnablepassthrough)
12. [Preserve the joke while generating its explanation](#12-preserve-the-joke-while-generating-its-explanation)
13. [Why passthrough is useful in real chains](#13-why-passthrough-is-useful-in-real-chains)

**[Part 5 — Adding custom Python logic](#part-5--adding-custom-python-logic)**

14. [`RunnableLambda`](#14-runnablelambda)
15. [Preprocess customer reviews before an LLM call](#15-preprocess-customer-reviews-before-an-llm-call)
16. [Generate a joke and calculate its word count](#16-generate-a-joke-and-calculate-its-word-count)

**[Part 6 — Conditional routing](#part-6--conditional-routing)**

17. [`RunnableBranch`](#17-runnablebranch)
18. [Email classification: a practical routing use case](#18-email-classification-a-practical-routing-use-case)
19. [Summarise a report only when it is too long](#19-summarise-a-report-only-when-it-is-too-long)
20. [How the branch decides what runs](#20-how-the-branch-decides-what-runs)

**[Part 7 — LCEL and composition](#part-7--lcel-and-composition)**

21. [Why the pipe operator exists](#21-why-the-pipe-operator-exists)
22. [LCEL is declarative composition](#22-lcel-is-declarative-composition)
23. [Compose sequence, parallel, passthrough, lambda and branch](#23-compose-sequence-parallel-passthrough-lambda-and-branch)
24. [Current LCEL behaviour: dictionaries and parallel stages](#24-current-lcel-behaviour-dictionaries-and-parallel-stages)

**[Part 8 — Engineering reference](#part-8--engineering-reference)**

25. [Runnable method recap](#25-runnable-method-recap)
26. [Input and output contracts](#26-input-and-output-contracts)
27. [Common mistakes and debugging](#27-common-mistakes-and-debugging)
28. [Current LangChain API notes](#28-current-langchain-api-notes)
29. [How this connects to the LEGO-style backend idea](#29-how-this-connects-to-the-lego-style-backend-idea)
30. [When to use each primitive](#30-when-to-use-each-primitive)
31. [Revision cheat sheet](#31-revision-cheat-sheet)
32. [Self-quiz](#32-self-quiz)
33. [Hands-on exercises](#33-hands-on-exercises)

---

## Lecture timeline

| Video time | Topic |
|---|---|
| 0:00 | Introduction: Runnable primitives and LCEL |
| 0:51 | Recap: why LangChain standardised its components |
| 4:29 | Two categories of Runnables |
| 9:33 | `RunnableSequence` |
| 15:00 | `RunnableParallel` |
| 21:55 | `RunnablePassthrough` |
| 30:09 | `RunnableLambda` |
| 39:59 | `RunnableBranch` |
| 50:09 | LangChain Expression Language (LCEL) |
| 54:16 | Conclusion and transition towards RAG |

---

# Part 1 — The bigger picture

> **Sections 1–4.** The previous lecture established the Runnable interface. This lecture introduces the building blocks that use that interface to orchestrate more complex workflows.

## 1. Where Part 2 picks up

In the previous lecture, we built a simplified system from scratch:

- a base `Runnable` abstraction;
- task-specific components such as a model, prompt template and output parser;
- a connector that accepts other Runnables and executes them in sequence.

The important idea was that **every component exposes a common interface**. A component can receive input through `invoke()` and return an output. When one component's output matches the next component's expected input, the two can be connected.

The even more powerful idea was that a connected workflow is itself a Runnable. That means a workflow can be passed into another workflow as if it were an ordinary component.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart LR
    A["Runnable A"] --> B["Runnable B"]
    B --> C["Runnable C"]
    C --> O["Workflow output"]
    subgraph W["The composed workflow is also a Runnable"]
      A
      B
      C
    end
```

This lecture answers the next question:

**What standard building blocks can we use to connect Runnables in different ways?**

The five primitives covered are:

1. `RunnableSequence` — connect steps one after another.
2. `RunnableParallel` — run independent branches using the same input.
3. `RunnablePassthrough` — pass an input forward unchanged.
4. `RunnableLambda` — turn a Python function into a Runnable.
5. `RunnableBranch` — select a path using conditions.

These primitives are not replacements for task-specific components. They are the orchestration tools that help task-specific components work together.

---

## 2. Two categories of Runnables

The lecture divides Runnables into two broad categories.

| Category | Main responsibility | Example |
|---|---|---|
| Task-specific Runnables | Perform a particular task | Chat model, prompt template, retriever, output parser |
| Runnable primitives | Control how other Runnables are connected or executed | Sequence, parallel, branch, lambda, passthrough |

### 2.1 Task-specific Runnables

A task-specific Runnable has a clear job of its own.

Examples:

- A prompt template accepts input variables and produces a formatted prompt.
- A chat model accepts messages or a prompt and generates a model response.
- An output parser accepts a model response and converts it into a desired representation.
- A retriever accepts a query and returns relevant documents.

These components are useful independently. Standardising their interface makes it possible to connect them to other Runnables.

### 2.2 Runnable primitives

A primitive is a reusable orchestration component. Its main job is not to generate a joke, retrieve a document or parse JSON. Its job is to control how other processing steps interact.

For example:

- `RunnableSequence` decides the order in which steps run.
- `RunnableParallel` runs independent branches concurrently.
- `RunnableBranch` decides which branch should run.
- `RunnableLambda` adapts application-specific Python logic into the Runnable system.
- `RunnablePassthrough` forwards data without changing it.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    R["Runnable ecosystem"] --> T["Task-specific Runnables"]
    R --> P["Runnable primitives"]
    T --> T1["Prompt / model / parser / retriever"]
    P --> P1["Sequence / parallel / branch"]
    P --> P2["Lambda / passthrough"]
    T1 --> W["Composable workflow"]
    P1 --> W
    P2 --> W
```

**Mental model:** task-specific Runnables do the work; primitives organise the work.

---

## 3. Task-specific Runnables vs Runnable primitives

Consider a customer-feedback workflow:

1. A prompt template prepares the classification instruction.
2. A chat model classifies the feedback.
3. A parser converts the response into a predictable value.
4. A branch selects the correct next step.
5. A response-generation chain creates the final reply.

The prompt, model and parser are task-specific Runnables. The branch is a primitive because it controls execution based on the classification result.

Another example is a joke-generation workflow:

1. A prompt template asks for a joke.
2. A model generates it.
3. A parser extracts text.
4. A parallel stage preserves the joke and generates an explanation.

The model and prompt perform task-specific work. The sequence and parallel components orchestrate the workflow.

### Why this distinction matters

When designing a workflow, avoid searching for a special built-in chain for every possible use case. First identify the task-specific components you need, then compose them with general-purpose primitives.

A new business requirement often needs a new combination of existing blocks, not a brand-new orchestration class.

---

## 4. Choose the primitive based on the workflow

| Requirement | Primitive to consider | Execution behaviour |
|---|---|---|
| Step B needs the result of step A | `RunnableSequence` | A runs, then B receives A's output |
| Two independent tasks need the same input | `RunnableParallel` | Both branches receive the same input and run concurrently |
| Keep the current value unchanged | `RunnablePassthrough` | Input is returned as output |
| Insert custom Python processing | `RunnableLambda` | A callable is adapted into a Runnable |
| Select a path based on a condition | `RunnableBranch` | The first matching branch runs |

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    Q{"What does the workflow need?"}
    Q -->|"One step depends on the previous result"| S["RunnableSequence"]
    Q -->|"Independent tasks share one input"| P["RunnableParallel"]
    Q -->|"Preserve the current data"| PT["RunnablePassthrough"]
    Q -->|"Run custom Python logic"| L["RunnableLambda"]
    Q -->|"Choose one route"| B["RunnableBranch"]
```

The primitives can be nested. A sequence can contain a parallel stage. A branch can contain a complete sequence. A parallel stage can contain multiple chains. This composability is the central design principle.

---

# Part 2 — Sequential composition

> **Sections 5–7.** `RunnableSequence` connects Runnables in order. The lecture first builds a joke generator and then adds a second model call to explain the joke.

## 5. `RunnableSequence`

`RunnableSequence` connects two or more Runnables so that the output of one becomes the input of the next.

Suppose:

- `R1` is a prompt template.
- `R2` is a chat model.
- `R3` is an output parser.

The data moves through the sequence like this:

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart LR
    I["Input dictionary"] --> R1["PromptTemplate"]
    R1 -->|"PromptValue"| R2["Chat model"]
    R2 -->|"AIMessage"| R3["StrOutputParser"]
    R3 -->|"str"| O["Final output"]
```

The first Runnable receives the initial input. Every later Runnable receives the output produced by the previous Runnable.

### Conceptual execution

```text
Input
  ↓
Runnable 1
  ↓ output of R1
Runnable 2
  ↓ output of R2
Runnable 3
  ↓
Final output
```

There is no fixed limit of three steps. You can compose a longer sequence as long as each step can accept the previous step's output.

### Direct construction vs the pipe operator

You can construct a sequence explicitly:

```python
from langchain_core.runnables import RunnableSequence

# Connect three Runnable components in execution order.
chain = RunnableSequence(
    first=prompt,
    middle=[model],
    last=parser,
)
```

But in everyday code, LCEL's pipe operator is usually cleaner:

```python
# The output of each component is passed to the component on its right.
chain = prompt | model | parser
```

Both forms describe sequential composition. The second form is the style used throughout modern LangChain examples.

---

## 6. Build a joke-generation chain

### Goal

Ask the user for a topic and generate a joke about it.

### Step 1: imports and setup

```python
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence

# Load provider credentials from environment variables.
load_dotenv()

# Create a chat model using a model available to your provider account.
model = ChatOpenAI(model="YOUR_SUPPORTED_OPENAI_MODEL")

# Convert AIMessage output into a plain Python string.
parser = StrOutputParser()
```

Do not hard-code API keys in source files. Store them in environment variables.

### Step 2: create the prompt

```python
# The caller must supply a value for the {topic} placeholder.
joke_prompt = PromptTemplate.from_template(
    "Write a short, funny joke about {topic}."
)
```

### Step 3: connect the components

```python
# Build one sequential Runnable from prompt, model and parser.
joke_chain = RunnableSequence(
    first=joke_prompt,
    middle=[model],
    last=parser,
)
```

Or with LCEL:

```python
# The pipe operator creates the same sequential composition.
joke_chain = joke_prompt | model | parser
```

### Step 4: invoke the complete chain

```python
# Start the chain with the input required by the prompt template.
joke = joke_chain.invoke({"topic": "cricket"})

print(joke)
```

The caller invokes the complete chain once. LangChain handles the intermediate hand-offs.

### Data flow

| Stage | Input | Output |
|---|---|---|
| `joke_prompt` | `{"topic": "cricket"}` | Formatted prompt |
| `model` | Formatted prompt | `AIMessage` |
| `parser` | `AIMessage` | Joke as `str` |
| Application | Joke string | Display or store it |

---

## 7. Extend it into a longer sequence

Now add a second task: explain the joke that was generated in the first step.

### Step 1: create a second prompt

```python
# The second prompt accepts the joke produced by the first chain.
explanation_prompt = PromptTemplate.from_template(
    "Explain the following joke in simple language:\n\n{joke}"
)
```

### Step 2: compose the full sequence

```python
# The first model call generates a joke and the second explains it.
joke_explanation_chain = (
    joke_prompt
    | model
    | parser
    | explanation_prompt
    | model
    | parser
)
```

### Step 3: invoke it once

```python
# Only the initial topic is required by the first prompt.
explanation = joke_explanation_chain.invoke({"topic": "cricket"})

print(explanation)
```

### Full execution flow

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart LR
    I["topic = cricket"] --> P1["Joke prompt"]
    P1 --> M1["Chat model"]
    M1 --> S1["String parser"]
    S1 -->|"Joke string"| P2["Explanation prompt"]
    P2 --> M2["Chat model"]
    M2 --> S2["String parser"]
    S2 --> O["Explanation"]
```

### Why does the final result contain only the explanation?

A sequence returns the output of its final step. The joke is an intermediate result. The second prompt consumes it, and the final parser returns the explanation.

This is correct when the only required output is the explanation. But what if the application needs both the original joke and its explanation? That is the problem solved by combining `RunnableParallel` with `RunnablePassthrough` in a later section.

**Engineering rule:** a sequential chain does not automatically preserve every intermediate value. If a later output must include an earlier value, explicitly carry that value forward.

---

# Part 3 — Parallel composition

> **Sections 8–10.** `RunnableParallel` runs independent branches using the same input and collects their results into a dictionary.

## 8. `RunnableParallel`

`RunnableParallel` is used when multiple tasks are independent and can run at the same time.

It has two essential behaviours:

1. Every configured branch receives the same input.
2. The result of each branch is returned in a dictionary, using the branch name as the key.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    I["One input: AI"] --> P{"RunnableParallel"}
    P --> A["Tweet chain"]
    P --> B["LinkedIn chain"]
    A --> OA["Tweet string"]
    B --> OB["LinkedIn post string"]
    OA --> D["Result dictionary"]
    OB --> D
```

### When is parallel execution appropriate?

Use it when branches do not need one another's results.

For example, given the same topic:

- one model call creates a short social-media post;
- another model call creates a longer professional-network post.

Neither task requires the result of the other.

If branch B requires branch A's output, the tasks are dependent and should not be placed in the same parallel stage. Use a later sequential stage instead.

---

## 9. Build independent social-media branches

### Goal

Accept a topic and generate:

- a short post suitable for X;
- a professional post suitable for LinkedIn.

The two outputs are independent and both use the same topic.

### Step 1: create prompts

```python
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel
from langchain_openai import ChatOpenAI

# Create one model instance for both independent generation tasks.
model = ChatOpenAI(model="YOUR_SUPPORTED_OPENAI_MODEL")

# Ask for a concise post suited to X.
tweet_prompt = PromptTemplate.from_template(
    "Write a concise and engaging X post about {topic}."
)

# Ask for a more detailed professional post.
linkedin_prompt = PromptTemplate.from_template(
    "Write a thoughtful professional LinkedIn post about {topic}."
)

# Convert both model responses to plain strings.
parser = StrOutputParser()
```

### Step 2: create one chain per branch

```python
# This branch generates the X post from the topic.
tweet_chain = tweet_prompt | model | parser

# This branch generates the LinkedIn post from the same topic.
linkedin_chain = linkedin_prompt | model | parser
```

Each branch is itself a Runnable sequence.

### Step 3: create the parallel stage

```python
# Both named branches receive the same input dictionary concurrently.
parallel_chain = RunnableParallel(
    tweet=tweet_chain,
    linkedin=linkedin_chain,
)
```

The names `tweet` and `linkedin` become keys in the final output dictionary.

### Step 4: invoke it

```python
# Provide one topic to both branches.
result = parallel_chain.invoke({"topic": "artificial intelligence"})

# Read the individual branch results by their dictionary keys.
print(result["tweet"])
print(result["linkedin"])
```

### Expected output shape

```python
{
    "tweet": "...short post about artificial intelligence...",
    "linkedin": "...professional post about artificial intelligence...",
}
```

The generated content varies, but the dictionary structure is predictable.

---

## 10. Understand parallel inputs and outputs

A frequent misunderstanding is to think that parallel branches pass results to one another. They do not.

Both branches receive the same original input:

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart LR
    I["{topic: AI}"] --> A["Tweet branch"]
    I --> B["LinkedIn branch"]
    A --> OA["tweet result"]
    B --> OB["linkedin result"]
```

The resulting dictionary is conceptually:

```python
{
    "tweet": tweet_output,
    "linkedin": linkedin_output,
}
```

### Important: parallel does not mean a single model call

If both branches invoke a model, they normally make two separate model requests. Parallelism overlaps their execution time. It does not combine them into one request.

This has practical consequences:

- token usage and provider cost are incurred independently;
- simultaneous calls may hit rate limits or concurrency limits;
- the overall latency is often close to the slowest branch, plus orchestration overhead;
- one failed branch can cause the overall parallel invocation to fail unless you add appropriate error handling or fallbacks.

### A good fit for parallel execution

| Input | Branch 1 | Branch 2 | Why they are independent |
|---|---|---|---|
| Lecture transcript | Notes | Quiz questions | Both can use the original transcript |
| Customer review | Sentiment | Product-feature extraction | Each task can inspect the original review |
| Support ticket | Category | Urgency | Both can analyse the same ticket |
| Research paper | Summary | Glossary | Neither needs the other's output |

### A poor fit

Generating a detailed report and then summarising that report is not parallel. The summary depends on the report. That is a sequential dependency.

---

# Part 4 — Passing data through

> **Sections 11–13.** `RunnablePassthrough` returns the input unchanged. It becomes especially useful when a workflow needs to preserve one value while another branch transforms the same value.

## 11. `RunnablePassthrough`

`RunnablePassthrough` is an identity-like Runnable: it receives an input and returns that same input without transforming it.

Examples:

```python
from langchain_core.runnables import RunnablePassthrough

# Create a Runnable that returns its input unchanged.
passthrough = RunnablePassthrough()

# The integer is returned unchanged.
print(passthrough.invoke(2))

# The dictionary is also returned unchanged.
print(passthrough.invoke({"name": "Nitesh"}))
```

Expected outputs:

```text
2
{'name': 'Nitesh'}
```

It does not print data as a side effect. It **returns** the same data, which the surrounding chain may later collect or transform.

### Why would a no-op component be useful?

A passthrough is useful when a pipeline fans out into multiple branches and one branch must preserve the original value while other branches perform additional work.

That is exactly what happens in the next example.

---

## 12. Preserve the joke while generating its explanation

### The requirement

We already have a sequential chain:

```text
Topic → Generate joke → Explain joke → Final explanation
```

It returns only the explanation because that is the last stage's output.

Now the application needs both values:

- the original joke;
- the explanation of that joke.

### The design

1. Generate the joke.
2. Send the joke into a parallel stage.
3. Branch A uses `RunnablePassthrough` to preserve the joke.
4. Branch B sends the same joke through an explanation chain.
5. Collect both results into a dictionary.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    I["Topic"] --> J["Joke-generation sequence"]
    J -->|"Generated joke"| P{"RunnableParallel"}
    P --> A["RunnablePassthrough"]
    P --> B["Explanation sequence"]
    A --> JA["Original joke"]
    B --> EX["Explanation"]
    JA --> D["{joke, explanation}"]
    EX --> D
```

### Complete implementation

```python
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnablePassthrough,
    RunnableParallel,
)
from langchain_openai import ChatOpenAI

# Create the model used by both generation stages.
model = ChatOpenAI(model="YOUR_SUPPORTED_OPENAI_MODEL")

# Convert model messages into strings.
parser = StrOutputParser()

# Create the prompt that generates a joke from a topic.
joke_prompt = PromptTemplate.from_template(
    "Write a short, funny joke about {topic}."
)

# Create the prompt that explains a supplied joke.
explanation_prompt = PromptTemplate.from_template(
    "Explain the following joke in simple language:\n\n{joke}"
)

# Generate the joke before the parallel stage begins.
joke_generation_chain = joke_prompt | model | parser

# Generate the explanation from the joke string.
explanation_chain = explanation_prompt | model | parser

# Preserve the joke in one branch and explain it in the other.
output_chain = RunnableParallel(
    joke=RunnablePassthrough(),
    explanation=explanation_chain,
)

# Generate the joke first, then collect the joke and its explanation.
final_chain = joke_generation_chain | output_chain

# Start the complete workflow with the initial topic.
result = final_chain.invoke({"topic": "cricket"})

print(result["joke"])
print(result["explanation"])
```

### Trace the changing input shape

| Stage | Input | Output |
|---|---|---|
| Joke prompt | `{"topic": "cricket"}` | Formatted prompt |
| Model + parser | Prompt | Joke string |
| Parallel branch: passthrough | Joke string | Same joke string |
| Parallel branch: explanation | Joke string | Explanation string |
| Parallel collector | Both branch results | `{"joke": ..., "explanation": ...}` |

`PromptTemplate` in this example has a single input variable (`joke`), so it can accept the incoming string directly. For more complicated input shapes, use an explicit mapping step so the input contract is obvious.

---

## 13. Why passthrough is useful in real chains

The same pattern appears in many production workflows.

### Example: preserve retrieved context

A RAG workflow may receive:

```python
{
    "question": "What does the service do?",
    "context": "Relevant retrieved repository documentation...",
}
```

A later branch might:

- preserve the original question;
- generate an answer from the question and context;
- calculate metadata such as the number of retrieved sources.

A passthrough or `RunnablePassthrough.assign()` can help preserve input fields while adding computed fields.

### `RunnablePassthrough()` vs `RunnablePassthrough.assign()`

These are related but different use cases.

| Form | Behaviour |
|---|---|
| `RunnablePassthrough()` | Return the input unchanged |
| `RunnablePassthrough.assign(...)` | Preserve a dictionary and add computed key-value pairs |

Example:

```python
from langchain_core.runnables import RunnablePassthrough

# Preserve the original input dictionary and add a derived field.
add_question_length = RunnablePassthrough.assign(
    question_length=lambda data: len(data["question"])
)

result = add_question_length.invoke(
    {"question": "What is a Runnable?"}
)

# Result contains both the original question and the added length.
print(result)
```

Conceptual output:

```python
{
    "question": "What is a Runnable?",
    "question_length": 19,
}
```

`assign()` is especially useful when later steps need access to both original data and derived results. The current reference describes it as merging the original dictionary with additional fields produced by the supplied mapping. See the [RunnablePassthrough reference](https://reference.langchain.com/python/langchain-core/runnables/passthrough/RunnablePassthrough).

---

# Part 5 — Adding custom Python logic

> **Sections 14–16.** `RunnableLambda` adapts a normal Python function into a Runnable so custom application logic can participate in a LangChain workflow.

## 14. `RunnableLambda`

LangChain provides components for common LLM tasks, but an application also needs its own business logic.

Examples include:

- cleaning a customer review;
- counting words;
- validating a field;
- converting a database record into a prompt input;
- calculating a score;
- selecting or transforming a value.

A normal Python function can do this work. But to compose it directly into a Runnable sequence, it must be Runnable-compatible.

`RunnableLambda` provides that adapter.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart LR
    F["Python function"] --> W["RunnableLambda"]
    W --> R["Runnable component"]
    R --> C["Can be composed with other Runnables"]
```

### Minimal example

```python
from langchain_core.runnables import RunnableLambda

# Define ordinary application logic.
def count_words(text: str) -> int:
    return len(text.split())

# Adapt the function into a Runnable.
word_counter = RunnableLambda(count_words)

# Invoke it using the standard Runnable interface.
word_count = word_counter.invoke("LangChain makes composition easier")

print(word_count)
```

Expected output:

```text
4
```

The important change is not the function's internal logic. It is that the function is now a Runnable and can be composed with other Runnables.

### Use a lambda expression directly

For short logic, a named function may not be necessary:

```python
# Create a Runnable directly from a small anonymous function.
word_counter = RunnableLambda(lambda text: len(text.split()))
```

Use a named function when the logic is substantial, deserves tests, or needs a descriptive name. Use an inline lambda for short transformations that are easy to understand at the call site.

---

## 15. Preprocess customer reviews before an LLM call

### The problem

Imagine a database contains customer reviews, but the text is messy:

```text
<p>THIS phone is GREAT!!! 😍</p>
<p>Battery life is not good though...</p>
```

Sending raw, inconsistent text to a model may make processing less predictable. A preprocessing function can normalise some of the text before it reaches the model.

Possible operations include:

- removing HTML tags;
- decoding HTML entities;
- normalising whitespace;
- converting text to lowercase;
- applying domain-specific text normalisation.

### Step 1: write a normal Python function

```python
import re
from html import unescape

# Clean common markup and whitespace before sentiment analysis.
def clean_review(review: str) -> str:
    # Decode entities such as &amp; into their readable characters.
    cleaned = unescape(review)

    # Replace HTML tags with spaces instead of joining adjacent words.
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)

    # Collapse repeated whitespace into single spaces.
    cleaned = re.sub(r"\s+", " ", cleaned)

    # Normalise casing for this example.
    return cleaned.strip().lower()
```

This is ordinary Python. It is not yet a Runnable.

### Step 2: wrap it

```python
from langchain_core.runnables import RunnableLambda

# Adapt the preprocessing function into a Runnable.
review_cleaner = RunnableLambda(clean_review)
```

### Step 3: compose it with an LLM workflow

```python
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

# Ask the model to classify the cleaned review.
sentiment_prompt = PromptTemplate.from_template(
    "Classify the sentiment of this customer review and explain briefly:\n\n{review}"
)

# Create a model and a parser for the final text output.
model = ChatOpenAI(model="YOUR_SUPPORTED_OPENAI_MODEL")
parser = StrOutputParser()

# Clean the review, format the prompt, call the model and parse the answer.
sentiment_chain = (
    review_cleaner
    | sentiment_prompt
    | model
    | parser
)

# Start with the raw review from the database.
result = sentiment_chain.invoke(
    "<p>THIS phone is GREAT!!! 😍</p>"
)

print(result)
```

### What makes the function composable?

Without `RunnableLambda`, the preprocessing step would need to be invoked manually between the previous and next components.

With `RunnableLambda`, the function follows the same Runnable interface and participates in the pipeline.

**Important data-quality note:** the example demonstrates where custom preprocessing belongs. Do not blindly remove punctuation, emojis or negation words in a sentiment system. These may carry important sentiment information. Preprocessing rules should be tested against the actual task and dataset.

---

## 16. Generate a joke and calculate its word count

The lecture's second `RunnableLambda` example extends the joke workflow.

### Requirement

Generate a joke and return two things:

1. The joke itself.
2. The number of words in the joke.

The word count is deterministic application logic. There is no reason to spend an LLM call asking the model to count its own output.

### Step 1: build the joke-generation chain

```python
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnableSequence,
    RunnableParallel,
    RunnablePassthrough,
    RunnableLambda,
)
from langchain_openai import ChatOpenAI

# Create the prompt that generates a joke from a supplied topic.
joke_prompt = PromptTemplate.from_template(
    "Write a short joke about {topic}."
)

# Create the model and convert its message into a string.
model = ChatOpenAI(model="YOUR_SUPPORTED_OPENAI_MODEL")
parser = StrOutputParser()

# Generate one joke before calculating any derived information.
joke_generation_chain = joke_prompt | model | parser
```

### Step 2: define word-count logic

```python
# Count whitespace-separated tokens in the supplied text.
def count_words(text: str) -> int:
    return len(text.split())
```

### Step 3: create a parallel stage

```python
# Preserve the joke and calculate its word count independently.
result_parallel = RunnableParallel(
    joke=RunnablePassthrough(),
    word_count=RunnableLambda(count_words),
)
```

Both branches receive the same joke string:

- `joke` returns the string unchanged.
- `word_count` returns an integer derived from that string.

### Step 4: compose the complete chain

```python
# Generate a joke, then fan out into the two result branches.
final_chain = joke_generation_chain | result_parallel

# Provide the initial topic and receive both outputs.
result = final_chain.invoke({"topic": "artificial intelligence"})

print(f"Joke: {result['joke']}")
print(f"Word count: {result['word_count']}")
```

### Complete data flow

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    I["Topic"] --> J["Prompt → model → parser"]
    J -->|"Joke string"| P{"RunnableParallel"}
    P --> A["RunnablePassthrough"]
    P --> B["RunnableLambda: count_words"]
    A --> OA["joke: str"]
    B --> OB["word_count: int"]
    OA --> D["Result dictionary"]
    OB --> D
```

### Word counting is a small but important example

`len(text.split())` counts whitespace-separated pieces. It is adequate for a simple demonstration, but it is not a sophisticated linguistic word-count algorithm. For example, punctuation remains attached to tokens and language-specific tokenisation rules are not considered.

The architectural lesson is more important than the counting algorithm: deterministic transformations should generally be implemented as ordinary code rather than delegated to an LLM.

---

# Part 6 — Conditional routing

> **Sections 17–20.** `RunnableBranch` is the conditional primitive. It behaves like an if/elif/else structure and invokes the first matching branch.

## 17. `RunnableBranch`

`RunnableBranch` selects a Runnable based on one or more conditions.

Its structure resembles:

```python
def route(input):
    if condition_one(input):
        return branch_one.invoke(input)
    elif condition_two(input):
        return branch_two.invoke(input)
    else:
        return default_branch.invoke(input)
```

The constructor receives:

- ordered `(condition, runnable)` pairs;
- a final default Runnable.

Conditions are checked in order. The first condition that evaluates to `True` determines the selected branch. If no condition matches, the default branch runs.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    I["Input"] --> C1{"Condition 1?"}
    C1 -->|"True"| A["Branch 1"]
    C1 -->|"False"| C2{"Condition 2?"}
    C2 -->|"True"| B["Branch 2"]
    C2 -->|"False"| D["Default branch"]
    A --> O["Selected output"]
    B --> O
    D --> O
```

Unlike `RunnableParallel`, a branch does not run every possible path. It chooses one route for the current input.

---

## 18. Email classification: a practical routing use case

Suppose an application receives customer emails. Each email may be:

- a complaint;
- a refund request;
- a general question.

Each category requires a different action.

| Email category | Appropriate route |
|---|---|
| Complaint | Send to customer support workflow |
| Refund request | Start the refund-review workflow |
| General question | Send to the chatbot response workflow |

The workflow can first classify the incoming email and then route it:

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    E["Customer email"] --> C["Classification prompt + model + parser"]
    C --> B{"RunnableBranch"}
    B -->|"complaint"| S["Support workflow"]
    B -->|"refund"| R["Refund workflow"]
    B -->|"general"| G["Chatbot workflow"]
    B -->|"unexpected value"| F["Fallback / manual review"]
```

### Why this needs a branch

The application must choose an action based on the email category. Running all three workflows would be wasteful and could trigger inappropriate actions.

A real financial or customer-account action should also have validation, authorisation and safeguards outside the model's classification decision. A category prediction alone should not be treated as permission to execute a sensitive transaction.

---

## 19. Summarise a report only when it is too long

This is the lecture's code example.

### Goal

1. Accept a topic.
2. Generate a report.
3. Count the words in the report.
4. If the report exceeds a threshold, summarise it.
5. Otherwise, return the report unchanged.

The lecture first demonstrates a 500-word threshold and later lowers it to 300 words to make the summarisation branch execute during the demo. The example below uses a configurable threshold.

### Step 1: create the prompts and model

```python
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnableSequence,
    RunnableBranch,
    RunnablePassthrough,
)
from langchain_openai import ChatOpenAI

# Generate a detailed report from a topic.
report_prompt = PromptTemplate.from_template(
    "Write a detailed report about {topic}."
)

# Summarise a report that exceeds the word limit.
summary_prompt = PromptTemplate.from_template(
    "Summarise the following report clearly and preserve its key points:\n\n{text}"
)

# Create one chat model and a parser for plain-text output.
model = ChatOpenAI(model="YOUR_SUPPORTED_OPENAI_MODEL")
parser = StrOutputParser()
```

### Step 2: create the report-generation chain

```python
# Produce a plain-text report from the initial topic.
report_generation_chain = report_prompt | model | parser
```

### Step 3: create the summarisation chain

```python
# Accept the report text and return a plain-text summary.
summarisation_chain = summary_prompt | model | parser
```

### Step 4: define the condition and branches

```python
# Set the maximum number of words allowed before summarisation.
WORD_LIMIT = 500

# Summarise long reports and return shorter reports unchanged.
length_branch = RunnableBranch(
    (
        lambda report: len(report.split()) > WORD_LIMIT,
        summarisation_chain,
    ),
    RunnablePassthrough(),
)
```

Read it as:

- First condition: does the report contain more than `WORD_LIMIT` whitespace-separated words?
- If yes: run `summarisation_chain`.
- Otherwise: run `RunnablePassthrough()` and return the report unchanged.

### Step 5: connect generation to conditional routing

```python
# Generate the report first, then choose whether to summarise it.
final_report_chain = report_generation_chain | length_branch

# Start the complete workflow with a topic.
final_result = final_report_chain.invoke(
    {"topic": "Renewable energy in India"}
)

print(final_result)
```

### Complete branch diagram

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    I["Topic"] --> R["Report prompt → model → parser"]
    R --> C{"Word count > 500?"}
    C -->|"Yes"| S["Summary prompt → model → parser"]
    C -->|"No"| P["RunnablePassthrough"]
    S --> O["Final report output"]
    P --> O
```

### What happens at the boundary?

The condition is `>` rather than `>=`.

- 501 words: summarisation branch runs.
- 500 words: default branch runs.
- 300 words: default branch runs.

This small detail matters. Conditions should express the exact business rule, including boundary behaviour.

### Why is the default branch `RunnablePassthrough()`?

The default case does not need any additional processing. It should return the original report. `RunnablePassthrough` gives the branch a valid Runnable that does exactly that.

---

## 20. How the branch decides what runs

A branch receives the input produced by the previous stage. In the report example, the preceding chain returns a string, so each condition receives that string.

```python
# The branch condition receives the report text as its argument.
condition = lambda report: len(report.split()) > WORD_LIMIT
```

The branch then invokes the selected Runnable with the same input.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
sequenceDiagram
    participant App as Application
    participant G as Report generation chain
    participant B as RunnableBranch
    participant S as Summary chain
    participant P as Passthrough

    App->>G: invoke(topic)
    G-->>B: report string
    B->>B: Evaluate word-count condition
    alt Report exceeds limit
        B->>S: invoke(report)
        S-->>App: summary string
    else Report is within limit
        B->>P: invoke(report)
        P-->>App: original report
    end
```

### Condition order matters

If multiple conditions could match, the first matching branch is chosen. Therefore, order branches from the most specific rule to the more general rule when overlap is possible.

### Branch conditions should be deterministic where possible

A simple length check is deterministic. An LLM-generated classification may be uncertain. If a branch depends on model output:

- constrain the output format;
- validate the parsed value;
- define a default route;
- avoid allowing an untrusted label to trigger sensitive actions without further checks.

---

# Part 7 — LCEL and composition

> **Sections 21–24.** LCEL provides a declarative way to describe Runnable composition. The pipe operator is the common shorthand for sequential composition.

## 21. Why the pipe operator exists

Across all the examples, `RunnableSequence` appears repeatedly:

- prompt → model → parser;
- prompt → model → parser → another prompt → model → parser;
- two separate sequences inside a `RunnableParallel`;
- a sequence followed by a passthrough/parallel stage;
- report generation followed by a `RunnableBranch`.

Sequential composition is so common that repeatedly constructing `RunnableSequence` objects explicitly becomes verbose.

Instead of writing:

```python
chain = RunnableSequence(
    first=prompt,
    middle=[model],
    last=parser,
)
```

we can write:

```python
# The pipe operator creates sequential Runnable composition.
chain = prompt | model | parser
```

This is shorter and makes the execution order immediately visible.

---

## 22. LCEL is declarative composition

LCEL stands for **LangChain Expression Language**.

It is a declarative way to compose Runnables. In other words, we describe the desired flow by connecting components rather than manually invoking every component and passing each intermediate value ourselves.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart LR
    A["Prompt"] --> B["Model"]
    B --> C["Parser"]
    C --> D["Final string"]
```

The code expresses that graph:

```python
chain = prompt | model | parser
```

### Declarative vs manual orchestration

**Manual orchestration:**

```python
# Format the prompt manually.
prompt_value = prompt.invoke({"topic": "AI"})

# Invoke the model manually with the formatted prompt.
model_message = model.invoke(prompt_value)

# Parse the response manually.
result = parser.invoke(model_message)
```

**Declarative composition:**

```python
# Define the pipeline once and invoke the complete workflow.
chain = prompt | model | parser
result = chain.invoke({"topic": "AI"})
```

The components still do their own work. LCEL describes how they are connected and lets the Runnable system coordinate execution.

### The pipe operator is not a shell pipe

In Python, `|` is an operator. LangChain Runnables implement composition behaviour for it. In an LCEL expression, it means: pass the left Runnable's output into the right Runnable.

It does not mean that arbitrary Python values can always be connected without conversion. The input and output contracts still have to match.

---

## 23. Compose sequence, parallel, passthrough, lambda and branch

LCEL is the common language for connecting the primitives and task-specific Runnables.

### Sequential composition

```python
# Run the prompt, model and parser in order.
sequence = prompt | model | parser
```

### Parallel composition

```python
from langchain_core.runnables import RunnableParallel

# Run both branches with the same incoming input.
parallel = RunnableParallel(
    first=first_chain,
    second=second_chain,
)
```

### Passthrough inside a parallel composition

```python
from langchain_core.runnables import RunnablePassthrough

# Preserve the incoming value while another branch transforms it.
parallel = RunnableParallel(
    original=RunnablePassthrough(),
    processed=processing_chain,
)
```

### Custom function in a sequence

```python
from langchain_core.runnables import RunnableLambda

# Convert custom Python logic into a composable step.
normalise = RunnableLambda(lambda text: text.strip().lower())

# Run custom normalisation before the prompt.
chain = normalise | prompt | model | parser
```

### Conditional composition

```python
from langchain_core.runnables import RunnableBranch, RunnablePassthrough

# Route long input to one chain and short input to the default.
branch = RunnableBranch(
    (lambda text: len(text.split()) > 500, summary_chain),
    RunnablePassthrough(),
)

# Generate a report, then decide what to do with it.
chain = report_chain | branch
```

The primitives can be combined because they all follow the Runnable contract.

---

## 24. Current LCEL behaviour: dictionaries and parallel stages

The lecture presents the pipe operator primarily as a shorthand for `RunnableSequence`. That is the key idea to retain.

There is also an important current-API detail: **a dictionary of Runnables inside a sequence is coerced into a `RunnableParallel`.** You do not need a separate parallel operator such as `&`.

For example:

```python
from langchain_core.runnables import RunnableLambda

# Add one to the incoming number.
add_one = RunnableLambda(lambda value: value + 1)

# Create two independent transformations of the same value.
parallel_outputs = add_one | {
    "double": RunnableLambda(lambda value: value * 2),
    "triple": RunnableLambda(lambda value: value * 3),
}

# The dictionary on the right is treated as RunnableParallel.
result = parallel_outputs.invoke(3)
print(result)
```

Conceptual output:

```python
{
    "double": 8,
    "triple": 12,
}
```

Why those numbers?

1. `add_one` transforms the initial `3` into `4`.
2. The parallel mapping receives `4` as its shared input.
3. The `double` branch returns `8`.
4. The `triple` branch returns `12`.
5. The outputs are collected into a dictionary.

The explicit form is also available:

```python
# These forms describe the same parallel mapping.
parallel_stage = RunnableParallel(
    double=RunnableLambda(lambda value: value * 2),
    triple=RunnableLambda(lambda value: value * 3),
)
```

### Historical note about the lecture

The lecture speculates that future versions might introduce a special declarative syntax for parallel execution, perhaps something resembling `R1 & R2`.

For current LangChain usage, do not assume that `&` is the supported parallel operator. The documented approach is `RunnableParallel(...)` or a dictionary of Runnables inside a sequence. The pipe operator remains the standard shorthand for sequential composition.

See the current [Runnable composition reference](https://reference.langchain.com/python/langchain-core/runnables) for the documented sequence and parallel composition patterns.

---

# Part 8 — Engineering reference

## 25. Runnable method recap

The previous lecture introduced the common Runnable interface. The primitives in this lecture use the same interface, so the common execution methods remain available.

| Method | Purpose | Typical use |
|---|---|---|
| `invoke(input)` | Process one input synchronously | A normal request/response call |
| `ainvoke(input)` | Process one input asynchronously | Async application code |
| `batch(inputs)` | Process multiple inputs | Bulk or offline processing |
| `abatch(inputs)` | Process multiple inputs asynchronously | Async bulk processing |
| `stream(input)` | Yield output chunks as they become available | Streaming output to a client |
| `astream(input)` | Asynchronous streaming | Async web endpoints or UI streaming |

Example:

```python
# Invoke the chain once.
one_result = chain.invoke({"topic": "AI"})

# Process several independent inputs through the chain.
several_results = chain.batch(
    [
        {"topic": "AI"},
        {"topic": "databases"},
        {"topic": "football"},
    ]
)
```

A composed Runnable sequence exposes the common Runnable operations. The underlying implementation and provider integrations determine how efficiently each operation is performed.

---

## 26. Input and output contracts

Composable pipelines depend on compatible data shapes.

For example:

```text
PromptTemplate
    Input:  dict with topic
    Output: PromptValue

Chat model
    Input:  PromptValue or supported message input
    Output: AIMessage

StrOutputParser
    Input:  AIMessage
    Output: str
```

A sequence is valid only if the next step can accept the previous step's output.

### Parallel contracts

Each branch receives the same input. The branches may return different output types:

```python
{
    "joke": "...",          # str
    "word_count": 12,       # int
}
```

That is acceptable. A parallel result is a dictionary whose values can have different types.

### Branch contracts

All possible branches should return compatible output shapes when the downstream caller expects one stable result type.

For example, if one branch returns a string and another returns a dictionary, the caller must be prepared to handle both shapes. In production applications, consistent output contracts make the rest of the system easier to reason about.

### Use adapters when the shapes do not match

Suppose a function expects a string but receives a dictionary. Do not hide the mismatch. Add a small transformation step that explicitly selects the required field or builds the expected input mapping.

```python
from langchain_core.runnables import RunnableLambda

# Adapt a dictionary into the string required by the next component.
extract_question = RunnableLambda(lambda data: data["question"])

# The next Runnable receives only the question string.
chain = extract_question | question_processing_chain
```

This is the Runnable equivalent of an adapter in ordinary software design.

---

## 27. Common mistakes and debugging

### Mistake 1: using parallel execution for dependent tasks

If step B requires the output of step A, they belong in a sequence.

```python
# Correct: the summary depends on the generated report.
chain = report_chain | summary_chain
```

### Mistake 2: assuming branches share intermediate outputs

`RunnableParallel` passes the same input to each branch. One branch does not automatically receive another branch's result.

Use a later merge stage if a task depends on multiple branch results.

### Mistake 3: expecting a sequence to return every intermediate result

A sequence returns its final step's output. Use a parallel fan-out with passthrough, or explicitly carry values forward, when multiple results must be returned.

### Mistake 4: thinking passthrough prints the input

`RunnablePassthrough` returns its input unchanged. The application or a later chain decides how to display it.

### Mistake 5: treating every Python function as a Runnable

A regular function is not automatically a Runnable object. Wrap it with `RunnableLambda` when it needs to participate in explicit Runnable composition.

### Mistake 6: asking an LLM to perform simple deterministic work

For word counts, string normalisation, field extraction or basic calculations, ordinary Python is often more accurate, cheaper and easier to test.

### Mistake 7: forgetting the default branch

A branch needs a defined fallback for inputs that do not match any condition. Choose a meaningful default rather than leaving an unexpected case undefined.

### Mistake 8: using the wrong threshold operator

`len(text.split()) > 500` and `len(text.split()) >= 500` behave differently for a 500-word input. Be explicit about boundary conditions.

### Mistake 9: assuming a valid classification is necessarily correct

A parser can validate a response's structure without guaranteeing that the model interpreted the email or review correctly. Validate high-impact decisions independently.

### Mistake 10: assuming the pipe operator connects arbitrary incompatible data

LCEL makes composition concise, but it does not remove input/output contracts. Inspect the output type of the left side and the expected input of the right side.

### Debugging checklist

When a composed workflow fails, inspect:

1. Initial input — are all prompt variables present?
2. First Runnable output — what exact type and shape does it return?
3. Next Runnable input — does the next component accept that value?
4. Parallel branches — are all branches receiving the intended common input?
5. Dictionary keys — do they match the names expected by later steps?
6. Branch conditions — are they receiving the expected value and returning a Boolean?
7. Default branch — does it handle unexpected values safely?
8. External operations — did a provider call fail because of a timeout, rate limit or invalid request?

---

## 28. Current LangChain API notes

The examples in this document use the current package layout for Runnable primitives.

### Imports

| Component | Import |
|---|---|
| `RunnableSequence` | `from langchain_core.runnables import RunnableSequence` |
| `RunnableParallel` | `from langchain_core.runnables import RunnableParallel` |
| `RunnablePassthrough` | `from langchain_core.runnables import RunnablePassthrough` |
| `RunnableLambda` | `from langchain_core.runnables import RunnableLambda` |
| `RunnableBranch` | `from langchain_core.runnables import RunnableBranch` |
| `PromptTemplate` | `from langchain_core.prompts import PromptTemplate` |
| `StrOutputParser` | `from langchain_core.output_parsers import StrOutputParser` |
| `ChatOpenAI` | `from langchain_openai import ChatOpenAI` |

Install the packages used by the examples:

```bash
pip install -U langchain-core langchain-openai python-dotenv
```

### Important current behaviour

- `RunnableSequence` is commonly created with the `|` operator.
- `RunnableParallel` runs a mapping of Runnables concurrently and returns a mapping of their outputs.
- A dictionary of Runnables inside a sequence is coerced into a parallel stage.
- `RunnablePassthrough()` returns the input unchanged. Its `assign()` method can preserve a dictionary while adding fields.
- `RunnableLambda` adapts Python callables for composition. It is best suited to logic that does not need to support streaming chunk by chunk.
- `RunnableBranch` checks conditions in order and runs the first matching branch, or its default branch.

### Streaming nuance for `RunnableLambda`

`RunnableLambda` is convenient for ordinary input-to-output transformations. However, it is not the best choice for arbitrary logic that must process and emit streaming chunks as they arrive. The current reference recommends `RunnableGenerator` for custom chunk-oriented streaming behaviour. A `RunnableSequence` can preserve streaming through components that support the relevant transformation interface, but a blocking component can delay when output streaming begins.

This is an implementation detail worth learning before building a token-streaming user interface.

### Official references

- [Runnable overview and composition](https://reference.langchain.com/python/langchain-core/runnables)
- [RunnableSequence](https://reference.langchain.com/python/langchain-core/runnables/base/RunnableSequence)
- [RunnableParallel](https://reference.langchain.com/python/langchain-core/runnables/base/RunnableParallel)
- [RunnablePassthrough](https://reference.langchain.com/python/langchain-core/runnables/passthrough/RunnablePassthrough)
- [RunnableLambda](https://reference.langchain.com/python/langchain-core/runnables/base/RunnableLambda)
- [RunnableBranch](https://reference.langchain.com/python/langchain-core/runnables/branch/RunnableBranch)

---

## 29. How this connects to the LEGO-style backend idea

The Runnable abstraction is interesting beyond LangChain because it demonstrates a general software-design principle:

**Standardise the contract of small components so that larger workflows can be assembled by composition.**

A backend platform could use a similar architecture. Imagine reusable components for:

- validating an HTTP request;
- loading a database record;
- checking permissions;
- calling an external API;
- transforming a payload;
- publishing an event;
- persisting a result.

Each component would expose a clearly defined input and output contract. A workflow builder could then connect compatible components into a larger process.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart LR
    A["Validate request"] --> B["Load record"]
    B --> C["Check permissions"]
    C --> D["Call service"]
    D --> E["Persist result"]
    E --> F["Return response"]
```

The important point is not that every backend function must literally inherit from LangChain's `Runnable`. The transferable idea is the standardised contract and composable execution model.

### What a backend component contract might define

| Contract element | Why it matters |
|---|---|
| Input schema | The component knows exactly what it accepts |
| Output schema | The next component knows what it receives |
| Error model | Failures can be handled consistently |
| Sync/async behaviour | The workflow can be executed in the appropriate runtime |
| Timeout and retry policy | External dependencies can fail safely |
| Observability metadata | Execution can be traced and debugged |
| Side-effect declaration | A workflow builder can distinguish pure transforms from database writes or external actions |

### One critical design lesson

A common interface should not mean that every component has identical behaviour. It means components are interacted with consistently while retaining their own responsibilities.

For example, a database write and a pure string transformation can both implement a common execution interface, but their side effects, error semantics and retry safety are different. A generic workflow engine must preserve those differences rather than hiding them.

### Where composition becomes powerful

If a reusable workflow is itself treated as a component, it can be nested inside a larger workflow:

```text
Reusable authentication workflow
              ↓
Reusable order-validation workflow
              ↓
Reusable payment workflow
              ↓
Reusable notification workflow
```

This is the same compositional insight as the Runnable model: a group of components can form a higher-level component, and that higher-level component can be composed again.

---

## 30. When to use each primitive

| Primitive | Use it when | Typical input | Typical output |
|---|---|---|---|
| `RunnableSequence` | A later step depends on an earlier step | One value or mapping | Final step's output |
| `RunnableParallel` | Independent tasks need the same input | One shared value or mapping | Dictionary of branch outputs |
| `RunnablePassthrough` | A value must remain unchanged | Any supported input | Same value |
| `RunnableLambda` | Custom Python logic must join the pipeline | Function-specific input | Function return value |
| `RunnableBranch` | Conditions select one of several paths | Value checked by conditions | Selected branch's output |

### One combined workflow

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    I["User input"] --> L["RunnableLambda: validate and normalise"]
    L --> S["RunnableSequence: prompt → model → parser"]
    S --> P{"RunnableParallel"}
    P --> A["RunnablePassthrough: preserve original result"]
    P --> B["RunnableLambda: derive metadata"]
    A --> D["Combined dictionary"]
    B --> D
    D --> C{"RunnableBranch"}
    C -->|"condition matched"| X["Special handling chain"]
    C -->|"otherwise"| Y["Default handling"]
    X --> O["Final output"]
    Y --> O
```

This example illustrates how primitives fit together. It is not a prescription to use all five in every application. Add a primitive only when its execution behaviour solves a real requirement.

---

## 31. Revision cheat sheet

### One-line definitions

| Term | Meaning |
|---|---|
| Task-specific Runnable | A Runnable that performs a particular task, such as prompting, model inference or parsing |
| Runnable primitive | A reusable building block that orchestrates or transforms other Runnable work |
| `RunnableSequence` | Runs Runnables in order, passing each output to the next |
| `RunnableParallel` | Runs multiple branches with the same input and collects their outputs |
| `RunnablePassthrough` | Returns its input unchanged |
| `RunnablePassthrough.assign` | Preserves a dictionary and adds computed fields |
| `RunnableLambda` | Converts a Python callable into a Runnable |
| `RunnableBranch` | Chooses the first branch whose condition is true, otherwise the default |
| LCEL | LangChain Expression Language, a declarative way to compose Runnables |
| Pipe operator (`|`) | Builds sequential composition |

### Most important syntax patterns

**Sequential chain**

```python
chain = prompt | model | parser
```

**Explicit sequence**

```python
chain = RunnableSequence(
    first=prompt,
    middle=[model],
    last=parser,
)
```

**Parallel chain**

```python
parallel = RunnableParallel(
    first=first_chain,
    second=second_chain,
)
```

**Passthrough**

```python
passthrough = RunnablePassthrough()
```

**Passthrough with extra fields**

```python
with_metadata = RunnablePassthrough.assign(
    length=lambda data: len(data["text"])
)
```

**Custom Python function**

```python
custom_step = RunnableLambda(my_function)
```

**Conditional branch**

```python
branch = RunnableBranch(
    (condition_one, chain_one),
    (condition_two, chain_two),
    default_chain,
)
```

**Dictionary-coerced parallel stage**

```python
parallel = some_runnable | {
    "first": first_chain,
    "second": second_chain,
}
```

### Mental model

```text
Sequence    = output of A goes into B
Parallel    = same input goes into A and B
Passthrough = return the input unchanged
Lambda      = turn custom Python logic into a Runnable
Branch      = condition chooses which path runs
```

---

## 32. Self-quiz

Try answering these without looking at the explanations above.

### Questions

1. What are the two broad categories of Runnables introduced in this lecture?
2. What is the difference between a task-specific Runnable and a Runnable primitive?
3. What does `RunnableSequence` do?
4. In a sequence, where does each Runnable after the first get its input?
5. Why does the joke-and-explanation sequence return only the explanation?
6. What problem does `RunnableParallel` solve?
7. What input does each parallel branch receive?
8. What is the output shape of `RunnableParallel(tweet=..., linkedin=...)`?
9. Does parallel execution mean both branches share a single LLM API request?
10. Why is report generation followed by summarisation not a parallel workflow?
11. What does `RunnablePassthrough` return?
12. Why is passthrough useful in the joke-plus-explanation example?
13. What is the difference between `RunnablePassthrough()` and `RunnablePassthrough.assign()`?
14. What does `RunnableLambda` do?
15. Why is word counting a good example of custom Python logic rather than an LLM task?
16. What does `len(text.split())` actually count?
17. What is `RunnableBranch` used for?
18. What does a `RunnableBranch` receive in its constructor?
19. What happens if multiple branch conditions could match?
20. What happens if no branch condition matches?
21. In the report example, what happens when the report has exactly 500 words if the condition uses `> 500`?
22. What does LCEL stand for?
23. What does `prompt | model | parser` mean?
24. Does the pipe operator remove the need to match input and output types?
25. What does a dictionary of Runnables inside a sequence represent in current LCEL?
26. Why should you not use an imaginary `&` operator for parallel composition?
27. Why might `RunnableLambda` not be ideal for custom chunk-by-chunk streaming logic?
28. What is the deeper architectural idea shared by Runnables and a LEGO-like backend component system?

### Answers

1. Task-specific Runnables and Runnable primitives.
2. A task-specific Runnable performs a defined task. A primitive controls how other Runnables are connected or executed.
3. It executes Runnables sequentially, passing the previous output into the next step.
4. It receives the output of the immediately preceding Runnable.
5. A sequence returns the output of its last step. The joke is an intermediate value consumed by the explanation stage.
6. It runs independent branches concurrently using the same input and collects their outputs.
7. Each branch receives the same original input to the parallel stage.
8. A dictionary with `tweet` and `linkedin` keys.
9. No. They are generally separate invocations whose execution overlaps.
10. Summarisation depends on the report, so the report must exist first.
11. The same input unchanged.
12. It preserves the joke while another branch generates the explanation.
13. The first returns the original input. The second preserves an input dictionary and adds computed fields.
14. It wraps a Python callable as a Runnable so it can be composed with other Runnables.
15. Word counting is deterministic and can be performed by ordinary code without an additional model request.
16. Whitespace-separated tokens, not necessarily linguistically correct words.
17. Conditional routing: selecting a branch based on a condition.
18. Ordered `(condition, runnable)` pairs followed by a default Runnable.
19. The first condition that evaluates to `True` is selected.
20. The default branch runs.
21. The condition is false, so the default passthrough returns the original report.
22. LangChain Expression Language.
23. Format the prompt, call the model, then parse the model response in order.
24. No. The output of one step must still be acceptable to the next step.
25. A parallel mapping. The dictionary is coerced into a `RunnableParallel`.
26. It is not the documented parallel-composition operator. Use `RunnableParallel` or a dictionary mapping of Runnables.
27. `RunnableLambda` is best suited to ordinary input-to-output logic. Use a streaming-oriented abstraction such as `RunnableGenerator` for chunk-processing logic.
28. Standardising component contracts so small reusable pieces and composed workflows can be connected and nested.

---

## 33. Hands-on exercises

### Exercise 1 — Simple sequential chain

Create a chain that accepts a subject and generates a short explanation.

Requirements:

- use `PromptTemplate`;
- use a chat model;
- use `StrOutputParser`;
- compose with `|`;
- invoke the complete chain once.

### Exercise 2 — Multi-step sequence

Build a chain that:

1. accepts a technical topic;
2. generates a detailed explanation;
3. creates a short summary of the explanation;
4. generates three flashcards from the summary.

Do not manually invoke intermediate stages.

### Exercise 3 — Parallel social content

Given one topic, generate:

- an X post;
- a LinkedIn post;
- a short email newsletter introduction.

Use `RunnableParallel` and return a dictionary with three named keys.

### Exercise 4 — Preserve both values

Generate a joke and then its explanation. Return both the joke and the explanation in a dictionary.

Use:

- one sequential joke-generation chain;
- one parallel stage;
- `RunnablePassthrough` for the original joke.

### Exercise 5 — Add deterministic metadata

Extend Exercise 4 to include:

- word count;
- character count;
- whether the text contains a question mark.

Use `RunnableLambda` for the calculations. Do not ask the LLM to calculate them.

### Exercise 6 — Preprocess text

Build a preprocessing function for customer reviews. Add it to a sentiment chain using `RunnableLambda`.

Be careful not to remove negation words such as `not` or sentiment cues without testing.

### Exercise 7 — Conditional summarisation

Generate a report. If it exceeds 400 whitespace-separated words, summarise it. Otherwise, return it unchanged.

Test the exact boundary cases:

- 399 words;
- 400 words;
- 401 words.

### Exercise 8 — Support-ticket routing

Classify a support ticket as one of:

- `billing`;
- `technical`;
- `account`.

Use `RunnableBranch` to route to the matching handler. Add a default path for unknown or invalid categories.

### Exercise 9 — Combine all five primitives

Create a workflow that:

1. normalises incoming text with `RunnableLambda`;
2. generates an answer using a sequential chain;
3. uses `RunnableParallel` to preserve the answer and calculate metadata;
4. uses `RunnableBranch` to choose a long-answer or short-answer handler;
5. returns a consistent final dictionary.

### Exercise 10 — Apply the architecture outside LangChain

Design a small backend workflow from reusable components:

- validate request;
- load a record;
- check permissions;
- update a record;
- publish an event.

For every component, specify its input type, output type, possible errors and side effects. Then sketch how a composed workflow could itself be reused as a higher-level component.

---

**End of Part 2 notes.** The next step in the playlist moves from the Runnable abstraction and its composition primitives toward building practical RAG applications.
