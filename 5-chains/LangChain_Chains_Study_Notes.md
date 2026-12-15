# LangChain Chains

> Detailed study notes on LangChain chains: why pipelines matter, how LCEL connects components, and how to build simple, sequential, parallel and conditional chains.
>
> **Lecture scope:** This is the first Chains lecture. It focuses on the fundamentals and common chain shapes. The deeper mechanics of `Runnable`, `RunnableSequence`, and LCEL are intentionally left for the next lecture.

---

## Contents

**[Part 1 — Foundations](#part-1--foundations)**

1. [The big picture: why chains exist](#1-the-big-picture-why-chains-exist)
2. [What is a chain?](#2-what-is-a-chain)
3. [Three pipeline shapes](#3-three-pipeline-shapes)

**[Part 2 — LCEL and the simple chain](#part-2--lcel-and-the-simple-chain)**

4. [The components of a basic chain](#4-the-components-of-a-basic-chain)
5. [Build the first chain](#5-build-the-first-chain)
6. [What happens when `invoke()` runs?](#6-what-happens-when-invoke-runs)
7. [Visualise a chain](#7-visualise-a-chain)

**[Part 3 — Sequential chains](#part-3--sequential-chains)**

8. [The report-to-summary use case](#8-the-report-to-summary-use-case)
9. [Build a sequential chain](#9-build-a-sequential-chain)
10. [Understand the data flowing between steps](#10-understand-the-data-flowing-between-steps)

**[Part 4 — Parallel chains](#part-4--parallel-chains)**

11. [The notes-and-quiz use case](#11-the-notes-and-quiz-use-case)
12. [`RunnableParallel`](#12-runnableparallel)
13. [Merge parallel outputs](#13-merge-parallel-outputs)
14. [When parallel execution actually helps](#14-when-parallel-execution-actually-helps)

**[Part 5 — Conditional chains](#part-5--conditional-chains)**

15. [The sentiment-based response use case](#15-the-sentiment-based-response-use-case)
16. [Build a reliable classification step](#16-build-a-reliable-classification-step)
17. [`RunnableBranch`](#17-runnablebranch)
18. [Why `RunnableLambda` is needed for custom logic](#18-why-runnablelambda-is-needed-for-custom-logic)
19. [Preserve the original input across a branch](#19-preserve-the-original-input-across-a-branch)

**[Part 6 — Engineering reference](#part-6--engineering-reference)**

20. [Sequential vs parallel vs conditional](#20-sequential-vs-parallel-vs-conditional)
21. [Common mistakes and debugging](#21-common-mistakes-and-debugging)
22. [Current LangChain API notes](#22-current-langchain-api-notes)
23. [How chains connect to RepoLens and Threadline](#23-how-chains-connect-to-repolens-and-threadline)
24. [Revision cheat sheet](#24-revision-cheat-sheet)
25. [Self-quiz](#25-self-quiz)
26. [Hands-on exercises](#26-hands-on-exercises)

---

## Lecture timeline

| Video time | Topic |
|---|---|
| 0:00 | Introduction and why Chains are important |
| 0:47 | Recap: Models, Prompts and structured output |
| 2:43 | What chains are and why we need them |
| 6:40 | Sequential, parallel and conditional pipeline shapes |
| 8:16 | First simple chain |
| 13:31 | Inspecting a chain with `get_graph()` |
| 14:32 | Sequential chain: detailed report → five-point summary |
| 19:42 | Parallel chain: notes + quiz from one document |
| 26:17 | `RunnableParallel` |
| 32:27 | Conditional chain: sentiment-based response |
| 40:13 | Pydantic output parser for consistent sentiment labels |
| 43:56 | `RunnableBranch` and if/else-style routing |
| 49:44 | `RunnableLambda` for a default branch |
| 53:09 | Recap and preview of the Runnable lecture |

---

# Part 1 — Foundations

> **Sections 1–3.** Why multi-step LLM applications are difficult to manage manually, what a chain does, and the three pipeline shapes covered in this lecture.

## 1. The big picture: why chains exist

### An LLM application is usually more than one model call

A very small LLM application may appear to have only one job: accept a user's prompt and return an answer. But even that simple application contains multiple steps:

1. Accept input from the user.
2. Prepare the prompt and send it to the model.
3. Process the model's response and show the result to the user.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart LR
    U["User input"] --> P["Prepare prompt"]
    P --> M["Call LLM"]
    M --> R["Process response"]
    R --> O["Show output"]
```

As an application grows, the number of steps grows too. For example, a research assistant may:

- accept a research topic;
- generate a detailed report;
- extract important points from the report;
- turn those points into notes;
- create quiz questions;
- format everything into a final document.

The difficulty is not necessarily that any individual step is complicated. The difficulty is coordinating the steps and transferring data between them.

### The manual approach

Before learning chains, we handled every component separately:

```python
# Step 1: Format the prompt using user input.
prompt_value = prompt_template.invoke({"topic": "cricket"})

# Step 2: Send the formatted prompt to the model.
model_response = model.invoke(prompt_value)

# Step 3: Extract the actual text from the model response.
final_text = model_response.content

# Step 4: Display the result.
print(final_text)
```

This works, but the programmer must manually coordinate every transition:

- call the prompt template;
- take its output and pass it to the model;
- receive the model response;
- extract the content;
- pass that content to the next operation, if another step exists.

With a larger workflow, this quickly becomes repetitive and error-prone.

### The problem chains solve

A **chain** connects multiple processing steps into one executable pipeline. The output from one step is passed to the next step automatically.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart LR
    I["One input"] --> S1["Step 1"]
    S1 -->|"output becomes input"| S2["Step 2"]
    S2 -->|"output becomes input"| S3["Step 3"]
    S3 --> O["Final output"]
```

Once the pipeline is built, the caller generally invokes the complete chain once with the required initial input. LangChain executes the connected steps and returns the final result.

**Core idea:** instead of manually orchestrating every component, describe how the components connect and let the chain execute that workflow.

---

## 2. What is a chain?

A **chain** is a composition of processing components where the output of one component is used as the input to another.

In the LangChain Expression Language (LCEL), this composition is commonly written with the pipe operator (`|`).

For example:

```python
chain = prompt | model | parser
```

Read this from left to right:

1. `prompt` receives the initial input and formats it.
2. `model` receives the formatted prompt and generates a response.
3. `parser` receives the model response and converts it into the desired output representation.

The chain is a declarative description of the workflow. It says **what connects to what**, rather than requiring us to write every intermediate call ourselves.

### Input and output contract

Every step in a pipeline has an input and an output. For the pipeline to work, the output of one component must be acceptable to the next component.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    A["PromptTemplate"] -->|"PromptValue"| B["Chat model"]
    B -->|"AIMessage"| C["StrOutputParser"]
    C -->|"str"| D["Application"]
```

This is one of the most important mental models for chains: **the connection between two steps is a data hand-off.**

If a step produces a type or shape that the next step does not understand, the chain will fail. In more complex workflows, you must also ensure that dictionary keys and prompt input-variable names line up.

### A chain is not necessarily an LLM

A chain can contain models, prompt templates, output parsers, and ordinary Python functions wrapped as Runnables. A chain is the workflow created by connecting these units; it is not another name for the language model.

---

## 3. Three pipeline shapes

This lecture builds three common kinds of pipelines.

### 3.1 Sequential chain

Steps execute one after another. The output of each step feeds the next step.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart LR
    I["Input"] --> A["Step A"] --> B["Step B"] --> C["Step C"] --> O["Output"]
```

Use this when step B depends on the result of step A, and step C depends on the result of step B.

**Example:** generate a detailed report, then summarise that report.

### 3.2 Parallel chain

Multiple independent branches receive the same input and execute concurrently. Their outputs are collected into a mapping (dictionary).

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    I["Input document"] --> P{"Parallel execution"}
    P --> A["Notes branch"]
    P --> B["Quiz branch"]
    A --> M["Collect both results"]
    B --> M
    M --> O["Combined output"]
```

Use this when tasks are independent and can be performed without waiting for one another.

**Example:** generate notes and quiz questions from the same document.

### 3.3 Conditional chain

A condition decides which branch should execute. Only the selected branch is run.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    I["Customer feedback"] --> C["Classify sentiment"]
    C --> D{"Sentiment?"}
    D -->|"positive"| P["Positive reply chain"]
    D -->|"negative"| N["Negative reply chain"]
    D -->|"neither / unknown"| F["Default branch"]
    P --> O["Final response"]
    N --> O
    F --> O
```

Use this when later processing depends on a classification, condition, or decision.

### Comparison at a glance

| Pipeline | Execution pattern | Input to branches | What happens next? | Example |
|---|---|---|---|---|
| Sequential | One step after another | Previous step's output | The next step receives the previous output | Report → summary |
| Parallel | Independent branches run concurrently | Same input is given to each branch | Branch outputs are collected | Notes + quiz |
| Conditional | One matching branch is selected | The same decision input is checked against conditions | Only the selected branch runs | Positive/negative reply |

These are reusable workflow patterns. A real application can combine them—for example, a sequential chain can contain a parallel stage, followed by a conditional stage.

---

# Part 2 — LCEL and the simple chain

> **Sections 4–7.** The lecture's first example connects a prompt template, a chat model and a string output parser using the LCEL pipe operator.

## 4. The components of a basic chain

The first chain has three components:

| Component | Responsibility | Typical output |
|---|---|---|
| `PromptTemplate` | Builds a prompt from the provided input variables | `PromptValue` |
| Chat model | Processes the prompt and generates a response | `AIMessage` |
| `StrOutputParser` | Extracts the textual content from the model response | Python `str` |

The pipeline looks like this:

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart LR
    U["topic = cricket"] --> P["PromptTemplate"]
    P -->|"Generate five interesting facts about cricket"| M["ChatOpenAI"]
    M -->|"AIMessage + metadata"| S["StrOutputParser"]
    S -->|"Plain Python string"| O["Print / return"]
```

### Why include a parser?

A chat model normally returns an `AIMessage`, not just a raw Python string. The message can contain:

- generated content;
- response metadata;
- usage metadata, such as token counts;
- provider-specific information.

Without a parser, you may need to access `.content` yourself. `StrOutputParser` standardises that extraction step and makes the next pipeline component receive a plain string.

This is especially useful when the next operation expects text.

> **Important:** a parser is not mandatory in every chain. Include one when you need to convert a component's output into a particular representation. The lecture uses `StrOutputParser` because the final application wants text and because the parser is itself a composable step.

---

## 5. Build the first chain

### Goal

Ask the user for a topic and generate five interesting facts about it.

### Imports and setup

The following example uses the current package layout and LCEL style:

```python
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Load the API key from the environment, typically from a local .env file.
load_dotenv()

# Create the chat model; set a model name supported by your provider account.
model = ChatOpenAI(model="YOUR_OPENAI_MODEL")
```

Do not hard-code API keys into the Python source. Store them in environment variables.

### Step 1: create the prompt template

```python
prompt = PromptTemplate.from_template(
    "Generate five interesting facts about {topic}."
)
```

`{topic}` is a placeholder. The caller supplies its value when invoking the chain.

### Step 2: create the parser

```python
parser = StrOutputParser()
```

This parser will convert the chat model's message output into a string.

### Step 3: connect the components

```python
chain = prompt | model | parser
```

The pipe operator connects the components in order:

```text
PromptTemplate → ChatOpenAI → StrOutputParser
```

### Step 4: invoke the complete chain

```python
# Provide the initial input required by the prompt template.
result = chain.invoke({"topic": "cricket"})

# The parser has already converted the model response into a string.
print(result)
```

Notice that we call `invoke()` once on the complete chain. We do not separately invoke the prompt, then the model, then the parser.

### What each component receives

| Stage | Receives | Produces |
|---|---|---|
| Prompt template | `{"topic": "cricket"}` | A formatted prompt asking for five facts about cricket |
| Chat model | Formatted prompt | An `AIMessage` |
| String output parser | `AIMessage` | Plain text string |
| Caller | Final string | Displays or uses the answer |

---

## 6. What happens when `invoke()` runs?

When this code runs:

```python
result = chain.invoke({"topic": "cricket"})
```

LangChain executes the connected components in sequence.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
sequenceDiagram
    participant App as Application
    participant P as PromptTemplate
    participant M as ChatOpenAI
    participant S as StrOutputParser

    App->>P: invoke({topic: "cricket"})
    P-->>M: Formatted prompt
    M-->>S: AIMessage(content + metadata)
    S-->>App: Plain string
```

The key point is not that LangChain performs a magical new operation. The components still perform their usual jobs. The chain coordinates their execution and passes the data between them.

### Before chains vs after chains

**Manual orchestration:**

```python
prompt_value = prompt.invoke({"topic": "cricket"})
message = model.invoke(prompt_value)
text = parser.invoke(message)
print(text)
```

**Composed pipeline:**

```python
chain = prompt | model | parser
text = chain.invoke({"topic": "cricket"})
print(text)
```

The second style describes the workflow once and gives the caller a single object to invoke.

---

## 7. Visualise a chain

When a workflow contains multiple components, it is useful to inspect how they are connected.

The lecture uses:

```python
chain.get_graph().print_ascii()
```

- `get_graph()` obtains a graph representation of the composed Runnable workflow.
- `print_ascii()` prints that graph in the terminal.

A simplified representation of the first chain is:

```text
        +----------------+
        | PromptTemplate |
        +----------------+
                |
                v
        +----------------+
        |   ChatOpenAI   |
        +----------------+
                |
                v
        +----------------+
        | StrOutputParser|
        +----------------+
                |
                v
          Final string
```

You can also get Mermaid source from the graph:

```python
# Return Mermaid diagram text for documentation or visual inspection.
mermaid_diagram = chain.get_graph().draw_mermaid()
print(mermaid_diagram)
```

This is useful when a chain becomes larger and you want to inspect its structure rather than mentally tracing every pipe.

> **Practical note:** graph visualisation shows the composed workflow; it does not prove that the prompt is good, the model response is correct, or the external API will succeed.

---

# Part 3 — Sequential chains

> **Sections 8–10.** A sequential chain is useful when a later task depends on the output of an earlier task. The lecture demonstrates a report-generation step followed by a summary-generation step.

## 8. The report-to-summary use case

### Problem statement

Build an application that:

1. accepts a topic from the user;
2. asks an LLM to generate a detailed report on that topic;
3. sends the report back to an LLM with a second instruction;
4. asks the model to extract a five-point summary;
5. returns that summary to the user.

For example, the user provides:

```text
Topic: Unemployment in India
```

The workflow is:

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart LR
    I["Topic: unemployment in India"] --> P1["Prompt 1: generate detailed report"]
    P1 --> M1["LLM call 1"]
    M1 --> R["Detailed report"]
    R --> P2["Prompt 2: extract five key points"]
    P2 --> M2["LLM call 2"]
    M2 --> S["Five-point summary"]
```

The second model call cannot happen meaningfully until the first call has generated the report. This is a natural sequential workflow.

---

## 9. Build a sequential chain

### Step 1: create the two prompts

```python
from langchain_core.prompts import PromptTemplate

# Prompt 1: generate the detailed report from the user's topic.
report_prompt = PromptTemplate.from_template(
    "Generate a detailed report on the following topic:\n\n{topic}"
)

# Prompt 2: summarise the report generated by the first step.
summary_prompt = PromptTemplate.from_template(
    "Given the following report, extract the five most important points. "
    "Write a clear five-point summary.\n\n{report}"
)
```

There are two different input variables:

- `topic` belongs to the first prompt.
- `report` belongs to the second prompt.

### Step 2: create the model and parser

```python
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser

# The model is called twice: once for the report and once for the summary.
model = ChatOpenAI(model="YOUR_OPENAI_MODEL")

# Convert each model response into text before passing it to the next prompt.
parser = StrOutputParser()
```

### Step 3: connect all stages

```python
sequential_chain = (
    report_prompt
    | model
    | parser
    | summary_prompt
    | model
    | parser
)
```

Read the sequence from left to right:

1. `report_prompt` receives the user's topic.
2. `model` generates the detailed report.
3. `parser` converts the model message into a string.
4. `summary_prompt` uses that string as its `{report}` value.
5. `model` generates the summary.
6. `parser` converts the final model response into a string.

### Step 4: invoke it once

```python
# The initial input is required only by the first prompt in the sequence.
result = sequential_chain.invoke({"topic": "Unemployment in India"})

print(result)
```

The caller does not manually pass the report from step one into step two. The pipeline does that hand-off.

### Diagram of the complete sequential chain

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart LR
    I["{topic}"] --> P1["Report Prompt"]
    P1 --> M1["Chat Model"]
    M1 --> S1["String Parser"]
    S1 -->|"report string"| P2["Summary Prompt"]
    P2 --> M2["Chat Model"]
    M2 --> S2["String Parser"]
    S2 --> O["Five-point summary"]
```

> The same model object can be used at both model stages, as in the lecture. You can also use different models if there is a reason to do so—for example, a stronger model for report generation and a cheaper/faster model for summarisation.

---

## 10. Understand the data flowing between steps

The most important part of the sequential example is the hand-off between the two prompts.

```text
Initial input:
{"topic": "Unemployment in India"}

After report_prompt:
PromptValue("Generate a detailed report on unemployment in India")

After model:
AIMessage(content="...long detailed report...")

After parser:
"...long detailed report..."        ← plain string

After summary_prompt:
PromptValue("Given the following report, extract five points: ...")

After model + parser:
"1. ... 2. ... 3. ... 4. ... 5. ..."
```

### Why is `StrOutputParser` between the two model calls?

The second prompt requires report text. The first model returns an `AIMessage`. The parser extracts its content so the next step receives a string.

A parser also makes the contract between steps easier to reason about:

```text
model output: AIMessage
       |
       v
StrOutputParser
       |
       v
report: str
       |
       v
summary prompt input
```

### What if the first step fails?

In a simple sequential pipeline, if a step raises an exception, the later steps do not receive a valid output from that failed step. The chain invocation fails unless you deliberately add retry, fallback, or error-handling behaviour.

### What if the second prompt expects the wrong variable name?

Suppose the second prompt expects `{document}`, but the preceding stage produces a string that is being supplied under a different input shape. The chain may fail because the input contract does not match.

**Rule:** for every connection, ask: *What exactly does this step produce, and what exactly does the next step expect?*

---

# Part 4 — Parallel chains

> **Sections 11–14.** A parallel chain is useful when several independent tasks can be performed using the same input. The lecture builds a notes-and-quiz generator and then merges the results.

## 11. The notes-and-quiz use case

### Problem statement

The user provides a long document—for example, an explanation of linear regression.

The application must generate two independent outputs:

- short, simple notes;
- five short question-and-answer pairs.

These tasks do not depend on each other. Both need the same original document, so they can run in parallel.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    I["Input document"] --> P{"Run branches concurrently"}
    P --> N["Notes prompt"]
    P --> Q["Quiz prompt"]
    N --> MN["Model 1"]
    Q --> MQ["Model 2"]
    MN --> PN["Notes parser"]
    MQ --> PQ["Quiz parser"]
    PN --> C["Collect {notes, quiz}"]
    PQ --> C
    C --> MP["Merge prompt + model"]
    MP --> O["One combined document"]
```

The two branches are independent up to the point where their outputs are collected.

---

## 12. `RunnableParallel`

`RunnableParallel` is the LangChain component used to execute multiple Runnable branches concurrently.

It has two important behaviours:

1. It gives the **same input** to each branch.
2. It collects the outputs into a dictionary, using the provided branch names as keys.

### Example with two branches

```python
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic

# Create two provider models; replace model names with supported models in your accounts.
notes_model = ChatOpenAI(model="YOUR_OPENAI_MODEL")
quiz_model = ChatAnthropic(model="YOUR_ANTHROPIC_MODEL")

# Create a prompt that asks the first model to generate concise notes.
notes_prompt = PromptTemplate.from_template(
    "Generate short and simple notes from the following text:\n\n{text}"
)

# Create a prompt that asks the second model to generate five questions and answers.
quiz_prompt = PromptTemplate.from_template(
    "Generate five short question-answer pairs from the following text:\n\n{text}"
)

# Each branch is a small chain: prompt -> model -> parser.
notes_chain = notes_prompt | notes_model | StrOutputParser()
quiz_chain = quiz_prompt | quiz_model | StrOutputParser()

# Both branches receive the same {"text": ...} input concurrently.
parallel_chain = RunnableParallel(
    notes=notes_chain,
    quiz=quiz_chain,
)
```

`RunnableParallel` is given two named branches:

- `notes`: executes `notes_chain`;
- `quiz`: executes `quiz_chain`.

### Invoke the parallel stage

```python
# Supply one document; RunnableParallel passes it to both branches.
parallel_result = parallel_chain.invoke({"text": article_text})

print(parallel_result["notes"])
print(parallel_result["quiz"])
```

The output has this shape:

```python
{
    "notes": "...generated notes...",
    "quiz": "...generated questions and answers...",
}
```

The dictionary keys come from the names supplied to `RunnableParallel`.

### Important distinction: parallel inputs vs parallel outputs

Both branches receive the same original input, but they do not receive each other's intermediate outputs.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart LR
    I["Same document"] --> N["Notes branch"]
    I --> Q["Quiz branch"]
    N --> NO["Notes result"]
    Q --> QO["Quiz result"]
```

If the quiz branch needs the notes branch's result, the tasks are no longer independent in this form. You would need a later sequential stage or a different pipeline design.

---

## 13. Merge parallel outputs

After the parallel stage, the application has a dictionary containing both outputs. The lecture then uses a third prompt and model call to combine them into one document.

### Step 1: create the merge prompt

```python
merge_prompt = PromptTemplate.from_template(
    "Merge the following notes and quiz into one well-organised document.\n\n"
    "NOTES:\n{notes}\n\n"
    "QUIZ:\n{quiz}"
)
```

The prompt requires two variables:

- `{notes}`;
- `{quiz}`.

Those keys already exist in the dictionary returned by `parallel_chain`, so it can be passed directly to the merge prompt.

### Step 2: connect the merge stage

```python
merge_model = ChatOpenAI(model="YOUR_OPENAI_MODEL")

merge_chain = merge_prompt | merge_model | StrOutputParser()
```

### Step 3: connect parallel execution to merging

```python
# First generate notes and quiz in parallel, then merge both results.
full_chain = parallel_chain | merge_chain
```

The complete workflow is now:

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    I["Document input"] --> P["RunnableParallel"]
    P --> N["notes_chain"]
    P --> Q["quiz_chain"]
    N --> D["Dictionary: {notes, quiz}"]
    Q --> D
    D --> MP["merge_prompt"]
    MP --> MM["merge_model"]
    MM --> SP["StrOutputParser"]
    SP --> O["Combined document"]
```

### Step 4: invoke the whole workflow

```python
# Start the entire application with one initial document input.
final_document = full_chain.invoke({"text": article_text})

print(final_document)
```

One invocation executes:

1. the notes branch;
2. the quiz branch;
3. collection of their outputs into a dictionary;
4. the merge prompt;
5. the merge model call;
6. the final parser.

### Why combine the branches after parallel execution?

The notes and quiz tasks are independent, so they can be computed concurrently. The merge task depends on both outputs, so it must happen after both branches have completed.

This is a common pattern in applications:

```text
Independent work → collect results → dependent work
```

---

## 14. When parallel execution actually helps

Parallel execution can reduce elapsed time when branches are independent and their work can overlap.

Suppose:

- notes generation takes 8 seconds;
- quiz generation takes 10 seconds;
- merging takes 4 seconds.

A purely sequential implementation might take roughly:

\[
8 + 10 + 4 = 22\text{ seconds}
\]

A parallel implementation might take roughly:

\[
\max(8, 10) + 4 = 14\text{ seconds}
\]

These are illustrative numbers, not guaranteed timings. Real latency depends on model/provider response time, network conditions, concurrency limits, queueing and rate limits.

### Parallel does not mean free or unlimited

Parallel branches may still:

- consume separate model tokens and incur separate costs;
- compete for provider rate limits or account quotas;
- fail independently or time out;
- increase pressure on your service if too many requests run at once.

Use parallelism when the branches are truly independent and the expected latency benefit is worth the extra concurrent work.

### Good candidates for parallel execution

| Input | Branch A | Branch B | Why parallel works |
|---|---|---|---|
| Research paper | Summary | Key terms | Both can inspect the same paper independently |
| Product review | Sentiment | Feature extraction | One branch does not need the other's result |
| Support ticket | Category classification | Urgency estimation | Both can analyse the original ticket independently |
| Lecture transcript | Notes | Quiz questions | Both use the same transcript |

---

# Part 5 — Conditional chains

> **Sections 15–19.** A conditional chain selects one path based on a condition. The lecture uses sentiment classification to decide which customer response should be generated.

## 15. The sentiment-based response use case

### Problem statement

A customer sends feedback about a product. The application should:

1. classify the feedback as positive or negative;
2. if positive, generate an appreciative response;
3. if negative, generate an apologetic/helpful response;
4. if the sentiment cannot be identified, return a default response.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    I["Customer feedback"] --> C["Sentiment classification"]
    C --> D{"positive or negative?"}
    D -->|"positive"| P["Generate thank-you response"]
    D -->|"negative"| N["Generate apology / support response"]
    D -->|"no match"| F["Default response"]
    P --> O["Final reply"]
    N --> O
    F --> O
```

Only one response branch should run. This is the key difference from a parallel chain.

### Why not use a parallel chain here?

The application should not generate both a positive and a negative response and then choose one afterward. The sentiment determines which task is necessary.

A conditional pipeline selects the appropriate branch and avoids running the branch that is not needed.

---

## 16. Build a reliable classification step

### Problem: free-form model output is hard to route on

Imagine asking a model:

```text
Classify this feedback as positive or negative:
"This is a terrible smartphone."
```

The model might return:

- `negative`;
- `The sentiment is negative.`;
- `This review expresses a negative opinion.`;
- `NEGATIVE`.

These answers communicate a similar meaning to a human, but application code that checks exact string equality may not handle all of them.

For example:

```python
if sentiment == "negative":
    ...
```

This condition will not match the string `"The sentiment is negative."`.

The routing step therefore needs a stable output format.

### Use a Pydantic output parser

The lecture uses `PydanticOutputParser` to ask for a structured classification result.

```python
from typing import Literal
from pydantic import BaseModel, Field
from langchain_core.output_parsers import PydanticOutputParser

class FeedbackSentiment(BaseModel):
    # Restrict the classification to the two values used by the branches.
    sentiment: Literal["positive", "negative"] = Field(
        description="Sentiment of the customer feedback."
    )

# Create a parser that validates the model response against this Pydantic model.
sentiment_parser = PydanticOutputParser(
    pydantic_object=FeedbackSentiment
)
```

The `Literal` type restricts the allowed values to exactly:

- `positive`;
- `negative`.

The parser's format instructions tell the model what structured representation it should return.

### Create the classification prompt

```python
classify_prompt = PromptTemplate(
    template=(
        "Classify the sentiment of the following customer feedback.\n"
        "Return the result using the required format.\n\n"
        "Feedback:\n{feedback}\n\n"
        "{format_instructions}"
    ),
    input_variables=["feedback"],
    partial_variables={
        "format_instructions": sentiment_parser.get_format_instructions()
    },
)
```

`format_instructions` is supplied as a partial variable because the parser generates it. The user does not have to provide it at runtime.

### Create the classifier chain

```python
from langchain_openai import ChatOpenAI

model = ChatOpenAI(model="YOUR_OPENAI_MODEL")

# Prompt -> model -> Pydantic parser.
classification_chain = classify_prompt | model | sentiment_parser
```

### Invoke the classifier

```python
# Classify one piece of customer feedback.
classification = classification_chain.invoke(
    {"feedback": "This is a terrible smartphone."}
)

# Access the validated Pydantic field.
print(classification.sentiment)
```

The result is a Pydantic object, not an arbitrary paragraph of text. Its `sentiment` field is expected to be one of the two permitted labels.

### What this achieves—and what it does not

It gives the application a more predictable, typed value to use for routing. It does not prove that the model's classification is factually correct. A perfectly valid `positive` label can still be the wrong interpretation of a sarcastic or ambiguous review.

For more complex sentiment requirements, define a richer schema—for example, `positive`, `negative`, `neutral`, and `mixed`—and ensure your branch logic handles every allowed value.

---

## 17. `RunnableBranch`

`RunnableBranch` is the Runnable used to route an input to one branch based on conditions.

It follows an if / elif / else structure:

```text
if condition_1:
    run branch_1
elif condition_2:
    run branch_2
else:
    run default_branch
```

The constructor receives:

- one or more `(condition, runnable)` pairs;
- a final default Runnable.

Conditions are evaluated in order. The first condition that returns `True` is selected. If none match, the default Runnable runs.

### Build the two response chains

```python
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

positive_prompt = PromptTemplate.from_template(
    "Write a warm, appreciative response to this positive customer feedback:\n\n"
    "{feedback}"
)

negative_prompt = PromptTemplate.from_template(
    "Write a polite, empathetic response to this negative customer feedback. "
    "Acknowledge the issue and offer help:\n\n{feedback}"
)

positive_response_chain = positive_prompt | model | StrOutputParser()
negative_response_chain = negative_prompt | model | StrOutputParser()
```

Both response chains accept a dictionary containing a `feedback` key.

### Build a branch

The branch checks the sentiment field and executes the matching response chain.

```python
from langchain_core.runnables import RunnableBranch, RunnableLambda

branch_chain = RunnableBranch(
    (
        lambda result: result.sentiment == "positive",
        RunnableLambda(lambda result: "Positive route selected."),
    ),
    (
        lambda result: result.sentiment == "negative",
        RunnableLambda(lambda result: "Negative route selected."),
    ),
    RunnableLambda(lambda result: "Could not determine the feedback sentiment."),
)
```

Here, the branch outputs are intentionally simple messages so the routing logic can be understood in isolation. In the complete application, the selected branch should generate a response using the **original feedback text** as well as the classification. Section 19 shows how to preserve and pass both values into the actual response chains.

### Condition evaluation

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    X["Classification result"] --> C1{"sentiment == positive?"}
    C1 -->|"yes"| P["Positive response chain"]
    C1 -->|"no"| C2{"sentiment == negative?"}
    C2 -->|"yes"| N["Negative response chain"]
    C2 -->|"no"| F["Default Runnable"]
```

The branches are alternatives. A single invocation selects the first matching condition and runs that branch.

---

## 18. Why `RunnableLambda` is needed for custom logic

In the lecture, the default branch returns a fixed message such as:

```python
lambda x: "Could not find sentiment"
```

But `RunnableBranch` expects its branches—including the default—to be Runnable-compatible units. A plain Python function can be converted into one with `RunnableLambda`.

```python
from langchain_core.runnables import RunnableLambda

# Wrap a Python function so it can participate in a Runnable pipeline.
def default_response(data):
    return "Could not determine the feedback sentiment."

default_chain = RunnableLambda(default_response)
```

A compact version is:

```python
default_chain = RunnableLambda(
    lambda data: "Could not determine the feedback sentiment."
)
```

### What `RunnableLambda` does

It adapts a Python callable into a Runnable so it can be composed with other LangChain components.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart LR
    F["Python function"] --> R["RunnableLambda"]
    R --> C["Can be composed into a chain"]
```

It is useful for small pieces of custom logic such as:

- transforming a dictionary;
- selecting a field;
- applying a condition-specific calculation;
- formatting a value;
- creating a default result.

> **Scope note:** the next lecture explains the Runnable abstraction in depth. For this lecture, remember the practical idea: `RunnableLambda` turns a normal Python function into a component that can participate in a LangChain pipeline.

---

## 19. Preserve the original input across a branch

There is an important data-flow detail in the sentiment example.

The classification step returns a structured object such as:

```python
FeedbackSentiment(sentiment="negative")
```

But the response prompt needs the actual customer feedback too. If the next stage receives only the Pydantic object, it knows the sentiment but no longer has the original review text.

A robust workflow should preserve both:

```python
{
    "feedback": "This is a terrible smartphone.",
    "sentiment": FeedbackSentiment(sentiment="negative"),
}
```

### Preserve the original dictionary with `RunnablePassthrough.assign`

```python
from langchain_core.runnables import RunnablePassthrough

# Keep the original input fields and add the structured classification result.
classification_with_context = RunnablePassthrough.assign(
    sentiment=classification_chain
)
```

If the input is:

```python
{"feedback": "This is a terrible smartphone."}
```

then the output has the original `feedback` key plus a new `sentiment` key.

### Adapt the preserved input for each response prompt

```python
from langchain_core.runnables import RunnableLambda

# Keep only the original feedback field required by the response prompt.
feedback_only = RunnableLambda(
    lambda data: {"feedback": data["feedback"]}
)

positive_response_chain = (
    feedback_only
    | positive_prompt
    | model
    | StrOutputParser()
)

negative_response_chain = (
    feedback_only
    | negative_prompt
    | model
    | StrOutputParser()
)
```

### Create the complete conditional chain

```python
from langchain_core.runnables import RunnableBranch, RunnableLambda

branch_chain = RunnableBranch(
    (
        lambda data: data["sentiment"].sentiment == "positive",
        positive_response_chain,
    ),
    (
        lambda data: data["sentiment"].sentiment == "negative",
        negative_response_chain,
    ),
    RunnableLambda(
        lambda data: "Could not determine the feedback sentiment."
    ),
)

# Classify the feedback, preserve the original input, then route to one response branch.
conditional_chain = classification_with_context | branch_chain

response = conditional_chain.invoke(
    {"feedback": "This is a terrible smartphone."}
)

print(response)
```

### Complete conditional flow

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    I["{feedback: customer text}"] --> C["Classification chain"]
    I --> K["Preserve original input"]
    C --> K2["Add sentiment field"]
    K --> D["Input + sentiment dictionary"]
    K2 --> D
    D --> B{"RunnableBranch"}
    B -->|"positive"| P["Keep feedback → positive prompt → model → parser"]
    B -->|"negative"| N["Keep feedback → negative prompt → model → parser"]
    B -->|"no match"| F["Default response"]
    P --> O["Final response"]
    N --> O
    F --> O
```

This example is slightly more explicit than the minimal classroom sketch because it makes the input/output contract clear at every stage.

---

# Part 6 — Engineering reference

## 20. Sequential vs parallel vs conditional

| Dimension | Sequential | Parallel | Conditional |
|---|---|---|---|
| Main purpose | Execute dependent steps in order | Execute independent tasks concurrently | Select one path based on a condition |
| How many branches run? | All steps in sequence | All configured branches | Usually one matching branch |
| Input to the next operation | Previous operation's output | Same original input goes to each branch | Routing input is evaluated by conditions |
| Output shape | Output of the final step | Dictionary of branch results | Output of the selected branch |
| Typical component | `RunnableSequence` / `|` | `RunnableParallel` | `RunnableBranch` |
| Lecture example | Report → summary | Notes + quiz → merge | Sentiment → positive/negative response |

### Choosing the right shape

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    Q{"How are the tasks related?"}
    Q -->|"Each task needs previous result"| S["Sequential chain"]
    Q -->|"Tasks are independent and use same input"| P["Parallel chain"]
    Q -->|"Only one path should run based on a condition"| C["Conditional chain"]
```

A common design combines these shapes:

```text
Input
  ↓
Sequential preprocessing
  ↓
Parallel analysis branches
  ↓
Collect outputs
  ↓
Conditional routing
  ↓
Final output
```

---

## 21. Common mistakes and debugging

### Mistake 1: forgetting the input variable name

If the prompt contains `{topic}`, the input should provide `topic`:

```python
chain.invoke({"topic": "cricket"})
```

Not:

```python
chain.invoke({"subject": "cricket"})
```

The prompt template cannot fill a placeholder whose value was not provided under the expected name.

### Mistake 2: passing the wrong value to a later prompt

A chat model returns an `AIMessage`. If a later prompt expects a string report, put a parser between the model and that prompt:

```python
prompt_one | model | StrOutputParser() | prompt_two
```

### Mistake 3: expecting parallel branches to share each other's output

`RunnableParallel` sends the same input to each branch. It does not automatically send branch A's result into branch B.

To combine the results, place a later step after the parallel stage:

```python
parallel_chain | merge_chain
```

### Mistake 4: using parallel execution for dependent tasks

If the summary requires the report generated by the previous step, those two steps cannot be independent. Use a sequential pipeline for that dependency.

### Mistake 5: forgetting the default branch

A conditional pipeline should define what happens if none of the conditions match. The default branch prevents the workflow from having no defined route for an unexpected value.

### Mistake 6: relying on free-form labels for application routing

A classifier that returns a paragraph is not a stable routing contract. Use a parser and a constrained schema when the application depends on exact labels.

### Mistake 7: losing the original input after classification

A classification result may contain only `sentiment`. If the response generator also needs the original review, preserve that review through the pipeline.

### Mistake 8: assuming a chain graph proves the workflow is correct

Graph visualisation shows the structure, not the semantic correctness of each prompt or the validity of each intermediate value. Test the chain with representative inputs.

### Debugging checklist

When a chain fails, inspect these in order:

1. **Initial input:** Are all required keys present?
2. **Prompt output:** Did placeholders get filled as expected?
3. **Model output:** Did the provider return a response, or did the API call fail?
4. **Parser output:** Did the parser receive the expected message type and produce the expected type?
5. **Next-step input:** Does the next component accept the previous component's output?
6. **Branch condition:** Does the condition evaluate to the expected Boolean value?
7. **Default path:** Is there a valid fallback when no condition matches?

---

## 22. Current LangChain API notes

The lecture demonstrates LCEL using the pipe operator. That approach remains the standard way to compose Runnables, but some imports and examples found in older tutorials may differ from current packages.

### Imports used in these notes

| Component | Current import |
|---|---|
| `PromptTemplate` | `from langchain_core.prompts import PromptTemplate` |
| `StrOutputParser` | `from langchain_core.output_parsers import StrOutputParser` |
| `PydanticOutputParser` | `from langchain_core.output_parsers import PydanticOutputParser` |
| `RunnableParallel` | `from langchain_core.runnables import RunnableParallel` |
| `RunnableBranch` | `from langchain_core.runnables import RunnableBranch` |
| `RunnableLambda` | `from langchain_core.runnables import RunnableLambda` |
| `RunnablePassthrough` | `from langchain_core.runnables import RunnablePassthrough` |
| `ChatOpenAI` | `from langchain_openai import ChatOpenAI` |
| `ChatAnthropic` | `from langchain_anthropic import ChatAnthropic` |

Install provider integration packages separately when needed, for example:

```bash
pip install -U langchain-core langchain-openai langchain-anthropic python-dotenv pydantic
```

### LCEL composition primitives

The two core composition primitives are:

- `RunnableSequence`: runs Runnables in order, where the previous output becomes the next input. The `|` operator constructs this type of composition.
- `RunnableParallel`: runs a mapping of Runnables concurrently using the same input and returns a mapping of their outputs.

`RunnableBranch` adds conditional routing, while `RunnableLambda` adapts a Python callable so it can be composed as a Runnable.

### Important version distinction

These notes follow the lecture's LCEL/Runnable style. They do not use older chain classes such as `LLMChain` or `SequentialChain`. For new code, prefer composing prompt templates, models, parsers and other Runnables with LCEL.

### Sources for current API details

- [LangChain reference: Runnable composition](https://reference.langchain.com/python/langchain-core/runnables)
- [Runnable base class and composition](https://reference.langchain.com/python/langchain-core/runnables/base)
- [RunnableParallel reference](https://reference.langchain.com/python/langchain-core/runnables/base/RunnableParallel)
- [RunnableBranch reference](https://reference.langchain.com/python/langchain-core/runnables/branch/RunnableBranch)
- [RunnableLambda reference](https://reference.langchain.com/python/langchain-core/runnables/base/RunnableLambda)
- [Runnable graph reference](https://reference.langchain.com/python/langchain-core/runnables/graph/Graph)

---

## 23. How chains connect to RepoLens and Threadline

These examples are not separate LangChain topics; they show where the chain patterns can be useful in real applications.

### RepoLens: repository question answering

A simplified RepoLens request may involve:

1. validate and parse the repository URL;
2. retrieve repository metadata and relevant code chunks;
3. build a prompt containing the question and evidence;
4. call the model;
5. parse the answer and attach source references.

Some steps are sequential because later steps depend on retrieved evidence. Independent retrieval or analysis tasks may be parallelised if their data dependencies allow it.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart LR
    Q["User question + repo"] --> V["Validate repository"]
    V --> R["Retrieve relevant code"]
    R --> P["Build evidence prompt"]
    P --> M["LLM"]
    M --> O["Parse answer + citations"]
```

### Threadline: response generation

Threadline's chat request can be thought of as a workflow:

1. load conversation state;
2. select the context that fits the token budget;
3. build the chat prompt;
4. call the model;
5. process the response;
6. persist the completed turn and usage information.

The overall request path is sequential because the later steps depend on earlier results. Some independent tasks—such as collecting separate usage or observability information—may be handled alongside other work, provided persistence and correctness requirements are respected.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    I["User message"] --> H["Load conversation history"]
    H --> C["Build context"]
    C --> P["Build prompt"]
    P --> M["Chat model"]
    M --> R["Process response"]
    R --> D["Persist messages + usage"]
    D --> O["Return response"]
```

The main lesson is to identify dependencies first. Do not make a step parallel merely because it is possible to run two functions at once.

---

## 24. Revision cheat sheet

### One-line definitions

| Term | Meaning |
|---|---|
| Chain | A composed workflow of connected processing components |
| LCEL | LangChain Expression Language; a declarative way to compose Runnables |
| Pipe operator (`|`) | Connects one Runnable's output to the next Runnable's input |
| `RunnableSequence` | Executes Runnables in order |
| `RunnableParallel` | Executes independent Runnables concurrently with the same input |
| `RunnableBranch` | Selects and runs a branch based on conditions |
| `RunnableLambda` | Wraps a Python callable as a Runnable |
| `RunnablePassthrough.assign` | Preserves input dictionary fields and adds computed fields |
| `StrOutputParser` | Extracts text from a model message |
| `get_graph()` | Returns a graph representation of a composed Runnable workflow |

### Most important syntax patterns

**Simple chain**

```python
chain = prompt | model | StrOutputParser()
result = chain.invoke({"topic": "cricket"})
```

**Sequential chain**

```python
chain = prompt_one | model | StrOutputParser() | prompt_two | model | StrOutputParser()
result = chain.invoke({"topic": "cricket"})
```

**Parallel chain**

```python
parallel_chain = RunnableParallel(
    first=first_chain,
    second=second_chain,
)
```

**Parallel followed by merge**

```python
full_chain = parallel_chain | merge_chain
```

**Conditional chain**

```python
branch = RunnableBranch(
    (condition_one, chain_one),
    (condition_two, chain_two),
    default_chain,
)
```

**Wrap custom Python logic**

```python
custom_step = RunnableLambda(my_function)
```

**Inspect the graph**

```python
chain.get_graph().print_ascii()
```

### Mental model to remember

```text
Sequential  = output of A goes into B
Parallel    = same input goes into A and B
Conditional = condition chooses A or B
```

---

## 25. Self-quiz

Try answering these without looking at the explanations above.

### Questions

1. What problem do chains solve in an LLM application?
2. What does the pipe operator (`|`) represent in LCEL?
3. In `prompt | model | parser`, what does each component do?
4. Why is `StrOutputParser` useful after a chat model?
5. In a sequential chain, where does the second prompt get its input from?
6. Why is report generation followed by summarisation a sequential workflow?
7. What does `RunnableParallel` pass to each branch?
8. What is the output shape of a `RunnableParallel` with branches named `notes` and `quiz`?
9. Why does the notes-and-quiz workflow need a merge stage after parallel execution?
10. Why would parallel execution be inappropriate if the quiz generation step required the generated notes?
11. What is the difference between parallel and conditional execution?
12. What does `RunnableBranch` receive in its constructor?
13. What happens when no `RunnableBranch` condition evaluates to `True`?
14. Why is a default branch useful?
15. Why is a free-form sentiment label a weak routing contract?
16. How does a Pydantic output parser help the sentiment workflow?
17. Does a valid Pydantic result prove the model interpreted the review correctly?
18. What does `RunnableLambda` do?
19. Why might a sentiment-routing chain need to preserve the original customer feedback?
20. What does `get_graph().print_ascii()` help you inspect?
21. What is the difference between a chain's structure and its runtime correctness?
22. Can a large workflow combine sequential, parallel and conditional stages?
23. Why can parallel execution reduce latency but increase API concurrency and cost?
24. What should you inspect first when a chain fails due to a missing prompt variable?

### Answers

1. They coordinate multiple application steps and pass outputs between them automatically.
2. It composes Runnables so the output of the left component is passed to the right component.
3. The prompt formats input, the model generates a response, and the parser converts the response into the required output form.
4. A chat model returns an `AIMessage` with content and metadata; the parser extracts the content as a string.
5. It receives the output of the previous stage, often after parsing.
6. The summary cannot be generated until the detailed report exists.
7. The same input to every configured branch.
8. A dictionary such as `{"notes": ..., "quiz": ...}`.
9. The two independent results must be combined into one final document.
10. Because quiz generation would depend on the notes output; that is a data dependency, not independent work.
11. Parallel runs multiple independent branches; conditional chooses one branch based on a condition.
12. Ordered `(condition, runnable)` pairs followed by a default Runnable.
13. The default Runnable runs.
14. It defines what the application should do for an unhandled or unexpected value.
15. The model may express the same meaning in different wording, punctuation or casing, making exact comparisons unreliable.
16. It asks for a defined schema and parses/validates the resulting data against that model.
17. No. It validates structure and types, not factual or semantic correctness.
18. It wraps a Python callable so it can be composed as a Runnable.
19. The response-generation step needs the original text, not just the classification label.
20. The graph of connected steps in the composed chain.
21. Structure shows which components connect; runtime correctness also depends on inputs, prompts, model responses, parsers and business logic.
22. Yes. Complex applications often combine all three patterns.
23. Concurrent tasks overlap in time, but they make multiple requests at once and may incur independent usage, queueing or rate-limit pressure.
24. Check that the input dictionary contains the exact key expected by the prompt template.

---

## 26. Hands-on exercises

### Exercise 1 — Simple chain

Build a chain that accepts a programming language and asks an LLM to list five interesting facts about it.

Requirements:

- use `PromptTemplate`;
- use a chat model;
- use `StrOutputParser`;
- invoke the chain with a dictionary input.

### Exercise 2 — Sequential chain

Build a chain that:

1. generates a detailed explanation of a technical concept;
2. extracts a five-point summary from that explanation;
3. creates three revision flashcards from the summary.

**Challenge:** do not manually invoke the intermediate stages. Compose the full pipeline and invoke it once.

### Exercise 3 — Parallel chain

Given a text document, generate these outputs at the same time:

- a glossary of important terms;
- five quiz questions;
- a short summary.

Use `RunnableParallel` and collect the results in a dictionary.

### Exercise 4 — Parallel plus sequential merge

Take the outputs from Exercise 3 and pass them to a final merge prompt that creates one revision sheet.

### Exercise 5 — Conditional chain

Build a support-response workflow with three classifications:

- `positive`;
- `negative`;
- `neutral`.

Route each classification to a different response chain. Include a default branch for invalid or unexpected output.

### Exercise 6 — Preserve input context

Make sure the final response chain receives both:

- the original customer feedback;
- the structured sentiment classification.

Do not lose the original feedback after the classifier runs.

---

## Final takeaway

Chains let you build an LLM application as a connected workflow instead of manually coordinating every prompt, model call, parser and transformation.

The three patterns in this lecture solve three different coordination problems:

- **Sequential:** one operation depends on the previous operation's result.
- **Parallel:** multiple independent operations can process the same input concurrently.
- **Conditional:** a decision determines which operation should run.

The next lecture goes deeper into the abstraction that makes this composition possible: **Runnables and the LangChain Expression Language (LCEL).**
