# LangChain Runnables

> Detailed study notes on the Runnable abstraction: why LangChain introduced a common component interface, how abstraction makes components composable, how a chain can itself be a Runnable, and how the LEGO-block model enables arbitrarily large workflows.
>
> **Lecture scope:** This lecture builds the idea from first principles using simplified Python classes. It introduces the common `invoke()` contract and a connector that composes Runnables. The deeper implementation details of LangChain's real Runnable classes, streaming transformations, and execution configuration are only introduced here; they can be explored further in the next lecture.

> **Central idea:** A component should not need to know the internal implementation of the component before it. It should only need to know the common interface. Once every component follows that interface, components and composed workflows can be connected using the same mechanism.

---

## Contents

**[Part 1 — Why Runnables exist](#part-1--why-runnables-exist)**

1. [Recap: chains are compositions of components](#1-recap-chains-are-compositions-of-components)
2. [The first problem: working with different model providers](#2-the-first-problem-working-with-different-model-providers)
3. [An LLM application contains more than an LLM](#3-an-llm-application-contains-more-than-an-llm)
4. [The component ecosystem and the LEGO vision](#4-the-component-ecosystem-and-the-lego-vision)
5. [Why many specialised chain classes became a problem](#5-why-many-specialised-chain-classes-became-a-problem)
6. [The underlying problem: inconsistent component interfaces](#6-the-underlying-problem-inconsistent-component-interfaces)

**[Part 2 — The Runnable abstraction](#part-2--the-runnable-abstraction)**

7. [What is a Runnable?](#7-what-is-a-runnable)
8. [The four principles of Runnables](#8-the-four-principles-of-runnables)
9. [The LEGO analogy, properly understood](#9-the-lego-analogy-properly-understood)
10. [Common Runnable methods](#10-common-runnable-methods)

**[Part 3 — Build the idea from scratch](#part-3--build-the-idea-from-scratch)**

11. [Build a model component](#11-build-a-model-component)
12. [Build a prompt-template component](#12-build-a-prompt-template-component)
13. [Manually connect the components](#13-manually-connect-the-components)
14. [Why a specialised LLM chain is not flexible enough](#14-why-a-specialised-llm-chain-is-not-flexible-enough)
15. [Introduce an abstract Runnable interface](#15-introduce-an-abstract-runnable-interface)
16. [Convert each component to a Runnable](#16-convert-each-component-to-a-runnable)
17. [Build a generic Runnable connector](#17-build-a-generic-runnable-connector)
18. [Add an output parser as another Runnable](#18-add-an-output-parser-as-another-runnable)
19. [Compose a chain of chains](#19-compose-a-chain-of-chains)
20. [Inspect the input and output flowing through a chain](#20-inspect-the-input-and-output-flowing-through-a-chain)

**[Part 4 — Connect the idea to LangChain](#part-4--connect-the-idea-to-langchain)**

21. [How real LangChain components follow the Runnable contract](#21-how-real-langchain-components-follow-the-runnable-contract)
22. [The modern LCEL equivalent](#22-the-modern-lcel-equivalent)
23. [What the simplified connector leaves out](#23-what-the-simplified-connector-leaves-out)
24. [Current API and version notes](#24-current-api-and-version-notes)

**[Part 5 — Engineering perspective](#part-5--engineering-perspective)**

25. [Why this abstraction is powerful](#25-why-this-abstraction-is-powerful)
26. [Designing components with clear contracts](#26-designing-components-with-clear-contracts)
27. [Connecting the LEGO idea to backend architecture](#27-connecting-the-lego-idea-to-backend-architecture)
28. [How this applies to RepoLens and Threadline](#28-how-this-applies-to-repolens-and-threadline)
29. [Common mistakes and debugging](#29-common-mistakes-and-debugging)
30. [Revision cheat sheet](#30-revision-cheat-sheet)
31. [Self-quiz](#31-self-quiz)
32. [Hands-on exercises](#32-hands-on-exercises)

---

## Lecture timeline

| Video time | Topic |
|---|---|
| 0:00 | Introduction: why Runnables matter |
| 1:46 | Recap of sequential, parallel and conditional chains |
| 3:16 | Why LangChain needed a common abstraction |
| 6:50 | LLM applications contain many non-LLM tasks |
| 9:10 | LangChain's component ecosystem |
| 11:47 | A simple LLM application using separate components |
| 13:01 | PDF reader / RAG workflow using components |
| 15:42 | The idea of composing reusable components |
| 18:10 | Why the first chain abstractions were introduced |
| 20:08 | Retrieval QA as a reusable workflow |
| 24:04 | Different specialised chain types |
| 26:44 | Problems caused by too many specialised chains |
| 29:06 | The LEGO-block design goal |
| 30:02 | Inconsistent interfaces make composition difficult |
| 33:41 | What a Runnable is |
| 34:43 | Common interface: `invoke`, `batch`, `stream` |
| 35:54 | Connecting Runnables and the chain-is-a-Runnable principle |
| 37:30 | LEGO analogy |
| 39:54 | Build components from scratch |
| 40:24 | Implement a model component |
| 44:02 | Implement a prompt-template component |
| 47:00 | Manually connecting the two components |
| 48:28 | Build a specialised LLM chain and identify its limitation |
| 53:29 | Standardise components using an abstract base class |
| 59:45 | Implement a generic Runnable connector |
| 1:04:08 | Run a composed chain |
| 1:05:15 | Add an output parser |
| 1:07:16 | Compose two chains into a larger chain |
| 1:13:44 | Relate the simplified design to LangChain's class hierarchy |

---

# Part 1 — Why Runnables exist

> **Sections 1–6.** The lecture starts with a design problem: LangChain had many useful components, but those components were not designed around one shared contract. Specialised chain classes helped connect them, but creating a separate chain for every workflow did not scale.

## 1. Recap: chains are compositions of components

In the previous lecture, we learned that a chain connects processing components into a pipeline. A simple chain might contain:

1. a prompt template;
2. a language model;
3. an output parser.

The result is one workflow that the application can invoke as a single unit.

```mermaid
flowchart LR
    I["Input dictionary"] --> P["Prompt template"]
    P --> M["Language model"]
    M --> O["Output parser"]
    O --> R["Final result"]
```

The previous lecture focused on the shapes of workflows:

| Chain shape | What it does |
|---|---|
| Sequential | Passes the output of one step to the next step |
| Parallel | Sends the same input to multiple independent branches |
| Conditional | Selects a branch based on a condition |

This lecture goes one level deeper. It asks: **what makes the components inside a chain connectable in the first place?**

The answer is the common Runnable interface.

## 2. The first problem: working with different model providers

### 2.1 Different providers expose different APIs

When LLM applications started becoming common, developers wanted to use models from different providers. However, each provider exposed its own API conventions, request formats, response structures and model-specific options.

Without an abstraction layer, application code could become tightly coupled to one provider:

```python
# Pseudocode: provider-specific calls may have different APIs.
openai_client.create_completion(...)
anthropic_client.messages_create(...)
google_client.generate_content(...)
```

Switching providers could require changes throughout the application.

### 2.2 A framework can provide provider adapters

One of LangChain's early goals was to provide common model-facing abstractions. A developer could work with a LangChain model component rather than writing every provider's raw API integration directly.

```mermaid
flowchart TD
    APP["Application code"] --> INTERFACE["Common model interface"]
    INTERFACE --> OA["OpenAI integration"]
    INTERFACE --> AN["Anthropic integration"]
    INTERFACE --> GO["Google integration"]
    INTERFACE --> OT["Other provider integrations"]
```

This reduces provider-specific code in the application. It does not mean that every provider has identical capabilities or parameters; provider-specific features may still require provider-specific configuration.

### 2.3 Provider abstraction was only one part of the problem

Even after model access becomes easier, an LLM is only one component of a complete application. Loading files, splitting text, generating embeddings, retrieving evidence and parsing outputs are separate tasks.

That leads to the next problem.

## 3. An LLM application contains more than an LLM

Consider a PDF question-answering application. The model does not magically read and search the PDF by itself. The application needs a pipeline around it.

### 3.1 Typical PDF / RAG workflow

```mermaid
flowchart TD
    DOC["PDF or source document"] --> LOAD["Document loader"]
    LOAD --> SPLIT["Text splitter"]
    SPLIT --> EMB["Embedding model"]
    EMB --> STORE["Vector store"]

    Q["User question"] --> RET["Retriever"]
    STORE --> RET
    RET --> CONTEXT["Relevant document chunks"]
    Q --> PROMPT["Build answer prompt"]
    CONTEXT --> PROMPT
    PROMPT --> LLM["Language model"]
    LLM --> PARSE["Parse / format response"]
    PARSE --> USER["Answer to user"]
```

A typical ingestion path includes:

1. **Document loading:** read the PDF or another source format.
2. **Text splitting:** divide a large document into manageable chunks.
3. **Embedding:** convert chunks into vector representations.
4. **Vector storage:** persist the vectors and their associated content.

A typical question-answering path includes:

1. **Retrieval:** embed or otherwise process the question and find relevant chunks.
2. **Prompt construction:** combine the question with the retrieved evidence.
3. **Model invocation:** ask the LLM to answer using the evidence.
4. **Output processing:** parse or format the model result for the application.

The LLM call is important, but it is only one stage in the overall system.

### 3.2 LangChain's component ecosystem

LangChain provides components for many of these recurring jobs:

| Component category | Responsibility |
|---|---|
| Document loaders | Load documents from supported sources |
| Text splitters | Divide documents into chunks |
| Embedding models | Convert text into vectors |
| Vector stores | Store and search vector representations |
| Retrievers | Find relevant documents for a query |
| Prompt templates | Build model input from variables and instructions |
| Language models | Generate responses |
| Output parsers | Convert model output into a desired representation |

The benefit is that developers do not have to implement every integration from scratch. They can choose components and combine them into an application.

## 4. The component ecosystem and the LEGO vision

### 4.1 Reusable components are valuable only when they can be combined

Imagine that a framework gives you 100 useful components. That is valuable, but it is not enough. The components also need to fit together cleanly.

For example, a prompt template might expose:

```python
formatted_prompt = prompt.format(topic="cricket")
```

A model might expose:

```python
response = model.predict(formatted_prompt)
```

A retriever might expose:

```python
documents = retriever.get_relevant_documents(question)
```

A parser might expose:

```python
parsed = parser.parse(model_text)
```

Each component has a useful job, but they do not share one consistent way of being called.

### 4.2 The LEGO-block vision

The desired experience is similar to LEGO:

- each block has a purpose;
- each block follows a compatible connection standard;
- blocks can be connected without understanding their internal construction;
- the resulting structure can itself be connected to another structure.

```mermaid
flowchart LR
    A["Component A"] --> B["Component B"]
    B --> C["Component C"]
    C --> D["Component D"]
```

The important detail is not merely that components exist. It is that they share a contract that makes them interchangeable at the composition boundary.

## 5. Why many specialised chain classes became a problem

### 5.1 The initial solution: create a chain for a recurring workflow

Suppose developers repeatedly perform this operation:

1. format a prompt;
2. send it to a model;
3. return the model response.

A framework can package that sequence into a reusable chain. Historically, LangChain provided chain abstractions such as `LLMChain` for common workflows.

Similarly, a retrieval question-answering workflow repeatedly performs:

1. receive a question;
2. retrieve relevant documents;
3. prepare a prompt from the question and documents;
4. call the model;
5. return an answer.

A specialised retrieval QA chain can package those operations.

### 5.2 More use cases led to more specialised chains

The lecture names several examples of chain types that appeared as the library grew:

| Chain type mentioned in the lecture | Intended workflow |
|---|---|
| `LLMChain` | Combine a prompt template with a language model |
| `RetrievalQA` / retrieval QA chain | Retrieve relevant documents and answer a question |
| `SimpleSequentialChain` | Connect steps where one output feeds the next |
| `SequentialChain` | Support more involved sequential workflows and intermediate variables |
| SQL database chain | Work with a SQL database as part of an LLM workflow |
| API chain | Use an API as part of an LLM workflow |
| LLM math chain | Handle calculation-oriented questions through a specialised workflow |

These examples describe the historical chain-oriented approach discussed in the lecture. They are not a recommendation to start a new application by collecting many old chain classes.

### 5.3 Two problems with having a chain for every use case

**Problem 1 — Framework complexity.** Every specialised workflow brings implementation and maintenance work. As the number of chain classes grows, the framework becomes harder to maintain.

**Problem 2 — Learning complexity.** Developers must learn which chain class matches each use case, its constructor arguments, its expected inputs and its output shape. The learning curve becomes steep.

```mermaid
flowchart TD
    USECASES["Many recurring use cases"] --> SPECIAL["Many specialised chain classes"]
    SPECIAL --> MAINT["Larger codebase to maintain"]
    SPECIAL --> LEARN["Harder to learn which chain to use"]
    MAINT --> PROBLEM["Composition becomes harder to scale"]
    LEARN --> PROBLEM
```

The framework was trying to make development easier, but a large catalogue of specialised chain classes created a different kind of complexity.

## 6. The underlying problem: inconsistent component interfaces

This is the key diagnosis in the lecture.

### 6.1 Components used different method names

The components had different interaction methods:

| Component | Method in the lecture's simplified examples |
|---|---|
| Language model | `predict()` |
| Prompt template | `format()` |
| Retriever | `get_relevant_documents()` |
| Output parser | `parse()` |

A component that knows how to call a model does not automatically know how to call a prompt template. The framework therefore needed custom glue code for different combinations.

### 6.2 Why custom chain code kept appearing

For a prompt plus model, a chain had to know that it should call `format()` first and `predict()` second.

For retrieval QA, a different chain had to know how to call the retriever, assemble the prompt and invoke the model.

For another workflow, another custom function was needed.

```mermaid
flowchart TD
    P["Prompt: format()"] --> GLUE1["Custom LLM chain glue"]
    M["Model: predict()"] --> GLUE1

    R["Retriever: get_relevant_documents()"] --> GLUE2["Custom retrieval QA glue"]
    P2["Prompt: format()"] --> GLUE2
    M2["Model: predict()"] --> GLUE2

    PARSE["Parser: parse()"] --> GLUE3["Another workflow-specific adapter"]
```

The issue is not that these methods are bad. Each method makes sense for its component. The issue is that the components do not share a standard invocation contract.

### 6.3 The desired solution

Instead of building another specialised chain every time, standardise the components themselves.

If every component exposes the same core method, a generic connector can call every component in the same way:

```python
output = component.invoke(input_data)
```

The connector no longer needs to know whether it received a prompt, a model or a parser. It only needs to know that the object follows the Runnable contract.

That is the reason for Runnables.

---

# Part 2 — The Runnable abstraction

> **Sections 7–10.** A Runnable is a unit of work with a common interface. The interface makes individual components composable, and it also makes a composed workflow composable.

## 7. What is a Runnable?

A **Runnable** is a unit of work that accepts an input, performs an operation and returns an output through a standard interface.

The simplified model is:

```mermaid
flowchart LR
    I["Input"] --> R["Runnable: one unit of work"]
    R --> O["Output"]
```

Every Runnable has a purpose. For example:

| Runnable | Input | Output |
|---|---|---|
| Prompt template | Dictionary of variables | Formatted prompt value |
| Language model | Prompt or messages | Model response |
| Output parser | Model response | Parsed string / object |
| Retriever | Search query | Relevant documents |
| Text transformation | Text / document | Transformed text / document |

A Runnable does not have to call an LLM. It can represent any operation that fits the input-to-output contract.

## 8. The four principles of Runnables

The lecture builds the concept around four principles.

### Principle 1 — A Runnable represents one unit of work

A Runnable has a defined responsibility. You give it input, it performs its operation and returns output.

For instance:

- a prompt template turns variables into a prompt;
- a model turns a prompt into a model response;
- a parser converts that response into a string or structured object.

### Principle 2 — Every Runnable follows a common interface

The most important method is `invoke()`.

```python
result = runnable.invoke(input_data)
```

This gives every component the same outer shape, even though their internal implementations are completely different.

A model may make an HTTP request. A prompt template may perform string formatting. A parser may extract a field from a dictionary. The caller does not need to know those internals to invoke the component.

### Principle 3 — Runnables can be connected

If Runnable A returns a value that Runnable B accepts, their outputs and inputs can be connected:

```mermaid
flowchart LR
    I["Initial input"] --> A["Runnable A"]
    A -->|"A's output"| B["Runnable B"]
    B -->|"B's output"| C["Runnable C"]
    C --> O["Final output"]
```

The connector performs the hand-off. The application does not have to manually call each component and assign every intermediate value.

### Principle 4 — A composed workflow is itself a Runnable

This is the most powerful principle.

If a connector combines Runnables A, B and C, that connector can itself expose the same `invoke()` method. Therefore, the complete A → B → C workflow is also a Runnable.

```mermaid
flowchart TD
    subgraph INNER["Composed workflow: itself a Runnable"]
        A["Runnable A"] --> B["Runnable B"] --> C["Runnable C"]
    end
    INNER --> OUTER["Can be connected to another Runnable"]
```

You can therefore connect a component to another component, or connect a complete workflow to another complete workflow. The composition mechanism does not need to change.

## 9. The LEGO analogy, properly understood

The Runnable abstraction and LEGO blocks share the same compositional idea.

| LEGO block | Runnable equivalent |
|---|---|
| Each block has a shape and purpose | Each Runnable has a responsibility |
| Blocks use compatible connection points | Runnables expose a compatible interface |
| Blocks can connect to form a structure | Runnables can connect to form a chain |
| A completed structure can connect to another block | A composed chain can connect to another Runnable |

```mermaid
flowchart TD
    subgraph A["Small composed unit"]
        A1["Prompt"] --> A2["Model"]
    end
    subgraph B["Another composed unit"]
        B1["Prompt"] --> B2["Model"] --> B3["Parser"]
    end
    A --> B
    B --> C["Larger composed workflow"]
```

### Why the fourth principle matters most

Suppose you build these two workflows:

- Workflow A: prompt → model
- Workflow B: prompt → model → parser

If both workflows expose the same Runnable interface, you can connect them without writing a special connector for “workflow A followed by workflow B.”

A composed workflow does not become a special kind of object that can no longer participate in composition. It remains a Runnable.

That is what makes the design recursive and scalable.

## 10. Common Runnable methods

The lecture introduces three important methods: `invoke`, `batch` and `stream`.

### 10.1 `invoke()` — one input, one result

```python
result = runnable.invoke(input_data)
```

Use `invoke()` when you want to run a component or a complete chain once.

### 10.2 `batch()` — multiple inputs

```python
results = runnable.batch([
    input_one,
    input_two,
    input_three,
])
```

`batch()` lets a Runnable process multiple inputs through one interface call. The returned list contains the results corresponding to the supplied inputs.

The current default implementation commonly executes individual invocations concurrently using a thread pool. A component can override batching when its underlying service provides a more efficient native batch operation. [Official Runnable reference](https://reference.langchain.com/python/langchain-core/runnables/base/Runnable/batch)

### 10.3 `stream()` — receive output progressively

```python
for chunk in runnable.stream(input_data):
    print(chunk, end="", flush=True)
```

Streaming is useful when output can be produced in pieces and the application wants to display those pieces as they arrive.

Important distinction: having a `stream()` method does not guarantee that every Runnable produces meaningful incremental chunks. The default implementation can simply call `invoke()` and yield its completed result. A component must implement streaming behaviour to provide progressive output. [Official Runnable reference](https://reference.langchain.com/python/langchain-core/runnables/base/Runnable)

### 10.4 Async counterparts

Modern Runnables also expose asynchronous counterparts:

| Synchronous | Asynchronous | Purpose |
|---|---|---|
| `invoke()` | `ainvoke()` | Run one input |
| `batch()` | `abatch()` | Run multiple inputs |
| `stream()` | `astream()` | Stream one input |

For async code:

```python
result = await runnable.ainvoke(input_data)

async for chunk in runnable.astream(input_data):
    print(chunk, end="", flush=True)
```

The prefix `a` indicates an asynchronous method. The actual performance characteristics depend on whether a component implements native asynchronous work or delegates to its synchronous implementation. [Runnable reference](https://reference.langchain.com/python/langchain-core/runnables/base/Runnable)

### Mental model

- `invoke`: run this component once.
- `batch`: run this component for several inputs.
- `stream`: expose output progressively when supported.
- `ainvoke`, `abatch`, `astream`: asynchronous counterparts.

---

# Part 3 — Build the idea from scratch

> **Sections 11–20.** This is the most important implementation part of the lecture. We first build components with different methods, see why a specialised chain is inflexible, then introduce an abstract Runnable contract and a generic connector.

## 11. Build a model component

The lecture starts with a simplified model class. We will call it `DemoLLM` because it is a demonstration implementation, not a real language model.

The class will:

1. contain a list of sample responses;
2. expose a method that accepts a prompt;
3. return one sample response inside a dictionary.

```python
import random

class DemoLLM:
    """A small demonstration model that returns a sample response."""

    def __init__(self):
        # Store possible outputs to simulate a model response.
        self.responses = [
            "Delhi is the capital of India.",
            "The IPL is a cricket league.",
            "AI stands for Artificial Intelligence.",
        ]

    def predict(self, prompt: str) -> dict[str, str]:
        # Select one sample response; the prompt is intentionally not interpreted.
        response = random.choice(self.responses)

        # Return the response in a dictionary, as the lecture's demo expects.
        return {"response": response}
```

Create and use the component:

```python
# Create the demonstration model component.
llm = DemoLLM()

# Ask the model component to process a prompt.
model_output = llm.predict("What is the capital of India?")

print(model_output)
```

Possible output:

```python
{"response": "The IPL is a cricket league."}
```

The answer may not match the prompt because this is a deliberately simplistic demo. It chooses from a fixed list instead of calling an actual LLM.

**Why use a fake model at all?** The purpose is to study the architecture. We do not need a live provider API to understand how model components are composed.

## 12. Build a prompt-template component

Next, build a component that stores a template and fills its placeholders from an input dictionary.

```python
class DemoPromptTemplate:
    """Format a prompt string using values from an input dictionary."""

    def __init__(self, template: str):
        # Store the prompt template for future formatting calls.
        self.template = template

    def format(self, input_data: dict[str, str]) -> str:
        # Replace template placeholders with values from the input dictionary.
        return self.template.format(**input_data)
```

Create an instance:

```python
# Define a prompt template with two variables.
prompt = DemoPromptTemplate(
    template="Write a {length} poem about {topic}."
)

# Supply the values required by the template.
formatted_prompt = prompt.format({
    "topic": "India",
    "length": "short",
})

print(formatted_prompt)
```

Output:

```text
Write a short poem about India.
```

The prompt component exposes `format()`, while the model component exposes `predict()`.

They perform different jobs, but their interaction styles are different.

## 13. Manually connect the components

Before introducing a generic chain, an application developer has to coordinate the steps manually.

```python
# Create the prompt component.
prompt = DemoPromptTemplate(
    template="Write a {length} poem about {topic}."
)

# Create the model component.
llm = DemoLLM()

# Format the input dictionary into a prompt string.
formatted_prompt = prompt.format({
    "topic": "India",
    "length": "short",
})

# Send the formatted prompt to the model.
model_output = llm.predict(formatted_prompt)

# Extract the response field for the application.
final_response = model_output["response"]

print(final_response)
```

The data flow is:

```mermaid
sequenceDiagram
    participant App as Application
    participant Prompt as PromptTemplate
    participant Model as DemoLLM

    App->>Prompt: format({topic, length})
    Prompt-->>App: Formatted prompt string
    App->>Model: predict(prompt string)
    Model-->>App: {response: ...}
    App->>App: Extract response field
```

This works, but the application needs to know each component's specific method name and output shape.

That is the composition problem.

## 14. Why a specialised LLM chain is not flexible enough

### 14.1 First attempt: write a chain just for prompt + model

We can write a class that knows how to connect one prompt template to one model.

```python
class PromptLLMChain:
    """A specialised chain that connects one prompt template to one model."""

    def __init__(self, prompt: DemoPromptTemplate, llm: DemoLLM):
        # Keep references to the components used by this chain.
        self.prompt = prompt
        self.llm = llm

    def run(self, input_data: dict[str, str]) -> str:
        # Convert the caller's dictionary into a formatted prompt.
        formatted_prompt = self.prompt.format(input_data)

        # Ask the model to process the formatted prompt.
        model_output = self.llm.predict(formatted_prompt)

        # Return only the text response needed by the caller.
        return model_output["response"]
```

Use it:

```python
# Create the reusable prompt and model components.
prompt = DemoPromptTemplate("Write a {length} poem about {topic}.")
llm = DemoLLM()

# Build the specialised prompt-plus-model chain.
chain = PromptLLMChain(prompt=prompt, llm=llm)

# Execute the complete workflow with one call.
result = chain.run({"topic": "India", "length": "short"})

print(result)
```

The caller no longer needs to manually call `format()` and `predict()`. The chain performs both operations.

### 14.2 The limitation: this class knows only one workflow

Now consider another application:

1. generate a joke from a topic;
2. pass that joke to a second prompt;
3. ask the model to explain the joke;
4. parse the final output.

The specialised `PromptLLMChain` was designed for exactly one prompt followed by exactly one model call. It does not naturally represent an arbitrary number of components or a composition of already-built workflows.

We could keep adding more chain classes:

- prompt → model;
- prompt → model → parser;
- prompt → model → prompt → model;
- retriever → prompt → model;
- and so on.

But that recreates the specialised-chain explosion.

### 14.3 The real requirement

We need a generic composition mechanism that can accept any number of standardised components and execute them in order.

For that to work, each component must expose the same invocation interface.

## 15. Introduce an abstract Runnable interface

### 15.1 Use abstraction to enforce a common contract

Python's `abc` module provides abstract base classes. An abstract base class can define a method that subclasses are required to implement.

We will create a simplified `Runnable` abstraction with one abstract method: `invoke()`.

```python
from abc import ABC, abstractmethod
from typing import Any, Generic, TypeVar

InputT = TypeVar("InputT")
OutputT = TypeVar("OutputT")

class Runnable(ABC, Generic[InputT, OutputT]):
    """Common interface for components that transform input into output."""

    @abstractmethod
    def invoke(self, input_data: InputT) -> OutputT:
        """Execute the component's unit of work."""
        raise NotImplementedError
```

The `InputT` and `OutputT` type variables are included to make each component's input and output contract more explicit. The key architectural idea remains the same: every subclass must implement `invoke()`.

### 15.2 What does `@abstractmethod` enforce?

A child class can inherit from `Runnable`, but it cannot be instantiated until it implements the abstract `invoke()` method.

```mermaid
classDiagram
    class Runnable {
        <<abstract>>
        +invoke(input_data)*
    }
    class DemoLLM {
        +invoke(prompt)
    }
    class DemoPromptTemplate {
        +invoke(input_data)
    }
    class StringOutputParser {
        +invoke(model_output)
    }
    Runnable <|-- DemoLLM
    Runnable <|-- DemoPromptTemplate
    Runnable <|-- StringOutputParser
```

This is not just a naming convention. The abstract base class makes the contract enforceable.

If a child class forgets to implement `invoke()`, Python raises a `TypeError` when you try to instantiate it.

### 15.3 Why this is an OOP abstraction problem

The base class defines **what every component must expose**. The child class defines **how that particular component performs its work**.

- `Runnable` says that an `invoke()` method must exist.
- `DemoLLM.invoke()` defines how the model demo generates its response.
- `DemoPromptTemplate.invoke()` defines how the prompt demo formats its input.
- `StringOutputParser.invoke()` defines how the parser extracts a string.

The caller depends on the abstraction, not on each component's internal implementation.

## 16. Convert each component to a Runnable

Now update the model and prompt components to inherit from `Runnable` and implement `invoke()`.

### 16.1 Model component

```python
import random

class DemoLLM(Runnable[str, dict[str, str]]):
    """Demonstration model that follows the Runnable interface."""

    def __init__(self):
        # Store sample responses for this demonstration model.
        self.responses = [
            "Delhi is the capital of India.",
            "The IPL is a cricket league.",
            "AI stands for Artificial Intelligence.",
        ]

    def invoke(self, input_data: str) -> dict[str, str]:
        # Pick one sample response to simulate a model invocation.
        response = random.choice(self.responses)

        # Return a consistent response dictionary.
        return {"response": response}

    def predict(self, prompt: str) -> dict[str, str]:
        # Preserve the old method as a compatibility wrapper for this demo.
        return self.invoke(prompt)
```

The important change is that the model now exposes `invoke()`.

The lecture also discusses not immediately removing an old method such as `predict()`. In a real library, removing a method can break existing applications. A deprecated compatibility method can warn users and delegate to the new method during a migration period.

For this study example, `predict()` is only a compatibility wrapper. New composition code will use `invoke()`.

### 16.2 Prompt-template component

```python
class DemoPromptTemplate(Runnable[dict[str, str], str]):
    """Prompt template that follows the Runnable interface."""

    def __init__(self, template: str):
        # Keep the template that will be formatted at invocation time.
        self.template = template

    def invoke(self, input_data: dict[str, str]) -> str:
        # Format the template using the supplied variable dictionary.
        return self.template.format(**input_data)

    def format(self, input_data: dict[str, str]) -> str:
        # Preserve the old method as a compatibility wrapper for this demo.
        return self.invoke(input_data)
```

The prompt template now exposes the exact same method name as the model: `invoke()`.

The implementations differ, but the outer interface is consistent.

### 16.3 The common interface in action

| Component | Old method | Standardised method | Input | Output |
|---|---|---|---|---|
| `DemoPromptTemplate` | `format()` | `invoke()` | `dict[str, str]` | `str` |
| `DemoLLM` | `predict()` | `invoke()` | `str` | `dict[str, str]` |

The components can now be called in the same way:

```python
prompt_output = prompt.invoke({"topic": "India", "length": "short"})
model_output = llm.invoke(prompt_output)
```

This is the standardisation that makes a generic connector possible.

## 17. Build a generic Runnable connector

Now comes the central implementation of the lecture.

### 17.1 What should the connector do?

The connector should:

1. receive a list of Runnables in its constructor;
2. store those components in the requested order;
3. implement `invoke()` because the connector itself is also a Runnable;
4. pass the current input to the first Runnable;
5. replace the current input with each step's output;
6. return the output from the final step.

### 17.2 Implement `RunnableConnector`

```python
from collections.abc import Sequence
from typing import Any

class RunnableConnector(Runnable[Any, Any]):
    """Compose multiple Runnables into one sequential Runnable."""

    def __init__(self, runnables: Sequence[Runnable[Any, Any]]):
        # Reject an empty pipeline because it has no operation to execute.
        if not runnables:
            raise ValueError("RunnableConnector requires at least one Runnable.")

        # Store the ordered components as an immutable sequence.
        self.runnables = tuple(runnables)

    def invoke(self, input_data: Any) -> Any:
        # Hold the value that will be passed from one step to the next.
        current_input = input_data

        # Execute each component in the order supplied to the connector.
        for runnable in self.runnables:
            # The current step's output becomes the next step's input.
            current_input = runnable.invoke(current_input)

        # Return the output produced by the final Runnable.
        return current_input
```

This is a simplified teaching implementation. It captures the central composition idea, but it is not a replacement for LangChain's production `RunnableSequence` implementation.

### 17.3 Why does the connector inherit from Runnable?

Because we want the connector itself to be usable wherever a Runnable is accepted.

The connector implements `invoke()`, so it satisfies the same contract as the components it contains.

```mermaid
classDiagram
    class Runnable {
        <<abstract>>
        +invoke(input_data)*
    }
    class DemoPromptTemplate {
        +invoke(input_data)
    }
    class DemoLLM {
        +invoke(prompt)
    }
    class RunnableConnector {
        -runnables
        +invoke(input_data)
    }
    Runnable <|-- DemoPromptTemplate
    Runnable <|-- DemoLLM
    Runnable <|-- RunnableConnector
    RunnableConnector o-- Runnable : contains ordered steps
```

This is the core LEGO property: a composition object follows the same contract as a leaf component.

### 17.4 Execute a prompt → model pipeline

```python
# Create a prompt component that expects topic and length.
prompt = DemoPromptTemplate(
    "Write a {length} poem about {topic}."
)

# Create the model component.
llm = DemoLLM()

# Compose the prompt and model into a single Runnable.
chain = RunnableConnector([prompt, llm])

# Invoke the entire workflow using the input required by the first component.
result = chain.invoke({
    "topic": "India",
    "length": "short",
})

print(result)
```

Possible output:

```python
{"response": "Delhi is the capital of India."}
```

### 17.5 Trace the connector's loop

Suppose the initial input is:

```python
{"topic": "India", "length": "short"}
```

The connector behaves like this:

| Loop iteration | Runnable | Input | Output |
|---|---|---|---|
| 1 | `DemoPromptTemplate` | `{"topic": "India", "length": "short"}` | `"Write a short poem about India."` |
| 2 | `DemoLLM` | Formatted prompt string | `{"response": "..."}` |

The variable `current_input` is reassigned after every step:

```python
current_input = input_data

for runnable in self.runnables:
    current_input = runnable.invoke(current_input)

return current_input
```

The connector does not need an `if` statement for prompt templates, models or parsers. It simply invokes every step.

This is possible because all the components follow the same interface.

## 18. Add an output parser as another Runnable

A model might return a dictionary containing a `response` field. The application may want only the response string.

Rather than adding parser-specific logic to `RunnableConnector`, create another component that follows the same interface.

```python
class StringOutputParser(Runnable[dict[str, str], str]):
    """Extract the response text from the model output dictionary."""

    def invoke(self, input_data: dict[str, str]) -> str:
        # Return only the text field expected by the application.
        return input_data["response"]
```

Add it to the pipeline:

```python
# Create all three reusable components.
prompt = DemoPromptTemplate(
    "Write a {length} poem about {topic}."
)
llm = DemoLLM()
parser = StringOutputParser()

# Compose prompt, model and parser into one Runnable.
chain = RunnableConnector([prompt, llm, parser])

# Execute the entire three-step workflow once.
result = chain.invoke({
    "topic": "India",
    "length": "short",
})

print(result)
```

Now the final output is a string rather than a dictionary.

```mermaid
flowchart LR
    I["{topic, length}"] --> P["Prompt Runnable"]
    P -->|"prompt string"| M["Model Runnable"]
    M -->|"{response: ...}"| S["String parser Runnable"]
    S -->|"response string"| O["Application"]
```

Notice what we did **not** change:

- We did not modify `RunnableConnector` to understand parsers.
- We did not add parser-specific logic to its loop.
- We did not create a `PromptModelParserChain` class.

We only added another Runnable to the list.

That is the practical advantage of standardised components.

## 19. Compose a chain of chains

Now we demonstrate the fourth principle: a chain is itself a Runnable, so chains can be composed into larger chains.

### 19.1 The use case: generate a joke, then explain it

The workflow contains two sub-workflows:

**Chain 1 — Joke generation**

- Input: topic
- Prompt: write a joke about the topic
- Model: generate the joke
- Output: a dictionary containing the response

**Chain 2 — Joke explanation**

- Input: dictionary containing the joke under `response`
- Prompt: explain the supplied joke
- Model: generate the explanation
- Parser: extract the final response string

The output of Chain 1 is compatible with the input expected by Chain 2.

```mermaid
flowchart LR
    I["Topic"] --> C1["Chain 1: generate joke"]
    C1 -->|"{response: joke}"| C2["Chain 2: explain joke"]
    C2 --> O["Explanation string"]
```

### 19.2 Create the first chain

```python
# Ask the model to generate a joke from a topic.
joke_prompt = DemoPromptTemplate(
    "Write a joke about {topic}."
)

# Build a Runnable that formats the topic and generates the joke.
joke_chain = RunnableConnector([
    joke_prompt,
    llm,
])
```

Because the parser is not included yet, the first chain returns the model's response dictionary:

```python
{
    "response": "...generated joke..."
}
```

### 19.3 Create the second chain

```python
# Ask the model to explain the joke found in the response field.
explanation_prompt = DemoPromptTemplate(
    "Explain the following joke: {response}"
)

# Build a Runnable that formats the joke, generates an explanation and extracts text.
explanation_chain = RunnableConnector([
    explanation_prompt,
    llm,
    parser,
])
```

The second chain expects a dictionary with the `response` key. That exactly matches the output shape of the first chain.

### 19.4 Compose the two chains

```python
# Treat both completed chains as Runnables and connect them.
full_chain = RunnableConnector([
    joke_chain,
    explanation_chain,
])

# Invoke the full workflow with only the original topic.
final_result = full_chain.invoke({"topic": "cricket"})

print(final_result)
```

The complete workflow executes as follows:

1. `full_chain` invokes `joke_chain` with the topic dictionary.
2. `joke_chain` invokes its prompt component.
3. The prompt output is passed to the model.
4. The joke chain returns a response dictionary.
5. `full_chain` passes that dictionary to `explanation_chain`.
6. The explanation prompt formats the joke.
7. The model generates an explanation.
8. The parser extracts the response string.
9. `full_chain` returns the final string.

### 19.5 Why this is so powerful

The outer connector does not know that its first step is another connector. It only knows that the first step is a Runnable.

The outer connector calls:

```python
current_input = runnable.invoke(current_input)
```

That call works for:

- a prompt component;
- a model component;
- a parser component;
- a complete chain containing several components;
- a larger chain containing other chains.

```mermaid
flowchart TD
    TOPIC["Initial topic"] --> OUTER["Outer RunnableConnector"]
    OUTER --> JOKE["Joke chain"]
    JOKE --> JP["Joke prompt"] --> JM["Model"]
    JM --> JO["Joke response dictionary"]
    JO --> EXPLAIN["Explanation chain"]
    EXPLAIN --> EP["Explanation prompt"] --> EM["Model"] --> PARSER["Parser"]
    PARSER --> RESULT["Final explanation string"]
```

A composed workflow remains a Runnable, so the same composition mechanism works at every level.

## 20. Inspect the input and output flowing through a chain

When a pipeline fails, the most useful debugging technique is to inspect the value after each stage.

For the three-stage prompt → model → parser chain:

| Stage | Expected input | Expected output |
|---|---|---|
| Prompt | Dictionary with `topic` and `length` | Formatted prompt string |
| Model | Prompt string | Dictionary with `response` |
| Parser | Dictionary with `response` | Response string |

A data-flow trace might look like:

```text
Initial input:
{"topic": "India", "length": "short"}

After prompt.invoke(...):
"Write a short poem about India."

After llm.invoke(...):
{"response": "Delhi is the capital of India."}

After parser.invoke(...):
"Delhi is the capital of India."
```

The key rule is:

> The output type and shape of one Runnable must be acceptable to the input contract of the next Runnable.

The common interface standardises **how** components are called. It does not make incompatible data shapes magically compatible.

---

# Part 4 — Connect the idea to LangChain

> **Sections 21–24.** The scratch implementation is an educational model. LangChain's actual implementation has more capabilities, but it follows the same underlying design principle.

## 21. How real LangChain components follow the Runnable contract

The lecture opens the LangChain source hierarchy to show that real components ultimately implement or inherit the Runnable abstraction.

The exact class hierarchy contains intermediate base classes and can change between releases. The important architectural relationship is that model, prompt and parser components expose the common Runnable behaviour.

Examples from the current Python reference:

| LangChain component | Runnable relationship |
|---|---|
| `BasePromptTemplate` | Inherits from `RunnableSerializable[dict[str, Any], PromptValue]` |
| `BaseLanguageModel` | Inherits from `RunnableSerializable[LanguageModelInput, LanguageModelOutput]` |
| `BaseOutputParser` | Inherits from `RunnableSerializable[LanguageModelOutput, T]` |

References: [BasePromptTemplate](https://reference.langchain.com/python/langchain-core/prompts/base/BasePromptTemplate), [BaseLanguageModel](https://reference.langchain.com/python/langchain-core/language_models/base/BaseLanguageModel), [BaseOutputParser](https://reference.langchain.com/python/langchain-core/output_parsers/base/BaseOutputParser).

### 21.1 Why the inheritance relationship matters

Because those components follow a common interface, they can participate in the same composition system.

```mermaid
classDiagram
    class Runnable {
        <<interface / base abstraction>>
        +invoke(input)
        +batch(inputs)
        +stream(input)
    }
    class BasePromptTemplate
    class BaseLanguageModel
    class BaseOutputParser
    class RunnableSequence

    Runnable <|-- BasePromptTemplate
    Runnable <|-- BaseLanguageModel
    Runnable <|-- BaseOutputParser
    Runnable <|-- RunnableSequence
```

The diagram is conceptual. The actual inheritance paths include serialisation and other base classes; it is not intended as a complete source-code class diagram.

### 21.2 The connector is also a Runnable

The simplified connector created in this lecture demonstrates the same architectural idea as LangChain's sequential composition object.

However, `RunnableConnector` is our teaching class name. It is **not** the official LangChain class name. The corresponding built-in composition primitive in modern LangChain is `RunnableSequence`.

## 22. The modern LCEL equivalent

The manual connector demonstrates the concept. In modern LangChain, the same sequential composition is normally expressed using LCEL and the pipe operator (`|`).

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

# Create a chat model from the provider integration package.
model = ChatOpenAI(model="YOUR_OPENAI_MODEL")

# Create a prompt component with a topic input variable.
prompt = ChatPromptTemplate.from_template(
    "Write a short explanation of {topic}."
)

# Compose the prompt, model and parser into one Runnable sequence.
chain = prompt | model | StrOutputParser()

# Invoke the complete workflow with its initial input.
result = chain.invoke({"topic": "Runnable abstraction"})

print(result)
```

The conceptual mapping is:

| Scratch implementation | Current LangChain equivalent |
|---|---|
| `Runnable` base abstraction | `langchain_core.runnables.Runnable` and related types |
| `RunnableConnector([...])` | `RunnableSequence`, commonly created with `|` |
| `DemoPromptTemplate` | `PromptTemplate` / `ChatPromptTemplate` |
| `DemoLLM` | A model Runnable such as `ChatOpenAI` |
| `StringOutputParser` | `StrOutputParser` |
| `chain.invoke(input)` | `chain.invoke(input)` |

### 22.1 What does the pipe operator create?

The pipe operator composes Runnables into a `RunnableSequence`:

```python
chain = first_runnable | second_runnable | third_runnable
```

Conceptually, this is equivalent to a sequential connector containing the same three components.

The official reference describes `RunnableSequence` as a sequence in which the output of one Runnable becomes the input of the next. It can be constructed with the `|` operator or instantiated directly. [RunnableSequence reference](https://reference.langchain.com/python/langchain-core/runnables/base/RunnableSequence)

### 22.2 Composition is broader than a simple list

The lecture's `RunnableConnector` is deliberately a simple sequential loop. Modern LangChain also provides higher-level composition primitives, including:

- `RunnableSequence` for sequential execution;
- `RunnableParallel` for independent branches that receive the same input;
- `RunnableBranch` for conditional routing.

These patterns were covered in the previous Chains lecture. The common Runnable contract is what lets these composition objects participate in larger pipelines too. [Runnable reference](https://reference.langchain.com/python/langchain-core/runnables/base/Runnable)

## 23. What the simplified connector leaves out

The scratch-built connector is intentionally small. It teaches the core idea but does not implement the complete production behaviour of LangChain's Runnable system.

| Capability | Scratch `RunnableConnector` | Production LangChain Runnable system |
|---|---|---|
| Common `invoke()` method | Yes | Yes |
| Sequential composition | Yes | Yes, through `RunnableSequence` |
| Nested chain composition | Yes | Yes |
| Batch execution | Not implemented | Standard `batch()` / `abatch()` interface |
| Streaming | Not implemented | `stream()` / `astream()` and transformation support |
| Async execution | Not implemented | `ainvoke()` / `abatch()` / `astream()` |
| Execution configuration | Not implemented | Config supports tags, metadata, concurrency and other settings |
| Tracing / callbacks | Not implemented | Integrated execution and callback support |
| Input / output schema inspection | Not implemented | Schema and graph inspection facilities |
| Retry / fallback helpers | Not implemented | Runnable helper methods are available |

### 23.1 The abstraction is simple; the runtime is more involved

The minimum conceptual contract is easy to understand:

```python
output = runnable.invoke(input_data)
```

But a real framework also needs to make the same workflow work with async calls, batching, streaming, configuration, tracing, errors and composition.

The important distinction is:

- **Runnable abstraction:** the shared interface and composability model.
- **Runnable implementation:** the execution machinery that provides capabilities such as async, batch, stream, tracing and configuration.

### 23.2 Streaming is not automatically token streaming

The presence of a `stream()` method does not guarantee incremental output at every point in a chain. A default implementation may call `invoke()` and yield its final result. A sequence can preserve streaming when its components implement the relevant transformation behaviour; a blocking component may delay downstream streaming. See the [RunnableSequence reference](https://reference.langchain.com/python/langchain-core/runnables/base/RunnableSequence).

This matters when designing a user-facing chatbot: the model may support token streaming, but a custom intermediate step can still prevent the complete pipeline from streaming immediately.

## 24. Current API and version notes

The notes use modern `langchain-core` Runnable APIs for current examples.

### 24.1 Useful imports

| Component | Import |
|---|---|
| `Runnable` | `from langchain_core.runnables import Runnable` |
| `RunnableSequence` | `from langchain_core.runnables import RunnableSequence` |
| `RunnableParallel` | `from langchain_core.runnables import RunnableParallel` |
| `RunnableLambda` | `from langchain_core.runnables import RunnableLambda` |
| `ChatPromptTemplate` | `from langchain_core.prompts import ChatPromptTemplate` |
| `StrOutputParser` | `from langchain_core.output_parsers import StrOutputParser` |
| `ChatOpenAI` | `from langchain_openai import ChatOpenAI` |

Install the components used in the modern example:

```bash
pip install -U langchain-core langchain-openai
```

### 24.2 Legacy chain classes and LangChain v1

The lecture discusses historical chain abstractions such as `LLMChain` and retrieval QA chains to explain why a common composition interface became important.

In LangChain v1, many legacy chain implementations moved out of the main `langchain` package into `langchain-classic`. For new composition code, prefer the Runnable / LCEL approach rather than starting with older specialised chain classes. The migration guide explains the package changes and imports. [LangChain v1 migration guide](https://docs.langchain.com/oss/python/migrate/langchain-v1)

For example, an older import may have looked like:

```python
# Legacy package layout from older versions.
from langchain.chains import LLMChain
```

The v1 compatibility package uses:

```python
# Legacy chain support when maintaining an older application.
from langchain_classic.chains import LLMChain
```

This is for compatibility and migration. It is separate from the modern LCEL composition shown above.

### 24.3 Current official references

- [Runnable overview and methods](https://reference.langchain.com/python/langchain-core/runnables)
- [Runnable base class](https://reference.langchain.com/python/langchain-core/runnables/base/Runnable)
- [RunnableSequence](https://reference.langchain.com/python/langchain-core/runnables/base/RunnableSequence)
- [Runnable batch method](https://reference.langchain.com/python/langchain-core/runnables/base/Runnable/batch)
- [BasePromptTemplate](https://reference.langchain.com/python/langchain-core/prompts/base/BasePromptTemplate)
- [BaseLanguageModel](https://reference.langchain.com/python/langchain-core/language_models/base/BaseLanguageModel)
- [BaseOutputParser](https://reference.langchain.com/python/langchain-core/output_parsers/base/BaseOutputParser)
- [LangChain v1 migration guide](https://docs.langchain.com/oss/python/migrate/langchain-v1)

---

# Part 5 — Engineering perspective

> **Sections 25–29.** The Runnable concept is not just a LangChain implementation detail. It is an example of a general software design principle: define a stable contract for components, then make compositions obey the same contract.

## 25. Why this abstraction is powerful

### 25.1 It separates interface from implementation

A connector does not need to know how a model calls an API, how a prompt formats text or how a parser extracts a field.

It only needs to know:

```python
next_output = component.invoke(current_input)
```

This reduces coupling between the orchestration layer and the individual components.

### 25.2 It makes components interchangeable at the composition boundary

A developer can replace one model Runnable with another compatible model Runnable without rewriting the sequence orchestration.

The replacement still needs to respect the expected input/output contract. A different provider may have different capabilities, so provider configuration and feature compatibility still matter.

### 25.3 It reduces the need for workflow-specific glue classes

Instead of creating a new chain class every time a new combination appears, developers can compose standardised units.

```mermaid
flowchart TD
    COMPONENTS["Reusable Runnable components"] --> COMPOSE["Generic composition"]
    COMPOSE --> W1["Workflow A"]
    COMPOSE --> W2["Workflow B"]
    COMPOSE --> W3["Workflow C"]
    W1 --> COMPOSE2["Workflows can also be composed"]
    W2 --> COMPOSE2
    W3 --> COMPOSE2
```

### 25.4 It enables recursive composition

A component can be composed into a chain. That chain can be composed into a larger chain. The larger chain remains compatible with the same interface.

This removes the need for the orchestration layer to have separate logic for “simple component” and “already-composed workflow.”

### 25.5 It creates a strong mental model for framework design

A good framework does not only provide many useful classes. It provides a small number of stable abstractions that make those classes work together.

The Runnable interface is powerful because it standardises the connection point.

## 26. Designing components with clear contracts

The `invoke()` method standardises how a component is called, but every component still needs a clear input/output contract.

For example:

```text
Prompt Runnable
Input:  {"topic": str, "length": str}
Output: str

Model Runnable
Input:  str
Output: {"response": str}

Parser Runnable
Input:  {"response": str}
Output: str
```

### 26.1 Method compatibility is not data compatibility

Two objects may both implement `invoke()` and still be incompatible with one another.

For example:

- Runnable A returns a plain string.
- Runnable B expects a dictionary with a `query` key.

Both are Runnables, but they cannot be connected directly without an adapter.

### 26.2 Use adapters when shapes do not match

An adapter can transform one output shape into the input expected by the next component.

```mermaid
flowchart LR
    A["Runnable A\nreturns str"] --> ADAPT["Adapter Runnable\nwrap string in dict"]
    ADAPT --> B["Runnable B\nexpects {query: str}"]
```

For example:

```python
class QueryAdapter(Runnable[str, dict[str, str]]):
    """Convert a plain query string into the dictionary expected downstream."""

    def invoke(self, input_data: str) -> dict[str, str]:
        # Give the string the key required by the next Runnable.
        return {"query": input_data}
```

Now the adapter's output matches the downstream Runnable's input.

### 26.3 Think about errors and side effects too

A useful production contract should document more than the Python type:

- required fields and validation rules;
- possible exceptions and retry behaviour;
- whether the component performs I/O;
- whether it changes persistent state;
- whether it is safe to retry;
- whether it supports async and streaming;
- what configuration or external dependencies it needs.

The Runnable abstraction provides a common execution interface. It does not automatically solve these application-specific design concerns.

## 27. Connecting the LEGO idea to backend architecture

The lecture's LEGO analogy connects naturally to a broader backend design idea: build reusable, standardised components that can be connected to assemble workflows.

### 27.1 The general design

Imagine a backend component interface:

```python
class BackendComponent(ABC):
    @abstractmethod
    def execute(self, input_data):
        raise NotImplementedError
```

Individual components could implement tasks such as:

- validate request;
- load a database record;
- call an external API;
- transform data;
- apply a business rule;
- persist a result;
- publish an event.

A workflow connector could invoke those components in order, passing each result to the next.

The architectural shape is similar to the Runnable design:

```mermaid
flowchart TD
    REQUEST["Incoming request"] --> VALIDATE["Validation component"]
    VALIDATE --> LOAD["Repository component"]
    LOAD --> TRANSFORM["Transformation component"]
    TRANSFORM --> SERVICE["Business logic component"]
    SERVICE --> SAVE["Persistence component"]
    SAVE --> RESPONSE["Response"]
```

### 27.2 The important challenge is standardising contracts

If the repository returns a database model but the service expects a plain dictionary, the two components cannot be connected safely without defining the transformation.

A robust component system should make these contracts explicit:

| Contract dimension | Question |
|---|---|
| Input | What exact data does the component accept? |
| Output | What exact data does it return? |
| Errors | Which failures can it raise? |
| Side effects | Does it write to a database or call an external service? |
| Dependencies | Does it need a DB connection, API client or configuration? |
| Execution | Is it synchronous, asynchronous, batchable or streamable? |
| Transactions | Which component owns transaction boundaries? |

### 27.3 Do not blindly turn every backend function into a Runnable

The analogy is useful, but backend systems have concerns that a simple `invoke(input) -> output` interface does not automatically address.

For example:

- database operations may need to share a transaction;
- two operations may depend on the same connection or unit of work;
- retries may duplicate a payment or another non-idempotent side effect;
- a workflow may need branching, compensation or concurrency limits;
- security and authorisation must be enforced at the correct boundary.

The lesson is to borrow the compositional principle, not copy the abstraction without considering backend semantics.

## 28. How this applies to RepoLens and Threadline

### 28.1 RepoLens: repository question-answering pipeline

A simplified RepoLens request can be broken into components:

| Component | Input | Output |
|---|---|---|
| Repository validator | Repository URL | Validated repository identifier |
| Repository loader | Repository identifier | Repository metadata / file tree |
| Retriever | Question + repository index | Relevant code chunks |
| Prompt builder | Question + evidence | Model prompt/messages |
| Model | Prompt/messages | Model response |
| Answer parser | Model response | Answer + source references |

```mermaid
flowchart LR
    Q["Question + repository URL"] --> V["Validate repository"]
    V --> R["Retrieve relevant code"]
    R --> P["Build evidence prompt"]
    P --> M["LLM"]
    M --> PARSE["Parse answer and citations"]
    PARSE --> O["Answer with GitHub source links"]
```

Some parts are sequential because later steps depend on earlier results. Other independent retrieval or analysis operations could be parallelised if they do not depend on each other's output.

### 28.2 Threadline: a chat turn pipeline

Threadline's backend has a naturally sequential path:

1. validate the request and expected conversation head;
2. load conversation state;
3. select recent messages and summary context;
4. build the prompt/messages;
5. call the model;
6. process the model response;
7. persist the completed turn and usage information.

```mermaid
flowchart TD
    REQ["Chat request"] --> VALIDATE["Validate request and conversation head"]
    VALIDATE --> LOAD["Load conversation state"]
    LOAD --> CONTEXT["Build model context"]
    CONTEXT --> PROMPT["Build prompt/messages"]
    PROMPT --> MODEL["Call chat model"]
    MODEL --> PROCESS["Process response and usage"]
    PROCESS --> SAVE["Persist completed turn"]
    SAVE --> OUT["Return response"]
```

The Runnable mental model can help make each transformation explicit. However, persistence and concurrency rules must remain deliberately designed. For example, a stale-tab check and the atomic persistence of a turn should not be treated as ordinary interchangeable text transformations.

### 28.3 A useful way to think about component design

For each stage, ask:

1. What is its responsibility?
2. What does it require as input?
3. What does it guarantee as output?
4. What errors or side effects can occur?
5. Can it be reused independently?
6. Can it be composed with other components without knowing their internal implementation?

This is the engineering value of the Runnable idea beyond LangChain.

## 29. Common mistakes and debugging

### Mistake 1: thinking a Runnable must contain an LLM

A Runnable is a unit of work, not an LLM wrapper. Prompt templates, parsers, retrievers, transformations and composed workflows can all be Runnables.

### Mistake 2: thinking the common method makes all components interchangeable in every position

The common interface standardises invocation. It does not guarantee that the output from one component matches the input expected by another.

### Mistake 3: forgetting that the connector must itself implement the interface

If the connector is supposed to be composable, it must expose the same public contract—`invoke()` in the simplified design.

### Mistake 4: writing a specialised connector for each new combination

That recreates the original problem. Keep the connector generic and let each component own its own work.

### Mistake 5: assuming that a nested chain is a special case

A nested chain is simply another Runnable from the outer connector's perspective. Invoke it like any other component.

### Mistake 6: mismatching dictionary keys

If the next prompt requires `{response}`, the previous step must provide a dictionary containing `response`, or an adapter must create it.

### Mistake 7: confusing `invoke()` with actual model prediction

A Runnable's `invoke()` method performs that component's own unit of work. For a prompt, it may format a prompt. For a parser, it may parse data. Only a model Runnable performs model inference.

### Mistake 8: assuming `stream()` always streams tokens

Streaming depends on the component implementation and the chain's ability to propagate chunks. A method named `stream()` is not a guarantee of token-level streaming at every stage.

### Mistake 9: assuming the lecture's `RunnableConnector` is a real LangChain class

It is a teaching implementation used to demonstrate the design. In current LangChain, sequential composition is provided by `RunnableSequence`, usually through the `|` operator.

### Debugging checklist

When a composed Runnable fails, inspect:

1. **Initial input:** Does it match the first component's expected input?
2. **Step output:** What exact type and shape did the current component return?
3. **Next-step contract:** Can the next component accept that output?
4. **Dictionary keys:** Are required keys present and spelled correctly?
5. **Component order:** Are the steps in dependency order?
6. **Nested workflow:** Does the inner chain return the shape expected by the outer chain?
7. **Exceptions:** Did a component raise an error before the next step ran?
8. **Streaming requirement:** Does every stage support the streaming behaviour the application expects?

---

## 30. Revision cheat sheet

### One-line definitions

| Term | Meaning |
|---|---|
| Runnable | A unit of work with a common execution interface |
| `invoke()` | Executes one input through a Runnable |
| `batch()` | Executes a Runnable against multiple inputs |
| `stream()` | Yields output progressively when supported |
| Abstract base class | A base class that can enforce required methods on subclasses |
| `@abstractmethod` | Marks a method that concrete subclasses must implement |
| Runnable connector | The lecture's generic teaching class for sequential composition |
| `RunnableSequence` | LangChain's built-in sequential composition primitive |
| LCEL | LangChain Expression Language for composing Runnables |
| `|` | Composes Runnable-like units into a sequence |
| Recursive composition | A composed workflow can itself be used as a component |
| Input/output contract | The expected data shape accepted and produced by a component |

### The four principles

1. A Runnable represents a unit of work.
2. Every Runnable follows a common interface.
3. Runnables can be connected, passing outputs to the next input.
4. A composed workflow is itself a Runnable and can be composed again.

### The central implementation pattern

```python
class Runnable(ABC):
    @abstractmethod
    def invoke(self, input_data):
        raise NotImplementedError
```

### Generic sequential connector

```python
class RunnableConnector(Runnable):
    def __init__(self, runnables):
        self.runnables = runnables

    def invoke(self, input_data):
        current_input = input_data
        for runnable in self.runnables:
            current_input = runnable.invoke(current_input)
        return current_input
```

### Modern LangChain composition

```python
chain = prompt | model | StrOutputParser()
result = chain.invoke({"topic": "Runnables"})
```

### Most important mental model

```text
One component       = one Runnable
Multiple Runnables  = one composed Runnable
Multiple chains     = a larger composed Runnable

The interface stays the same at every level.
```

---

## 31. Self-quiz

Try answering these without looking at the explanations above.

### Questions

1. Why was a common Runnable abstraction needed after LangChain already had model, prompt, retriever and parser components?
2. Why was provider abstraction useful when different companies exposed different LLM APIs?
3. Why is an LLM only one component of a RAG application?
4. What were the two major disadvantages of having many specialised chain classes?
5. What was the core interface mismatch between prompt templates, models, retrievers and parsers in the lecture's simplified examples?
6. What is a Runnable?
7. What does the `invoke()` method standardise?
8. What are the four principles of Runnables described in the lecture?
9. Why is the fourth principle—chain itself is a Runnable—especially powerful?
10. What is the difference between `invoke()`, `batch()` and `stream()`?
11. Does the existence of a `stream()` method guarantee token-by-token streaming?
12. Why does a prompt template need an input dictionary in the demonstration?
13. Why does the demonstration model return a dictionary containing `response`?
14. Why did the specialised `PromptLLMChain` lack flexibility?
15. What does an abstract base class enforce?
16. What role does `@abstractmethod` play in the `Runnable` base class?
17. Why must `DemoLLM` implement `invoke()` after inheriting from `Runnable`?
18. Why should a library avoid immediately removing an old method such as `predict()` when introducing a new interface?
19. What does `RunnableConnector` store?
20. What happens to `current_input` inside the connector's loop?
21. Why is the connector itself a Runnable?
22. How can a parser be added without changing the connector implementation?
23. What input/output compatibility is required to compose two Runnables?
24. How can two chains be connected into a larger chain?
25. Is `RunnableConnector` the actual current LangChain class for sequential composition?
26. What is the modern built-in equivalent used for sequential composition?
27. What does the pipe operator (`|`) construct?
28. What additional features does the production Runnable system provide beyond the simple lecture connector?
29. Why is an adapter useful between two otherwise incompatible Runnables?
30. What backend concerns are not automatically solved by a common `invoke()` interface?

### Answers

1. The components had different method names and interaction styles, so connecting them required workflow-specific glue code.
2. It reduced the amount of provider-specific API code application developers had to write when switching or supporting providers.
3. A RAG application must load and split documents, embed and store them, retrieve evidence, construct a prompt and process the model output.
4. The framework became harder to maintain, and developers had to learn which specialised chain to use for each workflow.
5. The model used `predict()`, the prompt used `format()`, the retriever used a retrieval method and the parser used `parse()`.
6. A unit of work that accepts input, performs an operation and returns output through a common interface.
7. It standardises how a component is invoked, regardless of its internal implementation.
8. Unit of work; common interface; composable components; and a composed workflow is itself a Runnable.
9. Because a chain can be passed to the same connector as an individual component, enabling recursive composition.
10. `invoke()` runs one input, `batch()` runs multiple inputs and `stream()` yields output progressively when supported.
11. No. The implementation must support incremental streaming; a default may simply yield the completed result.
12. The template contains placeholders such as `topic` and `length`, which must be filled at invocation time.
13. It provides a predictable output shape so the next parser or component can retrieve the response using a known key.
14. It was written for one fixed workflow—one prompt followed by one model call—not arbitrary sequences or nested workflows.
15. It defines a common structure and can prevent instantiation until required abstract methods are implemented.
16. It marks `invoke()` as a method every concrete Runnable subclass must implement.
17. The base abstraction requires every concrete subclass to provide its own `invoke()` implementation.
18. Existing users may depend on the old method. A deprecation period and compatibility wrapper reduce breaking changes.
19. An ordered sequence of Runnable components.
20. It is replaced by the output of each component, which becomes the next component's input.
21. So it can be passed into another connector and composed like any other Runnable.
22. Implement the parser as a Runnable and append it to the component sequence.
23. The output produced by the first must match the input expected by the second, including type, keys and structure.
24. Put the first chain and second chain inside another connector because each chain exposes `invoke()`.
25. No. It is a simplified teaching class created for the lecture's demonstration.
26. `RunnableSequence`.
27. A Runnable sequence, where each step receives the previous step's output.
28. Async execution, batch, streaming support, execution configuration, tracing, schema inspection, and other helpers.
29. It transforms the output shape of one component into the input shape expected by the next.
30. Transaction ownership, side-effect safety, idempotency, authorisation, dependency management, retries and workflow-specific error handling.

---

## 32. Hands-on exercises

### Exercise 1 — Standardise a text transformer

Create a `TextUppercase` component that inherits from `Runnable`.

Requirements:

- its `invoke()` method accepts a string;
- it returns the string in uppercase;
- it can be used inside `RunnableConnector`.

### Exercise 2 — Build a three-component pipeline

Create:

1. a prompt template that accepts a `name`;
2. a demonstration processor that wraps the text in a dictionary;
3. a parser that extracts the value from the dictionary.

Connect them using one generic connector. Do not add special-case logic to the connector.

### Exercise 3 — Verify the abstract contract

Create a class that inherits from `Runnable` but does not implement `invoke()`.

Try to instantiate it. Observe the error, then implement the missing method and try again.

### Exercise 4 — Build a chain of chains

Create two chains:

- Chain A: accepts a topic and generates a short description dictionary.
- Chain B: accepts that dictionary and returns a formatted final string.

Create a third connector that combines Chain A and Chain B. Invoke only the outer chain.

### Exercise 5 — Add an adapter

Create one Runnable that returns a string and another that expects `{"query": ...}`. Write an adapter Runnable between them so they can be composed.

### Exercise 6 — Design a backend component contract

Choose a small backend workflow, such as:

- validate an input;
- load a record;
- transform the record;
- persist a result.

For each component, document its input type, output type, errors, side effects and dependencies. Decide where transaction boundaries should live. Then sketch a connector that composes the workflow without knowing each component's internals.

---

## Final takeaway

The most important shift is from **building a separate chain for every workflow** to **building components that share one interface and composing them generically**.

The `invoke()` contract makes individual components compatible at the orchestration boundary. The connector follows the same contract, so a completed chain can be reused as a component in a larger chain. This is the foundation of the LEGO-like composition model.

The lecture's simplified `RunnableConnector` makes that idea visible in a few lines of Python. Modern LangChain provides the production version of the composition model through Runnables, `RunnableSequence`, LCEL and the broader execution interface.
