# LangChain Tools, Toolkits, and MCP — Complete Study Notes

> **Chapter:** Building tools for agents  
> **Lecture length:** ~45 minutes  
> **Notes updated:** 18 December 2026  
> **Primary focus:** What tools are, how LangChain represents them, the three custom-tool construction patterns, toolkits, and how LangChain tools relate to MCP.

These notes preserve the lecture's progression and examples, then add a separate **current-practice and MCP discussion** based on the questions raised after the lecture. The distinction matters because the lecture uses older LangChain integrations and a simplified description of how an LLM executes a tool.

## Table of contents

- [1. Where this chapter fits in the playlist](#1-where-this-chapter-fits-in-the-playlist)
- [2. Why do LLM applications need tools?](#2-why-do-llm-applications-need-tools)
- [3. What exactly is a tool?](#3-what-exactly-is-a-tool)
- [4. How tools fit into an agent](#4-how-tools-fit-into-an-agent)
- [5. Built-in tools and custom tools](#5-built-in-tools-and-custom-tools)
- [6. Built-in tool examples from the lecture](#6-built-in-tool-examples-from-the-lecture)
- [7. Creating custom tools: three patterns](#7-creating-custom-tools-three-patterns)
  - [7.1 The `@tool` decorator](#71-the-tool-decorator)
  - [7.2 `StructuredTool` with a Pydantic schema](#72-structuredtool-with-a-pydantic-schema)
  - [7.3 Subclassing `BaseTool`](#73-subclassing-basetool)
  - [7.4 Comparing the three patterns](#74-comparing-the-three-patterns)
- [8. Tool metadata and the schema sent to the model](#8-tool-metadata-and-the-schema-sent-to-the-model)
- [9. Toolkits](#9-toolkits)
- [10. Tool integrations vs MCP — the key architectural distinction](#10-tool-integrations-vs-mcp--the-key-architectural-distinction)
  - [10.1 Native LangChain integration path](#101-native-langchain-integration-path)
  - [10.2 MCP path](#102-mcp-path)
  - [10.3 Is the difference simply where the code lives?](#103-is-the-difference-simply-where-the-code-lives)
  - [10.4 Can LangChain use both?](#104-can-langchain-use-both)
- [11. LangChain as an MCP client](#11-langchain-as-an-mcp-client)
- [12. Building an MCP server with FastMCP](#12-building-an-mcp-server-with-fastmcp)
- [13. A practical architecture using both approaches](#13-a-practical-architecture-using-both-approaches)
- [14. Designing safe, production-quality tools](#14-designing-safe-production-quality-tools)
- [15. Common misconceptions and corrections](#15-common-misconceptions-and-corrections)
- [16. Revision sheet](#16-revision-sheet)
- [17. Knowledge-check questions with answers](#17-knowledge-check-questions-with-answers)
- [18. Hands-on exercises](#18-hands-on-exercises)
- [19. Official references and further reading](#19-official-references-and-further-reading)

---

## 1. Where this chapter fits in the playlist

The lecturer divides the playlist so far into two broad parts, and introduces a third part in this video.

| Playlist segment | What it covers | Examples |
|---|---|---|
| Part 1 — LangChain fundamentals | The building blocks used to construct LLM applications | Models, prompts, chains, and related abstractions |
| Part 2 — Retrieval-Augmented Generation | Building a pipeline that retrieves relevant external information before generation | Document loaders, text splitters, vector stores, retrievers, RAG systems |
| Part 3 — Agents | Giving an LLM access to actions and letting it choose when to use them | Tools, tool calling, agents, and later agent workflows |

This chapter is the first chapter of the agents segment. It focuses on **tools**. The next conceptual step is tool calling: connecting a model to tools so that it can request their execution. Agents combine the model, tool-calling mechanism, and tools into a loop that can work towards a goal.

### The dependency between the topics

```mermaid
flowchart TD
    A[LLM fundamentals] --> B[Tools]
    B --> C[Tool calling]
    A --> C
    C --> D[Agents]
    D --> E[Multi-step agent workflows]
    style B fill:#dbeafe,stroke:#2563eb,color:#111827
    style D fill:#dcfce7,stroke:#16a34a,color:#111827
```

The order is intentional: before learning how an LLM requests a tool, understand what a tool is, what information describes it, and what code runs when it is invoked.

---

## 2. Why do LLM applications need tools?

### 2.1 The two core capabilities in the lecture's mental model

The lecturer starts with two broad capabilities of an LLM:

1. **Reasoning:** interpreting a request, breaking it into steps, comparing alternatives, and deciding what kind of answer or action may be needed.
2. **Language generation:** producing text in response to the request.

The lecture summarizes this as:

> An LLM can think and speak, but it cannot independently perform arbitrary actions in the outside world.

This is a teaching simplification, not a complete technical definition of every modern model. Models may have other capabilities (for example, image understanding), and some hosted products include provider-managed tools. The important distinction for this chapter is that **the model's text-generation process is not itself the execution of your application's Python code, a database query, or an external API request**.

### 2.2 The train-booking example

Imagine a user asks:

> What is the best way to travel from Delhi to Mumbai?

An LLM can explain that flights, trains, and buses are possible options. But then the user asks:

> Book me a ticket on this train.

Generating a sentence that says a ticket was booked is not the same as actually booking one. A real booking requires interaction with a booking system, authentication, availability checks, user details, payment, and a confirmed write operation.

The model needs an external capability that can perform the operation. A tool can provide that capability.

### 2.3 Examples of tasks that benefit from tools

| Task | Why a tool is useful |
|---|---|
| Search for current news or weather | The model's learned knowledge is not a live feed of current events. A search or weather API can retrieve current data. |
| Perform exact or complex calculations | A calculator or code-execution tool can return deterministic results instead of relying on generated arithmetic. |
| Call an external API | A tool can send an authenticated request to a service and return its response. |
| Send an email or Slack message | A tool can perform the actual side effect after permission and input checks. |
| Query an application database | A tool can run a restricted, validated database operation and return relevant records. |
| Run code or shell commands | A tool can execute code in a controlled runtime or sandbox. |

An LLM can sometimes do arithmetic or write code in its response. The point is not that it is incapable of producing such text. The point is that **textual reasoning is not a substitute for an authoritative execution environment** when correctness, freshness, or side effects matter.

### 2.4 The lecturer's “hands and legs” analogy

The lecturer compares an LLM to a human body with a brain and the ability to speak, but without hands and legs. Tools provide the ability to perform actions.

```mermaid
flowchart LR
    A[LLM] --> B[Reason about the request]
    A --> C[Generate language]
    A -. needs an external capability .-> D[Tool]
    D --> E[Search]
    D --> F[Call an API]
    D --> G[Query a database]
    D --> H[Execute code]
```

The analogy is useful for remembering the motivation. It should not be taken literally: the model does not reach out and execute arbitrary functions by itself. The application runtime mediates that execution, as explained in Section 4.

---

## 3. What exactly is a tool?

### 3.1 Basic definition

A tool is a callable capability exposed to an LLM application through a defined interface. In a simple LangChain example, it may wrap a Python function. That function contains the actual implementation, while the tool also carries information that describes how it can be used.

A tool commonly has three important pieces of metadata:

| Piece | Purpose | Example |
|---|---|---|
| **Name** | Identifies the capability | `multiply` |
| **Description** | Explains what it does and when it should be used | “Multiply two integers and return the product.” |
| **Input schema** | Defines the arguments and their types | `a: integer`, `b: integer` |

It also has an implementation: the function, coroutine, class method, API wrapper, or remote operation that performs the work.

### 3.2 The multiplication example

Suppose the model should not be trusted to perform an exact multiplication itself. We write a normal function:

```python
def multiply(a: int, b: int) -> int:
    """Multiply two integers and return their product."""
    return a * b
```

By itself, this is an ordinary Python function. It is executable by Python code, but it has not yet been packaged as a LangChain tool.

LangChain can turn it into a tool and infer an input schema from its type hints. The tool then becomes something an agent can be given as an available capability.

### 3.3 Why type hints and descriptions matter

The model needs a useful contract for every tool:

- What can this tool do?
- Under what circumstances should the model use it?
- What arguments does it need?
- What does each argument mean?
- What kind of result should it expect?

Type hints help construct the input schema. Descriptions help the model distinguish between tools and choose the right one. Descriptions are therefore part of the tool's interface, not merely comments for human developers.

For example, compare:

- Weak: `Search the web.`
- Better: `Search the web for current information. Use this when the question depends on recent events or facts that may have changed.`

The second description gives the model more guidance about when the tool is appropriate.

### 3.4 A tool is also a Runnable in LangChain

A LangChain tool implements the Runnable interface. It can be called directly with `.invoke(...)` or asynchronously with `.ainvoke(...)`.

```python
result = multiply_tool.invoke({"a": 3, "b": 5})
print(result)  # 15
```

This is useful to understand: a tool does not need an agent or an LLM to be executed. You can invoke and test it directly. The agent integration is a separate step.

```mermaid
flowchart TD
    A[Python function or remote capability] --> B[LangChain tool wrapper]
    B --> C[Runnable interface]
    C --> D[invoke / ainvoke]
    C --> E[Can be provided to an agent]
```

**Important distinction:** creating a tool object does not automatically connect it to a model. You must still provide it to the model/agent using the tool-calling integration.

---

## 4. How tools fit into an agent

### 4.1 Agent definition from the lecture

The lecture describes an AI agent as an LLM-powered system that can autonomously reason, decide, and take actions using external tools or APIs to achieve a goal.

This gives two high-level responsibilities:

- **Reasoning and decision-making:** supplied by the model.
- **Action execution:** made possible by tools and the surrounding runtime.

The agent combines the two.

### 4.2 The complete tool-use cycle

The lecture informally says that the LLM selects a tool, gives it inputs, the tool performs the task, and the result comes back. That is a useful high-level story, but the execution boundary deserves precision.

In a typical tool-calling application:

1. The application registers a set of tools and makes their descriptions and input schemas available to the model.
2. The model decides whether a tool is useful.
3. If it wants a tool, the model returns a **tool-call request**: a tool name plus structured arguments.
4. The application/agent runtime validates and dispatches that request to the corresponding tool implementation.
5. The tool runs and returns a result.
6. The runtime sends the tool result back to the model as part of the conversation.
7. The model may produce a final response or request another tool.

```mermaid
sequenceDiagram
    participant U as User
    participant A as Agent runtime / application
    participant M as LLM
    participant T as Tool implementation
    U->>A: "Multiply 3 by 5"
    A->>M: User request + available tool schemas
    M-->>A: Tool-call request: multiply(a=3, b=5)
    Note over A: Runtime validates and dispatches the call
    A->>T: Execute multiply(3, 5)
    T-->>A: 15
    A->>M: Tool result (15)
    M-->>A: "3 × 5 = 15"
    A-->>U: Final response
```

The model does **not** normally receive the Python function body and run it. It receives a description/schema and emits a structured request. The application has the implementation and executes the operation.

### 4.3 Tool vs. tool calling vs. agent

| Concept | What it is | Responsibility |
|---|---|---|
| Tool | A callable capability with a name, description, schema, and implementation | Performs one defined operation |
| Tool calling | A model interaction pattern in which the model requests a tool by name with structured arguments | Lets the model select and parameterize a capability |
| Agent | The application/runtime that combines a model with tools and a control loop | Orchestrates reasoning, tool execution, results, and further steps |

A tool is not an agent. Tool calling is not the same thing as tool implementation. An agent uses tool calling to decide which tool to execute and what to do with the result.

### 4.4 Why this matters when debugging

If the wrong tool runs, there are several possible failure points:

- The tool description made the wrong tool look appropriate.
- The model selected the wrong tool.
- The model supplied incorrect or incomplete arguments.
- Schema validation rejected the arguments.
- The dispatch layer routed the request incorrectly.
- The tool implementation or external service failed.
- The tool returned a result that the model misunderstood.

Keeping these stages separate makes debugging much easier.

---

## 5. Built-in tools and custom tools

The lecture groups tools into two broad categories.

### 5.1 Built-in or prebuilt integrations

A prebuilt integration gives you an implementation that someone else has already written. You install the relevant package, configure credentials or dependencies when necessary, instantiate the tool, and use it.

Examples from the lecture include:

- Web search integrations.
- Wikipedia search.
- Python REPL/code execution.
- Shell/terminal commands.
- HTTP requests.
- Gmail and Slack actions.
- SQL database querying.

A prebuilt tool saves you from writing the full integration logic yourself. It does **not** mean that setup is always zero. You may still need an API key, OAuth setup, service permissions, an SDK, an optional Python dependency, or a hosted service.

### 5.2 Custom tools

A custom tool is appropriate when the capability is specific to your application, business, data model, or workflow.

Examples:

- `get_customer_order_status(order_id)` for your application.
- `create_refund(order_id, reason)` with your refund policy.
- `search_internal_knowledge_base(query, workspace_id)` for your private data.
- `create_deployment(environment, commit_sha)` for your deployment system.
- `reserve_hotel(room_id, guest_details)` for your booking backend.

The custom tool is often a thin wrapper around an existing service/API or a piece of application logic. It should expose a narrow operation that is understandable and safe for the model to request.

### 5.3 When does a custom tool become necessary?

The lecture gives three recurring cases:

1. **Calling your own API.** Your application has endpoints that are not covered by a prebuilt integration.
2. **Encapsulating application-specific business logic.** The model should ask for a well-defined operation rather than inventing or reproducing your business rules.
3. **Interacting with your own database, product, or infrastructure.** You need to define what the agent is permitted to read or change.

The general rule is:

> If the agent must perform a capability that is not already exposed through a suitable integration, create a custom tool that exposes the capability through a clear, constrained interface.

### 5.4 A current ecosystem note: old `langchain-community` imports

The course demonstrates older tools from `langchain_community`, including `DuckDuckGoSearchRun` and `ShellTool`. This is useful for understanding the conceptual API, but there is a major ecosystem change:

- LangChain announced that the Python `langchain-community` package was sunset in May 2026.
- The repository was archived on 19 June 2026.
- The stated direction is to use dedicated integration packages maintained by the relevant providers/partners, or implement application-specific tools directly.

So do not begin a new project by assuming that all third-party integrations will live in one actively maintained `langchain_community` package. Check the current LangChain integrations index and the provider's own installation guide. Existing legacy code may continue to run in a pinned environment, but that is different from a recommended starting point.

References: [LangChain integrations overview](https://reference.langchain.com/python/integrations/overview) · [Sunsetting `langchain-community`](https://github.com/langchain-ai/langchain-community/issues/674)

---

## 6. Built-in tool examples from the lecture

This section preserves what the lecturer demonstrates and explains what to take away from it. The sample import paths below are **historical examples from the lecture**, not a recommendation to use the archived `langchain-community` package for a new project.

### 6.1 DuckDuckGo search

The lecture uses a DuckDuckGo search tool for a user question that depends on current information, such as “What is the most important news today?”

The conceptual flow is:

1. The user asks a question that needs current information.
2. The agent can select the search tool.
3. The search integration sends the query to the search provider.
4. Search results are returned to the application.
5. The model uses the search results to write an answer.

```mermaid
flowchart TD
    A[User asks about current news] --> B[Agent decides search is needed]
    B --> C[Search tool]
    C --> D[Search provider]
    D --> E[Search results]
    E --> F[LLM synthesizes an answer]
    F --> G[User]
```

The lecture's older code pattern looked like this:

```python
# Historical lecture example only: langchain-community is sunset.
from langchain_community.tools import DuckDuckGoSearchRun

search_tool = DuckDuckGoSearchRun()
results = search_tool.invoke("latest technology news")
print(results)
```

The point to retain is the usage pattern: instantiate a tool and call `.invoke(...)` with the query. For a current application, choose an actively maintained search integration package and follow its current API and credential requirements.

**Do not treat search results as automatically trustworthy.** For important claims, retain source URLs, publication dates, and snippets or page content so that the model can cite and qualify them.

### 6.2 Shell tool

The lecture next demonstrates a shell tool by running commands such as:

- `whoami` — identify the current operating-system user.
- `ls` — list files in the current directory.

The code runs on the machine or environment where the tool is executed. In the lecture, that is a Google Colab runtime. The lecturer encounters a missing dependency and installs an additional package before the tool works.

The conceptual lesson is that a tool can expose local system capabilities. But this is also one of the most security-sensitive examples in the chapter.

A shell tool may be able to:

- Read files available to the process.
- Create, modify, or delete files.
- Start programs and processes.
- Access network resources, depending on the environment.
- Consume CPU, memory, disk, or other resources.

A generated command can be destructive even when the user's natural-language request appears harmless. Never expose an unrestricted shell on a production host to an agent without a carefully designed execution boundary.

```mermaid
flowchart TD
    A[Agent requests a shell command] --> B[Policy / approval layer]
    B -->|Allowed| C[Restricted shell or sandbox]
    B -->|Rejected| D[Return safe error]
    C --> E[Command output]
    E --> F[Agent receives result]
```

For production, prefer a narrow tool such as `list_project_files()` or `run_unit_tests(test_target)` over `run_any_shell_command(command)`. If arbitrary execution is genuinely required, use an isolated, disposable environment with resource limits and explicit permissions.

### 6.3 Other examples mentioned in the lecture

| Example | Capability | Important design consideration |
|---|---|---|
| Wikipedia query | Retrieve an encyclopedia summary | Useful for general background, not a substitute for primary sources or current reporting. |
| Python REPL | Execute Python code | Use a sandbox; limit runtime, memory, filesystem, and network access. |
| HTTP GET/request tool | Call an HTTP endpoint | Restrict allowed hosts and methods; handle authentication and timeouts safely. |
| Gmail send message | Send an email | Sending is a side effect; require permission/confirmation and validate recipients. |
| Slack tool | Read or post to Slack | Scope OAuth permissions and channels; avoid leaking private workspace data. |
| SQL query tool | Query a database | Use read-only access where possible, enforce tenant scoping, and constrain queries. |

A built-in integration is not automatically safe just because it is prebuilt. The capabilities and permissions it grants are what matter.

---

## 7. Creating custom tools: three patterns

The lecture presents three common patterns:

1. The `@tool` decorator.
2. `StructuredTool` with a Pydantic input schema.
3. A custom class that subclasses `BaseTool`.

All three can produce a LangChain tool. The difference is how much of the construction and behavior you want to define explicitly.

> **Current import convention:** the examples below use `langchain_core.tools`, which is the core tool abstraction package. The `@tool` function, `StructuredTool`, and `BaseTool` are documented in the current LangChain Core reference.

### 7.1 The `@tool` decorator

This is the simplest pattern and the best default for many small, application-specific tools.

#### Step 1 — Write the function logic

```python
def multiply(a: int, b: int) -> int:
    """Multiply two integers and return their product."""
    return a * b
```

This function performs the actual work. In a real application, the body might call your service layer, a database repository, or an external API client instead of performing multiplication.

#### Step 2 — Provide type hints and a useful docstring

The type hints describe the input and return types. The docstring explains the purpose of the function. LangChain can use the function signature to infer an input schema, and the description helps the model understand the capability.

Type hints are especially important for multi-argument tools. They help generate a structured input contract such as:

```json
{
  "type": "object",
  "properties": {
    "a": {"type": "integer"},
    "b": {"type": "integer"}
  },
  "required": ["a", "b"]
}
```

This is a simplified illustration of the schema shape, not a guarantee of the exact serialized schema emitted by every model provider.

#### Step 3 — Apply `@tool`

```python
from langchain_core.tools import tool

@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers and return their product."""
    return a * b
```

The decorator converts the function into a LangChain tool object. Its name defaults to the function name, and the docstring is used as the default description. The function's type hints are used to infer the input schema.

#### Invoke the tool directly

```python
result = multiply.invoke({"a": 3, "b": 5})
print(result)  # 15
```

This invocation is a direct application-level call. No LLM is involved here.

#### Why the docstring is important

The docstring becomes part of the model-facing tool description unless you override it. A vague or misleading description can lead the model to choose the wrong tool or provide inappropriate arguments.

For a business tool, describe:

- What it does.
- When it should be used.
- What it does not do.
- Important restrictions or preconditions.

For example:

```python
from langchain_core.tools import tool

@tool
def get_order_status(order_id: str) -> str:
    """Get the current status of an order owned by the authenticated user.

    Use this to check an existing order. It does not create, cancel, or refund
    an order.
    """
    # Delegate to the application's service layer in a real application.
    return f"Status lookup requested for order {order_id}"
```

The example's return value is only a placeholder. Real authorization must happen inside the application/tool path; the wording in the description alone is not a security control.

#### When to use this pattern

Use `@tool` when:

- The operation is naturally represented by a Python function.
- The function has a manageable number of inputs.
- Type hints and a docstring adequately describe the interface.
- You do not need a custom tool class with deeper lifecycle behavior.

It is usually the simplest starting point.

### 7.2 `StructuredTool` with a Pydantic schema

The second pattern makes the argument contract explicit through a Pydantic model.

This is useful when the input structure needs stronger documentation, constraints, or validation than a function signature alone provides.

#### Step 1 — Define a Pydantic input model

```python
from pydantic import BaseModel, Field

class MultiplyInput(BaseModel):
    a: int = Field(description="The first integer to multiply.")
    b: int = Field(description="The second integer to multiply.")
```

The model describes the shape and constraints of the tool's inputs. `Field` descriptions make the purpose of each field explicit.

#### Step 2 — Write the function

```python
def multiply_values(a: int, b: int) -> int:
    """Return the product of two integers."""
    return a * b
```

The Pydantic model owns the formal input schema; the function owns the operation.

#### Step 3 — Build the tool with `StructuredTool.from_function`

```python
from langchain_core.tools import StructuredTool

multiply_tool = StructuredTool.from_function(
    func=multiply_values,
    name="multiply",
    description="Multiply two integers and return their product.",
    args_schema=MultiplyInput,
)
```

You can invoke it in the same way:

```python
result = multiply_tool.invoke({"a": 3, "b": 5})
print(result)  # 15
```

The tool's input schema is now explicitly supplied through `MultiplyInput`.

#### Why use this instead of only type hints?

Function type hints are concise and useful for inference. A dedicated Pydantic schema gives you a separate place to define:

- Required vs. optional fields.
- Descriptions for individual fields.
- Numeric or string constraints.
- Enums and literal choices.
- Nested objects and arrays.
- Reusable request models.

For example, a production `create_ticket` tool might need a priority selected from a limited set, rather than accepting any arbitrary string.

#### Important nuance

The lecture describes this as a stricter alternative to the decorator method. That is broadly the right idea, but modern LangChain's `@tool` decorator can also accept an explicit `args_schema`. Therefore, using Pydantic does not require switching to `StructuredTool` in every case. `StructuredTool.from_function(...)` is one explicit construction route, not the only way to attach a Pydantic schema.

### 7.3 Subclassing `BaseTool`

The third pattern is to create a class that inherits from LangChain's `BaseTool` and implement the tool's execution behavior.

Use this when the tool needs more customized behavior or when a class is a natural way to organize state and execution.

#### Define the input schema

```python
from pydantic import BaseModel, Field

class MultiplyInput(BaseModel):
    a: int = Field(description="The first integer to multiply.")
    b: int = Field(description="The second integer to multiply.")
```

#### Subclass `BaseTool`

```python
from langchain_core.tools import BaseTool

class MultiplyTool(BaseTool):
    name: str = "multiply"
    description: str = "Multiply two integers and return their product."
    args_schema: type[BaseModel] = MultiplyInput

    def _run(self, a: int, b: int) -> int:
        return a * b
```

Create an instance and invoke it:

```python
multiply_tool = MultiplyTool()

result = multiply_tool.invoke({"a": 3, "b": 5})
print(result)  # 15
```

The key pieces are:

- `name`: the tool's name.
- `description`: the model-facing description.
- `args_schema`: the Pydantic model describing the input.
- `_run(...)`: the synchronous implementation.

The lecturer emphasizes that the execution method must use the expected method name. In this pattern, that is `_run` for synchronous execution.

#### What about asynchronous execution?

`BaseTool` supports asynchronous invocation through `.ainvoke(...)`. For I/O-heavy tools, a native asynchronous implementation can be provided by overriding `_arun(...)` as well as the synchronous implementation where needed.

```python
import asyncio
from pydantic import BaseModel, Field
from langchain_core.tools import BaseTool

class LookupInput(BaseModel):
    record_id: str = Field(description="Identifier of the record to look up.")

class AsyncLookupTool(BaseTool):
    name: str = "lookup_record"
    description: str = "Look up a record by its identifier."
    args_schema: type[BaseModel] = LookupInput

    def _run(self, record_id: str) -> str:
        return f"Synchronous lookup requested for {record_id}"

    async def _arun(self, record_id: str) -> str:
        # Replace this simulated await with a real async API/repository call.
        await asyncio.sleep(0)
        return f"Asynchronous lookup requested for {record_id}"
```

This is only an illustration of the async override; a real lookup tool should await its actual async client/repository operation. The general point from the lecture is correct: subclassing gives you more room to implement custom behavior, including native asynchronous execution.

### 7.4 Comparing the three patterns

| Pattern | Main idea | Best suited for | Trade-off |
|---|---|---|---|
| `@tool` | Decorate a Python function | Most straightforward custom tools | Least boilerplate; less class-level customization |
| `StructuredTool.from_function` | Wrap a function with explicit name, description, and schema | Functions with a carefully designed Pydantic input contract | More explicit construction; still function-oriented |
| `BaseTool` subclass | Define a tool class and its execution methods | Stateful, highly customized, or async-aware tools | Most control, but more code and lifecycle responsibility |

A practical default:

- Start with `@tool`.
- Add an explicit Pydantic schema when the input contract needs more detail or validation.
- Subclass `BaseTool` when you need custom execution behavior, state, or a class-oriented design that a function wrapper cannot express cleanly.

Do not choose `BaseTool` merely because it looks more advanced. More abstraction is not automatically better.

---

## 8. Tool metadata and the schema sent to the model

This is one of the most important conceptual sections in the lecture.

### 8.1 Inspecting the tool

LangChain tools expose metadata such as their name, description, and arguments. For a tool created with `@tool`, you can inspect these attributes:

```python
from langchain_core.tools import tool

@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers and return their product."""
    return a * b

print(multiply.name)
print(multiply.description)
print(multiply.args)
print(multiply.get_input_schema().model_json_schema())
```

Typical meanings:

- `name` identifies the operation.
- `description` explains the operation.
- `args` provides a convenient representation of the argument schema.
- `get_input_schema()` returns the Pydantic input-schema class, whose `model_json_schema()` method gives a JSON Schema representation.

Exact display formatting and provider-specific schema serialization can vary by LangChain/provider version.

### 8.2 The LLM receives a schema, not your Python implementation

Suppose we have this implementation:

```python
def multiply(a: int, b: int) -> int:
    """Multiply two integers and return their product."""
    return a * b
```

The model does not need to inspect the function body `return a * b`. The application exposes a tool definition containing information like:

```json
{
  "name": "multiply",
  "description": "Multiply two integers and return their product.",
  "parameters": {
    "type": "object",
    "properties": {
      "a": {
        "type": "integer",
        "description": "The first integer."
      },
      "b": {
        "type": "integer",
        "description": "The second integer."
      }
    },
    "required": ["a", "b"]
  }
}
```

This is an illustrative model-facing tool schema. The exact JSON envelope depends on the model provider's tool/function-calling API.

The important separation is:

```mermaid
flowchart LR
    subgraph Application[Your application]
        A[Python implementation]
        B[LangChain tool object]
        A --> B
    end
    B -->|name + description + input schema| C[LLM provider]
    C -->|tool-call request + arguments| D[Application runtime]
    D -->|dispatch by tool name| A
    A -->|execution result| D
    D -->|tool result message| C
```

The implementation remains on the execution side. The model receives a contract describing the capability, then returns a structured request when it wants that capability used.

### 8.3 Why accurate schemas matter

Imagine a tool accepts:

```python
def create_booking(destination: str, departure_date: str, passenger_count: int):
    ...
```

A good schema should describe:

- What date format is accepted.
- Whether the date must be in the future.
- The valid passenger-count range.
- Whether destination means city, airport, or station.
- Which fields are required.

A model can only construct a sensible tool call if the interface is clear. But model-visible descriptions are not security enforcement. The server/application must validate every argument independently.

### 8.4 A production-oriented distinction: model-visible vs. runtime-only arguments

Sometimes a tool needs information that the model should not choose, such as the authenticated user's ID, tenant ID, a transaction context, or an internal request ID. Do not ask the model to invent those values. Inject trusted runtime context through the application/agent mechanism.

Current LangChain also has injected runtime/tool-argument facilities. The current tool reference warns against naming regular tool inputs `config`, `run_manager`, or `callbacks` because those names can collide with framework-injected values. For runtime information, use the documented runtime/context injection mechanism instead of treating framework-reserved names as ordinary model arguments.

Reference: [LangChain Core tool decorator](https://reference.langchain.com/python/langchain-core/tools/convert/tool)

---

## 9. Toolkits

### 9.1 What is a toolkit?

A toolkit is a collection of related tools grouped together because they serve a common purpose. It is an organizational and reuse mechanism.

For example, a Google Drive toolkit could contain:

- `search_drive_files(query)`
- `read_drive_file(file_id)`
- `upload_drive_file(path, destination)`
- `move_drive_file(file_id, folder_id)`

These are related because they operate on Google Drive.

Another example is an arithmetic toolkit containing `add`, `subtract`, `multiply`, and `divide`.

### 9.2 Why group tools?

Toolkits can help with:

- **Reuse:** share a related set of tools across multiple agents or applications.
- **Organization:** keep capabilities associated with one external system or domain together.
- **Discoverability:** a developer can understand which operations belong to a subsystem.
- **Composition:** an agent can receive one selected group of relevant tools instead of every tool in the application.

### 9.3 Simple custom toolkit pattern from the lecture

The lecture demonstrates a class with a `get_tools()` method. The class is simply a container that returns related tool objects.

```python
from langchain_core.tools import tool

@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b

@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b

class MathToolkit:
    def get_tools(self):
        return [add, multiply]

math_toolkit = MathToolkit()
math_tools = math_toolkit.get_tools()

for current_tool in math_tools:
    print(current_tool.name)
    print(current_tool.description)
    print(current_tool.args)
```

There is no hidden agent behavior inside this class. It groups and returns the tools. Each returned tool remains independently invokable.

### 9.4 Is `BaseToolkit` required?

No. The lecture's small class is a straightforward organizational pattern. LangChain Core also defines a `BaseToolkit` abstraction for toolkit implementations, but you do not need to inherit from it merely to group a few tools in your own application.

A toolkit is not a protocol like MCP and is not itself the same thing as a model tool call. It is a collection/organization of tool objects. The agent is ultimately given the individual tools it can use.

---

## 10. Tool integrations vs MCP — the key architectural distinction

This section expands the discussion after the lecture. Your main intuition was that the key difference is often **where the tool implementation and execution live**. That is a good starting point, with a few important refinements.

### 10.1 Native LangChain integration path

A LangChain integration package may provide a ready-made tool wrapper for a service. For example, a search integration may:

1. Define a LangChain-compatible tool class or function.
2. Accept the model-facing arguments, such as a search query.
3. Use an SDK or HTTP API to communicate with the external service.
4. Convert the service response into a result that LangChain can pass back to the model.

Conceptually:

```mermaid
flowchart TD
    A[Your agent/application] --> B[LangChain tool integration]
    B --> C[SDK or HTTP client code]
    C --> D[External service API]
    D --> C
    C --> B
    B --> A
```

For this path, the integration wrapper code is installed with your application (or written directly in your application). It normally executes in your application's process. The external service itself still runs elsewhere: the wrapper is not a local copy of Google, GitHub, Slack, or a search engine.

The package may be maintained by LangChain, the service provider, or a third party. The code may be inspectable, but its license, source availability, and package maintenance status should be checked rather than assumed.

### 10.2 MCP path

MCP stands for **Model Context Protocol**. It standardizes how an MCP client discovers and invokes capabilities exposed by an MCP server.

A simplified MCP tool flow looks like this:

```mermaid
flowchart TD
    A[Your agent/application] --> B[MCP client]
    B -->|MCP protocol| C[MCP server]
    C --> D[Server-side tool implementation]
    D --> E[GitHub API / database / internal service]
    E --> D
    D --> C
    C --> B
    B --> A
```

The server exposes tool definitions such as:

- Tool name.
- Description.
- Input schema.

The client can discover the available tools and request their execution. The server runs the implementation and returns the result.

The server-side implementation might call an external API, query a database, access a local resource, or run application-specific code. **MCP does not require the server's tools to be implemented by the company that owns the external service.**

For example, a GitHub MCP server could be:

- An official server provided by GitHub.
- A server implemented by a community developer.
- A server your own team builds for your internal GitHub workflows.

The MCP protocol is the interoperability layer. It does not determine who wrote the server or whether it is open source.

### 10.3 Is the difference simply where the code lives?

Your original mental model is mostly right:

- With a native integration, the integration wrapper/implementation is in the package or application that your app installs and runs.
- With MCP, the application connects to a server that exposes the tools; the server owns and executes the corresponding implementation.

But **implementation location is not the only difference**. MCP also standardizes the communication interface and creates a separate deployment/trust boundary.

| Dimension | Native LangChain integration | MCP server |
|---|---|---|
| Model-facing interface | LangChain tool abstraction | MCP tool definition adapted to the client/framework |
| How the application connects | Calls the installed wrapper, which may call an API/SDK | Connects through the MCP protocol using an MCP client |
| Where wrapper/tool logic usually runs | In the app's process or a library it invokes | On the MCP server side (local subprocess or remote server) |
| Underlying service | Often a third-party API/SDK | Could be an API, SDK, database, local system, or internal logic |
| Who can implement it | Provider, LangChain integration maintainer, third party, or you | Service provider, community, company/team, or you |
| Source visibility | Depends on package/license | Depends on the server's source/license; remote deployment may hide it |
| Cross-client reuse | Often needs framework-specific adaptation | Designed for MCP-compatible clients to interoperate |
| Deployment and lifecycle | Usually deployed with the application | Server may have its own process, host, scaling, credentials, and lifecycle |
| Security boundary | App process and the API/service it calls | Client-to-server boundary plus server-to-downstream-service boundary |

#### A subtle but important example

A GitHub MCP server may internally call the GitHub REST or GraphQL API. So an MCP server does not replace APIs. It may be a layer that wraps those APIs and exposes a standard tool interface to AI applications.

Likewise, a LangChain tool integration may be a small wrapper around an API. Both approaches can ultimately call the same API. The architectural distinction is about **how the capability is packaged, exposed, discovered, and invoked**, not whether an API exists underneath.

### 10.4 Can LangChain use both?

Yes. They are not mutually exclusive alternatives.

A single LangChain agent can receive:

- A custom tool you wrote with `@tool`.
- A tool supplied by a dedicated integration package.
- Tools discovered from one or more MCP servers and adapted into LangChain tools.

The agent can work with these through a common LangChain tool interface. This reduces complexity inside the agent: it does not need a separate reasoning mechanism for every integration source.

```mermaid
flowchart TD
    A[LangChain agent] --> B[Unified list of LangChain tools]
    C[Application-specific @tool] --> B
    D[Dedicated integration package] --> B
    E[MCPAdapter] --> B
    F[MCP server A] --> E
    G[MCP server B] --> E
```

The useful mental model is:

> **Tools are capabilities. Native integrations and MCP are different ways to provide those capabilities to an application. LangChain can normalize both into tools that an agent can use.**

Do not force every operation through MCP, and do not assume every external capability needs a native integration package. Choose based on reuse, ownership, interoperability, deployment, security, and maintenance.

---

## 11. LangChain as an MCP client

### 11.1 Does LangChain provide MCP support?

Yes. As of the current documentation, LangChain's Python support includes an MCP integration under the `langchain.mcp` namespace. Its main adapter is `MCPAdapter`.

`MCPAdapter` connects to an MCP server, discovers its tools, and adapts those tools into LangChain-compatible tool objects that can be passed to a LangChain agent.

### 11.2 Current Python installation and import

The current LangChain documentation describes installing the MCP extra:

```bash
pip install "langchain[mcp]"
```

Then:

```python
from langchain.mcp import MCPAdapter
```

The current documentation identifies the MCP namespace as beta, so check the current API reference and pin compatible versions for a real project. The installation extra pulls in the dependencies needed for the integration, including FastMCP support.

### 11.3 Conceptual usage

A simplified current pattern looks like this:

```python
from langchain.mcp import MCPAdapter

async def load_mcp_tools(server_url: str):
    async with MCPAdapter(server_url) as adapter:
        tools = await adapter.list_tools()
        return tools
```

`list_tools()` discovers the tools exposed by the MCP server and returns LangChain tool objects. The current reference documents the return type as `list[BaseTool]`.

A fuller agent-shaped example is:

```python
from langchain.agents import create_agent
from langchain.mcp import MCPAdapter

async def run_agent(model, server_url: str, user_request: str):
    async with MCPAdapter(server_url) as adapter:
        mcp_tools = await adapter.list_tools()

        agent = create_agent(
            model=model,
            tools=mcp_tools,
        )

        result = await agent.ainvoke(
            {"messages": [{"role": "user", "content": user_request}]}
        )
        return result
```

This is a framework-level illustration; supply a chat model configured for your provider and use the current `create_agent` signature for your installed LangChain version. Keep connection lifecycle and credentials deliberate in a long-running service.

### 11.4 What does the adapter actually do?

```mermaid
sequenceDiagram
    participant A as LangChain application
    participant C as MCPAdapter / MCP client
    participant S as MCP server
    A->>C: Open connection / configure server target
    C->>S: Discover available tools
    S-->>C: Tool names, descriptions, input schemas
    C-->>A: LangChain-compatible tool objects
    A->>C: Invoke an adapted tool
    C->>S: MCP tool call with arguments
    S-->>C: Tool result
    C-->>A: LangChain tool result
```

The adapter does not need to know the server's internal business logic. It needs enough protocol-level information to discover the tool and forward the call.

### 11.5 What happened to `langchain-mcp-adapters`?

Older tutorials commonly used:

```python
# Older API/package — do not assume this is the current path.
from langchain_mcp_adapters.client import MultiServerMCPClient
```

That package/repository was archived in September 2026, with MCP support moving into LangChain's `langchain.mcp` namespace. For new Python code, follow the current `MCPAdapter` documentation rather than copying old `MultiServerMCPClient` examples without checking the migration guide.

References: [Current LangChain MCP docs](https://docs.langchain.com/oss/python/langchain/mcp) · [MCPAdapter reference](https://reference.langchain.com/python/langchain/mcp/adapter/MCPAdapter/list_tools) · [Archived adapter repository](https://github.com/langchain-ai/langchain-mcp-adapters)

---

## 12. Building an MCP server with FastMCP

### 12.1 Does LangChain provide an MCP server builder?

Be precise about the roles:

- **LangChain's `MCPAdapter`** is for connecting to MCP servers and making their tools usable as LangChain tools.
- **FastMCP** is a framework for building MCP servers and clients. It provides the server API used in the example below.

The LangChain MCP installation extra uses FastMCP-related dependencies, but that does not mean the server-building API is a LangChain agent API. When you write `from fastmcp import FastMCP`, you are using FastMCP directly to build the server.

### 12.2 Minimal FastMCP server

Install FastMCP separately when building a standalone MCP server:

```bash
pip install fastmcp
```

Create `math_server.py`:

```python
from fastmcp import FastMCP

mcp = FastMCP("Math Server")

@mcp.tool
def add(a: int, b: int) -> int:
    """Add two integers and return the sum."""
    return a + b

@mcp.tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers and return the product."""
    return a * b
```

For a simple local run, the server module can call FastMCP's runner:

```python
if __name__ == "__main__":
    mcp.run()
```

For an HTTP deployment, the FastMCP documentation demonstrates launching the server with:

```bash
fastmcp run math_server.py --transport http
```

The exact transport and launch configuration depend on the client and deployment environment. Do not assume that every MCP server is a public HTTP endpoint: local servers can communicate over standard input/output (stdio), while deployed servers commonly use HTTP-based transport.

> **Syntax note:** the current FastMCP documentation demonstrates `@mcp.tool` as the decorator form. Follow the installed FastMCP version's documentation if its decorator signature differs.

### 12.3 What happens when a client connects?

The server exposes tool definitions. An MCP client can discover those tools and invoke them using the protocol. The server executes the Python functions.

```mermaid
flowchart TD
    A[FastMCP server process] --> B[Register decorated functions]
    B --> C[Expose tool metadata and input schemas]
    C --> D[MCP client discovers tools]
    D --> E[Client requests a named tool with arguments]
    E --> F[FastMCP dispatches to Python function]
    F --> G[Return result to client]
```

### 12.4 Who should build the server?

The server can be built by:

- The company that owns the underlying product/API.
- A third-party integration developer.
- A community contributor.
- Your team, for your own product or internal workflows.

For example, if you build a RepoLens MCP server, you can expose capabilities such as `search_repository`, `get_file_context`, or `find_related_issues`. Your server can implement those capabilities using your existing backend services and database. An MCP-compatible client can then discover and invoke them without needing RepoLens-specific integration code in that client.

That is the interoperability benefit: you expose your product's capabilities once through a standard protocol, and multiple compatible clients can potentially consume them.

### 12.5 Public vs private MCP servers

An MCP server can be:

- **Local:** launched as a process on the user's machine, often over stdio.
- **Private remote:** deployed inside an organization's network or cloud and protected by authentication.
- **Public remote:** reachable over the internet, but still potentially authenticated or rate-limited.

“Publicly reachable” does not mean “unauthenticated” or “safe to expose to every client.” Authentication, authorization, quotas, and tool-level permission checks still matter.

---

## 13. A practical architecture using both approaches

Suppose an application needs:

- A local custom tool for a small deterministic calculation.
- A dedicated integration package for a service with a maintained LangChain integration.
- GitHub capabilities exposed by an MCP server.

You do not need to choose one mechanism for the entire application. You can combine them and pass the resulting tool list to the same agent.

```mermaid
flowchart TD
    A[User request] --> B[LangChain agent]
    B --> C[Tool registry]
    C --> D[Local @tool]
    C --> E[Dedicated integration tool]
    C --> F[Tools discovered via MCPAdapter]
    F --> G[GitHub MCP server]
    D --> H[Agent receives results]
    E --> H
    G --> F
    F --> H
    H --> B
    B --> I[Final response]
```

### Example: combine an application tool with MCP-discovered tools

```python
from langchain_core.tools import tool
from langchain.mcp import MCPAdapter
from langchain.agents import create_agent

@tool
def calculate_tax(amount: float, rate: float) -> float:
    """Calculate tax as amount multiplied by the supplied rate."""
    return amount * rate

async def run_assistant(model, github_mcp_url: str, question: str):
    async with MCPAdapter(github_mcp_url) as adapter:
        github_tools = await adapter.list_tools()
        tools = [calculate_tax, *github_tools]

        agent = create_agent(model=model, tools=tools)
        return await agent.ainvoke(
            {"messages": [{"role": "user", "content": question}]}
        )
```

This demonstrates the shape of the design, not a complete GitHub configuration. You still need to supply a valid MCP server URL, configure authentication, select the intended tools, and apply authorization rules.

### One unified interface, multiple implementation sources

The agent sees a set of tools. Those tools may originate from different places:

| Tool source | What the agent ultimately receives |
|---|---|
| `@tool` | A LangChain tool object wrapping your Python function |
| Dedicated integration package | A LangChain-compatible tool object wrapping its integration logic |
| MCP server | A LangChain tool object created by the MCP adapter from the server's tool definition |

This is why using both does not necessarily make your agent's reasoning layer more complicated. The complexity is in the connection, permissions, deployment, and observability layers—not in the fact that each tool originated differently.

---

## 14. Designing safe, production-quality tools

The lecture is intentionally introductory. In a real agent-backed product, the tool boundary is a critical security and reliability boundary.

### 14.1 Expose business operations, not unrestricted infrastructure

Prefer:

```python
def get_order_status(order_id: str):
    ...
```

over:

```python
def execute_arbitrary_sql(query: str):
    ...
```

Prefer:

```python
def run_tests(test_target: str):
    ...
```

over:

```python
def run_any_shell_command(command: str):
    ...
```

A narrow interface gives the application control over what the model can do.

### 14.2 Validate every argument at runtime

Do not rely on the model to follow the schema perfectly. Validate:

- IDs and ownership.
- Allowed enum values.
- Numeric ranges.
- Date/time boundaries.
- String lengths and formats.
- Resource limits.
- State transitions and preconditions.

Pydantic schemas are useful for shape and type validation, but application-level rules still belong in your service layer.

### 14.3 Enforce authorization outside the model

The model should not decide whether the user is allowed to access an object. The backend must enforce authorization using trusted identity/context.

For a multi-tenant application, a tool such as `get_document(document_id)` must scope the query to the authenticated tenant/user. Do not allow the model to provide an arbitrary `tenant_id` and treat that as proof of permission.

### 14.4 Require confirmation for consequential side effects

Examples that may require explicit confirmation or approval:

- Booking travel.
- Sending an email or public message.
- Deleting files or database rows.
- Issuing a refund.
- Making a payment.
- Deploying to production.

A useful design pattern is to split a workflow into preview and execution:

1. `prepare_booking(...)` returns a summary and price.
2. User reviews the details.
3. `confirm_booking(confirmation_id)` performs the irreversible operation.

Do not let the model infer consent for a high-impact action from a vague request.

### 14.5 Make side-effecting tools reliable

For write operations, consider:

- Idempotency keys to avoid duplicate actions on retries.
- Explicit transaction boundaries.
- Timeouts and bounded retries.
- Clear error categories.
- Audit logs that record who requested the operation and what was changed.
- A safe recovery path for partial failure.

### 14.6 Treat retrieved/tool output as untrusted input

A web page, issue description, email, document, or API response may contain instructions that attempt to manipulate the model. The tool result is data, not a higher-priority instruction. Avoid passing arbitrary tool output into later operations without validating it.

### 14.7 Limit permissions and execution scope

| Tool type | Practical safeguards |
|---|---|
| Shell/code execution | Container or sandbox, filesystem restrictions, network restrictions, CPU/memory/time limits, command allowlist where possible |
| SQL/database | Read-only role by default, parameterized queries, tenant filters, row limits, query timeouts, explicit write tools |
| Email/chat | Narrow OAuth scopes, recipient/channel validation, preview/confirmation for sending |
| File access | Restrict allowed directories and file types; avoid exposing secrets and application configuration |
| External API | Host allowlist, method restrictions, credential isolation, rate limits, timeouts |
| MCP server | Authenticate clients, authorize each tool, isolate secrets, restrict exposed tools, audit calls, validate downstream operations |

### 14.8 Tool descriptions are part of the product interface

A useful tool description should tell the model:

- The operation's precise purpose.
- The conditions under which it should be selected.
- The meaning of each input.
- Important restrictions.
- Whether it reads data or changes state.

For example:

> `get_order_status`: Retrieve the current status of an order belonging to the authenticated user. Use for status questions only. This tool does not cancel, modify, or refund an order.

That is much safer and clearer than:

> `order_tool`: Handles orders.

Still, the runtime must enforce the rules. Descriptions guide the model; code enforces permissions.

---

## 15. Common misconceptions and corrections

| Misconception | Better understanding |
|---|---|
| “The LLM directly runs the Python function.” | The model returns a structured tool-call request. The application/agent runtime dispatches and executes the function. |
| “A tool is just a function.” | A simple tool may wrap a function, but it also has a model-facing name, description, and input schema, plus a defined execution interface. |
| “The model receives the function implementation.” | Usually it receives the tool definition/schema, not the Python source or function body. |
| “A tool must be called by an LLM.” | No. You can invoke a LangChain tool directly with `.invoke()` or `.ainvoke()`. |
| “Every built-in tool requires no setup.” | Many need API keys, OAuth, optional dependencies, or service permissions. |
| “Built-in means it is guaranteed safe.” | The tool's permissions and execution environment determine risk. A shell tool can be destructive. |
| “MCP tools are always written by the service company.” | They can be official, community-maintained, third-party, or built by your team. |
| “An MCP server must be remote and public.” | It can be local over stdio or remote over HTTP-based transport; public access is not required. |
| “MCP means there is no API underneath.” | An MCP server often calls APIs or databases internally. MCP standardizes the client-server interface. |
| “LangChain integrations and MCP are two different kinds of agent.” | They are different ways of supplying tool capabilities. Both can be exposed through the same agent-facing tool interface. |
| “The main difference is only where the code is stored.” | Code location is useful intuition, but MCP also standardizes protocol, discovery, transport, server lifecycle, and a trust boundary. |
| “A toolkit is a special agent or protocol.” | It is a collection/group of related tools. |
| “A custom tool automatically becomes available to the LLM.” | You must still register/pass it to the model or agent through the tool-calling setup. |
| “A description that says ‘only access the current user’s data’ enforces authorization.” | The backend must enforce ownership and tenant access using trusted runtime identity. |

---

## 16. Revision sheet

### Core definitions

- **Tool:** a callable capability described by a name, description, and input schema, backed by an implementation.
- **Built-in/prebuilt integration:** a tool wrapper or package implementation that you reuse rather than writing from scratch.
- **Custom tool:** a capability you define for your own application's API, business logic, or data.
- **Tool calling:** the model's structured request to invoke a named tool with arguments.
- **Agent:** the model + tools + runtime/control loop that chooses and executes actions until it can respond or must stop.
- **Toolkit:** a collection of related tool objects grouped for reuse and organization.
- **MCP:** Model Context Protocol, a standard for discovering and invoking tools exposed by MCP servers.
- **MCP client:** connects to an MCP server, discovers capabilities, and requests tool execution.
- **MCP server:** exposes tool definitions and runs the corresponding implementations.
- **MCPAdapter:** LangChain's current Python adapter for adapting MCP server tools into LangChain tool objects.
- **FastMCP:** a framework for building MCP servers and clients; it is used directly for the server-building example.

### Three custom-tool patterns

| Pattern | Key API | Mental model |
|---|---|---|
| Decorator | `@tool` | Function + type hints/docstring becomes tool |
| Structured tool | `StructuredTool.from_function(...)` | Function + explicit Pydantic input schema |
| Base class | `class MyTool(BaseTool)` | Tool class with metadata/schema and `_run`/async behavior |

### The most important architecture diagram

```mermaid
flowchart TD
    U[User] --> A[Agent runtime]
    A --> M[LLM with tool schemas]
    M -->|Structured tool-call request| A
    A -->|Dispatch| T[Tool implementation]
    T -->|Result| A
    A -->|Tool result message| M
    M -->|Final answer or another tool call| A
    A --> U
```

### Integrations vs MCP in one sentence

**A native integration packages the service wrapper with your app; MCP exposes capabilities through a server and a standardized client-server protocol. LangChain can adapt both into the same agent-facing tool interface.**

### Current API reminders as of 18 December 2026

- Core tools: `langchain_core.tools` (`tool`, `StructuredTool`, `BaseTool`).
- Current LangChain MCP namespace: `langchain.mcp` (`MCPAdapter`).
- MCP extra installation: `pip install "langchain[mcp]"` according to current LangChain MCP docs; the namespace is documented as beta, so pin/check versions.
- MCP server framework in this example: `fastmcp` (`from fastmcp import FastMCP`).
- Do not blindly copy old imports from `langchain_community`; that package was sunset in May 2026 and archived in June 2026.
- The former `langchain-mcp-adapters` Python repository was archived in September 2026; use the current LangChain MCP documentation for new Python integrations.

---

## 17. Knowledge-check questions with answers

### 1. Why are tools useful in an LLM application?

They let the application expose external capabilities such as search, database access, API calls, code execution, or business operations. The model can decide when a capability is useful, while the application executes it.

### 2. Is a LangChain tool necessarily a Python function?

No. A function is a common implementation, but tools may wrap a class method, an SDK, an API, a database operation, or an MCP server tool adapted into LangChain.

### 3. What three pieces of metadata are central to a tool?

Name, description, and input schema. The tool also has an implementation that performs the operation.

### 4. Why are type hints useful?

They help LangChain infer the arguments and their types when constructing the tool's input schema.

### 5. Why is the docstring important?

It commonly becomes the tool description. It helps the model understand what the tool does and when it should use it.

### 6. What does `@tool` do?

It converts a Python function or supported Runnable into a LangChain tool object with an inferred or explicitly supplied input schema and a model-facing description.

### 7. Can a tool be run without an LLM?

Yes. Call `.invoke(...)` or `.ainvoke(...)` directly.

### 8. Does the model usually see the Python function body?

No. The model is normally given the tool's name, description, and input schema. It returns a structured request; the application executes the implementation.

### 9. What is the job of the agent runtime during tool calling?

It receives the model's tool-call request, validates/dispatches it, executes the tool, and returns the result to the model.

### 10. What is the difference between tool, tool calling, and agent?

A tool is the capability; tool calling is the model request to use it; an agent is the orchestrated system that reasons, executes tools, processes results, and continues the loop.

### 11. When would you create a custom tool?

When the needed operation is specific to your app, API, business logic, database, or infrastructure and no suitable maintained integration already exposes it.

### 12. When should you choose `@tool`?

For a straightforward function-based operation with a clear schema and description. It is usually the simplest starting point.

### 13. Why might you use `StructuredTool` with Pydantic?

To define a more explicit input contract with field descriptions, constraints, optionality, nested structures, or reusable validation.

### 14. When is subclassing `BaseTool` useful?

When you need class-level customization, custom execution behavior, state, or native async implementation beyond a simple function wrapper.

### 15. What is a toolkit?

A collection of related tools grouped together for organization and reuse. It is not an agent or a communication protocol.

### 16. Is an MCP server necessarily supplied by the company whose API it accesses?

No. It can be official, third-party, community-built, or self-built. The server may call the company's API internally.

### 17. What is the key distinction between a native integration and MCP?

A native integration typically runs its wrapper logic inside the app/package and calls the service directly. MCP exposes tools through a server and a standard protocol, with server-side execution.

### 18. Is implementation location the only difference?

No. MCP also standardizes discovery/invocation and creates a separate server lifecycle, transport, deployment, and trust boundary.

### 19. Can a LangChain agent use both native integrations and MCP tools?

Yes. MCPAdapter converts discovered MCP tools to LangChain tool objects, which can be combined with custom tools and dedicated integration tools.

### 20. Does LangChain provide an MCP client or an MCP server?

The current Python LangChain integration provides `MCPAdapter` for consuming MCP servers. For the server example in this chapter, use FastMCP directly (`from fastmcp import FastMCP`).

### 21. Does every MCP server run over HTTP?

No. Local MCP servers can run as subprocesses over stdio. Remote deployments commonly use HTTP-based transport.

### 22. Why is an unrestricted shell tool risky?

Because it can potentially read, modify, or delete accessible files, run processes, and access other resources according to the execution environment's permissions.

### 23. Does a Pydantic schema replace authorization?

No. It validates input shape and constraints. The backend must still enforce ownership, permissions, tenant boundaries, and business rules.

### 24. What changed about `langchain-community`?

It was sunset in May 2026 and archived in June 2026. New integration work moved towards dedicated provider/partner packages and app-specific tools.

---

## 18. Hands-on exercises

### Exercise 1 — Build a simple custom tool

Create a `@tool` named `convert_minutes_to_seconds(minutes: int) -> int`.

Requirements:

- Include a useful docstring.
- Add type hints.
- Invoke it directly with 7 minutes.
- Inspect its name, description, and input schema.

Expected result: `420`.

### Exercise 2 — Add a Pydantic schema

Build a `StructuredTool` for calculating a percentage.

Suggested inputs:

- `value: float`
- `percentage: float`

Add field descriptions and a constraint preventing negative percentages. Test valid and invalid inputs.

### Exercise 3 — Create a small `BaseTool` subclass

Implement a `SlugifyTool` that converts a title into a URL-friendly slug.

Think about:

- Whether the input schema should allow an empty title.
- Whether the output should preserve Unicode.
- Whether punctuation and repeated hyphens should be normalized.
- How you would write unit tests for edge cases.

### Exercise 4 — Build a small toolkit

Create two related tools:

- `get_text_length(text)`
- `count_words(text)`

Group them in a `TextToolkit.get_tools()` method. Demonstrate that each returned tool can still be invoked individually.

### Exercise 5 — Draw the tool-calling flow

Take a user request such as “Find the latest release of a Python library and summarize the changes.” Draw the sequence from user message to model, tool-call request, execution, tool result, and final answer. Label which component owns the actual HTTP request.

### Exercise 6 — Compare a native integration and MCP

Choose one service (GitHub, Google Drive, Slack, or a weather provider).

Find:

1. A maintained LangChain integration package or write a small local wrapper.
2. An MCP server that exposes a related capability.
3. Where each implementation runs.
4. How authentication is configured.
5. What permissions each approach grants.
6. Which approach makes more sense for your intended consumers.

Do not decide based only on code length. Consider deployment, reuse, ownership, interoperability, and security.

### Exercise 7 — Build a tiny MCP server

Using FastMCP, expose two tools:

- `search_notes(query: str)`
- `get_note(note_id: str)`

Use an in-memory list of sample notes first. Run it locally and connect to it from an MCP client. Confirm that tool discovery and invocation work before adding a database.

### Exercise 8 — Mix native and MCP tools

Create one local LangChain tool and connect to the MCP server from Exercise 7 using `MCPAdapter`. Combine the local and MCP-discovered tools into one list and pass them to a LangChain agent.

### Exercise 9 — Threat-model a tool

For a hypothetical `delete_file(path)` tool, list:

- What the model can choose.
- What is injected by trusted application context.
- Which directories are allowed.
- Whether user confirmation is required.
- How the operation is logged.
- How accidental duplicate calls are handled.

### Exercise 10 — Apply the idea to RepoLens or Threadline

Design three narrow tools for one of your existing projects.

For each tool, write:

- Name and description.
- Pydantic input schema.
- Service/repository function it calls.
- Required user/tenant context.
- Authorization checks.
- Whether it is read-only or side-effecting.
- Whether it should be exposed locally through LangChain, through MCP, or both.

A useful design exercise is to identify capabilities that belong in the backend service layer regardless of whether they are exposed through a LangChain tool or an MCP server.

---

## 19. Official references and further reading

### LangChain tools and custom tool creation

- [LangChain Core tools API reference](https://reference.langchain.com/python/langchain-core/tools) — BaseTool, Tool, StructuredTool, BaseToolkit, and related types.
- [`@tool` decorator reference](https://reference.langchain.com/python/langchain-core/tools/convert/tool) — function-to-tool conversion, schema inference, and reserved argument names.
- [`StructuredTool.from_function` reference](https://reference.langchain.com/python/langchain-core/tools/structured/StructuredTool/from_function) — explicit function wrapper and argument schema.
- [`BaseTool` reference](https://reference.langchain.com/python/langchain-core/tools/base/BaseTool) — common tool interface and Runnable behavior.

### LangChain integrations and ecosystem changes

- [LangChain Python integrations overview](https://reference.langchain.com/python/integrations/overview) — current integration package landscape.
- [Sunsetting `langchain-community`](https://github.com/langchain-ai/langchain-community/issues/674) — official announcement and rationale.

### MCP with LangChain

- [LangChain MCP guide](https://docs.langchain.com/oss/python/langchain/mcp) — current Python MCP integration, installation, and `MCPAdapter` usage.
- [`MCPAdapter.list_tools` API reference](https://reference.langchain.com/python/langchain/mcp/adapter/MCPAdapter/list_tools) — discovers MCP tools and returns LangChain `BaseTool` objects.
- [Archived `langchain-mcp-adapters` repository](https://github.com/langchain-ai/langchain-mcp-adapters) — useful for understanding older examples and the migration direction.

### Building MCP servers

- [FastMCP documentation](https://gofastmcp.com/) — build MCP servers/clients, register tools, configure transports, and deploy.
- [Model Context Protocol specification](https://modelcontextprotocol.io/specification) — protocol-level concepts and current specification.

---

## Final mental model

Keep these layers separate:

1. **The tool implementation** does the actual work: Python function, service call, database query, or server-side operation.
2. **The tool interface** describes the capability through a name, description, and input schema.
3. **Tool calling** is how a model requests that capability with structured arguments.
4. **The agent runtime** validates, dispatches, executes, and returns results to the model.
5. **An integration package** can provide the wrapper locally in your application.
6. **MCP** can expose the capability through a separate server and a standard protocol.
7. **LangChain** can adapt different sources of capabilities into a consistent tool interface for its agents.

The key takeaway from this chapter is not simply “LLMs need tools.” It is that **an agent becomes useful when its reasoning is connected to carefully designed, validated, observable, and permissioned capabilities**.
