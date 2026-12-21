# LangChain Tool Calling — Complete Study Notes

> **Topic:** Tool binding, tool calling, tool execution, message flow, injected arguments, and a currency-conversion application  
> **Lecture chapters:** 1–7  
> **Lecture duration:** approximately 58 minutes  
> **Last API/documentation review:** 21 December 2026  
> **Focus:** Understand the mechanics behind tool calling before building autonomous agents.

---

## Table of contents

- [1. Where this lecture fits in the LangChain learning path](#1-where-this-lecture-fits-in-the-langchain-learning-path)
- [2. Quick revision: why tools are needed](#2-quick-revision-why-tools-are-needed)
- [3. The four stages of tool use](#3-the-four-stages-of-tool-use)
- [4. Tool binding](#4-tool-binding)
- [5. Tool calling: the model requests an action](#5-tool-calling-the-model-requests-an-action)
- [6. Tool execution: the application runs the tool](#6-tool-execution-the-application-runs-the-tool)
- [7. The complete message sequence](#7-the-complete-message-sequence)
- [8. A manual tool-calling implementation](#8-a-manual-tool-calling-implementation)
- [9. Important details about tool calls](#9-important-details-about-tool-calls)
- [10. Currency-conversion application](#10-currency-conversion-application)
- [11. The dependent-tool problem](#11-the-dependent-tool-problem)
- [12. Injected tool arguments](#12-injected-tool-arguments)
- [13. Tool calling versus an AI agent](#13-tool-calling-versus-an-ai-agent)
- [14. What changes when using a LangChain agent](#14-what-changes-when-using-a-langchain-agent)
- [15. Reliability and security considerations](#15-reliability-and-security-considerations)
- [16. Common confusions](#16-common-confusions)
- [17. Debugging checklist](#17-debugging-checklist)
- [18. Revision sheet](#18-revision-sheet)
- [19. Knowledge check](#19-knowledge-check)
- [20. Practical exercises](#20-practical-exercises)
- [21. References and further reading](#21-references-and-further-reading)

---

## 1. Where this lecture fits in the LangChain learning path

The previous lesson introduced **tools**: callable functions wrapped with metadata and an input schema so that a model can understand what they do and request them when appropriate.

This lesson answers the next questions:

1. How does a model learn which tools are available?
2. What exactly does the model return when it decides a tool is useful?
3. Who actually invokes the function?
4. How does the model receive the result and produce a final answer?
5. How do we handle multiple tools when one tool depends on the output of another?

The lecture deliberately builds these pieces manually before moving to autonomous agents in a later lesson.

### The learning sequence

```text
Tools
  ↓
Tool binding
  ↓
Tool calling
  ↓
Tool execution
  ↓
Tool result returned to the model
  ↓
Model generates the user-facing answer
  ↓
Agent loop automates repeated decisions and execution
```

**Central idea:** tool calling is not the whole execution process. It is the model's structured request for an action. The application or agent runtime is responsible for deciding whether and how to execute it.

---

## 2. Quick revision: why tools are needed

The lecture begins by revisiting two broad capabilities of a language model:

- **Reasoning / interpretation:** understanding the request and deciding what information or steps may be needed.
- **Language generation:** producing a response in natural language or another structured format.

A model on its own does not necessarily have access to the external systems needed to perform actions. For example, it cannot automatically:

- Fetch a live exchange rate from an external API.
- Query a private application database.
- Publish a social-media post.
- Execute a program on the application's machine.
- Create or modify a booking in an external service.

A tool supplies an executable capability. It may call an API, query a database, run a calculation, or invoke another service.

### The “brain and hands” analogy

The lecture compares an LLM to a person who can think and speak but has no hands or legs. Tools provide the ability to act.

The analogy is useful, but remember that a tool is not literally part of the model. The model selects and describes a possible action; software outside the model performs it.

### Model plus tools

```mermaid
flowchart LR
    U[User request] --> M[Language model]
    M --> D{Does this need an external action?}
    D -- No --> A[Generate normal answer]
    D -- Yes --> T[Request a named tool with arguments]
    T --> R[Application executes tool]
    R --> O[Tool result]
    O --> M
    M --> F[Final answer]
```

A tool usually has two conceptual parts:

1. **Tool definition / schema:** name, description, input arguments and their types.
2. **Implementation:** the actual function or coroutine that performs the operation.

For example, a `get_weather` tool might expose a `city: str` argument and internally call a weather API. The model needs the description and schema to request the tool; the application needs the implementation to perform it.

---

## 3. The four stages of tool use

The lecture separates the process into four stages. Keep these stages distinct when debugging an application.

| Stage | What happens | Main responsibility |
|---|---|---|
| Tool creation | Define the function, description and schema | Developer |
| Tool binding | Make the tool definitions available to the model | Developer / framework |
| Tool calling | Model chooses a tool and generates structured arguments | Model |
| Tool execution | Actual function is invoked and a result is produced | Application / orchestrator / agent runtime |

The model can decide that it needs a tool, but **that decision is not the same thing as executing the tool**.

### End-to-end architecture

```mermaid
flowchart TD
    A[Developer defines tool] --> B[Tool has name, description, input schema and implementation]
    B --> C[Bind tool definitions to model]
    C --> D[Send user request to model]
    D --> E{Model chooses a tool?}
    E -- No --> F[Normal AI response]
    E -- Yes --> G[AIMessage contains tool_calls]
    G --> H[Application validates and dispatches tool call]
    H --> I[Tool implementation executes]
    I --> J[ToolMessage contains result]
    J --> K[Send conversation history back to model]
    K --> L[Final AI response or another tool request]
```

A useful debugging question is: **At which stage did the process fail?** A missing tool in the model response is different from a tool call with bad arguments, and both are different from a function that raises an exception during execution.

---

## 4. Tool binding

### 4.1 What is tool binding?

**Tool binding** is the process of registering or exposing tool definitions to a chat model so it knows:

- Which tools are available.
- What each tool is intended to do.
- Which input arguments each tool expects.
- The expected structure and types of those arguments.

In LangChain, the common low-level API is:

```python
model_with_tools = model.bind_tools([tool_a, tool_b])
```

`bind_tools()` returns a model runnable configured with those tool definitions. It does not execute the tools and does not mean that every subsequent request must use a tool.

### 4.2 What information is bound?

Suppose we define this tool:

```python
from langchain.tools import tool


@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers and return their product."""
    return a * b
```

The model-facing definition is conceptually similar to this JSON schema:

```json
{
  "name": "multiply",
  "description": "Multiply two integers and return their product.",
  "parameters": {
    "type": "object",
    "properties": {
      "a": {"type": "integer"},
      "b": {"type": "integer"}
    },
    "required": ["a", "b"]
  }
}
```

This is an illustrative representation of the tool definition. The exact provider-specific wire format can differ.

**Important:** the model is not sent the Python function's implementation code. It receives a machine-readable description of the available operation. The actual Python logic remains in the application/runtime that owns the tool.

### 4.3 Binding a tool

```python
from langchain_openai import ChatOpenAI

# Use a model/provider that supports tool calling.
model = ChatOpenAI(model="YOUR_TOOL_CALLING_MODEL")

model_with_tools = model.bind_tools([multiply])
```

The variable `model_with_tools` is still a chat model interface. It is configured to offer `multiply` as an available tool during future model calls.

### 4.4 Binding does not force a call

By default, the model can choose whether a tool is appropriate.

For example:

| User request | Likely model behaviour |
|---|---|
| “Hi, how are you?” | Return a normal text response |
| “What is 3 × 10?” | Request the `multiply` tool, if it judges that tool appropriate |
| “Explain what multiplication means.” | Usually answer directly without calling a tool |

The model is not expected to call a tool merely because one is available.

### 4.5 Tool choice controls

Some providers and LangChain model integrations allow a tool choice setting. Examples include asking the model to use any available tool or requiring a particular tool.

```python
# Illustrative provider-supported options:
model_with_tools = model.bind_tools(
    [multiply],
    tool_choice="any",
)
```

Provider behaviour and accepted values vary. Forcing a call is not automatically safer or better: the model may be forced to invoke a tool even when the user request does not need it. Only force tool use when that is genuinely appropriate.

### 4.6 Tool calling support is model-dependent

Not every chat model/provider supports tool calling, and supported features can differ between model versions. Check the selected provider integration and exact model's capabilities. LangChain offers a common interface, but it cannot create tool-calling support inside a model that does not implement it.

---

## 5. Tool calling: the model requests an action

### 5.1 Definition

**Tool calling** is the step where the model decides that a tool may help answer the request and generates a structured tool-call object containing:

- The tool name.
- The input arguments.
- A tool-call identifier.

This is the crucial distinction from the everyday meaning of “calling a function.” In the low-level model/tool-calling flow, the model produces a request; it does not itself run the application's Python function.

### 5.2 Example: ordinary chat

```python
response = model_with_tools.invoke("Hi, how are you?")

print(response.content)
print(response.tool_calls)
```

For a normal greeting, the model may return text in `response.content` and an empty `response.tool_calls` list. No tool needs to run.

### 5.3 Example: request that needs multiplication

```python
response = model_with_tools.invoke("Can you multiply 3 by 10?")

print(response.content)
print(response.tool_calls)
```

A tool call may look conceptually like:

```python
[
    {
        "name": "multiply",
        "args": {"a": 3, "b": 10},
        "id": "call_abc123",
        "type": "tool_call",
    }
]
```

The exact identifier and metadata are generated by the model/provider. The important fields are `name`, `args`, and `id`.

### 5.4 The four important fields

| Field | Meaning |
|---|---|
| `name` | Which registered tool the model is requesting |
| `args` | Structured input arguments for that tool |
| `id` | Identifier for this particular tool-call request |
| `type` | Marks the object as a tool call in the message representation |

The call ID matters because one AI message can contain multiple tool calls. Each execution result must be linked to the correct request.

### 5.5 What the model actually does

```mermaid
sequenceDiagram
    participant U as User
    participant M as Model
    participant A as Application
    participant T as Tool function
    U->>A: "Multiply 3 by 10"
    A->>M: User message + available tool definitions
    M-->>A: ToolCall(name=multiply, args={a:3,b:10}, id=call_1)
    Note over M,A: The model has proposed an action; the function has not run yet.
```

The model's output is structured data that tells the application what operation it wants performed.

### 5.6 Why the separation matters

The separation is important for both architecture and safety:

- The application can check whether the tool is allowed.
- It can validate arguments and enforce access permissions.
- It can ask for user confirmation before a consequential action.
- It can reject malformed or suspicious requests.
- It can log the request and resulting action.
- It can decide not to execute the requested tool at all.

A model-generated tool call should be treated as a request to your software, not as an unquestionable command.

---

## 6. Tool execution: the application runs the tool

### 6.1 Definition

**Tool execution** is the step where the actual function or tool implementation is invoked using the arguments requested by the model (possibly after validation or trusted-value injection).

For example, given this model-generated tool call:

```python
{
    "name": "multiply",
    "args": {"a": 3, "b": 10},
    "id": "call_abc123",
    "type": "tool_call",
}
```

The application looks up the implementation registered under `multiply`, supplies the arguments, and obtains the result `30`.

### 6.2 Who executes it?

The execution is performed by whichever runtime owns the tool implementation:

- Your own application code in a manually orchestrated workflow.
- LangChain/LangGraph's agent or tool-execution runtime.
- Another orchestration service that receives the tool-call request.

In the lecture's manual implementation, the programmer explicitly looks up the tool and calls `.invoke(...)`.

### 6.3 Why use the whole tool-call object?

Modern LangChain tools can accept a tool-call object directly:

```python
result_message = multiply.invoke(tool_call)
```

When invoked this way, LangChain can preserve the call ID and wrap the function's result in a `ToolMessage`. This makes it straightforward to return the result to the model with the correct correlation identifier.

If you instead call the underlying Python function directly, you must manage the result/message formatting yourself when continuing a tool-calling conversation.

### 6.4 ToolMessage

A `ToolMessage` is the response associated with a tool call. Its `tool_call_id` should match the ID on the model's original tool request.

Conceptually:

```python
ToolMessage(
    content="30",
    tool_call_id="call_abc123",
)
```

This tells the model: the tool request you made with ID `call_abc123` has now been executed, and this is the result.

The tool message is not the user's final answer. It is an observation that the model can read and use when generating the answer.

### 6.5 Request and response correlation

```mermaid
flowchart LR
    A[AIMessage tool_calls] --> B[Tool call ID: call_abc123]
    B --> C[Execute multiply]
    C --> D[Result: 30]
    D --> E[ToolMessage]
    E --> F[tool_call_id: call_abc123]
    F --> G[Model can match result to request]
```

When multiple calls are made, IDs prevent the results from becoming ambiguous.

---

## 7. The complete message sequence

The full flow requires more than the model's initial tool-call response.

For a single multiplication request:

1. The user sends a request.
2. The application sends the conversation and tool definitions to the model.
3. The model returns an `AIMessage` containing a tool call.
4. The application executes the requested tool.
5. The application appends the resulting `ToolMessage` to the conversation.
6. The application invokes the model again with the updated conversation.
7. The model reads the tool result and generates a normal response.

### Message history

```mermaid
sequenceDiagram
    participant U as User
    participant A as Application
    participant M as Model
    participant T as multiply tool
    U->>A: HumanMessage("Multiply 3 by 10")
    A->>M: HumanMessage + bound tool definitions
    M-->>A: AIMessage(tool_calls=[multiply(3,10)])
    A->>T: Execute multiply(3,10)
    T-->>A: 30
    A->>A: Append ToolMessage("30", matching tool_call_id)
    A->>M: HumanMessage + AIMessage(tool call) + ToolMessage(result)
    M-->>A: AIMessage("3 × 10 = 30")
    A-->>U: Final answer
```

### Why send the original AIMessage back?

The conversation history should include:

- The user's request.
- The model's message containing the tool-call request.
- The tool's result message.

This preserves the relationship between the request and its result. Sending only the final tool output without the original assistant tool-call message can produce an invalid or incomplete tool-calling conversation for providers that expect the full sequence.

### Roles in this sequence

| Message type | What it represents |
|---|---|
| `HumanMessage` | User's input |
| `AIMessage` | Model's response; may contain text, tool calls, or both depending on provider |
| `ToolMessage` | Output returned from executing a particular tool call |

The lecture had previously covered human, AI and system messages. This lesson introduces the tool message as the message used to return an execution result.

---

## 8. A manual tool-calling implementation

This example captures the core pattern from the lecture using the current LangChain message/tool-call interface.

### 8.1 Define a tool and bind it

```python
from langchain.tools import tool
from langchain_openai import ChatOpenAI


@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers and return their product."""
    return a * b


model = ChatOpenAI(model="YOUR_TOOL_CALLING_MODEL")
model_with_tools = model.bind_tools([multiply])
```

### 8.2 Send the user's message

```python
messages = [
    {"role": "user", "content": "What is 3 multiplied by 10?"}
]

ai_message = model_with_tools.invoke(messages)
messages.append(ai_message)
```

### 8.3 Inspect and execute model-requested tools

```python
tools_by_name = {
    multiply.name: multiply,
}

if ai_message.tool_calls:
    for tool_call in ai_message.tool_calls:
        tool_name = tool_call["name"]
        tool = tools_by_name[tool_name]

        # Invoking with the full call preserves its ID for the ToolMessage.
        tool_message = tool.invoke(tool_call)
        messages.append(tool_message)

    # Ask the model to interpret the tool result(s).
    final_message = model_with_tools.invoke(messages)
    print(final_message.text)
else:
    # The model chose to answer without using a tool.
    print(ai_message.text)
```

### 8.4 Ask the model to produce the final answer

The final model invocation belongs after the tool result(s) have been appended. If the model did not request any tool, use its normal text response directly.

### 8.5 What this code does not do

This small example is deliberately manual. It does not yet implement a robust production dispatcher. A production implementation should also handle:

- Unknown tool names.
- Invalid or incomplete arguments.
- Tool execution exceptions.
- Timeouts and retries.
- User permissions and confirmation requirements.
- Multiple tool calls and dependencies between them.
- Maximum iteration limits if the model keeps requesting tools.

### 8.6 Safer dispatch pattern

Do not execute arbitrary names from model output. Resolve the name through a fixed registry, validate the call, and reject tools that are not registered or permitted for the current request.

```python
from langchain_core.tools import BaseTool


def execute_tool_call(
    tool_call: dict,
    tools_by_name: dict[str, BaseTool],
):
    name = tool_call.get("name")
    tool = tools_by_name.get(name)

    if tool is None:
        raise ValueError(f"Unknown tool requested: {name!r}")

    return tool.invoke(tool_call)
```

This is a small dispatch example, not a complete security boundary. Permission checks should be enforced by the application/service layer, not by trusting the model's choice.

---

## 9. Important details about tool calls

### 9.1 A model may decide not to call a tool

The model may respond normally. Check `AIMessage.tool_calls` rather than assuming that a bound tool will always be invoked.

```python
if not ai_message.tool_calls:
    print(ai_message.text)
```

### 9.2 One AIMessage may contain multiple tool calls

The lecture first demonstrates one tool call, then the currency example returns two calls in one AI message.

For example:

```python
[
    {
        "name": "get_conversion_factor",
        "args": {"base_currency": "USD", "target_currency": "INR"},
        "id": "call_1",
        "type": "tool_call",
    },
    {
        "name": "convert",
        "args": {"amount": 10, "conversion_rate": 74.53},
        "id": "call_2",
        "type": "tool_call",
    },
]
```

This example illustrates the structure only. The value in the second call is deliberately not treated as trustworthy.

### 9.3 Independent calls can run in parallel

If a user asks for the weather in two unrelated cities, both requests can be made independently. A model may return two tool calls in one response, and the application may execute them concurrently.

```mermaid
flowchart TD
    A[User asks for weather in Boston and Tokyo] --> B[Model emits two tool calls]
    B --> C1[get_weather Boston]
    B --> C2[get_weather Tokyo]
    C1 --> D[Boston result]
    C2 --> E[Tokyo result]
    D --> F[Return both ToolMessages]
    E --> F
    F --> G[Model produces combined answer]
```

Parallel execution is appropriate only when operations do not depend on each other's outputs and can safely run concurrently.

### 9.4 Dependent calls must be sequenced

If tool B requires a value that only tool A can produce, the application needs a dependency-aware execution strategy. A model cannot know the result of tool A before tool A has actually executed.

This is the main engineering lesson in the currency-conversion example.

### 9.5 The model may return text as well as tool calls

Do not assume that tool calls and content are mutually exclusive in every provider response. Inspect the structured message fields your integration exposes. In the lecture's multiplication example, the tool-call AI message has empty text content, but this should not be generalized into a universal rule.

### 9.6 Tool calling is provider-dependent

LangChain normalizes tool calls into a common interface such as `AIMessage.tool_calls`, but provider support, parallel-call behaviour, tool-choice settings and streaming details can differ. Check the exact provider/model integration.

### 9.7 Special case: provider-hosted tools

The lecture is explaining **application-defined tools**: the model requests an operation and your application executes its function. Some providers also offer provider-hosted tools (for example, a provider's built-in search or code-execution capability). In those cases the provider may perform the operation on its own infrastructure. This is a separate execution arrangement; do not confuse it with the normal application-side execution of your own Python tools.

---

## 10. Currency-conversion application

The lecture now combines the previous concepts into a small practical example: answer questions such as:

- “What is the current conversion rate between USD and INR?”
- “Convert 10 USD to INR.”
- “Convert 10 INR to USD.”

### 10.1 Why is an external tool required?

Exchange rates change over time. The model's training data is not a reliable source of the current rate. A real-time conversion application should obtain the rate from an external exchange-rate API and use that returned value for the calculation.

The lecture's proposed decomposition is:

1. `get_conversion_factor(base_currency, target_currency)` — fetch the latest rate from an external API.
2. `convert(amount, conversion_rate)` — multiply the amount by the rate.

### 10.2 Architecture

```mermaid
flowchart TD
    U[User: Convert 10 USD to INR] --> M[LLM with two bound tools]
    M --> C1[Tool call: get_conversion_factor USD → INR]
    C1 --> A1[Application executes API request]
    A1 --> R[Live rate from API]
    R --> C2[Application supplies trusted rate to convert tool]
    C2 --> A2[Execute amount × rate]
    A2 --> V[Converted amount]
    V --> H[Append tool results to message history]
    H --> M2[LLM interprets results]
    M2 --> F[Final response with rate and amount]
```

### 10.3 Tool 1: fetch the exchange rate

The lecture uses a currency API that accepts a base currency and a target currency. The exact endpoint and response schema depend on the provider and API plan, so keep the URL and response parsing aligned with the API you actually select.

A safer illustrative implementation:

```python
import os
import requests
from langchain.tools import tool


@tool
def get_conversion_factor(
    base_currency: str,
    target_currency: str,
) -> dict:
    """Fetch the latest conversion rate between two currency codes."""
    api_key = os.environ["EXCHANGE_RATE_API_KEY"]
    url = (
        "https://api.example.com/latest"
        f"?base={base_currency}&symbols={target_currency}"
    )

    response = requests.get(
        url,
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=10,
    )
    response.raise_for_status()
    data = response.json()

    # Adapt these keys to the response schema of the selected provider.
    rate = data["rates"][target_currency]

    return {
        "base_currency": base_currency,
        "target_currency": target_currency,
        "conversion_rate": rate,
        "updated_at": data.get("updated_at"),
    }
```

The host, authentication method and JSON keys above are placeholders, not a claim about a particular provider's API. The lesson is the shape of the tool: receive the two currency codes, perform an HTTP request, validate the result, and return structured data.

### 10.4 Tool 2: perform the arithmetic

The lecture's second tool accepts the amount and conversion rate and returns the converted value.

```python
from langchain.tools import tool


@tool
def convert(amount: float, conversion_rate: float) -> float:
    """Convert an amount using the supplied conversion rate."""
    return amount * conversion_rate
```

For a learning example this is sufficient. For real financial or accounting systems, use `Decimal` rather than binary floating-point arithmetic, apply the correct rounding rules, and distinguish a displayed indicative conversion from an actual executable transaction quote.

### 10.5 Bind both tools

```python
model_with_tools = model.bind_tools(
    [get_conversion_factor, convert]
)
```

Now the model can request either tool. But the application still has to execute the calls, handle their dependencies, and return the tool results.

---

## 11. The dependent-tool problem

This is one of the most important parts of the lecture.

### 11.1 What went wrong?

The user's request asks for two related things:

1. Find the current USD-to-INR conversion rate.
2. Convert an amount using that rate.

The intended dependency is:

```text
Get live rate → receive the API result → multiply amount by that exact rate
```

However, the model may emit both tool calls in a single response. At the moment it creates that response, the first tool has not run yet. Therefore, the live rate does not exist in the model's available context.

The model still needs to fill the second tool's arguments. It may therefore supply a number from its prior knowledge or produce a plausible-looking guess. The lecture demonstrates this problem with an outdated exchange-rate value.

### 11.2 Why the first tool's output cannot magically become the second call's input

Tool calls in one AI message are generated together. The model generates the names and arguments before the application executes the batch. It cannot condition the second call's arguments on an output that has not yet been produced.

```mermaid
sequenceDiagram
    participant U as User
    participant M as Model
    participant A as Application
    participant FX as Rate API
    U->>A: Convert 10 USD to INR
    A->>M: Request + both tool schemas
    M-->>A: Call 1: get_conversion_factor(USD, INR)
    M-->>A: Call 2: convert(10, guessed_rate)
    Note over M,A: Both calls were generated before the rate API ran.
    A->>FX: Fetch live USD/INR rate
    FX-->>A: Live rate = R
    Note over A: Call 2 still contains the model's guessed rate unless application code replaces it.
```

This is not a currency-specific problem. The same issue appears whenever one operation depends on another operation's result:

- Search for a customer, then create a ticket for that customer's ID.
- Fetch an order, then cancel it using the returned order state/version.
- Retrieve an access token, then call an authenticated API.
- Query a database, then run an update based on the returned row.

### 11.3 Two broad solutions

**Solution A — make the dependency explicit in application orchestration.** Execute the first operation, obtain the result, then invoke the second operation with that result. This is the clearest approach when the workflow is deterministic.

**Solution B — hide a trusted argument from the model and inject it at execution time.** This is the approach the lecture demonstrates with `InjectedToolArg`.

Neither approach means that the model somehow receives the first tool's output before it exists. The application is responsible for supplying the trusted value.

---

## 12. Injected tool arguments

### 12.1 What is an injected argument?

An injected tool argument is an argument that the tool needs at execution time but that the model should not be asked to supply in its tool-call schema.

This is useful for values such as:

- A live exchange rate fetched by an earlier operation.
- An authenticated user ID derived from the session.
- A tenant ID taken from trusted application context.
- A database transaction or runtime object.
- A value derived by deterministic application logic.

The key idea is **the model does not control this argument**. The application or agent runtime supplies it.

### 12.2 The lecture's `InjectedToolArg` pattern

The lecture annotates `conversion_rate` so it is excluded from the model-facing tool schema:

```python
from typing import Annotated
from langchain_core.tools import InjectedToolArg
from langchain.tools import tool


@tool
def convert(
    amount: float,
    conversion_rate: Annotated[float, InjectedToolArg],
) -> float:
    """Convert an amount using an application-supplied rate."""
    return amount * conversion_rate
```

The model-facing schema now exposes `amount`, but not `conversion_rate`.

### 12.3 Before and after

```mermaid
flowchart TB
    subgraph Before[Without injected argument]
        A[Model sees amount and conversion_rate]
        A --> B[Model must fill both values]
        B --> C[It may guess the rate]
    end
    subgraph After[With injected argument]
        D[Model sees amount only]
        D --> E[Application obtains trusted live rate]
        E --> F[Application injects conversion_rate]
        F --> G[Tool executes with both values]
    end
```

### 12.4 What `InjectedToolArg` does — and does not do

| It does | It does not |
|---|---|
| Mark a parameter as not model-supplied | Fetch the value automatically |
| Exclude the parameter from the model-facing tool schema | Execute the earlier tool |
| Allow the runtime/application to provide the value | Guarantee that your orchestration is correct |
| Prevent the model from inventing that particular argument as part of the call schema | Replace validation, authorization or type checking |

The developer must still supply the value through the execution path.

### 12.5 Inject the rate after the first tool runs

A simplified manual orchestration sketch:

```python
# `rate` is obtained by executing get_conversion_factor first.
rate = 85.34  # Example only; use the actual API result.

# `convert_call` is the model-generated tool call for `convert`.
# Its model-visible args contain `amount`, but not `conversion_rate`.

call_with_injected_value = {
    **convert_call,
    "args": {
        **convert_call["args"],
        "conversion_rate": rate,
    },
}

tool_message = convert.invoke(call_with_injected_value)
```

This is conceptual manual dispatch: the application adds the trusted argument before invoking the tool. The exact calling path should match the LangChain version and orchestration mechanism in use.

### 12.6 Current runtime-injection guidance

The `InjectedToolArg` annotation remains part of the `langchain_core` tool API. Current LangChain tool documentation also provides `ToolRuntime` as a unified mechanism for injecting runtime information such as state, context, store, execution metadata and the current tool-call ID. For agent-managed workflows, `ToolRuntime` is often the cleaner interface for accessing trusted runtime context.

Example of current runtime access:

```python
from langchain.tools import ToolRuntime, tool


@tool
def get_current_user_summary(runtime: ToolRuntime) -> str:
    """Return a summary scoped to the authenticated user."""
    user_id = runtime.context["user_id"]
    return f"Summary for authenticated user {user_id}"
```

Here, `runtime` is injected by the tool runtime and is not an argument the model must invent. The application must populate `runtime.context` with trusted data when starting the run.

Use the patterns for their intended purposes:

- Use `InjectedToolArg` when a particular parameter must be supplied by the orchestrator rather than the model.
- Use `ToolRuntime` when a tool needs access to the agent's runtime state, context, persistent store or execution metadata.

### 12.7 A design alternative: deterministic sequencing

For a fixed currency-conversion workflow, it can be simpler not to ask the model to request the second arithmetic tool at all:

```python
rate_data = get_conversion_factor.invoke(
    {
        "base_currency": "USD",
        "target_currency": "INR",
    }
)

# Extract and validate the rate from the structured result.
rate = float(rate_data["conversion_rate"])

converted_amount = convert.invoke(
    {
        "amount": 10,
        "conversion_rate": rate,
    }
)
```

This direct orchestration is deterministic. The model can still explain the result or choose among higher-level operations, but the dependency itself is enforced by application code.

**Engineering rule:** use model discretion where it adds value; use ordinary program logic where an exact dependency or invariant must be guaranteed.

---

## 13. Tool calling versus an AI agent

The lecture asks whether the currency-conversion application is already an AI agent. Its answer is **not in the stronger autonomous sense being taught in the next lesson**.

The application uses:

- Tools.
- Tool binding.
- Model-generated tool calls.
- Tool execution.
- Results returned to the model.

But the programmer still writes much of the workflow and decides how to execute the calls, extract the rate, inject it, and run the next operation.

### Workflow versus autonomous agent

| Manually orchestrated tool workflow | Autonomous agent loop |
|---|---|
| Application code controls the sequence | Model can choose the next step based on observations |
| Developer writes explicit branching/order logic | Runtime repeatedly asks model what to do next |
| Good for known, fixed workflows | Useful for tasks whose next step may vary |
| Easier to make deterministic | More flexible, but needs stronger controls |
| Can use tool calling without being an autonomous agent | Uses tool calling inside an iterative control loop |

### Visual comparison

```mermaid
flowchart TD
    subgraph Manual[Manual tool workflow]
        U1[User request] --> P[Programmer-defined sequence]
        P --> T1[Execute tool A]
        T1 --> P2[Programmer passes result to tool B]
        P2 --> T2[Execute tool B]
        T2 --> O1[Return answer]
    end
    subgraph Agent[Agent loop]
        U2[User request] --> M[Model decides next action]
        M --> X{Tool call?}
        X -- Yes --> EX[Agent runtime executes tool]
        EX --> OBS[Tool result added to state]
        OBS --> M
        X -- No --> O2[Final answer]
    end
```

### Important qualification

An agent is not “a model that executes code by itself.” The model remains the decision-maker. The agent framework/runtime implements the loop around it: call the model, inspect its response, execute requested tools, return observations, and repeat until an exit condition is reached.

The degree of autonomy depends on the system's design, permissions and stopping rules. A manually orchestrated workflow can still be useful and intelligent; it simply has less open-ended decision-making than an agent loop.

---

## 14. What changes when using a LangChain agent

The lecture implements the tool loop manually to teach the mechanics. In modern LangChain, `create_agent` can manage the repeated model/tool cycle for you.

### 14.1 Manual low-level pattern

```python
model_with_tools = model.bind_tools(tools)

ai_message = model_with_tools.invoke(messages)
# Application inspects ai_message.tool_calls.
# Application selects and executes tools.
# Application adds ToolMessages to messages.
# Application invokes the model again.
```

### 14.2 Agent-managed pattern

```python
from langchain.agents import create_agent
from langchain.tools import tool


@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    # Call a real weather API here.
    return f"Weather data for {city}"


agent = create_agent(
    model="YOUR_PROVIDER:YOUR_TOOL_CALLING_MODEL",
    tools=[get_weather],
    system_prompt="You are a helpful assistant.",
)

result = agent.invoke(
    {
        "messages": [
            {"role": "user", "content": "What is the weather in Delhi?"}
        ]
    }
)
```

The agent harness manages the model/tool loop. The tool implementation still executes in the runtime that owns it; the model is not directly running the Python body.

### 14.3 Who does what in an agent?

```mermaid
sequenceDiagram
    participant U as User
    participant G as LangChain agent runtime
    participant M as Model
    participant T as Tool
    U->>G: Request
    G->>M: Invoke model with current messages and tools
    M-->>G: AIMessage with tool call
    G->>T: Dispatch and execute tool
    T-->>G: ToolMessage result
    G->>M: Invoke model again with updated messages
    M-->>G: Final response (or another tool call)
    G-->>U: Final result
```

### 14.4 Why learn the manual flow anyway?

Even when a framework automates execution, knowing the underlying flow helps you:

- Debug why a tool was or was not selected.
- Inspect tool-call arguments.
- Understand `AIMessage` and `ToolMessage` history.
- Reason about multiple or parallel tool calls.
- Handle dependent operations correctly.
- Add approval, authorization and custom execution policies.
- Build custom LangGraph workflows when a standard agent loop is insufficient.

---

## 15. Reliability and security considerations

The lecture motivates keeping execution control in the application. In production, that control needs to be implemented deliberately.

### 15.1 Treat model-generated calls as untrusted requests

Before execution, consider:

- Is the requested tool registered and allowed in this context?
- Are all required arguments present?
- Are argument types and ranges valid?
- Does the authenticated user have permission to perform this operation?
- Is the requested action read-only or state-changing?
- Does the action require explicit user confirmation?

A model may generate a syntactically valid but inappropriate tool call.

### 15.2 Do not trust model-supplied identity or authorization

For an application with multiple users, do not let the model choose arbitrary `user_id`, `tenant_id`, account ownership or role values as normal tool arguments.

Derive those values from authenticated application context and inject them at execution time. The service layer should enforce authorization even if the model requests an operation.

### 15.3 Be careful with side effects

Operations such as deleting files, sending emails, issuing refunds, placing orders, publishing content or changing database records can have real consequences.

Use explicit confirmation or human-in-the-loop approval for high-impact actions. Make state-changing calls idempotent where possible so retries do not accidentally duplicate actions.

### 15.4 Validate API results

For the currency example:

- Set a network timeout.
- Check the HTTP status.
- Validate the response shape.
- Confirm that the returned base and target currencies match the request.
- Check that the rate is numeric, positive and finite.
- Record the timestamp/source of the rate.
- Handle missing currencies, rate limits and provider errors.

### 15.5 Limit execution

Useful controls include:

- Per-tool timeout.
- Maximum number of tool calls per model turn.
- Maximum agent iterations.
- Rate limits and quotas.
- Cost budgets.
- Allowlisted API hosts.
- Sandboxing for code or shell execution.
- Logging and tracing of inputs, outputs, failures and latency.

### 15.6 Parallelism is not always safe

Two read-only weather lookups may be independent. Two updates to the same database row may not be. Do not run calls concurrently merely because the model returned them together. Decide based on operation semantics and dependencies.

---

## 16. Common confusions

| Confusion | Correct understanding |
|---|---|
| “Tool calling means the LLM executed the function.” | For application-defined tools, the model returns a structured request. The application/runtime executes it. |
| “Binding a tool means it will always be called.” | Binding makes the definition available; the model may still answer without a tool. |
| “The model receives the Python function body.” | Normally the model receives the tool's name, description and input schema, not the implementation source code. |
| “The tool result is the final assistant response.” | The tool result is usually returned as a `ToolMessage`; the model can then produce a user-facing answer. |
| “Two tool calls in one response automatically run sequentially.” | They may be executed as a batch or in parallel. A dependency must be handled by orchestration logic. |
| “InjectedToolArg fetches the missing value.” | It hides a parameter from the model-facing schema; the application/runtime must supply the value. |
| “A workflow with tools is automatically an autonomous agent.” | Tool use is one ingredient. An agent loop adds repeated model-driven decisions and tool execution. |
| “LangChain agents make the model execute code.” | The agent runtime dispatches tools; the model proposes the calls and interprets the observations. |
| “Every model supports tool calling.” | Support varies by provider and model. |

### A small but important exception

Some model providers offer their own hosted tools that execute on the provider's infrastructure. The application's own tools generally follow the request → application execution → tool result pattern. When using provider-hosted capabilities, check the provider's execution and data-handling model separately.

---

## 17. Debugging checklist

When a tool-calling flow does not work, inspect it stage by stage.

### A. Tool definition

- Does the tool have a clear, unique name?
- Does the description explain when to use it?
- Are all model-facing input arguments correctly typed and described?
- Does the function work when invoked directly with valid inputs?

### B. Binding

- Was the tool included in `bind_tools()` or the agent's `tools` list?
- Does the selected model/provider support tool calling?
- Is the right provider package and model configured?
- Was the return value of `bind_tools()` stored and used?

### C. Model response

- Did the model return a normal text answer or `tool_calls`?
- Is the selected tool name exactly the name in the registry?
- Are the requested arguments correct and complete?
- Did the model try to call multiple tools in one response?

### D. Execution

- Did the application resolve the name to a registered tool?
- Did schema validation succeed?
- Did the function make the expected API/database call?
- Did the external service return an error or rate-limit response?
- Was the result converted into a `ToolMessage` with the matching call ID?

### E. Final model response

- Was the original `AIMessage` appended to the message history?
- Were all corresponding `ToolMessage` results appended?
- Was the complete message history passed back to the model?
- Did the model receive the actual tool result rather than an untrusted or guessed value?

---

## 18. Revision sheet

### The four stages

1. **Creation:** developer defines a tool.
2. **Binding:** tool definitions are exposed to the model.
3. **Calling:** model returns a structured request with tool name and arguments.
4. **Execution:** application/runtime invokes the implementation and returns the result.

### The message cycle

```text
HumanMessage
    ↓
AIMessage(tool_calls=[...])
    ↓
Application/runtime executes requested tool(s)
    ↓
ToolMessage(tool_call_id=matching_call_id, content=result)
    ↓
Model invoked again with updated history
    ↓
AIMessage(final answer or another tool request)
```

### Key API names

| API / field | Purpose |
|---|---|
| `@tool` | Convert a Python callable into a LangChain tool |
| `bind_tools([...])` | Expose tool definitions to a supported chat model |
| `AIMessage.tool_calls` | Structured tool-call requests returned by the model |
| `tool_call["name"]` | Requested tool name |
| `tool_call["args"]` | Requested argument dictionary |
| `tool_call["id"]` | Unique correlation identifier for the request |
| `tool.invoke(tool_call)` | Execute a LangChain tool using the call object |
| `ToolMessage` | Return the execution result to the model |
| `ToolRuntime` | Access trusted runtime state/context/store and execution information in current agent tools |
| `InjectedToolArg` | Hide a parameter from the model-facing schema so it can be injected at execution time |
| `create_agent(...)` | Create an agent harness that manages repeated model/tool execution |

### Five principles to remember

1. The model proposes; the runtime executes.
2. Binding exposes a schema; it does not perform the action.
3. The tool-call ID links a request to its `ToolMessage` result.
4. Independent operations may run in parallel; dependent operations need orchestration.
5. Use application-controlled values for permissions, identity and data that must be trusted.

---

## 19. Knowledge check

### Questions

1. What is the difference between tool binding and tool calling?
2. What does `bind_tools()` return conceptually?
3. Does binding a tool guarantee that the model will use it?
4. What are the main fields in a LangChain tool-call object?
5. Why does a tool call have an ID?
6. What is the difference between an `AIMessage` containing a tool call and a `ToolMessage`?
7. Who executes an application-defined Python tool in the manual tool-calling pattern?
8. Why do we append the tool-call `AIMessage` to the message history?
9. Why must the tool result be sent back to the model?
10. What happens if the user asks a greeting and the model decides no tool is needed?
11. Can one `AIMessage` contain multiple tool calls?
12. When is parallel tool execution appropriate?
13. Why is parallel execution unsafe for dependent operations?
14. Explain the exchange-rate bug demonstrated in the lecture.
15. What does `InjectedToolArg` do?
16. Does `InjectedToolArg` fetch the missing value automatically?
17. What is the purpose of `ToolRuntime` in current LangChain agent tools?
18. Is a manually orchestrated tool workflow automatically an autonomous agent?
19. What work does `create_agent` automate compared with the lecture's manual implementation?
20. Why should the application not blindly execute every model-generated tool call?
21. How should the application handle a tool call for an unregistered tool?
22. Why should authenticated user and tenant identifiers come from trusted application context?
23. What should happen after a tool execution error?
24. What is the difference between a provider-hosted tool and an application-defined tool?

### Answers

1. Binding makes tool definitions available to the model; calling is the model's decision to request a tool with structured arguments.
2. A model runnable configured with the specified tool definitions.
3. No. The model can produce an ordinary response without using a tool.
4. `name`, `args`, `id`, and usually a `type` discriminator.
5. To correlate the model's request with the corresponding tool result, especially when multiple calls are present.
6. The AI message contains the model's request; the ToolMessage contains the output after execution.
7. The application or orchestration runtime that owns the tool implementation.
8. It preserves the model's request in the conversation so the following tool result has the correct context.
9. The model needs the observation to interpret the result and generate the next response or decide on another action.
10. It returns a normal AI response, usually with no tool calls.
11. Yes.
12. When the operations are independent and safe to perform concurrently.
13. The second operation may need a result that does not exist until the first operation completes.
14. The model generated both tool calls together and guessed a conversion rate for the second call before the first tool had fetched the live rate.
15. It marks a parameter as hidden from the model-facing tool schema and supplied by the runtime/application during execution.
16. No. The application/runtime must supply it.
17. It provides trusted runtime information such as state, context, store and execution metadata to tool implementations.
18. No. It can be a fixed workflow where the programmer controls the sequence.
19. It manages the repeated model invocation, tool dispatch/execution and result-return loop.
20. The model's suggestion may be invalid, unauthorized, unsafe or inappropriate for the user's request.
21. Reject it safely; never dynamically execute arbitrary model-supplied code or names.
22. Because the model is not an authentication authority and must not be able to select another user's identity or tenant.
23. Handle/log the error and return a suitable tool error result or stop/retry according to policy; do not fabricate success.
24. A provider-hosted tool may execute on the provider's infrastructure; an application-defined tool is executed by the application/agent runtime that owns its implementation.

---

## 20. Practical exercises

### Exercise 1 — Inspect a tool call

Create a `multiply(a, b)` tool, bind it to a supported model, and inspect:

- `AIMessage.content`
- `AIMessage.tool_calls`
- Tool-call `name`, `args` and `id`

Then ask a question that should not require multiplication and observe the response.

### Exercise 2 — Complete the manual round trip

Implement the complete cycle:

1. User message.
2. Model tool-call response.
3. Tool execution.
4. ToolMessage appended to history.
5. Second model invocation.
6. Final answer.

### Exercise 3 — Two independent calls

Create two read-only tools and ask a question that requires both. Execute the two calls concurrently using an appropriate async approach. Make sure both `ToolMessage` objects refer to the correct call IDs.

### Exercise 4 — Enforce a dependency

Create `get_conversion_factor()` followed by `convert()`. Ensure the second operation uses the exact rate returned by the first operation. Do not let the model invent the rate.

### Exercise 5 — Inject a trusted value

Annotate a tool parameter with `InjectedToolArg`. Inspect the schema sent to the model and confirm that the injected field is absent. Supply that value from application code during execution.

### Exercise 6 — Handle errors

Make the external API return an error, a missing field, or a non-numeric rate. Ensure the application does not treat the failure as a successful conversion.

### Exercise 7 — Add a confirmation step

Create a mock `send_email` or `delete_record` tool. Require application-side confirmation before executing it. The model can request the action, but it must not bypass the confirmation gate.

### Exercise 8 — Compare manual flow and agent flow

Implement a simple weather tool twice:

- First using `bind_tools()` and a manual execution loop.
- Then using `create_agent()`.

Compare the amount of orchestration code and inspect the message/tool trace in each implementation.

---

## 21. References and further reading

The lecture uses an older hands-on code style. The concepts remain useful, but check current documentation before copying package imports or implementation details.

1. [LangChain — Models and tool calling](https://docs.langchain.com/oss/python/langchain/models#tool-calling) — `bind_tools`, tool-call responses, execution loop, multiple calls and streaming.
2. [LangChain — Tools](https://docs.langchain.com/oss/python/langchain/tools) — defining tools, schemas, execution, runtime context, return values and error handling.
3. [LangChain — Agents](https://docs.langchain.com/oss/python/langchain/agents) — agent-managed model/tool loop.
4. [LangChain — Middleware](https://docs.langchain.com/oss/python/langchain/middleware/overview) — control and customization around agent execution.
5. [LangChain Core — ToolCall reference](https://reference.langchain.com/python/langchain-core/messages/tool/ToolCall) — structured tool-call fields.
6. [LangChain Core — ToolMessage reference](https://reference.langchain.com/python/langchain-core/messages/tool/ToolMessage) — tool result messages and correlation IDs.
7. [LangChain Core — InjectedToolArg reference](https://reference.langchain.com/python/langchain-core/tools/base) — runtime-injected tool arguments.

### API/version note

The lecture's central APIs and concepts are `@tool`, `bind_tools()`, `AIMessage.tool_calls`, tool invocation and `ToolMessage`. Current LangChain documentation continues to describe this low-level tool-calling pattern. Current agent implementations can automate the execution loop, and current tool documentation recommends `ToolRuntime` for access to agent runtime state/context/store. Check the provider-specific chat-model integration for exact tool-call support and settings.

---

## Final mental model

> **Tool calling is the model telling your software what it wants done. Tool execution is your software deciding whether to do it, invoking the implementation, and returning the result.**

That distinction is the foundation for understanding LangChain agents. An agent does not remove the execution boundary; it provides a loop that repeatedly asks the model what to do next and coordinates the requested tool executions.
