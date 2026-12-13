# LangChain Prompts

> Detailed study notes on LangChain's Prompts component: static vs dynamic prompts, `PromptTemplate`, chat messages, `ChatPromptTemplate`, and `MessagesPlaceholder`.
>
> **Source:** CampusX LangChain playlist — *Prompts* video (approximately 1:18:26). These notes preserve the lecture's sequence while adding clearly marked implementation details and current LangChain API clarifications.

---

## Contents

**[Part 1 — Foundations](#part-1--foundations)**

1. [The big picture: what is a prompt?](#1-the-big-picture-what-is-a-prompt)
2. [Text prompts vs multimodal prompts](#2-text-prompts-vs-multimodal-prompts)
3. [A correction from the previous video: temperature](#3-a-correction-from-the-previous-video-temperature)

**[Part 2 — Static and dynamic prompts](#part-2--static-and-dynamic-prompts)**

4. [The research-assistant example](#4-the-research-assistant-example)
5. [Static prompts](#5-static-prompts)
6. [Why static prompts are limiting in an application](#6-why-static-prompts-are-limiting-in-an-application)
7. [Dynamic prompts and the template approach](#7-dynamic-prompts-and-the-template-approach)
8. [Building a dynamic prompt with `PromptTemplate`](#8-building-a-dynamic-prompt-with-prompttemplate)

**[Part 3 — PromptTemplate in practice](#part-3--prompttemplate-in-practice)**

9. [Why not use Python f-strings?](#9-why-not-use-python-f-strings)
10. [Template validation and input variables](#10-template-validation-and-input-variables)
11. [Saving and reusing prompt templates](#11-saving-and-reusing-prompt-templates)
12. [Composing a prompt and model into a chain](#12-composing-a-prompt-and-model-into-a-chain)

**[Part 4 — Messages and conversation history](#part-4--messages-and-conversation-history)**

13. [A first console chatbot](#13-a-first-console-chatbot)
14. [Why the chatbot loses context](#14-why-the-chatbot-loses-context)
15. [Maintaining chat history](#15-maintaining-chat-history)
16. [The three message types covered in the lecture](#16-the-three-message-types-covered-in-the-lecture)
17. [How `invoke()` accepts a single prompt or a message list](#17-how-invoke-accepts-a-single-prompt-or-a-message-list)

**[Part 5 — Chat prompt templates and history placeholders](#part-5--chat-prompt-templates-and-history-placeholders)**

18. [Static messages vs dynamic messages](#18-static-messages-vs-dynamic-messages)
19. [`ChatPromptTemplate`](#19-chatprompttemplate)
20. [`MessagesPlaceholder`](#20-messagesplaceholder)
21. [Putting the pieces together: a refund-support prompt](#21-putting-the-pieces-together-a-refund-support-prompt)

**[Part 6 — Reference and revision](#part-6--reference-and-revision)**

22. [The complete mental model](#22-the-complete-mental-model)
23. [What to remember for implementation](#23-what-to-remember-for-implementation)
24. [Common mistakes and debugging checklist](#24-common-mistakes-and-debugging-checklist)
25. [Version and accuracy notes](#25-version-and-accuracy-notes)
26. [Cheat sheet](#26-cheat-sheet)
27. [Self-quiz](#27-self-quiz)
28. [Small practice tasks](#28-small-practice-tasks)
29. [Official references](#29-official-references)

---

## Video roadmap

| Timestamp | Topic |
|---|---|
| 0:23 | Introduction to the Prompts component |
| 2:19 | Correction to the previous video's temperature explanation |
| 6:16 | What a prompt is |
| 7:03 | Text prompts and multimodal prompts |
| 9:14 | Static vs dynamic prompts |
| 10:30 | Research-assistant application example |
| 17:51 | Designing a reusable dynamic prompt |
| 27:10 | `PromptTemplate` vs Python f-strings |
| 27:55 | Template validation |
| 29:59 | Saving and reusing a template |
| 33:37 | Connecting a prompt template to a model |
| 36:45 | Building a simple console chatbot |
| 41:08 | The chatbot's missing-context problem |
| 45:16 | Why message roles matter in chat history |
| 47:50 | System, human, and AI messages |
| 56:32 | Recap: single prompt vs list of messages |
| 58:02 | Dynamic message lists and `ChatPromptTemplate` |
| 1:06:40 | `MessagesPlaceholder` and loading previous history |

---

# Part 1 — Foundations

> **Sections 1–3.** Understand what a prompt is, what kinds of input a model can receive, and the temperature correction mentioned at the beginning of the lecture.

## 1. The big picture: what is a prompt?

A **prompt** is the input instruction, question, or message given to a language model to guide the response it generates.

For example:

```text
Write a five-line poem about cricket.
```

When we call a model with this input:

```python
response = model.invoke("Write a five-line poem about cricket")
```

the string passed to `invoke()` is the prompt.

A prompt does not have to be a sophisticated structure. It can be a plain string. The important point is that it is the information and instructions the model receives for a particular request.

### Why prompts matter

A model's response depends heavily on the information and instructions in its input. Changing the wording, constraints, context, or requested output format can change the response.

Consider these two prompts:

```text
Explain attention in simple terms.
```

```text
Explain attention in a code-oriented way. Include a small Python example.
```

Both ask about the same subject, but they communicate different expectations. The second prompt gives the model more specific guidance about the form of the answer.

> **Core idea:** the model generates a response based on the prompt it receives. Designing the prompt is therefore part of designing the application's behaviour.

### Where prompts fit in a LangChain application

The application usually sits between the user and the model. It receives input, prepares the model request, calls the model, and returns the response.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart LR
    U["User"] --> APP["Application"]
    APP --> P["Prepare prompt"]
    P --> M["Language model"]
    M --> R["Model response"]
    R --> APP
    APP --> U
```

The developer decides how the prompt should be constructed. The user may provide the complete prompt, or the user may provide only a few values that the application inserts into a predefined template. That distinction leads to **static prompts vs dynamic prompts**.

---

## 2. Text prompts vs multimodal prompts

The lecture introduces two broad categories of prompts.

### 2.1 Text-based prompts

A text-based prompt communicates through text alone.

Example:

```text
Summarise the following research paper in five bullet points.
```

The application sends textual instructions and textual context to the model.

### 2.2 Multimodal prompts

A multimodal prompt combines text with one or more other input modalities. Depending on the model and provider, these may include:

- **Images:** ask a question about an uploaded image.
- **Audio:** provide a recording and ask for transcription, identification, or analysis.
- **Video:** provide a video or its frames and ask questions about the content.

Example:

```text
[Image attached]
Describe the main objects in this picture.
```

The text provides the instruction; the image provides additional input.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    P["Prompt"] --> T["Text-only prompt"]
    P --> MM["Multimodal prompt"]
    MM --> I["Text + image"]
    MM --> A["Text + audio"]
    MM --> V["Text + video / frames"]
```

The video focuses on **text-based prompts**, because that is the main subject of the lesson. Multimodal input is introduced only to show that prompts are not restricted to plain text.

> **Important distinction:** a model must support the relevant modality. A text-only model cannot automatically understand an image merely because the application attaches one.

---

## 3. A correction from the previous video: temperature

The instructor begins by correcting the previous explanation of the `temperature` parameter.

Temperature is a **generation parameter**, not a prompt. It influences how the model selects its next token from the probability distribution it has produced.

A simplified intuition:

- Lower temperature makes the model favour higher-probability next tokens more strongly. Responses often become more predictable and less varied.
- Higher temperature makes lower-probability alternatives more likely to be selected. Responses can become more varied and surprising.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    T["Temperature"] --> L["Lower value"]
    T --> H["Higher value"]
    L --> LP["More concentrated token choices"]
    LP --> LO["Usually more predictable output"]
    H --> HP["More varied token choices"]
    HP --> HO["Usually more varied output"]
```

### Practical use

| Application behaviour | Typical temperature choice |
|---|---|
| Structured extraction or classification | Lower temperature |
| A predictable support response | Lower temperature |
| Brainstorming names or ideas | Higher temperature |
| Creative writing | Higher temperature |

### Accuracy note: temperature `0` is not a universal determinism guarantee

The instructor's demonstration shows that the same prompt with temperature set to `0` produced the same poem in repeated runs, while a higher setting produced more variation. That is a useful intuition, but it should not be treated as a guarantee for every model and provider.

- Temperature `0` usually makes generation more predictable, but backend execution can still introduce variation.
- Different providers and models support different temperature ranges and may interpret or restrict the parameter differently.
- A value such as `1.5` is not a universal recommendation. Always check the selected model's API documentation.
- The transcript's spoken number around `0.5` is transcribed inconsistently; do not rely on the apparent value `5` as a valid setting.

**Takeaway:** lower temperature is useful when consistency matters; higher temperature can be useful when diversity matters. It is a control over generation, not a way to make an application logically correct.

---

# Part 2 — Static and dynamic prompts

> **Sections 4–8.** The central idea of this video is that a real application should normally own the prompt structure and let the user provide controlled values, rather than asking every user to write the entire prompt from scratch.

## 4. The research-assistant example

Imagine building a research-assistant application. A user chooses a research paper and asks the application to summarise it.

At a high level, the application has to:

1. Collect input from the user.
2. Prepare the prompt that will be sent to the model.
3. Invoke the model.
4. Display the model's response.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    U["User opens research tool"] --> UI["Application UI"]
    UI --> IN["Collect user input"]
    IN --> PROMPT["Construct prompt"]
    PROMPT --> MODEL["Invoke model"]
    MODEL --> OUT["Receive response"]
    OUT --> DISPLAY["Display summary"]
```

The instructor uses Streamlit to demonstrate the user interface. The exact UI framework is not the important concept here; the important part is how the application turns user input into a model prompt.

### A minimal Streamlit UI shape

The first UI asks the user to type a complete prompt into one text box.

```python
import streamlit as st

st.header("Research Tool")

# Stores the complete prompt typed by the user.
user_prompt = st.text_input("Enter your prompt")

# True when the user clicks the button.
submitted = st.button("Summarise")

if submitted:
    # Send the user-provided prompt directly to the model.
    response = model.invoke(user_prompt)

    # Display the response in the Streamlit page.
    st.write(response.content)
```

The model setup and API-key loading are assumed to have been configured separately. A typical project may load an API key from an environment variable rather than placing it directly in source code.

---

## 5. Static prompts

In the terminology used in this lecture, a **static prompt** is a complete prompt supplied directly by the user and passed to the model as-is.

Example:

```text
Summarise the Attention Is All You Need paper in a simple way.
```

The application does not control the structure of the instruction. It simply forwards the text entered by the user.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart LR
    U["User types complete prompt"] --> APP["Application receives string"]
    APP --> M["model.invoke(user_prompt)"]
    M --> R["Response"]
```

The user can change the entire prompt for every request:

```text
Summarise Attention Is All You Need in simple language.
```

or:

```text
Summarise Word2Vec in five lines.
```

This is easy to implement and is perfectly valid for an application whose purpose is to let users freely instruct the model. The problem appears when the product needs a **consistent experience** and the developer wants to control the model's behaviour.

---

## 6. Why static prompts are limiting in an application

The instructor identifies a few problems with asking every user to write the entire prompt.

### 6.1 Too much control is handed to the user

Users may phrase the same request in many different ways. Even small wording changes can influence the model's output.

For example, one user might ask for a simple explanation, while another asks for a mathematics-heavy explanation. A third might request code, even if the product is supposed to provide intuitive explanations.

### 6.2 The application cannot guarantee a consistent experience

Suppose the research assistant is designed to always produce summaries with:

- Relevant equations when the paper contains them.
- Simple explanations of mathematical concepts.
- Small code examples where applicable.
- Helpful analogies.
- A clear indication when the paper does not provide enough information.

When users write the entire prompt themselves, the application cannot reliably enforce those product-specific requirements.

### 6.3 Users can enter incorrect or ambiguous information

A user may mistype a paper title or provide an inaccurate instruction. The model may then misunderstand the request or produce an answer that is not grounded in the intended paper.

This does not mean that a static prompt always causes hallucinations. The broader point is that an application should validate important user inputs and control the instructions that define its product behaviour.

### 6.4 Better product design

The developer should usually own the stable instructions, while the user supplies only the values that genuinely need to vary.

For example:

| Information | Who should control it? | Why? |
|---|---|---|
| Required summary structure | Developer | It defines the product's standard output |
| Whether to include equations | Developer or a controlled option | It is part of the product's behaviour |
| Research paper | User | It changes from request to request |
| Explanation style | User selects from allowed choices | It is a preference the product can safely expose |
| Summary length | User selects from allowed choices | It varies, but can be constrained |

---

## 7. Dynamic prompts and the template approach

A **dynamic prompt** uses a predefined prompt template containing placeholders. The application fills those placeholders with values collected at runtime.

Instead of asking for the entire prompt, the research assistant asks for three values:

1. Which paper should be summarised?
2. What explanation style is required?
3. What length should the summary have?

The interface can provide controlled choices:

| Input | Example options |
|---|---|
| Paper | Attention Is All You Need, Word2Vec, etc. |
| Explanation style | Simple and intuitive, mathematics-heavy, code-oriented |
| Summary length | Short, medium, long |

The application owns the reusable instructions; only the selected values change.

### The template

The instructor's example has this general structure:

```text
Please summarise the research paper titled {paper_input}.

Use the following explanation style: {style_input}.
Use the following explanation length: {length_input}.

Requirements:
- Include relevant mathematical equations if they are present in the paper.
- Explain mathematical concepts using simple, intuitive explanations.
- Include code snippets where useful and applicable.
- Add relatable analogies where they help understanding.
- If information is not available in the paper, say that insufficient information is available instead of inventing it.
- Keep the summary clear, accurate, and aligned with the selected style and length.
```

The three values inside `{...}` are placeholders. They are not filled until the application has received the user's selections.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    UI["User interface"] --> P["paper_input"]
    UI --> S["style_input"]
    UI --> L["length_input"]
    P --> T["Prompt template"]
    S --> T
    L --> T
    T --> F["Formatted prompt"]
    F --> M["Language model"]
    M --> R["Summary"]
```

### Why this is dynamic

The template itself stays the same, but its values change at runtime.

For example:

```python
# The same prompt structure can be reused with different values.
inputs = {
    "paper_input": "Attention Is All You Need",
    "style_input": "code-oriented",
    "length_input": "medium",
}
```

A different user can provide another set of values without changing the template.

> **The key distinction:** the developer designs the prompt structure once; the application fills the placeholders for each request.

### Example UI with controlled selections

The instructor replaces the free-text prompt box with three dropdowns. Assuming `prompt_template` and `model` have already been configured, a simplified Streamlit version is:

```python
import streamlit as st

# Let the user select from supported paper choices.
paper_input = st.selectbox(
    "Choose a research paper",
    ["Attention Is All You Need", "Word2Vec"],
)

# Let the user select an allowed explanation style.
style_input = st.selectbox(
    "Choose explanation style",
    ["simple and intuitive", "mathematics-heavy", "code-oriented"],
)

# Let the user select an allowed summary length.
length_input = st.selectbox(
    "Choose summary length",
    ["short", "medium", "long"],
)

# True when the user requests the summary.
submitted = st.button("Summarise")

if submitted:
    # Compose the prompt and model into one reusable Runnable pipeline.
    chain = prompt_template | model

    # Fill the reusable prompt with the three UI selections.
    response = chain.invoke(
        {
            "paper_input": paper_input,
            "style_input": style_input,
            "length_input": length_input,
        }
    )

    # Display the generated summary in the application.
    st.write(response.content)
```

The dropdowns reduce accidental input variations, but they do not replace validation or source-grounding. For example, the application must still ensure that the selected paper is actually available to summarise.

---

## 8. Building a dynamic prompt with `PromptTemplate`

LangChain provides `PromptTemplate` for creating reusable text prompt templates.

### 8.1 Import the class

```python
from langchain_core.prompts import PromptTemplate
```

The class belongs to `langchain-core`, which contains LangChain's core abstractions.

### 8.2 Create the template

```python
from langchain_core.prompts import PromptTemplate

# A reusable template with three runtime placeholders.
prompt_template = PromptTemplate.from_template(
    """
    Please summarise the research paper titled {paper_input}.

    Explanation style: {style_input}
    Explanation length: {length_input}

    Include relevant equations when present, explain difficult concepts simply,
    add code examples or analogies when useful, and do not invent missing details.
    """
)
```

`PromptTemplate.from_template(...)` creates a template from a string. With the default f-string-style syntax, variables are written inside curly braces.

### 8.3 Fill the placeholders

```python
# Runtime values collected from the UI.
user_inputs = {
    "paper_input": "Attention Is All You Need",
    "style_input": "code-oriented",
    "length_input": "medium",
}

# Produces a prompt value with all placeholders filled.
formatted_prompt = prompt_template.invoke(user_inputs)
```

The keys in the dictionary must match the placeholder names in the template.

### 8.4 Send the formatted prompt to the model

```python
# The model receives the completed prompt and generates a response.
response = model.invoke(formatted_prompt)

# Chat-model responses are AIMessage objects; content contains the answer text.
print(response.content)
```

The complete flow is:

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
sequenceDiagram
    participant UI as Streamlit UI
    participant PT as PromptTemplate
    participant M as Chat model
    UI->>PT: invoke({paper, style, length})
    Note over PT: Replace the named placeholders
    PT-->>UI: Formatted PromptValue
    UI->>M: invoke(formatted prompt)
    M-->>UI: AIMessage
    UI->>UI: Display response.content
```

### 8.5 A compact version using `format()`

A prompt template can also be formatted into a plain string directly:

```python
# Returns the completed prompt as a normal Python string.
formatted_text = prompt_template.format(
    paper_input="Attention Is All You Need",
    style_input="simple and intuitive",
    length_input="short",
)

# Send the resulting string to the model.
response = model.invoke(formatted_text)
```

The practical distinction is:

| Method | Result |
|---|---|
| `prompt_template.format(...)` | A formatted Python string |
| `prompt_template.invoke({...})` | A LangChain `PromptValue` object |

Both can be useful. `invoke()` is especially convenient when composing LangChain Runnables.

---

# Part 3 — PromptTemplate in practice

## 9. Why not use Python f-strings?

This is a very reasonable question.

Python f-strings can perform the same basic placeholder substitution:

```python
paper = "Attention Is All You Need"
style = "simple and intuitive"
length = "short"

# A normal Python f-string can produce the same final text.
plain_prompt = f"Summarise {paper} in a {style} style. Keep it {length}."
```

So why introduce `PromptTemplate`?

The lecture gives three main reasons.

### Reason 1: template and input validation

A template has named input variables. LangChain can check whether the template's expected variables and the supplied variable definitions are consistent.

For example, this template expects three variables:

```python
# The template contains paper_input, style_input and length_input.
prompt_template = PromptTemplate.from_template(
    "Summarise {paper_input} in a {style_input} style. Keep it {length_input}."
)
```

The application should provide values for all required variables when formatting or invoking it:

```python
# All three required variables are supplied.
formatted_prompt = prompt_template.invoke(
    {
        "paper_input": "Word2Vec",
        "style_input": "simple",
        "length_input": "short",
    }
)
```

If a required placeholder is missing, prompt formatting/invocation raises an error rather than silently producing a completed prompt with a missing value.

**Accuracy detail:** `validate_template=True` is an explicit validation option, and the current reference lists its default as `False`. LangChain also infers the template's input-variable names and checks that required values are available when the template is used. These are related but distinct checks; do not assume every possible validation is enabled by default.

### Reason 2: templates can be reused and managed separately

A long prompt is application configuration. Keeping it embedded in the middle of UI or business-logic code makes that code harder to read and maintain.

A better structure is to separate prompt construction from the code that handles the request.

```text
research_assistant/
├── app.py                 # UI and request handling
├── prompts.py             # Prompt template definitions
└── model.py               # Model configuration
```

The prompt can then be imported and reused by multiple parts of the application.

The video demonstrates serialising a prompt to a JSON file and loading it later. That is a useful example of separation and reuse, but see [Version and accuracy notes](#25-version-and-accuracy-notes): the older `save()` / `load_prompt()` workflow is deprecated in current LangChain reference documentation.

### Reason 3: prompt templates integrate with LangChain's Runnable ecosystem

A `PromptTemplate` is not merely a Python string formatter. It is a LangChain Runnable, which means it can be composed with other Runnables such as a model.

This allows a prompt and a model to become one pipeline.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart LR
    I["Input dictionary"] --> P["PromptTemplate"]
    P --> M["Chat model"]
    M --> O["AIMessage response"]
```

A plain f-string gives you a string. It does not itself provide the LangChain Runnable interface or the integration features of a prompt template.

---

## 10. Template validation and input variables

A prompt template's placeholders define the values the application must provide.

### 10.1 Input variables

For this template:

```python
# This template contains two placeholders.
prompt = PromptTemplate.from_template(
    "Explain {topic} for a {audience} audience."
)
```

The input-variable names are:

```python
["topic", "audience"]
```

In normal use, LangChain can infer these names from the template. You do not need to manually repeat the list for every template.

### 10.2 Explicit validation

You can request template validation explicitly:

```python
from langchain_core.prompts import PromptTemplate

# Ask LangChain to validate consistency between the template and declared variables.
prompt = PromptTemplate(
    template="Explain {topic} for a {audience} audience.",
    input_variables=["topic", "audience"],
    validate_template=True,
)
```

This is helpful when defining templates from configuration or when you want to catch template-definition mistakes early.

### 10.3 Missing values

```python
# This invocation is missing the required audience variable.
prompt.invoke({"topic": "embeddings"})
```

The template cannot fill every placeholder, so invocation fails with a missing-input error.

### 10.4 Keep names consistent

If the template contains `{paper_input}`, the input dictionary must use the same key:

```python
# Correct: the key matches the placeholder name.
{"paper_input": "Word2Vec"}
```

A key called `paper` is not the same as `paper_input`.

---

## 11. Saving and reusing prompt templates

The instructor demonstrates the following older workflow:

1. Define a `PromptTemplate` in a separate Python file.
2. Save it to a JSON file using `template.save(...)`.
3. Load it with `load_prompt(...)` from another part of the application.
4. Reuse the loaded prompt without copying the long prompt text into the UI file.

Conceptually:

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart LR
    DEF["Define prompt template"] --> SAVE["Serialize / save"]
    SAVE --> FILE["Prompt configuration file"]
    FILE --> LOAD["Load in application"]
    LOAD --> USE["Format and invoke"]
```

### What the example is teaching

The important design idea is **separation of concerns**:

- UI code should handle user interaction.
- Model code should handle model configuration.
- Prompt definitions should hold the reusable instructions.

That makes prompts easier to review, edit, test, and share across application components.

### Current API note

The current LangChain reference marks the old prompt `save()` method as deprecated and recommends serialisation helpers such as `dumpd` / `dumps` and `load` / `loads` from `langchain_core.load` instead. The precise APIs can evolve, so check the installed version before copying an older tutorial's loading code.

A current-style serialisation sketch is:

```python
from langchain_core.load import dumps, loads

# Convert a serialisable prompt object into a serialised string.
serialized_prompt = dumps(prompt_template)

# Reconstruct the prompt object from the serialised representation.
restored_prompt = loads(serialized_prompt)
```

> **Security warning:** only deserialize trusted LangChain payloads. A serialized object can contain configuration such as a model name, endpoint URL, or headers. LangChain's current loading documentation explicitly warns against using `load()` / `loads()` on untrusted input.

For many application projects, keeping prompt definitions in version-controlled Python modules or configuration files is also a straightforward choice. The right storage approach depends on whether prompts need to be edited independently, versioned, or managed by a prompt-management platform.

---

## 12. Composing a prompt and model into a chain

Before composition, the application performs two separate steps:

1. Format the template using the input values.
2. Send the formatted prompt to the model.

```python
# Step 1: Format the prompt with runtime values.
formatted_prompt = prompt_template.invoke(
    {
        "paper_input": "Attention Is All You Need",
        "style_input": "simple and intuitive",
        "length_input": "medium",
    }
)

# Step 2: Send the formatted prompt to the model.
response = model.invoke(formatted_prompt)
```

LangChain lets us compose these steps using the pipe operator (`|`). This is commonly called **LCEL — LangChain Expression Language**.

```python
# Compose prompt formatting and model invocation into a single Runnable pipeline.
chain = prompt_template | model

# One invocation now performs both steps.
response = chain.invoke(
    {
        "paper_input": "Attention Is All You Need",
        "style_input": "simple and intuitive",
        "length_input": "medium",
    }
)

# The chat model returns an AIMessage; content contains the generated text.
print(response.content)
```

### What happens inside the chain?

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
sequenceDiagram
    participant App as Application
    participant P as PromptTemplate
    participant M as Chat model
    App->>P: invoke(input dictionary)
    P->>P: Fill placeholders
    P-->>M: Formatted PromptValue
    M->>M: Generate response
    M-->>App: AIMessage
```

The application calls `chain.invoke(...)` once. The chain passes the input through the prompt template first and then passes the formatted prompt to the model.

### Optional: extract only the response text

A chat model returns a message object, which contains more than just text. When the next step needs a plain string, an output parser can extract it:

```python
from langchain_core.output_parsers import StrOutputParser

# Add a parser that converts the AIMessage into its text content.
text_chain = prompt_template | model | StrOutputParser()

# This invocation returns a string rather than an AIMessage.
answer_text = text_chain.invoke(
    {
        "paper_input": "Attention Is All You Need",
        "style_input": "simple and intuitive",
        "length_input": "short",
    }
)
```

This parser is an additional modern LangChain pattern; the instructor's main point in the video is the composition of a prompt template and a model.

---

# Part 4 — Messages and conversation history

> **Sections 13–17.** A chatbot needs more than a single prompt. It needs to send the model the right sequence of messages, with roles that identify who said what.

## 13. A first console chatbot

The instructor next builds a simple chatbot that runs in the terminal rather than using a web UI.

The basic loop is:

1. Ask the user for input.
2. Check whether the user wants to exit.
3. Send the input to the model.
4. Print the model's answer.
5. Repeat.

A simplified implementation:

```python
# Keep asking for input until the user enters "exit".
while True:
    # Store the current message typed by the user.
    user_input = input("You: ")

    # Stop the chatbot when the user enters the exit command.
    if user_input.strip().lower() == "exit":
        break

    # Send this one message to the model.
    response = model.invoke(user_input)

    # Display the generated answer.
    print("AI:", response.content)
```

This is a basic request-response loop. It works for independent questions.

### Example interaction

```text
You: Hi
AI: Hello! How can I help you today?

You: What is the capital of India?
AI: The capital of India is New Delhi.

You: exit
```

### The limitation

Each call sends only the latest user message. The model does not automatically receive the messages from earlier turns.

That becomes a problem when the user's next question depends on something discussed earlier.

---

## 14. Why the chatbot loses context

Consider this conversation:

```text
User: Tell me which number is greater: 2 or 0.
AI: 2 is greater than 0.

User: Now multiply the bigger number by 10.
```

The latest user message refers to **the bigger number**. Without the earlier exchange, that phrase is ambiguous.

If the application sends only:

```text
Now multiply the bigger number by 10.
```

the model has no reliable way to know that the intended number is `2`.

### Why did this happen?

The application is not maintaining or sending the previous conversation. Each model invocation receives only the current input.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    U1["Turn 1: Which is greater, 2 or 0?"] --> M1["Model answers: 2"]
    U2["Turn 2: Multiply the bigger number by 10"] --> M2["Model receives only Turn 2"]
    M2 --> X["Missing context: what is 'the bigger number'?"]
```

### The solution: maintain chat history

The application should store the messages exchanged so far and send the relevant history with the next request.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    U["New user message"] --> H["Append to chat history"]
    H --> M["Send full message history to model"]
    M --> A["Receive AI response"]
    A --> H2["Append AI response to history"]
    H2 --> NEXT["Ready for next turn"]
```

This creates a multi-turn conversation from the application's point of view.

> **Important:** chat models are not automatically remembering the previous request just because the same model object is reused. The application must provide the conversation context, unless it is deliberately using a provider feature that manages state on its behalf.

---

## 15. Maintaining chat history

A simple in-memory history can be represented as a Python list.

The instructor first demonstrates the concept by collecting messages in a list and sending that list to the model.

The instructor first builds the history as a simple list of strings to introduce the idea of retaining earlier turns:

```python
# Conceptual example of the text being collected across turns.
chat_history = [
    "Which number is greater: 2 or 0?",
    "2 is greater than 0.",
    "Now multiply the bigger number by 10.",
]
```

This list shows that earlier text can be collected, but it is **not the recommended input representation for a current chat model**. A chat model should receive supported message-like values, and the role of each message must be preserved. The next section introduces the message classes used for that purpose.

### Why a plain list of strings is not enough

Suppose the history looks like this:

```python
chat_history = [
    "Hi",
    "Hello! How can I help you?",
    "What is the capital of India?",
    "New Delhi is the capital of India.",
]
```

Looking at the strings alone, the role of each message is not explicitly represented. A model or application should not have to guess whether a message came from the user or the assistant.

The application needs a structured representation that records both:

- The message content.
- The speaker or role associated with that content.

---

## 16. The three message types covered in the lecture

LangChain represents chat conversations using message objects. The lecture focuses on three fundamental roles.

### 16.1 `SystemMessage`

A system message provides high-level instructions or behavioural guidance to the model.

Example:

```text
You are a helpful assistant. Answer patiently and explain concepts clearly.
```

It is usually placed at the beginning of the conversation.

### 16.2 `HumanMessage`

A human message represents input from the user.

Example:

```text
What is the capital of India?
```

### 16.3 `AIMessage`

An AI message represents a response from the assistant/model.

Example:

```text
The capital of India is New Delhi.
```

### Comparison

| Message class | Represents | Typical source |
|---|---|---|
| `SystemMessage` | Instructions that guide model behaviour | Application/developer |
| `HumanMessage` | User input | User |
| `AIMessage` | Assistant response | Model |

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    C["Chat conversation"] --> S["SystemMessage"]
    C --> H["HumanMessage"]
    C --> A["AIMessage"]
    S --> SI["Behaviour / rules"]
    H --> HI["User's request"]
    A --> AI["Assistant's response"]
```

### Creating and sending messages

```python
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

# Build the initial conversation with a system instruction and user question.
messages = [
    SystemMessage(content="You are a helpful assistant."),
    HumanMessage(content="Tell me about LangChain."),
]

# Send the message sequence to the chat model.
response = model.invoke(messages)

# The chat model response is already an AIMessage.
messages.append(response)

# Inspect the conversation with the role of each message preserved.
for message in messages:
    print(type(message).__name__, message.content)
```

### A useful detail: the model already returns an `AIMessage`

In the lecture's demonstration, the response content is wrapped into a new `AIMessage`. In normal current LangChain chat-model usage, the result of `model.invoke(...)` is already an `AIMessage` (or a compatible message object). You can append the returned message directly:

```python
# response is already an AIMessage from a chat model.
messages.append(response)
```

Avoid wrapping it again unless you have a specific reason to construct a different message.

### What about other message types?

The lesson focuses on system, human, and AI messages because they are enough to demonstrate a normal user-assistant conversation. Modern LangChain also supports other message types, notably `ToolMessage`, which is used to represent the result of a tool call. Tool-calling workflows therefore involve more than these three roles.

---

## 17. How `invoke()` accepts a single prompt or a message list

The instructor recaps two common ways of calling a chat model.

### Option A: one standalone prompt

Use a single input when the task is independent and does not rely on earlier turns.

```python
# A standalone question with no earlier conversation context.
response = model.invoke("Explain embeddings in simple terms.")
```

Typical examples:

- Summarising a document.
- Translating a sentence.
- Asking one self-contained question.
- Extracting information from one provided piece of text.

### Option B: a list of messages

Use a message list when the model needs role information or previous conversation context.

```python
messages = [
    SystemMessage(content="You are a helpful maths tutor."),
    HumanMessage(content="Which number is greater: 2 or 0?"),
    AIMessage(content="2 is greater than 0."),
    HumanMessage(content="Now multiply the bigger number by 10."),
]

# The model receives the complete structured conversation.
response = model.invoke(messages)
```

### Side-by-side comparison

| | Single prompt | List of messages |
|---|---|---|
| Input shape | One prompt/string | Sequence of role-labelled messages |
| Typical use | Independent request | Multi-turn conversation or role-specific instructions |
| Role information | Not explicitly represented in the string | Explicitly represented by message types/roles |
| History | Must be included manually in the prompt if needed | Can be included as earlier messages |

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    INV["Chat model invoke()"] --> ONE["Single prompt"]
    INV --> LIST["List of messages"]
    ONE --> ST["Standalone request"]
    LIST --> MT["Conversation / role-aware input"]
```

---

# Part 5 — Chat prompt templates and history placeholders

> **Sections 18–21.** `PromptTemplate` creates a dynamic text prompt. `ChatPromptTemplate` creates a dynamic sequence of role-labelled messages. `MessagesPlaceholder` inserts a variable-length sequence of messages, such as previously stored chat history.

## 18. Static messages vs dynamic messages

The lecture now extends the static/dynamic prompt idea to a list of chat messages.

A message list can contain:

- Static messages whose content is already known.
- Dynamic messages whose content includes placeholders filled at runtime.

Example of a static message list:

```python
messages = [
    SystemMessage(content="You are a helpful assistant."),
    HumanMessage(content="Explain cricket."),
]
```

The message content is fixed in the source code.

A dynamic message list might instead need:

- A system message whose domain changes.
- A human message whose topic changes.

For example:

```text
System: You are a helpful {domain} expert.
Human: Explain in simple terms what {topic} is.
```

The roles are part of the template, and the content values are filled at runtime.

---

## 19. `ChatPromptTemplate`

`ChatPromptTemplate` is used to create a reusable template for a sequence of chat messages.

It is the chat-message equivalent of `PromptTemplate`.

### 19.1 Import

```python
from langchain_core.prompts import ChatPromptTemplate
```

### 19.2 Build a dynamic chat template

The current, clear shorthand is a list of `(role, template)` tuples:

```python
from langchain_core.prompts import ChatPromptTemplate

# Define a system message and a human message with runtime placeholders.
chat_template = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful {domain} expert."),
        ("human", "Explain in simple terms what {topic} is."),
    ]
)
```

The placeholders are:

- `{domain}` in the system message.
- `{topic}` in the human message.

### 19.3 Fill the placeholders

```python
# Provide runtime values for both message templates.
chat_prompt_value = chat_template.invoke(
    {
        "domain": "cricket",
        "topic": "the second innings",
    }
)
```

The resulting messages are conceptually:

```text
SystemMessage: You are a helpful cricket expert.
HumanMessage: Explain in simple terms what the second innings is.
```

The output of `ChatPromptTemplate.invoke(...)` is a `ChatPromptValue` containing the formatted message sequence.

### 19.4 Send it to a model

```python
# The model receives the formatted sequence of messages.
response = model.invoke(chat_prompt_value)

# Display the text response.
print(response.content)
```

Or compose the chat prompt and model into a single Runnable pipeline:

```python
# Compose the dynamic chat prompt and chat model.
chat_chain = chat_template | model

# Fill the template and invoke the model with one call.
response = chat_chain.invoke(
    {
        "domain": "cricket",
        "topic": "the second innings",
    }
)
```

### 19.5 Why did the instructor's first version not fill the placeholders?

The video first constructs message objects such as `SystemMessage` and `HumanMessage`, placing strings containing `{domain}` and `{topic}` inside them. Those are already-created message instances, not message *templates*.

A concrete message object is treated as the message content it already contains. It is not automatically reinterpreted as a template string.

That is why this is not the right way to create interpolated messages:

```python
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate

# These are concrete messages, not role-specific message templates.
chat_template = ChatPromptTemplate(
    [
        SystemMessage(content="You are a helpful {domain} expert."),
        HumanMessage(content="Explain what {topic} is."),
    ]
)
```

The placeholders in these already-constructed messages are not formatted as intended.

Use tuple representations instead:

```python
# Each tuple identifies the role and a template string to be formatted.
chat_template = ChatPromptTemplate(
    [
        ("system", "You are a helpful {domain} expert."),
        ("human", "Explain what {topic} is."),
    ]
)
```

Or use `ChatPromptTemplate.from_messages(...)`, as shown above.

> **Clarification:** this is not simply a strange or unreliable LangChain behaviour. The two inputs represent different concepts: a `SystemMessage` is an already-formed message, while `("system", "...")` tells `ChatPromptTemplate` to build a system-message template.

### 19.6 `ChatPromptTemplate` vs `PromptTemplate`

| | `PromptTemplate` | `ChatPromptTemplate` |
|---|---|---|
| Main purpose | Build a dynamic text prompt | Build a dynamic sequence of chat messages |
| Template structure | One string | Multiple role-labelled messages |
| Input placeholders | Yes | Yes, across message templates |
| Output from `invoke()` | `StringPromptValue` | `ChatPromptValue` |
| Typical use | Standalone text task | Chat model with system/user/assistant message structure |

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    PT["PromptTemplate"] --> TXT["One formatted text prompt"]
    CPT["ChatPromptTemplate"] --> MSG["Formatted message sequence"]
    TXT --> LM["Model"]
    MSG --> CM["Chat model"]
```

### 19.7 `from_messages()` and tuple shorthand

You may see both of these forms in LangChain code:

```python
# Explicit factory method.
chat_template = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant."),
        ("human", "{question}"),
    ]
)
```

```python
# Direct constructor with the same message representations.
chat_template = ChatPromptTemplate(
    [
        ("system", "You are a helpful assistant."),
        ("human", "{question}"),
    ]
)
```

Both are supported by current reference documentation. The factory method often makes the intent especially clear.

---

## 20. `MessagesPlaceholder`

A chat prompt template can contain a variable number of messages. This is especially useful for inserting conversation history.

A **`MessagesPlaceholder`** marks a position in a chat prompt where a list of messages should be inserted at runtime.

It does not contain the old messages itself. It defines where the application should pass those messages.

### 20.1 Why is it needed?

Imagine a customer-support chatbot.

On the first day, the customer says:

```text
Human: I want to request a refund for order 12345.
AI: Your refund request has been initiated. It will be processed within 3–5 business days.
```

The application stores this exchange.

The next day, the customer returns and asks:

```text
Human: Where is my refund?
```

The new question is difficult to answer correctly without the earlier context. The application must retrieve the previous messages and include them in the new model request.

### 20.2 Where should the history go?

A useful prompt structure is:

1. A stable system instruction.
2. A placeholder for previous conversation messages.
3. The current user question.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    S["System message\nYou are a helpful support agent"] --> H["MessagesPlaceholder\nchat_history"]
    H --> Q["Current human message\n{query}"]
    Q --> M["Chat model"]
    M --> R["Response"]
```

The placeholder makes the prompt reusable even though the number of previous messages can change from one request to another.

### 20.3 Import and construct the template

```python
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# Define a chat prompt with a slot for the prior conversation.
chat_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful customer-support agent."),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{query}"),
    ]
)
```

`MessagesPlaceholder(variable_name="chat_history")` tells LangChain to insert the list passed under the `chat_history` key.

### 20.4 Load and pass the previous messages

For the example, assume the application retrieved the previous messages from its storage layer:

```python
# Represents the conversation history retrieved for this customer.
chat_history = [
    ("human", "I want to request a refund for order 12345."),
    ("ai", "Your refund request has been initiated. It will be processed within 3–5 business days."),
]

# The current question is separate from the earlier messages.
current_query = "Where is my refund?"

# Insert the old history and the new question into the prompt template.
prompt_value = chat_prompt.invoke(
    {
        "chat_history": chat_history,
        "query": current_query,
    }
)
```

The final message sequence is conceptually:

```text
SystemMessage: You are a helpful customer-support agent.
HumanMessage: I want to request a refund for order 12345.
AIMessage: Your refund request has been initiated. It will be processed within 3–5 business days.
HumanMessage: Where is my refund?
```

Now the latest user message is accompanied by the relevant earlier context.

### 20.5 What if there is no history yet?

By default, `MessagesPlaceholder` is required. If the named variable is not passed, formatting raises an error.

You can make it optional:

```python
# The history key can be omitted; LangChain then inserts an empty message list.
chat_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful customer-support agent."),
        MessagesPlaceholder(variable_name="chat_history", optional=True),
        ("human", "{query}"),
    ]
)
```

### 20.6 Limiting how many messages are inserted

Current LangChain versions also support an `n_messages` option on `MessagesPlaceholder`:

```python
# Insert only the most recent two messages from the supplied history.
history_slot = MessagesPlaceholder(
    variable_name="chat_history",
    n_messages=2,
)
```

This is a message-count limit, not a token-count limit. Two long messages can still use a lot of context. For production applications, consider token-aware history trimming as well.

### 20.7 Very important: it does not fetch or persist history

`MessagesPlaceholder` is only a **slot in the prompt template**.

It does not:

- Query a database.
- Save user or assistant messages.
- Identify which user's conversation should be loaded.
- Automatically remember earlier API requests.
- Summarise or trim an oversized conversation.

Your application is responsible for retrieving the correct messages, passing them under the expected variable name, and persisting new messages after the turn completes.

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    DB["Conversation database"] --> LOAD["Application retrieves history"]
    LOAD --> VALUES["Pass chat_history to prompt"]
    VALUES --> PLACE["MessagesPlaceholder inserts messages"]
    PLACE --> MODEL["Invoke chat model"]
    MODEL --> SAVE["Application stores new messages"]
    SAVE --> DB
```

---

## 21. Putting the pieces together: a refund-support prompt

This example combines the major concepts from the video:

- A fixed system instruction.
- A dynamic history placeholder.
- A dynamic current user question.
- A chat model.

```python
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# Create a reusable prompt structure for customer-support conversations.
refund_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful customer-support agent. Use the conversation history when answering."),
        MessagesPlaceholder(variable_name="chat_history", optional=True),
        ("human", "{query}"),
    ]
)

# Previous messages retrieved by the application for this conversation.
chat_history = [
    ("human", "I want to request a refund for order 12345."),
    ("ai", "Your refund request has been initiated. It will be processed within 3–5 business days."),
]

# The user's latest message in the current turn.
current_query = "Where is my refund?"

# Compose prompt formatting and model invocation into one Runnable pipeline.
refund_chain = refund_prompt | model

# Build the message sequence and ask the model for the next response.
response = refund_chain.invoke(
    {
        "chat_history": chat_history,
        "query": current_query,
    }
)

# Display the assistant's response text.
print(response.content)
```

### End-to-end request flow

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
sequenceDiagram
    participant User
    participant App as Backend application
    participant DB as Conversation database
    participant Prompt as ChatPromptTemplate
    participant Model as Chat model

    User->>App: "Where is my refund?"
    App->>DB: Fetch previous conversation messages
    DB-->>App: Human + AI messages
    App->>Prompt: invoke({chat_history, query})
    Note over Prompt: Add system instruction, history, current question
    Prompt-->>Model: Complete role-labelled message list
    Model-->>App: AIMessage response
    App->>DB: Persist current user message + AI response
    App-->>User: Display response
```

The application owns persistence. LangChain helps construct the model input from the history the application supplies.

---

# Part 6 — Reference and revision

## 22. The complete mental model

The full lesson can be condensed into this structure:

```mermaid
%%{init: {"themeVariables": {"fontFamily": "monospace"}}}%%
flowchart TD
    P["Prompts"] --> S["Single text prompt"]
    P --> C["Chat message sequence"]

    S --> STATIC["Static: pass a complete string"]
    S --> DYNAMIC["Dynamic: PromptTemplate"]
    DYNAMIC --> PF["Fill placeholders at runtime"]

    C --> ROLES["System / Human / AI messages"]
    C --> CPT["Dynamic messages: ChatPromptTemplate"]
    CPT --> MP["MessagesPlaceholder"]
    MP --> HIST["Insert variable-length chat history"]

    PF --> MODEL["Chat model"]
    ROLES --> MODEL
    HIST --> MODEL
```

### The important relationships

| Concept | What it solves |
|---|---|
| Prompt | Defines the input instructions/context for the model |
| Static prompt | Sends one complete prompt as provided |
| Dynamic prompt | Reuses a fixed prompt structure with runtime values |
| `PromptTemplate` | Formats a single text prompt using named variables |
| `ChatPromptTemplate` | Formats a sequence of role-labelled messages |
| `SystemMessage` | Provides application-level behavioural instructions |
| `HumanMessage` | Represents the user's message |
| `AIMessage` | Represents the assistant's response |
| `MessagesPlaceholder` | Inserts a list of existing messages into a chat template |
| Chat history | Preserves relevant earlier turns for future requests |

---

## 23. What to remember for implementation

### 23.1 Keep stable instructions under application control

If your application has a defined purpose, do not rely on every user to write the perfect prompt. Define the stable instructions in your code or prompt configuration and allow users to control only the appropriate inputs.

### 23.2 Use the simplest prompt structure that matches the task

- One independent request: a plain string may be enough.
- Reusable text instructions with changing values: `PromptTemplate`.
- Role-based conversation with dynamic message content: `ChatPromptTemplate`.
- Variable-length conversation history: `MessagesPlaceholder` inside a `ChatPromptTemplate`.

### 23.3 Store message roles, not only message text

A real chatbot should preserve whether each message came from the user, assistant, system, or a tool. Do not store a conversation as an unlabelled list of strings and expect the model to infer the roles.

### 23.4 Keep persistence outside the prompt template

In a backend application, a typical flow is:

1. Identify the conversation.
2. Load the relevant messages from storage.
3. Apply history limits or summarisation if necessary.
4. Pass the resulting messages to `MessagesPlaceholder`.
5. Invoke the model.
6. Persist the new user and assistant messages.

### 23.5 A prompt template does not guarantee a correct answer

Templates help standardise instructions and inputs. They do not guarantee that the model will follow every instruction, that the source data is correct, or that the model will never hallucinate. Use input validation, grounding, output validation, and tests where required.

---

## 24. Common mistakes and debugging checklist

| Mistake | Why it causes trouble | Better approach |
|---|---|---|
| Forgetting to pass a required placeholder | The template cannot be formatted | Check the template's input-variable names and supply each required value |
| Using the wrong dictionary key | The key does not match the placeholder | Keep names identical, e.g. `{paper_input}` → `"paper_input"` |
| Putting `{topic}` inside a concrete `HumanMessage` and expecting interpolation | A concrete message is not a message template | Use `("human", "{topic}")` in `ChatPromptTemplate` |
| Sending only the latest user turn in a chatbot | Earlier context is missing | Send the relevant role-labelled chat history too |
| Storing chat messages as plain strings | The speaker/role is lost | Store role and content for every message |
| Assuming `MessagesPlaceholder` loads history | It only inserts messages passed to it | Retrieve history in the application, then pass it to the template |
| Assuming the model object remembers previous calls | A normal model invocation is based on the current input | Resend prior messages or use an explicitly stateful provider feature |
| Sending unlimited conversation history | Token usage and latency can grow; context limits may be reached | Trim, summarise, or retrieve relevant history |
| Assuming temperature `0` guarantees identical output | Provider/backend execution may still vary | Treat it as a predictability control, not an absolute guarantee |
| Copying old prompt save/load snippets into a new project | Some serialization helpers are now deprecated | Check the installed LangChain version and use current serialization APIs |

### Quick debugging checklist

- [ ] Do the placeholder names in the template match the input dictionary keys?
- [ ] Are all required variables provided?
- [ ] Am I using a prompt template or a concrete message object?
- [ ] Does the chat prompt preserve the correct message roles and order?
- [ ] Did I include the earlier conversation messages needed to understand the current question?
- [ ] Did my application retrieve history for the correct conversation?
- [ ] Is the history within the model's context limit?
- [ ] Am I using APIs supported by my installed LangChain version?

---

## 25. Version and accuracy notes

The lecture demonstrates concepts using the LangChain API available when the video was recorded. The fundamentals remain useful, but some implementation details deserve an update before using them in a current project.

### 25.1 Current import locations

For current LangChain Core-style code, these imports are appropriate:

```python
from langchain_core.prompts import (
    PromptTemplate,
    ChatPromptTemplate,
    MessagesPlaceholder,
)

from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage,
)
```

Provider-specific model classes are installed through their integration packages. For example, `ChatOpenAI` comes from `langchain-openai`:

```python
from langchain_openai import ChatOpenAI
```

### 25.2 `PromptTemplate` validation

The lecture describes validation as a benefit of prompt templates. That is directionally right, but the current API's `validate_template` option defaults to `False`. Required variables are still inferred and checked when the prompt is used; explicit template-consistency validation can be requested with `validate_template=True`.

### 25.3 `ChatPromptTemplate` tuple syntax

The official reference supports role/template tuples such as:

```python
("system", "You are a helpful {domain} expert.")
("human", "Explain {topic}.")
```

This is the clearest way to create dynamic messages. Concrete `SystemMessage` / `HumanMessage` objects are useful for already-formed messages, but should not be confused with message templates.

### 25.4 Prompt serialization

The lecture shows `.save()` and `load_prompt()`. The current reference marks the `save()` workflow as deprecated and points to `dumpd` / `dumps` and `load` / `loads` from `langchain_core.load` for serialization and deserialization. Check your installed version before using these APIs.

### 25.5 Chat history is application state

`MessagesPlaceholder` inserts a supplied list of messages. It does not make the conversation persistent. A production application must decide how to store, retrieve, order, and limit the messages.

### 25.6 Tool messages exist too

The lecture teaches three common message types: system, human, and AI. Modern LangChain also has `ToolMessage` and other message representations for tool calls and richer interactions. The three types are sufficient for the simple chatbot shown in this video, but not for every agent/tool-calling workflow.

### 25.7 Long history needs management

Passing the entire conversation on every turn is simple, but history grows. LangChain provides utilities such as `trim_messages` to trim a message list to a token or message budget. A real application may combine recent-message retention with summarisation or retrieval.

---

## 26. Cheat sheet

| Need | Use | Example |
|---|---|---|
| Send one standalone request | `model.invoke()` with a string | `model.invoke("Explain RAG")` |
| Reuse a text prompt with changing values | `PromptTemplate` | `PromptTemplate.from_template("Explain {topic}")` |
| Format prompt as text | `.format()` | `prompt.format(topic="RAG")` |
| Invoke a prompt template | `.invoke()` | `prompt.invoke({"topic": "RAG"})` |
| Create dynamic role-based messages | `ChatPromptTemplate` | `ChatPromptTemplate.from_messages([...])` |
| Represent a user message | `HumanMessage` | `HumanMessage(content="Hi")` |
| Represent an assistant response | `AIMessage` | Returned by a chat model |
| Represent system instructions | `SystemMessage` | `SystemMessage(content="Be concise")` |
| Insert chat history into a chat template | `MessagesPlaceholder` | `MessagesPlaceholder("chat_history")` |
| Compose prompt + model | Runnable pipe `\|` | `chain = prompt \| model` |
| Convert AI message into plain text | `StrOutputParser` | `prompt \| model \| StrOutputParser()` |

### One-line distinctions

- **Prompt:** what the model receives as input.
- **PromptTemplate:** a reusable template for one text prompt.
- **ChatPromptTemplate:** a reusable template for a list of role-labelled messages.
- **MessagesPlaceholder:** a slot where a list of messages is inserted.
- **Chat history:** data managed by the application and resent as context.

---

## 27. Self-quiz

Try answering these before looking at the explanations.

### Questions

1. What is a prompt in the context of a language model?
2. What is the difference between a text prompt and a multimodal prompt?
3. Why can asking every user to write the complete prompt create an inconsistent product experience?
4. What makes a prompt dynamic?
5. What are the three runtime variables in the research-assistant example?
6. Why might you use `PromptTemplate` instead of a Python f-string?
7. What does `PromptTemplate.invoke()` return?
8. What is the advantage of composing a prompt and model with the `|` operator?
9. Why does the first console chatbot fail to understand “multiply the bigger number”?
10. Why should chat history store a role as well as message content?
11. What is the difference between `SystemMessage`, `HumanMessage`, and `AIMessage`?
12. When should a chat model receive a list of messages instead of one standalone prompt?
13. What is the purpose of `ChatPromptTemplate`?
14. Why does a concrete `SystemMessage` not behave like a system-message template containing `{domain}`?
15. What does `MessagesPlaceholder` do?
16. Does `MessagesPlaceholder` retrieve previous messages from a database?
17. What happens if a required `MessagesPlaceholder` variable is omitted?
18. Why can sending the entire chat history on every turn become problematic?
19. Does temperature `0` guarantee identical output across every provider and every run?
20. What is the difference between a chat prompt template and chat history persistence?

### Answers and explanations

1. A prompt is the input instruction, question, or context supplied to a model to guide its response.
2. A text prompt uses text only. A multimodal prompt combines text with another supported modality such as an image, audio, or video.
3. Users can phrase instructions differently, omit important constraints, or request output that does not match the product's intended behaviour.
4. A dynamic prompt has a predefined structure with placeholders whose values are supplied at runtime.
5. Paper title, explanation style, and explanation length.
6. `PromptTemplate` provides a reusable LangChain object, variable handling, integration with Runnables, and template-related validation capabilities.
7. A `PromptValue` (for `PromptTemplate`, a `StringPromptValue`).
8. It turns multiple processing steps into one composable Runnable pipeline that can be invoked with one input.
9. Because only the latest user input is sent; the earlier numbers and the model's earlier answer are not included.
10. Without the role, it is unclear whether a message came from the user, assistant, system, or a tool.
11. System messages provide instructions, human messages represent user input, and AI messages represent assistant output.
12. When the request is part of a multi-turn conversation or requires role-aware instructions and earlier messages.
13. It creates a reusable sequence of message templates with roles such as system and human, and supports runtime placeholders.
14. A concrete message object is already formed. Use a role/template tuple or message-prompt-template representation for interpolation.
15. It inserts a list of message objects or message-like values at a specified location in the chat prompt.
16. No. The application must retrieve the messages and pass them to the placeholder variable.
17. By default, formatting fails because the placeholder expects that variable. Set `optional=True` if absence should mean an empty list.
18. It increases token usage and latency and may eventually exceed the model's context window.
19. No. It usually makes generation more predictable, but exact repeatability is not universally guaranteed.
20. The template defines where messages go in the model input. Persistence is the application's responsibility: storing and retrieving those messages.

---

## 28. Small practice tasks

### Task 1 — Build a reusable explanation prompt

Create a `PromptTemplate` that accepts:

- `topic`
- `audience`
- `length`

It should ask the model to explain the topic for the given audience and length.

### Task 2 — Add a second output style

Extend the research-assistant prompt with a `format_input` variable that allows the user to choose between:

- Bullet points.
- A short essay.
- A table.

Keep the core instructions controlled by the application.

### Task 3 — Build a role-aware console chatbot

Create a chatbot that:

1. Begins with a `SystemMessage`.
2. Adds every user turn as a `HumanMessage`.
3. Sends the full message list to the chat model.
4. Appends the returned `AIMessage`.
5. Stops when the user enters `exit`.

### Task 4 — Add `MessagesPlaceholder`

Create a `ChatPromptTemplate` with:

- A fixed system message.
- A `MessagesPlaceholder` named `history`.
- A dynamic human message containing `{question}`.

Invoke it with two earlier messages and a new question. Print the final message list and verify the order.

### Task 5 — Think like a backend engineer

Design the database records needed to persist a conversation. At minimum, each message should have:

- A conversation identifier.
- A role.
- Message content.
- A creation timestamp.

Then sketch the application flow for loading the history, building the prompt, invoking the model, and saving the new turn.

---

## 29. Official references

The following current LangChain reference pages were used to clarify API behaviour and version-sensitive details:

- [PromptTemplate — LangChain Reference](https://reference.langchain.com/python/langchain-core/prompts/prompt/PromptTemplate)
- [ChatPromptTemplate — LangChain Reference](https://reference.langchain.com/python/langchain-core/prompts/chat/ChatPromptTemplate)
- [MessagesPlaceholder — LangChain Reference](https://reference.langchain.com/python/langchain-core/prompts/chat/MessagesPlaceholder)
- [LangChain message types](https://reference.langchain.com/python/langchain-core/messages)
- [Prompt serialization: `save()` deprecation notice](https://reference.langchain.com/python/langchain-core/prompts/chat/ChatPromptTemplate/save)
- [LangChain serialization and deserialization](https://reference.langchain.com/python/langchain-core/load)
- [trim_messages — LangChain Reference](https://reference.langchain.com/python/langchain-core/messages/utils/trim_messages)

---

> **Final takeaway:** prompts are not just strings passed to a model. In a real LangChain application, you design reusable prompt structures, represent conversations with explicit message roles, and insert the relevant history at runtime. `PromptTemplate`, `ChatPromptTemplate`, and `MessagesPlaceholder` each solve a different part of that problem.
