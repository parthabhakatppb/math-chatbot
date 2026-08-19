# 🚀 MathsGPT: Interview Preparation Guide

This document provides a line-by-line explanation and a deep-dive "How & Why" for the **MathsGPT** project. Use this guide to prepare for technical interviews and clearly articulate your architectural decisions, problem-solving skills, and deep understanding of the stack (Python, Streamlit, LangChain, Groq).

---

## 1. Imports and Environment Setup

```python
import streamlit as st
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_classic.chains import LLMMathChain, LLMChain
from langchain_core.prompts import PromptTemplate
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_classic.agents import AgentType
from langchain_core.tools import Tool
from langchain_classic.agents import initialize_agent
from langchain_community.callbacks import StreamlitCallbackHandler
```

### 🧠 Interview "Why" & "How":
- **Why `dotenv` and `os`?** 
  - **Security Best Practice:** Hardcoding API keys in source code is a massive security risk. We use `dotenv` to load environment variables from a local `.env` file into `os.environ`. This ensures keys are kept out of version control (since `.env` is in `.gitignore`).
- **Why LangChain?** 
  - LangChain acts as an orchestration framework. Instead of writing raw API calls to Groq and manually parsing text, LangChain provides high-level abstractions (Chains, Agents, Tools) that make complex AI workflows modular and easy to build.
- **Why the specific LangChain modules (`langchain_core`, `langchain_community`, `langchain_classic`)?**
  - As of LangChain 0.2+, the monolithic package was split into smaller, more manageable packages. We use the updated import paths to future-proof the application and avoid deprecation warnings.

---

## 2. App Initialization & LLM Setup

```python
load_dotenv()
st.set_page_config(page_title="Text To MAth Problem Solver And Data Serach Assistant",page_icon="🧮")
st.title("Text To Math Problem Solver Uing Google Gemma 2")

groq_api_key=os.getenv("GROQ_API_KEY")
if not groq_api_key:
    st.info("Please add your GROQ_API_KEY to the .env file to continue")
    st.stop()

llm=ChatGroq(model="openai/gpt-oss-120b",groq_api_key=groq_api_key)
```

### 🧠 Interview "Why" & "How":
- **Why Streamlit (`st.set_page_config`, etc.)?**
  - Streamlit allows for the rapid prototyping of data and AI applications purely in Python. It handles the frontend React components dynamically, allowing developers to focus on backend logic.
- **How does `st.stop()` work?**
  - It cleanly halts the execution of the Streamlit script if the API key is missing, preventing crashes further down the file when the LLM tries to initialize.
- **Why Groq?**
  - Groq uses LPUs (Language Processing Units) instead of GPUs. This provides **blazing fast inference speeds** (hundreds of tokens per second), which is crucial for Agentic workflows where the LLM has to "think" multiple times before giving a final answer. Fast inference makes the UI feel highly responsive.

---

## 3. Defining the Tools (The Agent's "Hands")

### Tool 1: Wikipedia
```python
wikipedia_wrapper=WikipediaAPIWrapper()
wikipedia_tool=Tool(
    name="Wikipedia",
    func=wikipedia_wrapper.run,
    description="A tool for searching the Internet to find the vatious information on the topics mentioned"
)
```
- **Why?** LLMs have a knowledge cutoff. Providing a Wikipedia tool allows the Agent to fetch real-time, factual data if the user asks a general knowledge question.

### Tool 2: Math Chain
```python
math_chain=LLMMathChain.from_llm(llm=llm)
calculator=Tool(
    name="Calculator",
    func=lambda q: math_chain.run(q),
    description="A tools for answering math related questions. Only input mathematical expression need to bed provided"
)
```
- **Why use `LLMMathChain`?**
  - Standard LLMs are notoriously bad at arithmetic because they are next-token predictors, not calculators. `LLMMathChain` works by translating the user's natural language into a mathematical expression, executing it safely using Python's `numexpr` library, and returning the exact numerical result. This prevents "hallucinated" math.
- **Why the `lambda q: math_chain.run(q)` wrapper? (🔥 Advanced Python Concept)**
  - Python 3.14 changes how type annotations are evaluated (PEP 649). Because `LLMMathChain` inherits from Pydantic's `BaseModel`, using `func=math_chain.run` directly causes `inspect.signature` to crash due to a conflict with Pydantic's `dict` class method. Wrapping it in a `lambda` shields the method from aggressive introspection, preventing a `TypeError`. *Mentioning this in an interview demonstrates deep debugging skills and understanding of Python's evolution!*

### Tool 3: Reasoning Chain
```python
prompt="""
Your a agent tasked for solving users mathemtical question. Logically arrive at the solution and provide a detailed explanation
and display it point wise for the question below
Question:{question}
Answer:
"""
prompt_template=PromptTemplate(input_variables=["question"], template=prompt)
chain=LLMChain(llm=llm,prompt=prompt_template)

reasoning_tool=Tool(
    name="Reasoning tool",
    func=lambda q: chain.run(q),
    description="A tool for answering logic-based and reasoning questions."
)
```
- **How does this work?**
  - We define a strict Prompt Template instructing the LLM to output point-wise logical steps. If the user asks a logic puzzle that isn't purely arithmetic, the Agent routes it to this specific tool.

---

## 4. Initializing the Agent (The "Brain")

```python
assistant_agent=initialize_agent(
    tools=[wikipedia_tool,calculator,reasoning_tool],
    llm=llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=False,
    handle_parsing_errors=True
)
```

### 🧠 Interview "Why" & "How":
- **What is an Agent?**
  - An Agent is an LLM that has access to a suite of Tools. It decides *which* tools to use, *when* to use them, and *what* inputs to give them based on the user's query.
- **What does `ZERO_SHOT_REACT_DESCRIPTION` mean?**
  - **Zero-Shot**: The agent doesn't need predefined examples. It relies solely on the `description` string we provided in each `Tool`.
  - **ReAct (Reason + Act)**: A paradigm where the LLM is prompted to output a "Thought" (Reasoning), choose an "Action" (Tool), observe the "Observation" (Tool output), and repeat until it reaches a "Final Answer".
- **Why `handle_parsing_errors=True`?**
  - Sometimes the LLM hallucinates an action format that LangChain's parser doesn't understand. Enabling this gracefully catches the error and tells the LLM "I didn't understand that format, please try again," making the application much more robust.

---

## 5. Managing State and Chat History

```python
if "messages" not in st.session_state:
    st.session_state["messages"]=[
        {"role":"assistant","content":"Hi, I'm a MAth chatbot who can answer all your maths questions"}
    ]

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg['content'])
```

### 🧠 Interview "Why" & "How":
- **Why do we need `st.session_state`?**
  - Streamlit's architecture is unique: *the entire Python script reruns from top to bottom every time the user interacts with the app* (e.g., clicks a button).
  - Without `session_state`, all variables are reset to their default values on every run, meaning the chat history would disappear. `session_state` allows us to persist data across these reruns, allowing us to display the historical conversation.

---

## 6. Processing User Input & Callbacks

```python
question=st.text_area("Enter youe question:","...")

if st.button("find my answer"):
    if question:
        with st.spinner("Generate response.."):
            st.session_state.messages.append({"role":"user","content":question})
            st.chat_message("user").write(question)

            st_cb=StreamlitCallbackHandler(st.container(),expand_new_thoughts=False)
            response=assistant_agent.run(st.session_state.messages,callbacks=[st_cb])
            
            st.session_state.messages.append({'role':'assistant',"content":response})
            st.write('### Response:')
            st.success(response)
    else:
        st.warning("Please enter the question")
```

### 🧠 Interview "Why" & "How":
- **What is the `StreamlitCallbackHandler`?**
  - When the ReAct Agent is "thinking", it might invoke the Calculator, read the output, then invoke the Reasoning tool. The user would normally just see a spinner and wait.
  - The Callback Handler hooks into LangChain's execution lifecycle and streams the Agent's internal "Thoughts" and "Actions" directly to the UI dynamically. This vastly improves the UX by showing the user exactly *how* the AI is arriving at the answer.
- **How does the interaction loop work?**
  1. User clicks the button.
  2. The query is appended to `session_state`.
  3. The agent is invoked with the message history and the callback handler.
  4. The final `response` string is yielded by the agent.
  5. The response is saved to `session_state` and rendered to the screen.

---

## 💡 Potential Interview Questions to Anticipate

1. **"What happens if Groq's API goes down?"**
   - *Answer:* Currently, it throws an unhandled exception. In a production environment, I would wrap the LLM call in a `try/except` block or use LangChain's fallback mechanisms to route to an OpenAI or local model if the primary provider fails.
2. **"Why did you choose a ReAct agent instead of just chaining prompts?"**
   - *Answer:* Simple chaining is deterministic (A -> B -> C). ReAct is non-deterministic and autonomous. The user's query might require a Wikipedia search, a Math calculation, or both! ReAct allows the model to dynamically choose its execution path based on the input complexity.
3. **"How does `LLMMathChain` securely execute code?"**
   - *Answer:* It parses the expression out of the LLM output using RegEx and passes it to `numexpr.evaluate()`. This avoids the massive security risks of running raw `eval()` or `exec()` on AI-generated strings, protecting against injection attacks.
