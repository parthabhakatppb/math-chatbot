# 🧮 MathsGPT: Text to Math Problem Solver

![Demo](demo.png)

A powerful, interactive AI assistant designed to solve complex mathematical, logic, and reasoning problems. Built using **Streamlit**, **LangChain**, and the **Google Gemma 2** model via **Groq**, this tool logically arrives at solutions and provides step-by-step explanations.

## 🌟 Features

- **Math Problem Solver**: Accurately computes mathematical expressions and word problems using LangChain's `LLMMathChain`.
- **Reasoning Assistant**: Handles logic-based questions and provides detailed, point-wise explanations.
- **Wikipedia Integration**: Searches Wikipedia to supplement answers with general knowledge and facts.
- **Blazing Fast**: Powered by the **Groq API** and the **Gemma2-9b-It** model for rapid, real-time inference.
- **Conversational UI**: Easy-to-use chat interface built with Streamlit.

## 🛠️ Tech Stack

- **Frontend**: [Streamlit](https://streamlit.io/)
- **LLM Orchestration**: [LangChain](https://www.langchain.com/) (Agents & Tools)
- **LLM Provider**: [Groq](https://groq.com/) (Google Gemma 2 Model)
- **Environment**: Python 3, `python-dotenv`

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/yourusername/8-MathsGPT.git
cd 8-MathsGPT
```

### 2. Set up the environment

Create a virtual environment and install the dependencies:

```bash
uv venv
uv pip install -r requirements.txt
```

### 3. Add your API Keys

Create a `.env` file in the root directory and add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key_here
```

### 4. Run the Application

Start the Streamlit server:

```bash
streamlit run app.py
```
*The application will be available in your browser at `http://localhost:8501`.*

## 🧠 How it Works

The app initializes a **Zero-Shot ReAct Agent** with three main tools:
1. **Wikipedia Tool**: For retrieving factual information from the web.
2. **Calculator Tool**: A dedicated Math chain for safely evaluating mathematical expressions.
3. **Reasoning Tool**: A standard LLM chain for logical deduction and step-by-step breakdowns.

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Feel free to check the issues page.
