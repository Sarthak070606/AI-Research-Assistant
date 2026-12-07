# 🔍 AI Research Platform
### An Intelligent Multi-Agent Research Assistant Powered by LangGraph, RAG & LLMs

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Streamlit-Frontend-FF4B4B?logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/LangGraph-Multi--Agent-orange" />
  <img src="https://img.shields.io/badge/ChromaDB-Vector%20Database-purple" />
  <img src="https://img.shields.io/badge/Ollama-Local%20LLMs-black?logo=ollama" />
  <img src="https://img.shields.io/badge/License-MIT-green" />
</p>

---

## 🚀 Overview

**AI Research Platform** is an intelligent research assistant that automates the process of researching complex topics using multiple AI agents.

Instead of relying on a single LLM response, the platform uses a **LangGraph-based multi-agent workflow** to plan research, gather information, retrieve relevant documents, analyze findings, identify contradictions, and generate structured research reports.

It combines **Retrieval-Augmented Generation (RAG)**, web search, local LLMs, and multi-model comparison to provide a more comprehensive research experience.

Whether you are exploring technical topics, analyzing documents, or conducting detailed research, this platform helps turn scattered information into organized insights.

## ✨ Key Features

### 🧠 Multi-Agent Research Workflow
- Built using LangGraph.
- Breaks complex research questions into manageable tasks.
- Coordinates multiple specialized agents.
- Supports iterative research and analysis.
- Generates structured research reports.

### 📋 Intelligent Research Planning
- Automatically creates a research plan.
- Allows users to review and approve the plan.
- Supports configurable research depth.
- Controls the maximum number of research loops.

### 🌐 Web Research
- Integrates Tavily for web search.
- Collects relevant online information.
- Extracts and organizes research findings.
- Maintains source URLs for reference.

### 📚 Document Intelligence (RAG)
- Upload your own research documents.
- Supports PDF, TXT, and DOCX files.
- Splits documents into smaller chunks.
- Generates embeddings and stores them in ChromaDB.
- Retrieves relevant context for research queries.

### 🤖 Multiple LLM Support
- Supports multiple Ollama models.
- Compare responses from different language models.
- Analyze differences in generated answers.
- Download model comparison results.

### 🔎 Research Verification
- Identifies potentially conflicting information.
- Organizes findings and supporting evidence.
- Includes a verification stage in the research workflow.
- Displays research sources separately.

### 📊 Interactive Streamlit Dashboard
- Clean and user-friendly interface.
- Research, Documents, and Diagnostics sections.
- Configurable research settings.
- Downloadable research output.
- System diagnostics for troubleshooting.

---

## 🏗️ System Architecture

The platform follows a modular, agent-based architecture.

```mermaid
flowchart TD
    A[User Research Query] --> B[Streamlit Interface]
    B --> C[Research Planning]
    C --> D{Plan Approval}
    D -->|Approved| E[LangGraph Research Workflow]
    D -->|Rejected| C

    E --> F[Web Research Agent]
    E --> G[Document Retrieval Agent]
    E --> H[Analysis Agent]

    F --> I[Research Findings]
    G --> I
    H --> I

    I --> J[Contradiction Analysis]
    J --> K[Verification]
    K --> L[Report Generation]
    L --> M[Final Research Report]
```

### 🔄 How It Works

1. **User Query:** The user enters a research topic or question.
2. **Planning:** The system creates a structured research plan.
3. **Approval:** The user can review and approve the plan when approval is enabled.
4. **Research:** LangGraph coordinates the research agents.
5. **Information Retrieval:** The system gathers relevant information from web sources and uploaded documents.
6. **Analysis:** Retrieved information is processed and organized into findings.
7. **Verification:** The workflow checks findings and identifies possible contradictions.
8. **Report Generation:** The system generates a structured research report with supporting sources.

---

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive frontend |
| LangGraph | Multi-agent orchestration |
| LangChain | LLM and RAG integration |
| Ollama | Local LLM inference |
| ChromaDB | Vector database |
| Hugging Face Embeddings | Text embeddings |
| Tavily | Web research and search |
| PyPDF / Document Loaders | Document processing |

---

## 📁 Project Structure

```text
LANGGRAPG_PRJECT2/
│
├── agents/
│   ├── multi_llm.py
│   └── ...
│
├── tools/
│   ├── rag_store.py
│   └── ...
│
├── utils/
│   ├── llm.py
│   └── ...
│
├── ui/
│   └── app.py
│
├── data/
│   └── chroma/
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

*Note: The structure above is illustrative. Update it to match the actual files and folders in your repository.*

---

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clon "https://github.com/Sarthak070606/AI-Research-Assistant.git
```

```bash
cd YOUR_REPOSITORY
```

### 2. Create a Virtual Environment

**Windows:**

```powershell
python -m venv .venv
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Install and Start Ollama

Download Ollama from:

https://ollama.com/

Pull the models you want to use:

```bash
ollama pull phi4-mini
ollama pull llama3.2:3b
ollama pull gemma3:4b
ollama pull qwen3:4b
ollama pull deepseek-coder:1.3b
```

Start the Ollama service if it is not already running:

```bash
ollama serve
```

### 5. Configure Environment Variables

Create a `.env` file in the project root:

```env
TAVILY_API_KEY=your_tavily_api_key

OLLAMA_BASE_URL=http://localhost:11434

OLLAMA_MODEL=qwen3:4b
```

Add other environment variables required by your project configuration.

**Important:** Never upload your `.env` file or API keys to GitHub.

### 6. Run the Application

From the project root:

```bash
streamlit run ui/app.py
```

The application will open in your browser.

---

## 🖥️ Application Modules

| Module | Description |
|---|---|
| Research | Submit queries and generate AI-powered research reports |
| Documents | Upload, process, and manage research documents |
| Diagnostics | Check model availability, dependencies, and system configuration |
| LLM Comparison | Compare generated answers from multiple language models |

---

## 🔐 Environment & Requirements

- Python 3.11 recommended.
- Ollama installed for local model inference.
- Internet connection for web research.
- Tavily API key for web search functionality.
- Sufficient RAM and storage for selected local models.
- ChromaDB storage for document embeddings.

---

## 🚧 Future Enhancements

- [ ] Cloud-based LLM provider support.
- [ ] Persistent cloud vector database.
- [ ] Research report export to PDF and DOCX.
- [ ] Advanced source credibility scoring.
- [ ] Research history and session management.
- [ ] Interactive research workflow visualization.
- [ ] Citation generation and reference formatting.
- [ ] More specialized research agents.
- [ ] User authentication and personalized workspaces.
- [ ] Improved research speed and parallel execution.

---

## 🎯 Project Goals

The main objective of this project is to explore how multiple AI agents can collaborate to perform complex research tasks.

It demonstrates practical applications of:

- Agentic AI
- Multi-agent orchestration
- Retrieval-Augmented Generation
- Vector databases
- Local LLM deployment
- Web research automation
- LLM evaluation and comparison

---

## 👨‍💻 Author

**SARTHAK JAIN**

AI / ML Developer | Python | LangChain | LangGraph | RAG | LLMs

- GitHub: github.com/Sarthak070606
- LinkedIn: linkedin.com/in/sarthak-jain-0aa9b834b

---

## ⭐ Support

If you find this project interesting or useful, consider giving it a ⭐ on GitHub!

Contributions, suggestions, and feedback are welcome.

---

<p align="center">
  <b>Built with Python, LangGraph, and a passion for Agentic AI 🚀</b>
</p>