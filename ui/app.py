
import streamlit as st
import sys
import os
import tempfile
import importlib.util
import requests

sys.path.append(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

from dotenv import load_dotenv

load_dotenv()

st.set_page_config(
    page_title="Research Platform",
    page_icon="🔍",
    layout="wide"
)




st.title("Research Platform")

st.caption(
    "Multi-agent research system "
    "(LangGraph + Chroma + Ollama / OpenRouter + Tavily)"
)


def get_setting(name, default=""):
    """Read configuration from environment or Streamlit Secrets."""

    value = os.getenv(name)

    if value:
        return value

    try:
        return st.secrets.get(name, default)

    except Exception:
        return default


LLM_PROVIDER = str(
    get_setting("LLM_PROVIDER", "ollama")
).strip().lower()


if LLM_PROVIDER == "openrouter":

    AVAILABLE_MODELS = [
        str(
            get_setting(
                "OPENROUTER_MODEL",
                "nvidia/nemotron-3.5-super-vl:free"
            )
        ).strip()
    ]

else:

    AVAILABLE_MODELS = [
        "phi4-mini:latest",
        "llama3.2:3b",
        "gemma3:4b",
        "qwen3:4b",
        "deepseek-coder:1.3b"
    ]




def compare_models(query, research_result, models):

    if not models:

        research_result["model_answers"] = {}

        return research_result

    from agents.multi_llm import generate_model_answers

    with st.spinner(
        "Generating answers from selected LLMs..."
    ):

        research_result["model_answers"] = generate_model_answers(
            query=query,
            research_result=research_result,
            selected_models=models
        )

    return research_result



def run_diagnostics():

    diagnostics = []

    provider = str(
        get_setting("LLM_PROVIDER", "ollama")
    ).strip().lower()

    diagnostics.append({
        "Component": "Python",
        "Status": "Success",
        "Details": sys.version.split()[0]
    })



    required_packages = [
        "streamlit",
        "langchain",
        "langgraph",
        "chromadb",
        "dotenv",
        "requests",
        "sentence_transformers",
        "langchain_text_splitters"
    ]

    if provider == "ollama":

        required_packages.append(
            "langchain_ollama"
        )

    elif provider == "openrouter":

        required_packages.append(
            "langchain_openai"
        )

    for package in required_packages:

        try:

            installed = (
                importlib.util.find_spec(package) is not None
            )

            diagnostics.append({
                "Component": package,
                "Status": (
                    "Success" if installed else "Failed"
                ),
                "Details": (
                    "Installed" if installed
                    else "Not installed"
                )
            })

        except Exception as exc:

            diagnostics.append({
                "Component": package,
                "Status": "Failed",
                "Details": str(exc)
            })



    diagnostics.append({
        "Component": "LLM Provider",
        "Status": (
            "Success"
            if provider in ["ollama", "openrouter"]
            else "Failed"
        ),
        "Details": provider
    })


    if provider == "ollama":

        ollama_url = str(
            get_setting(
                "OLLAMA_BASE_URL",
                "http://localhost:11434"
            )
        ).strip().rstrip("/")

        try:

            response = requests.get(
                f"{ollama_url}/api/tags",
                timeout=5
            )

            if response.ok:

                models = response.json().get(
                    "models", []
                )

                model_names = [
                    model.get("name", "")
                    for model in models
                ]

                diagnostics.append({
                    "Component": "Ollama Server",
                    "Status": "Success",
                    "Details": (
                        f"Connected | "
                        f"{len(model_names)} models available"
                    )
                })

                diagnostics.append({
                    "Component": "Available Ollama Models",
                    "Status": (
                        "Success" if model_names else "Warning"
                    ),
                    "Details": (
                        ", ".join(model_names)
                        if model_names
                        else "No models found"
                    )
                })

            else:

                diagnostics.append({
                    "Component": "Ollama Server",
                    "Status": "Failed",
                    "Details": f"HTTP {response.status_code}"
                })

        except Exception as exc:

            diagnostics.append({
                "Component": "Ollama Server",
                "Status": "Failed",
                "Details": str(exc)
            })

        default_model = get_setting(
            "LLM_MODEL",
            "phi4-mini:latest"
        )


    elif provider == "openrouter":

        api_key = str(
            get_setting(
                "OPENROUTER_API_KEY",
                ""
            )
        ).strip()

        default_model = str(
            get_setting(
                "OPENROUTER_MODEL",
                ""
            )
        ).strip()

        diagnostics.append({
            "Component": "Ollama Server",
            "Status": "Success",
            "Details": (
                "Skipped: OpenRouter selected. "
                "Local Ollama is not required."
            )
        })

        diagnostics.append({
            "Component": "OpenRouter API Key",
            "Status": (
                "Success" if api_key else "Failed"
            ),
            "Details": (
                "API key configured"
                if api_key
                else "OPENROUTER_API_KEY is missing"
            )
        })

        diagnostics.append({
            "Component": "OpenRouter Model",
            "Status": (
                "Success" if default_model else "Failed"
            ),
            "Details": (
                default_model
                if default_model
                else "OPENROUTER_MODEL is missing"
            )
        })

  

    else:

        default_model = ""

        diagnostics.append({
            "Component": "LLM Configuration",
            "Status": "Failed",
            "Details": (
                "Unsupported provider. "
                "Choose ollama or openrouter."
            )
        })

    diagnostics.append({
        "Component": "Default LLM",
        "Status": (
            "Success" if default_model else "Failed"
        ),
        "Details": (
            default_model
            if default_model
            else "No model configured"
        )
    })



    tavily_key = str(
        get_setting(
            "TAVILY_API_KEY",
            ""
        )
    ).strip()

    diagnostics.append({
        "Component": "Tavily API",
        "Status": (
            "Success" if tavily_key else "Warning"
        ),
        "Details": (
            "API key configured"
            if tavily_key
            else "API key not configured"
        )
    })


    embedding_model = get_setting(
        "EMBEDDING_MODEL",
        "all-MiniLM-L6-v2"
    )

    diagnostics.append({
        "Component": "Embedding Model",
        "Status": "Success",
        "Details": embedding_model
    })



    try:

        from tools.rag_store import get_collection

        collection = get_collection()

        if collection is not None:

            document_count = collection.count()

            diagnostics.append({
                "Component": "Chroma Vector Store",
                "Status": "Success",
                "Details": (
                    f"Connected successfully | "
                    f"Collection: research_docs | "
                    f"Documents: {document_count}"
                )
            })

        else:

            diagnostics.append({
                "Component": "Chroma Vector Store",
                "Status": "Failed",
                "Details": (
                    "Could not initialize Chroma collection"
                )
            })

    except Exception as exc:

        diagnostics.append({
            "Component": "Chroma Vector Store",
            "Status": "Failed",
            "Details": str(exc)
        })

    return diagnostics



with st.sidebar:

    st.header("Settings")

    max_iter = st.slider(
        "Max research loops",
        1,
        3,
        2
    )

    use_human = st.checkbox(
        "Require plan approval",
        value=True
    )

    mode = st.selectbox(
        "Mode",
        ["standard", "deep"],
        index=0
    )

    selected_models = st.multiselect(
        "Select LLMs to compare",
        options=AVAILABLE_MODELS,
        default=AVAILABLE_MODELS
    )

    st.markdown("---")

    st.markdown("**Pipeline**")

    st.markdown("""
1. Supervisor creates plan
2. Optional human approval
3. Retrieve from Chroma
4. Parallel research
5. Contradiction detection
6. Analysis and verification
7. Loop on missing questions
8. Final cited report
9. Multiple LLM comparison
""")

    st.markdown("---")

    if LLM_PROVIDER == "openrouter":

        st.info(
            "LLM runs through OpenRouter cloud API."
        )

        configured_model = get_setting(
            "OPENROUTER_MODEL",
            "Not configured"
        )

    else:

        st.info(
            "LLM runs locally through Ollama."
        )

        configured_model = get_setting(
            "LLM_MODEL",
            "phi4-mini:latest"
        )

    st.caption(
        f"Provider: {LLM_PROVIDER} | "
        f"Model: {configured_model}"
    )



tab_research, tab_docs, tab_diagnostics = st.tabs([
    "Research",
    "Documents",
    "Diagnostics"
])




with tab_docs:

    st.subheader(
        "Upload documents to knowledge base"
    )

    uploaded = st.file_uploader(
        "PDF / TXT / DOCX",
        type=["pdf", "txt", "docx"],
        accept_multiple_files=True
    )

    if st.button("Add to Chroma") and uploaded:

        from tools.doc_loader import load_document

        from tools.rag_store import (
            add_documents,
            split_text
        )

        texts = []
        metas = []

        for file in uploaded:

            suffix = os.path.splitext(
                file.name
            )[1]

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=suffix
            ) as tmp_file:

                tmp_file.write(
                    file.getbuffer()
                )

                tmp_path = tmp_file.name

            try:

                text = load_document(
                    tmp_path
                )

            finally:

                try:
                    os.unlink(tmp_path)

                except OSError:
                    pass

            if text and len(text) > 50:

                chunks = split_text(text)

                texts.extend(chunks)

                metas.extend([
                    {
                        "source": file.name,
                        "document_type": "upload"
                    }
                    for _ in chunks
                ])

        if texts:

            ok = add_documents(
                texts,
                metas
            )

            if ok:

                st.success(
                    f"Added {len(texts)} chunks "
                    f"from {len(uploaded)} files"
                )

            else:

                st.error(
                    "Failed to add documents"
                )

        else:

            st.warning(
                "No usable text extracted"
            )

    if st.button("Clear knowledge base"):

        from tools.rag_store import clear_collection

        clear_collection()

        st.info("Cleared")



with tab_diagnostics:

    st.subheader("System Diagnostics")

    st.write(
        "Check dependencies, selected LLM provider, "
        "API configuration, Tavily and Chroma initialization."
    )

    if st.button(
        "Run Diagnostics",
        type="primary"
    ):

        with st.spinner(
            "Checking system components..."
        ):

            diagnostics = run_diagnostics()

            st.session_state.diagnostics = diagnostics

    if "diagnostics" in st.session_state:

        diagnostics = st.session_state.diagnostics

        success_count = sum(
            item["Status"] == "Success"
            for item in diagnostics
        )

        failed_count = sum(
            item["Status"] == "Failed"
            for item in diagnostics
        )

        warning_count = sum(
            item["Status"] == "Warning"
            for item in diagnostics
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Successful",
            success_count
        )

        c2.metric(
            "Failed",
            failed_count
        )

        c3.metric(
            "Warnings",
            warning_count
        )

        st.markdown("---")

        for item in diagnostics:

            with st.container(border=True):

                c1, c2 = st.columns([1, 3])

                with c1:

                    if item["Status"] == "Success":

                        st.success(
                            item["Status"]
                        )

                    elif item["Status"] == "Failed":

                        st.error(
                            item["Status"]
                        )

                    else:

                        st.warning(
                            item["Status"]
                        )

                with c2:

                    st.markdown(
                        f"**{item['Component']}**"
                    )

                    st.caption(
                        item["Details"]
                    )




with tab_research:

    query = st.text_area(
        "Research Question",
        height=100,
        placeholder=(
            "e.g. Compare GraphRAG vs traditional RAG "
            "for low RAM systems"
        )
    )

    col1, col2 = st.columns([1, 3])

    with col1:

        start_btn = st.button(
            "Start Research",
            type="primary"
        )

    if "thread_id" not in st.session_state:

        st.session_state.thread_id = None

    if "plan" not in st.session_state:

        st.session_state.plan = []

    if "waiting_approval" not in st.session_state:

        st.session_state.waiting_approval = False

    if "result" not in st.session_state:

        st.session_state.result = None



    if start_btn and query.strip():

        st.session_state.query = query.strip()

        st.session_state.result = None

        if use_human:

            with st.spinner(
                "Creating research plan..."
            ):

                from graphs.research_graph import get_plan_only

                res = get_plan_only(
                    query.strip()
                )

                st.session_state.plan = res.get(
                    "plan",
                    []
                )

                st.session_state.thread_id = res.get(
                    "thread_id"
                )

                st.session_state.waiting_approval = True

                st.rerun()

        else:

            with st.spinner(
                "Running full research..."
            ):

                from graphs.research_graph import run_research

                result = run_research(
                    query.strip(),
                    max_iterations=max_iter,
                    approved=True,
                    mode=mode
                )

                result = compare_models(
                    query.strip(),
                    result,
                    selected_models
                )

                st.session_state.result = result

                st.session_state.waiting_approval = False


    if (
        st.session_state.waiting_approval
        and st.session_state.plan
    ):

        st.subheader(
            "Research Plan — Approve or edit"
        )

        plan_text = "\n".join([
            f"{i+1}. {plan}"
            for i, plan in enumerate(
                st.session_state.plan
            )
        ])

        edited = st.text_area(
            "Plan (edit freely)",
            value=plan_text,
            height=150
        )

        feedback = st.text_input(
            "Optional feedback for supervisor"
        )

        c1, c2 = st.columns(2)

        with c1:

            if st.button(
                "Approve & Run",
                type="primary"
            ):

                lines = [
                    line.strip()
                    for line in edited.split("\n")
                    if line.strip()
                ]

                new_plan = []

                for line in lines:

                    if ". " in line[:5]:

                        new_plan.append(
                            line.split(". ", 1)[-1]
                        )

                    else:

                        new_plan.append(
                            line
                        )

                with st.spinner(
                    "Agents working "
                    "(parallel research + verification)..."
                ):

                    from graphs.research_graph import run_research

                    result = run_research(
                        st.session_state.query,
                        max_iterations=max_iter,
                        approved=True,
                        human_feedback=feedback or "approved",
                        plan=new_plan,
                        thread_id=st.session_state.thread_id,
                        mode=mode
                    )

                    result = compare_models(
                        st.session_state.query,
                        result,
                        selected_models
                    )

                    st.session_state.result = result

                    st.session_state.waiting_approval = False

                    st.rerun()

        with c2:

            if st.button(
                "Reject / Redo plan"
            ):

                st.session_state.waiting_approval = False

                st.session_state.plan = []

                st.rerun()


    if st.session_state.result:

        result = st.session_state.result

        st.success(
            f"Done | Quality: "
            f"{result.get('quality_score', 0):.1f}/10 | "
            f"Iterations: {result.get('iteration', 0)}"
        )

        t1, t2, t3, t4, t5, t6, t7 = st.tabs([
            "Report",
            "Plan",
            "Findings",
            "Sources",
            "Contradictions",
            "Verification",
            "LLM Comparison"
        ])

        with t1:

            st.markdown(
                result.get(
                    "report",
                    "No report"
                )
            )

        with t2:

            for i, plan in enumerate(
                result.get("plan", []),
                1
            ):

                st.write(
                    f"{i}. {plan}"
                )

        with t3:

            for research in result.get(
                "research_results",
                []
            ):

                with st.expander(
                    research.get(
                        "question",
                        "Finding"
                    )
                ):

                    st.write(
                        research.get(
                            "findings",
                            ""
                        )
                    )

        with t4:

            sources = result.get(
                "sources",
                []
            )

            if sources:

                seen_urls = set()

                for source in sources:

                    url = source.get(
                        "url",
                        ""
                    )

                    if url and url in seen_urls:

                        continue

                    if url:

                        seen_urls.add(url)

                    st.markdown(
                        f"**[{source.get('source_id')}]** "
                        f"{source.get('title')}  \n"
                        f"{url}"
                    )

            else:

                st.info(
                    "No structured sources captured "
                    "(set TAVILY_API_KEY)"
                )

        with t5:

            contradictions = result.get(
                "contradictions",
                []
            )

            if contradictions:

                st.json(
                    contradictions
                )

            else:

                st.info(
                    "No strong contradictions detected"
                )

        with t6:

            st.json(
                result.get(
                    "verification",
                    {}
                )
            )

            st.metric(
                "Quality Score",
                f"{result.get('quality_score', 0):.1f}"
            )

        with t7:

            st.subheader(
                "Multiple LLM Answer Comparison"
            )

            model_answers = result.get(
                "model_answers",
                {}
            )

            if model_answers:

                successful_models = [
                    name
                    for name, data in model_answers.items()
                    if data.get("status") == "success"
                ]

                if successful_models:

                    for model_name in successful_models:

                        model_data = model_answers[
                            model_name
                        ]

                        with st.expander(
                            f"{model_name} | "
                            f"{model_data.get('time', 0)} seconds",
                            expanded=True
                        ):

                            st.markdown(
                                model_data.get(
                                    "answer",
                                    ""
                                )
                            )

                            st.download_button(
                                label=(
                                    f"Download {model_name} answer"
                                ),
                                data=model_data.get(
                                    "answer",
                                    ""
                                ),
                                file_name=(
                                    f"{model_name.replace(':', '_').replace('/', '_')}"
                                    "_answer.md"
                                ),
                                mime="text/markdown",
                                key=f"download_{model_name}"
                            )

                failed_models = [
                    (name, data)
                    for name, data in model_answers.items()
                    if data.get("status") == "error"
                ]

                if failed_models:

                    st.warning(
                        "Some models could not generate answers."
                    )

                    for name, data in failed_models:

                        with st.expander(
                            f"{name} - Error"
                        ):

                            st.error(
                                data.get(
                                    "answer",
                                    "Unknown error"
                                )
                            )

            else:

                st.info(
                    "No model answers available. "
                    "Select at least one model before starting research."
                )



st.markdown("""
<style>

.rainbow-text {

    text-align: center;

    padding: 25px 10px;

    font-size: 32px;

    font-weight: 900;

    letter-spacing: 2px;

    background: linear-gradient(
        90deg,
        #ff0000,
        #ff7f00,
        #ffff00,
        #00ff00,
        #00bfff,
        #0000ff,
        #9400d3,
        #ff0000
    );

    background-size: 300% auto;

    -webkit-background-clip: text;

    -webkit-text-fill-color: transparent;

    animation: rainbow 5s linear infinite;

    filter: drop-shadow(
        0px 0px 8px rgba(255, 0, 150, 0.25)
    );
}

@keyframes rainbow {

    0% {
        background-position: 0% center;
    }

    100% {
        background-position: 300% center;
    }

}

</style>

<div class="rainbow-text">
    ✨ Built with ❤️ by Sarthak Jain ✨
</div>
""", unsafe_allow_html=True)
