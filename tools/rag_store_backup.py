
def run_diagnostics():
    import os
    import sys
    import importlib.util
    import requests
    import streamlit as st

    from dotenv import load_dotenv

    load_dotenv()

    diagnostics = []

    def add_result(component, status, details):
        diagnostics.append({
            "Component": component,
            "Status": status,
            "Details": str(details)
        })

    add_result(
        "Python Environment",
        "Success",
        f"Python {sys.version.split()[0]}"
    )

    required_packages = [
        "streamlit",
        "langchain",
        "langgraph",
        "langchain_ollama",
        "chromadb",
        "sentence_transformers",
        "langchain_text_splitters",
        "dotenv",
        "requests",
    ]

    for package in required_packages:
        try:
            installed = importlib.util.find_spec(package) is not None

            add_result(
                f"Package: {package}",
                "Success" if installed else "Failed",
                "Package installed" if installed else "Package not found"
            )

        except Exception as exc:
            add_result(f"Package: {package}", "Failed", exc)

    # 3. Ollama Connection
    ollama_url = os.getenv(
        "OLLAMA_BASE_URL",
        "http://localhost:11434"
    ).strip().rstrip("/")

    try:
        response = requests.get(
            f"{ollama_url}/api/tags",
            timeout=10
        )

        response.raise_for_status()

        data = response.json()
        models = [
            model.get("name", "")
            for model in data.get("models", [])
        ]

        add_result(
            "Ollama Connection",
            "Success",
            f"Connected | Available models: {len(models)}"
        )

        if models:
            add_result(
                "Ollama Models",
                "Success",
                ", ".join(models)
            )
        else:
            add_result(
                "Ollama Models",
                "Warning",
                "Ollama connected, but no models were found"
            )

    except Exception as exc:
        add_result(
            "Ollama Connection",
            "Failed",
            exc
        )

    default_model = os.getenv(
        "LLM_MODEL",
        "phi4-mini:latest"
    )

    add_result(
        "Default LLM Configuration",
        "Success" if default_model else "Warning",
        f"Configured model: {default_model}"
    )

    embedding_model = os.getenv(
        "EMBEDDING_MODEL",
        "all-MiniLM-L6-v2"
    )

    add_result(
        "Embedding Configuration",
        "Success",
        f"Embedding model: {embedding_model}"
    )

    try:
        from tools.rag_store import get_collection

        collection = get_collection()

        if collection is not None:
            document_count = collection.count()

            add_result(
                "Chroma Vector Store",
                "Success",
                f"Connected | Collection: research_docs | Documents: {document_count}"
            )
        else:
            add_result(
                "Chroma Vector Store",
                "Failed",
                "Could not initialize Chroma collection"
            )

    except Exception as exc:
        add_result(
            "Chroma Vector Store",
            "Failed",
            exc
        )

    tavily_key = os.getenv("TAVILY_API_KEY", "").strip()

    if tavily_key:
        add_result(
            "Tavily API Configuration",
            "Success",
            "TAVILY_API_KEY is configured"
        )
    else:
        add_result(
            "Tavily API Configuration",
            "Warning",
            "TAVILY_API_KEY is missing. Web search may not work."
        )

    # 8. Project Directories
    project_directories = [
        "agents",
        "graphs",
        "tools",
        "utils",
        "data",
        "ui",
    ]

    for directory in project_directories:
        exists = os.path.isdir(directory)

        add_result(
            f"Directory: {directory}",
            "Success" if exists else "Warning",
            "Directory exists" if exists else "Directory not found"
        )

    # 9. Display Diagnostics
    st.subheader("System Diagnostics")

    success_count = sum(
        item["Status"] == "Success"
        for item in diagnostics
    )

    warning_count = sum(
        item["Status"] == "Warning"
        for item in diagnostics
    )

    failed_count = sum(
        item["Status"] == "Failed"
        for item in diagnostics
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Successful", success_count)
    col2.metric("Warnings", warning_count)
    col3.metric("Failed", failed_count)

    st.dataframe(
        diagnostics,
        use_container_width=True,
        hide_index=True
    )

    if failed_count == 0 and warning_count == 0:
        st.success("All diagnostic checks passed!")
    elif failed_count > 0:
        st.error("Some components need attention.")
    else:
        st.warning("Diagnostics completed with warnings.")

    return diagnostics
