import sys
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader, TextLoader, WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import create_retriever_tool
from langchain.agents import create_agent
from dotenv import load_dotenv
load_dotenv()

sys.path.append(str(Path(__file__).resolve().parent.parent / "data" / "historical"))
from filings import get_filing_documents, SEC_USER_AGENT

llm = ChatAnthropic(
    model="claude-haiku-4-5-20251001",
    temperature=0.1,
    max_retries=6,  # auto-retry transient errors (e.g. 529 Overloaded) with backoff
)


def load_local_file(path):
    """Load a locally uploaded document (e.g. an earnings-call transcript)."""
    p = Path(path)
    if not p.exists():
        print(f"file not found: {path}")
        return []
    docs = PyPDFLoader(str(p)).load() if p.suffix.lower() == ".pdf" else TextLoader(str(p)).load()
    for d in docs:
        d.metadata["source_file"] = p.name
    return docs


def gather_documents(tickers, years, files):
    """Build one corpus of chunks from SimFin filings and/or local files.

    Each chunk is prefixed with a short source tag (ticker+period or filename)
    so the model can attribute facts to the right document.
    """
    raw = []
    for ticker in tickers:
        docs_meta = get_filing_documents(ticker, years=years)
        if not docs_meta:
            print(f"no SimFin filings found for {ticker}"
                  + (f" in {years}" if years else ""))
        for url, meta in docs_meta:
            loaded = WebBaseLoader(url, header_template={"User-Agent": SEC_USER_AGENT}).load()
            for d in loaded:
                d.metadata.update(meta)
            raw += loaded
    for f in files:
        raw += load_local_file(f)

    if not raw:
        return []

    splits = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_documents(raw)
    for s in splits:
        m = s.metadata
        if m.get("ticker"):
            tag = f"[{m['ticker']} {m.get('fyear', '')} {m.get('period', '')}]".replace("  ", " ")
        else:
            tag = f"[{m.get('source_file', 'document')}]"
        s.page_content = f"{tag}\n{s.page_content}"
    return splits


def build_agent(docs):
    store = Chroma.from_documents(docs, collection_name="corpus")
    retriever_tool = create_retriever_tool(
        store.as_retriever(),
        "document_search",
        "Search the loaded SEC filings and uploaded documents for relevant passages.",
    )
    system_prompt = (
        "You answer questions about the user's loaded financial documents (SEC "
        "filings and uploaded files). The documents are already loaded and "
        "searchable. For every question, first use the document_search tool to "
        "find relevant passages, then answer based on what you find. Each passage "
        "is prefixed with a source tag like [AAPL 2026 Q2] or [filename]; cite it "
        "when relevant."
    )
    return create_agent(llm, [retriever_tool], system_prompt=system_prompt)


def parse_list(text):
    return [x.strip() for x in text.split(",") if x.strip()]


def main():
    tickers = [t.lower() for t in parse_list(input("Tickers (comma-sep, blank=none): "))]
    years_raw = parse_list(input("Years (comma-sep, blank=most recent): "))
    years = [int(y) for y in years_raw] if years_raw else None
    files = parse_list(input("Local files (comma-sep paths, blank=none): "))

    docs = gather_documents(tickers, years, files)
    if not docs:
        print("No documents loaded.")
        return
    print(f"Loaded {len(docs)} chunks.")
    agent = build_agent(docs)

    while True:
        query = input("\nAsk (blank to quit): ").strip()
        if not query:
            break
        try:
            result = agent.invoke({"messages": [("user", query)]})
            print(result["messages"][-1].content)
        except Exception as err:
            print(f"request failed ({err}); try again")


if __name__ == "__main__":
    main()