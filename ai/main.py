import sys
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import create_retriever_tool
from langchain.agents import create_agent
from dotenv import load_dotenv
load_dotenv()

sys.path.append(str(Path(__file__).resolve().parent.parent / "data" / "historical"))
from filings import get_recent_filing_documents, SEC_USER_AGENT

llm = ChatAnthropic(
    model="claude-haiku-4-5-20251001",
    temperature=0.1
)

def load_financial_statement_pdf(ticker):
    loader = PyPDFLoader(f"{ticker}.pdf")
    pages = loader.load_and_split()
    print(f"Loaded {len(pages)} pages from the PDF")
    return pages

def load_filing(ticker, n=4):
    docs_meta = get_recent_filing_documents(ticker, n=n)
    if not docs_meta:
        print(f"no SimFin filings found for {ticker}")
        return None

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    all_splits = []
    for url, meta in docs_meta:
        raw = WebBaseLoader(url, header_template={"User-Agent": SEC_USER_AGENT}).load()
        splits = splitter.split_documents(raw)
        tag = f"[Filing: {meta['fyear']} {meta['period']}, filed {meta['filingDate']}]"
        for s in splits:
            s.metadata.update(meta)              # keep period on the chunk
            s.page_content = f"{tag}\n{s.page_content}"  # and show it to the model
        all_splits.extend(splits)
        print(f"  {meta['fyear']} {meta['period']} ({meta['filingDate']}): {len(splits)} chunks")

    print(f"Loaded {len(all_splits)} chunks from {len(docs_meta)} {ticker} filings")
    return all_splits

def construct_chatbot(pages, ticker):
    store = Chroma.from_documents(pages, collection_name=f"{ticker.lower()}_filings")
    retriever = store.as_retriever()

    retriever_tool = create_retriever_tool(
        retriever,
        f"{ticker}_filings_search",
        f"Search {ticker}'s recent SEC filings (10-K/10-Q) for information about the business, "
        f"risk factors, strategy, management discussion, and reported financials."
    )

    return retriever_tool

def build_agent(ticker):
    docs = load_filing(ticker)
    if not docs:
        return None
    retriever_tool = construct_chatbot(docs, ticker)
    return create_agent(llm, [retriever_tool])

def main():
    agents = {}  # in-session cache: ticker -> agent (build each ticker once)
    print("Filing Q&A. Enter a ticker to load its filings, or 'exit' to quit.")

    while True:
        ticker = input("\nTicker: ").strip().lower()
        if ticker in ("exit", "quit", ""):
            break

        if ticker not in agents:
            agent = build_agent(ticker)
            if agent is None:
                continue  # no filings for that ticker; ask for another
            agents[ticker] = agent

        agent = agents[ticker]
        print(f"Ask questions about {ticker.upper()} (blank line to switch ticker).")
        while True:
            query = input(f"[{ticker.upper()}] Ask: ").strip()
            if not query:
                break  # back to the ticker prompt
            result = agent.invoke({"messages": [("user", query)]})
            print(result["messages"][-1].content)

if __name__ == "__main__":
    main()