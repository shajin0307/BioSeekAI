import requests
import xml.etree.ElementTree as ET
from sentence_transformers import SentenceTransformer, util
from concurrent.futures import ThreadPoolExecutor
import torch
import os
from dotenv import load_dotenv

# ---------------- CONFIG ----------------
load_dotenv("key.env")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_NAME = "pritamdeka/S-PubMedBERT-MS-MARCO"
model = SentenceTransformer(MODEL_NAME, device=DEVICE)

CANDIDATE_RETMAX = 100  # fetch top 100 articles
TOP_N = 10
ABSTRACT_TRUNCATE = None
API_KEY = os.getenv("PUBMED_API_KEY")   # ✅ store your PubMed API key in key.env like: PUBMED_API_KEY=your_key_here


# ---------------- UTILITIES ----------------
def truncate_text(text: str, max_chars: int = ABSTRACT_TRUNCATE) -> str:
    if text is None:
        return "No abstract"
    return text if max_chars is None else text[:max_chars]


# ---------------- MeSH VALIDATION ----------------
def validate_with_mesh(term: str) -> bool:
    """Check if a given term exists in MeSH database."""
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    params = {"db": "mesh", "term": term, "retmode": "json", "retmax": 1, "api_key": API_KEY}
    try:
        r = requests.get(url, params=params, timeout=10)
        r.raise_for_status()
        ids = r.json().get("esearchresult", {}).get("idlist", [])
        return bool(ids)
    except Exception as e:
        print("MeSH validation error:", e)
        return False


# ---------------- PUBMED SEARCH ----------------
def esearch_pubmed(query: str, retmax=CANDIDATE_RETMAX):
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    params = {
        "db": "pubmed",
        "term": query,
        "retmode": "json",
        "retmax": retmax,
        "api_key": API_KEY,
        "sort": "relevance",
    }
    r = requests.get(url, params=params, timeout=15)
    r.raise_for_status()
    return r.json().get("esearchresult", {}).get("idlist", [])


def efetch_chunk(pmids_chunk):
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
    params = {"db": "pubmed", "id": ",".join(pmids_chunk), "retmode": "xml", "api_key": API_KEY}
    r = requests.get(url, params=params, timeout=15)
    r.raise_for_status()
    return r.content


# ---------------- PARSING ----------------
def parse_pubmed_article(article):
    title = article.findtext(".//ArticleTitle", "No title")
    authors = ", ".join([
        f"{a.findtext('ForeName', '')} {a.findtext('LastName', '')}"
        for a in article.findall(".//Author")
        if a.findtext('LastName') and a.findtext('ForeName')
    ]) or "No authors listed"

    year_elem = article.find(".//PubDate/Year")
    medline_date = article.find(".//PubDate/MedlineDate")
    year = year_elem.text if year_elem is not None else (medline_date.text if medline_date is not None else "Unknown")

    abstract = " ".join([abst.text for abst in article.findall(".//AbstractText") if abst.text])
    abstract = truncate_text(abstract) or "No abstract"

    pmid = article.findtext(".//PMID", "")
    link = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else None

    return {"title": title, "authors": authors, "year": year, "abstract": abstract, "link": link}


def efetch_pubmed_optimized(pmids):
    chunks = [pmids[i:i+100] for i in range(0, len(pmids), 100)]

    def fetch_and_parse_chunk(chunk):
        xml_data = efetch_chunk(chunk)
        root = ET.fromstring(xml_data)
        return [parse_pubmed_article(a) for a in root.findall(".//PubmedArticle")]

    with ThreadPoolExecutor(max_workers=6) as executor:
        results = executor.map(fetch_and_parse_chunk, chunks)

    return [a for sublist in results for a in sublist]


# ---------------- SEMANTIC SEARCH ----------------
def semantic_search(user_query: str, top_n=TOP_N):
    """Search PubMed and rank articles using semantic similarity."""
    topic_query = user_query.strip()

    if validate_with_mesh(topic_query):
        print(f"✅ '{topic_query}' is a valid MeSH term.")
        query_to_use = f"{topic_query}[MeSH Terms]"
    else:
        print(f"⚠️ '{topic_query}' not found in MeSH, using as free-text...")
        query_to_use = topic_query

    pmids = esearch_pubmed(query_to_use)
    if not pmids:
        print("No articles found.")
        return []

    articles = efetch_pubmed_optimized(pmids)
    articles = [a for a in articles if a["abstract"] != "No abstract"]
    if not articles:
        print("No articles with abstracts found.")
        return []

    abstracts = [a["abstract"] for a in articles]

    query_emb = model.encode(topic_query, convert_to_tensor=True, device=DEVICE)
    doc_embs = model.encode(abstracts, convert_to_tensor=True, device=DEVICE, batch_size=32, show_progress_bar=False)

    sims = util.cos_sim(query_emb, doc_embs)[0].cpu().numpy()
    for i, a in enumerate(articles):
        a["similarity"] = float(sims[i])

    return sorted(articles, key=lambda x: x["similarity"], reverse=True)[:top_n]


# ---------------- TEST ----------------
if __name__ == "__main__":
    import time
    query = input("Enter your biomedical query: ")
    start_time = time.time()

    results = semantic_search(query)

    for i, art in enumerate(results, start=1):
        print(f"\n{i}. {art['title']} (sim={art['similarity']:.4f})")
        print(f"Year: {art['year']}")
        print(f"Authors: {art['authors']}")
        print(f"Link: {art['link']}")
        print(f"Abstract: {art['abstract']}\n")

    print(f"Completed in {time.time() - start_time:.2f}s")
