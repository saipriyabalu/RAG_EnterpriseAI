"""
RAG over OCI Generative AI using the Responses API with file_search.

The model retrieves chunks from a vector store (filtered metadata optional),
then answers using that context. Citations are printed from the file_search
tool output when `include` requests embedded results.
"""

from openai import OpenAI
import os
from dotenv import load_dotenv
load_dotenv()
# OCI OpenAI-compatible client: inference endpoint, auth, and optional
# conversation_store_id for persisted threads when store=True.
client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    # OCI OpenAI-compatible APIs are routed under /openai/v1.
    base_url="https://inference.generativeai.us-chicago-1.oci.oraclecloud.com/openai/v1",
    project="ocid1.generativeaiproject.oc1.us-chicago-1.amaaaaaaqq2qxyaahfrb6hcw4q67oc3fpyn7fshgkibngzkwwwd2znu3agia",
)

response = client.responses.create(
    # Model ID must be deployed / available in this OCI region.
    model="xai.grok-4",
    tools=[{
        # file_search: retrieve relevant chunks from the vector store, then inject into the prompt.
        "type": "file_search",
        "vector_store_ids": ["vs_ord_w9an5dykqk463cussreiuk4c02new7dumudmyr7ufvjw7dfp"],
        "max_num_results": 2,
    }],
    # Ask the API to embed file_search hit text/scores in the response payload (needed for citation printing below).
    include=["file_search_call.results"],
    # End-user question; the model answers using retrieved context.
    input="What is characterized by swing and blue notes, complex chords?",
    # Persist this turn in OCI conversation_store_id (not the same as the RAG vector store).
    store=False,
)
print("Response:")
print(response.output_text or "No response text returned.")
print()

print("Citations:")
citations_found = False

# Walk structured output: find file_search_call items and print each retrieved chunk.
for item in getattr(response, "output", []) or []:
    if getattr(item, "type", None) != "file_search_call":
        continue

    for idx, result in enumerate(getattr(item, "results", []) or [], start=1):
        citations_found = True
        # SDK may expose file name under different attribute names.
        filename = (
            getattr(result, "filename", None)
            or getattr(result, "file_name", None)
            or getattr(result, "file_id", "unknown_file")
        )
        score = getattr(result, "score", None)
        text = getattr(result, "text", None) or getattr(result, "content", None) or ""

        header = f"[{idx}] {filename}"
        if score is not None:
            header += f" (score={score})"
        print(header)

        if text:
            preview = text.strip().replace("\n", " ")
            print(f"    {preview[:300]}{'...' if len(preview) > 300 else ''}")

if not citations_found:
    print("No citations returned.")
