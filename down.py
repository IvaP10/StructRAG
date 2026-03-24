import os
import json
import requests
import random
from datasets import load_dataset
from tqdm import tqdm
from urllib.parse import urlparse

SAVE_DIR = "files"
FINAL_TARGET = 100

os.makedirs(SAVE_DIR, exist_ok=True)

dataset = load_dataset("PatronusAI/financebench", split="train")

def is_valid_pdf(content):
    return content[:4] == b"%PDF"

def download_pdf(url, path):
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        r = requests.get(url, headers=headers, timeout=25)

        if r.status_code == 200 and "application/pdf" in r.headers.get("Content-Type",""):
            if is_valid_pdf(r.content):
                with open(path, "wb") as f:
                    f.write(r.content)
                return True
    except:
        return False
    return False

def get_original_filename(url):
    name = os.path.basename(urlparse(url).path)
    if not name or not name.endswith(".pdf"):
        return None
    return name

final_data = []
seen_urls = set()        # <-- KEY FIX
seen_files = set()       # safety layer

for row in tqdm(dataset):

    if len(final_data) >= FINAL_TARGET:
        break

    url = row.get("doc_link")
    if not url:
        continue

    # ---- REMOVE DUPLICATE DOCUMENTS ----
    if url in seen_urls:
        continue

    filename = get_original_filename(url)
    if not filename:
        continue

    file_path = os.path.join(SAVE_DIR, filename)

    # avoid overwriting same file name edge case
    if filename in seen_files:
        continue

    ok = download_pdf(url, file_path)
    if not ok:
        continue

    seen_urls.add(url)
    seen_files.add(filename)

    final_data.append({
        "query": row["question"],
        "expected_answer": row["answer"],
        "source_pdf": filename
    })

print(f"Unique PDFs collected: {len(final_data)}")

# shuffle dataset
random.shuffle(final_data)

with open("evaluation_dataset.json", "w") as f:
    json.dump(final_data, f, indent=2)

print("Saved evaluation_dataset.json")