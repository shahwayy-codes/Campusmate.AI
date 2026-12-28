import csv
from app.rag import Index

index = Index()
with open("questions.csv", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

top1 = top3 = refused = 0
known = [r for r in rows if r["source"]]
unknown = [r for r in rows if not r["source"]]
for row in known:
    found = [c["source"] for c in index.search(row["question"], k=3)]
    top1 += found[:1] == [row["source"]]
    top3 += row["source"] in found
    if found[:1] != [row["source"]]:
        print(f"MISS: {row['question']} -> got {found}, expected {row['source']}")
for row in unknown:
    if index.search(row["question"]):
        print(f"NOT REFUSED: {row['question']}")
    else:
        refused += 1

print(f"Answerable: {len(known)}  top-1: {top1/len(known):.0%}  top-3: {top3/len(known):.0%}")
if unknown:
    print(f"Unrelated: {len(unknown)}  refused before the LLM: {refused/len(unknown):.0%}")
