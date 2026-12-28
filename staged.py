import asyncio, csv, os, sys, time
import httpx

URL = "http://127.0.0.1:8000/ask"

async def run(questions, parallel, total, cache_on):
    times, errors = [], 0
    limit = asyncio.Semaphore(parallel)

    async def one(client, i):
        nonlocal errors
        question = questions[i % len(questions)]
        if not cache_on:  # a unique suffix avoids cache hits
            question += f" ref{time.time_ns()}{i}"
        async with limit:
            start = time.perf_counter()
            try:
                r = await client.post(URL, json={"question": question})
                r.raise_for_status()
                times.append(time.perf_counter() - start)
            except httpx.HTTPError:
                errors += 1

    async with httpx.AsyncClient(timeout=180) as client:
        start = time.perf_counter()
        await asyncio.gather(*(one(client, i) for i in range(total)))
        elapsed = time.perf_counter() - start
    times.sort()
    p95 = round(times[int(len(times) * 0.95)] * 1000) if times else ""
    return round(len(times) / elapsed, 1), p95, errors

async def main(label):
    with open("questions.csv", encoding="utf-8-sig") as f:
        questions = [r["question"] for r in csv.DictReader(f)]
    new = not os.path.exists("results.csv")
    with open("results.csv", "a", newline="") as f:
        out = csv.writer(f)
        if new:
            out.writerow(["mode", "cache", "parallel", "requests", "qps", "p95_ms", "errors"])
        for cache_on in (True, False):
            for parallel in (1, 2):
                total = parallel * 10
                row = [label, "on" if cache_on else "off", parallel, total,
                       *await run(questions, parallel, total, cache_on)]
                out.writerow(row)
                print(row)

asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "real"))
