import asyncio, csv, sys, time
import httpx

URL = "http://127.0.0.1:8000/ask"

async def main(total=500, parallel=20):
    with open("questions.csv", encoding="utf-8-sig") as f:
        questions = [r["question"] for r in csv.DictReader(f)]
    times, errors = [], 0
    limit = asyncio.Semaphore(parallel)

    async def one(client, i):
        nonlocal errors
        async with limit:
            start = time.perf_counter()
            try:
                r = await client.post(URL, json={"question": questions[i % len(questions)]})
                r.raise_for_status()
                times.append(time.perf_counter() - start)
            except httpx.HTTPError:
                errors += 1

    async with httpx.AsyncClient(timeout=120) as client:
        start = time.perf_counter()
        await asyncio.gather(*(one(client, i) for i in range(total)))
        elapsed = time.perf_counter() - start

    times.sort()
    p95 = f"{times[int(len(times) * 0.95)] * 1000:.0f} ms" if times else "n/a"
    print(f"Successful QPS: {len(times) / elapsed:.1f}  p95: {p95}  errors: {errors}")

asyncio.run(main(*map(int, sys.argv[1:3])))
