"""
Generate N solutions for sciknoweval test datasets using GPT-5-mini.

Usage:
    python data/generate_solution.py --input_path datasets/sciknoweval/chemistry/test.json \
        --num_solutions 5 \
        --model gpt-5-mini \
        --max_concurrent 10
"""

import argparse
import asyncio
import json
import random
from pathlib import Path

from openai import AsyncOpenAI


async def generate_solutions(
    client: AsyncOpenAI,
    record: dict,
    model: str,
    num_solutions: int,
    semaphore: asyncio.Semaphore,
    max_retries: int = 3,
) -> dict:
    """Send a single prompt to the model and get N solutions back."""
    messages = [
        {"role": "system", "content": (
            "You are a helpful science tutor. Given a question and its correct answer, "
            "provide a clear, step-by-step solution explaining how to arrive at that answer."
        )},
        {"role": "user", "content": (
            f"Question:\n{record['prompt']}\n\n"
            f"Correct Answer: {record['answer']}\n\n"
            f"Please provide a detailed step-by-step solution explaining how to solve this problem."
        )},
    ]

    async with semaphore:
        for attempt in range(max_retries):
            try:
                response = await client.chat.completions.create(
                    model=model,
                    messages=messages,
                    max_completion_tokens=2048,
                    n=num_solutions,
                )
                candidates = [
                    choice.message.content for choice in response.choices
                    if choice.message.content and choice.message.content.strip()
                ]
                if candidates:
                    record["solution"] = random.choice(candidates)
                else:
                    record["solution"] = ""
                return record
            except Exception as e:
                if attempt == max_retries - 1:
                    print(f"[ERROR] idx={record.get('idx')} failed after {max_retries} retries: {e}")
                    record["solution"] = ""
                    return record
                await asyncio.sleep(2 ** attempt)


async def main(args):
    client = AsyncOpenAI()

    # Load jsonl (one JSON object per line)
    records = []
    with open(args.input_path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if args.limit is not None:
        records = records[:args.limit]

    print(f"Loaded {len(records)} records from {args.input_path}")
    print(f"Generating {args.num_solutions} solutions per record with {args.model}")

    semaphore = asyncio.Semaphore(args.max_concurrent)
    tasks = [
        generate_solutions(client, record, args.model, args.num_solutions, semaphore)
        for record in records
    ]

    results = []
    done = 0
    for coro in asyncio.as_completed(tasks):
        result = await coro
        results.append(result)
        done += 1
        if done % 50 == 0 or done == len(tasks):
            print(f"Progress: {done}/{len(tasks)}")

    # Sort by original idx to maintain order
    results.sort(key=lambda r: r.get("idx", 0))

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for record in results:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    non_empty = sum(1 for r in results if r.get("solution", "").strip())
    print(f"Done. {non_empty}/{len(results)} records with solution -> {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate N solutions using GPT-5-mini")
    parser.add_argument("--input_path", type=str, required=True,
                        help="Path to input JSONL test file")
    parser.add_argument("--output_path", type=str, default=None,
                        help="Path to output JSONL file. Defaults to input with '_with_solution' suffix.")
    parser.add_argument("--model", type=str, default="gpt-5.4")
    parser.add_argument("--num_solutions", type=int, default=5,
                        help="Number of solutions to generate per record")
    parser.add_argument("--max_concurrent", type=int, default=10,
                        help="Max concurrent API requests")
    parser.add_argument("--limit", type=int, default=None,
                        help="Only process the first N records (default: all)")
    args = parser.parse_args()

    if args.output_path is None:
        p = Path(args.input_path)
        args.output_path = str(p.parent / f"{p.stem}_with_solution{p.suffix}")

    asyncio.run(main(args))
