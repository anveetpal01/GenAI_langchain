"""Retriever check (testing checklist A1-A2).

Runs only the retriever (no LLM, no cost) on questions whose answer you
know the location of in the video, and shows where the answer was found.

Run from backend/:
    ..\\venv\\Scripts\\python.exe -m scripts.check_retrieval
"""

import os

os.environ.setdefault("RERANK_ENABLED", "false")  # same as the server (t3.small)

from app.indexing import load_index  # noqa: E402
from app.retrieval import retrieve  # noqa: E402

VIDEO_ID = "IYFzj-7wGA0"

# (question, (start_s, end_s)): where in the video the answer is.
# Note these by watching the video. 8:00 = 480 seconds.
CASES = [
    ("What does he say about anger?", (470, 520)),
    ("What does he say about mind?", (90, 110)),
    ("Your third question?", (460, 500)),
]


def overlaps(chunk, start: float, end: float) -> bool:
    """Does this chunk's time range touch the answer's time range?"""
    return chunk.start_s <= end and chunk.end_s >= start


def main() -> None:
    index = load_index(VIDEO_ID)
    if index is None:
        raise SystemExit(f"{VIDEO_ID} is not indexed locally. Ask one question about it first.")

    found_count = 0
    for question, (start, end) in CASES:
        result = retrieve(index, question)
        print(f"\nQ: {question}   (answer at {start}-{end}s)")

        first_rank = None
        for rank, scored in enumerate(result.chunks, start=1):
            hit = overlaps(scored.chunk, start, end)
            if hit and first_rank is None:
                first_rank = rank
            mark = "[x]" if hit else "[ ]"
            print(f"  {rank}. {mark} {scored.chunk.timestamp:13} sim={scored.similarity:.2f}  {scored.chunk.text[:70]}")

        if first_rank:
            found_count += 1
            print(f"  -> found, at rank {first_rank}")
        else:
            print("  -> NOT found in top results")

    print(f"\nRecall: {found_count}/{len(CASES)} questions found their answer")


if __name__ == "__main__":
    main()