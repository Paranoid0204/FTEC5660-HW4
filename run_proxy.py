"""Run the full hw4.py pipeline with the deterministic reader instead of the API generator."""
from __future__ import annotations

import sys

import hw4
import proxy_reader

hw4.generate = lambda question, chunks: proxy_reader.answer(question, chunks)

if __name__ == "__main__":
    sys.argv = ["hw4.py", "--data-folder", "public_test", "--output", "results_proxy.csv"]
    hw4.main()
