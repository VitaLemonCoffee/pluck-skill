"""Print ids of items where some model turn stopped at the output-token cap (done_reason == 'length')."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__file__))
from analyze import load
for r in load(sys.argv[1]):
    if any(t.get("done_reason") == "length" for t in r["turns"]):
        print(r["id"])
