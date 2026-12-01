"""Retrieval eval: does the right subsection land in the top 5? Compares vector-only vs hybrid. No API calls."""
from embed import vector_search
from search import hybrid_search

# (question, citation a tax adviser would expect)
GOLD = [
    ("what counts as earnings from employment", "ITEPA s.62(2)"),
    ("what does money's worth mean", "ITEPA s.62(3)"),
    ("wholly, exclusively and necessarily", "ITEPA s.336(1)"),
    ("is a company car taxable", "ITEPA s.120(1)"),
    ("what is a full-time working director", "ITEPA s.67(2)"),
    ("material interest in a company", "ITEPA s.68(1)"),
    ("is ordinary commuting deductible", "ITEPA s.338(2)"),
    ("temporary workplace 24 month rule", "ITEPA s.339(5)"),
    ("termination payment £30,000 threshold", "ITEPA s.403(1)"),
    ("payments on death or disability exempt", "ITEPA s.406(1)"),
    ("can I deduct travel from home to my permanent workplace", "ITEPA s.338(2)"),  # known miss, see README
]

if __name__ == "__main__":
    vec_hits = hyb_hits = 0
    for q, want in GOLD:
        v = want in [c for c, _ in vector_search(q, 5)]
        h = want in [c["citation"] for c in hybrid_search(q, 5)]
        vec_hits, hyb_hits = vec_hits + v, hyb_hits + h
        print(f"{'✓' if v else '✗'} vec  {'✓' if h else '✗'} hybrid  {want:16} {q}")
    print(f"\nhit@5  vector {vec_hits}/{len(GOLD)}   hybrid {hyb_hits}/{len(GOLD)}")
