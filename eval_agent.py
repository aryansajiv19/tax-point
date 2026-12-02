"""Agent eval (calls Claude, costs money). Questions were written before the agent was first run; don't tune on them.
search = expected citation in hybrid top 5.  agent = expected citation cited in the final, reviewed answer."""
from concurrent.futures import ThreadPoolExecutor

from agent import NO_ANSWER, cited_numbers, research
from search import hybrid_search

GOLD = [  # None = not in the index, should refuse
    ("my boss paid me back for costs on a work trip, is that treated as pay", "ITEPA s.72(1)"),
    ("can I claim the cost of flying out to start a job abroad", "ITEPA s.341(1)"),
    ("I work for two companies in one group, can I claim for going between them", "ITEPA s.340(1)"),
    ("how much redundancy money can I get before tax", "ITEPA s.403(1)"),
    ("does my husband count as my relative when working out my stake in the firm", "ITEPA s.68(5)"),
    ("is a payout for hurt feelings treated as being for an injury", "ITEPA s.406(2)"),
    ("what is a post that exists whoever fills it", "ITEPA s.5(3)"),
    ("I am at a client site for three years, is it still a temporary place of work", "ITEPA s.339(5)"),
    ("my firm bans me from using its car at weekends, does that matter", "ITEPA s.118(1)"),
    ("my dad employs me and lends me a car as a family favour", "ITEPA s.117(2)"),
    ("can I deduct travel from home to my permanent workplace", "ITEPA s.338(2)"),  # the old known miss, not held out
    ("what is the corporation tax rate", None),
    ("how much national insurance do I pay", None),
]


def run(item):
    q, want = item
    answer, sources, steps = research(q)
    cited = [sources[n]["citation"] for n in cited_numbers(answer)]
    agent = answer == NO_ANSWER if want is None else want in cited
    search = None if want is None else want in [c["citation"] for c in hybrid_search(q)]
    return q, want, search, agent, len(steps), len(sources), cited


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as pool:
        rows = list(pool.map(run, GOLD))
    for q, want, search, agent, n, read, cited in rows:
        print(f"{'-' if search is None else '✓' if search else '✗'} search {'✓' if agent else '✗'} agent "
              f"{n:2} steps {read:2} read  {want or '(refuse)':15} {q}" + ("" if agent else f"\n     cited {cited}"))
    new = rows[:10]
    print(f"\n10 new questions: search {sum(r[2] for r in new)}/10, agent {sum(r[3] for r in new)}/10"
          f"   refusals: {sum(r[3] for r in rows[11:])}/2")
