"""queue_add.py ID…: add ideas to results/ideas/queue.txt and re-sort the ideas that have not
started yet by prior (predicted Δ, then P(win); baselines and unranked ids last)."""
import csv
import pathlib
import sys

HERE = pathlib.Path(__file__).parent
Q = HERE / "results" / "ideas" / "queue.txt"
P = {r["id"]: r for r in csv.DictReader(open(HERE.parent / "research" / "idea_priors.tsv"), delimiter="\t")}
f = lambda x: float(x) if x else 0.0


def key(i):
    r = P.get(i)
    if r and r["kind"] in "EX":
        return (0, f(r["d_pred"]), -f(r["p_win"]))
    return (1, 0.0, int(i))


q = Q.read_text().split()
started = [i for i in q if (HERE / "results" / "ideas" / i).is_dir()]
waiting = [i for i in q if i not in started] + [i for i in sys.argv[1:] if i not in q]
waiting = sorted(dict.fromkeys(waiting), key=key)
Q.write_text("\n".join(started + waiting) + "\n")
print(len(started), "started;", len(waiting), "waiting:", " ".join(waiting[:20]), "…")
