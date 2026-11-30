"""Manual vs AI-assisted time per object in the five-domain sessions (report §5.3d).
round2/ = main result (29 Nov), round1/ = first round (28 Nov). An image that was re-opened and saved again counts
once (its first session).   python eval/results/user_study/five_domains/summarize.py"""
import csv, glob, os
here = os.path.dirname(os.path.abspath(__file__))
for rnd in ("round2", "round1"):
    tot = {"manual": [0.0, 0], "assisted": [0.0, 0]}
    print(f"\n{rnd}: {'domain':12s} {'manual s/obj':>12s} {'assisted s/obj':>14s} {'saved':>7s}")
    for f in sorted(glob.glob(os.path.join(here, rnd, "*_sessions.csv"))):
        seen, agg = set(), {"manual": [0.0, 0], "assisted": [0.0, 0]}
        for r in csv.DictReader(open(f)):
            if r["image_id"] in seen:
                continue
            seen.add(r["image_id"])
            agg[r["mode"]][0] += float(r["duration_s"]); agg[r["mode"]][1] += int(r["n_final"])
        for m in agg:
            tot[m] = [tot[m][0] + agg[m][0], tot[m][1] + agg[m][1]]
        sm, sa = agg["manual"][0] / agg["manual"][1], agg["assisted"][0] / agg["assisted"][1]
        print(f"        {os.path.basename(f)[:-13]:12s} {sm:12.2f} {sa:14.2f} {100 * (1 - sa / sm):6.1f}%")
    sm, sa = tot["manual"][0] / tot["manual"][1], tot["assisted"][0] / tot["assisted"][1]
    print(f"        {'pooled':12s} {sm:12.2f} {sa:14.2f} {100 * (1 - sa / sm):6.1f}%")
