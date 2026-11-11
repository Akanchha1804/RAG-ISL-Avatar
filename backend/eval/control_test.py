"""Control test for the avatar-vs-signer handshape metric.

If the metric is meaningful, an avatar animation correlated against its own
signer's landmarks must score far higher than the same animation correlated
against a *different* sign's landmarks.

Builds per-gloss angle time series for both sides, then compares:

    matched    : avatar(gloss g) vs landmarks(gloss g)
    mismatched : avatar(gloss g) vs landmarks(gloss perm(g))

Folds the result into eval/avatar_vs_signer.json under "control".

Usage:
    python eval/control_test.py
"""
import json
import pathlib
import statistics
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare_avatar_vs_signer as C  # noqa: E402

REPORT = HERE / "avatar_vs_signer.json"

series = {}  # (gloss, side, key) -> {"lm": [...], "av": [...]}
glosses = []

for gloss, lp, ap in C.iter_gloss_pairs():
    lm = json.loads(lp.read_text())
    an = json.loads(ap.read_text())
    n = min(len(lm["frames"]), len(an["frames"]))
    if n < 5:
        continue
    glosses.append(gloss)
    for f in range(n):
        for side, (la, aa) in C.frame_channels(
                lm["frames"][f], an["frames"][f],
                lm.get("width", 1.0), lm.get("height", 1.0)).items():
            for key in la:
                if la[key] is None or aa.get(key) is None:
                    continue
                s = series.setdefault((gloss, side, key), {"lm": [], "av": []})
                s["lm"].append(la[key])
                s["av"].append(aa[key])


def mean_r(pairs):
    rs = [r for r in (C.pearson(a, b) for a, b in pairs) if r is not None]
    if not rs:
        return None, None, 0
    return round(statistics.fmean(rs), 3), round(statistics.median(rs), 3), len(rs)


matched = [(s["av"], s["lm"]) for s in series.values()]
print("MATCHED  (same gloss):", mean_r(matched))

# Pair each gloss with the one half the list away, so no gloss is ever
# compared with itself.
half = len(glosses) // 2
perm = {g: glosses[(i + half) % len(glosses)] for i, g in enumerate(glosses)}
mismatched = []
for (g, side, key), s in series.items():
    partner = series.get((perm[g], side, key))
    if not partner:
        continue
    n = min(len(s["av"]), len(partner["lm"]))
    if n >= 3:
        mismatched.append((s["av"][:n], partner["lm"][:n]))
print("MISMATCH (other sign):", mean_r(mismatched))

per_joint = {}
print("\nper-joint mean r  (matched / mismatched):")
for key in sorted({k[2] for k in series}):
    m = [(s["av"], s["lm"]) for (g, side, k), s in series.items() if k == key]
    mm = []
    for (g, side, k), s in series.items():
        if k != key:
            continue
        partner = series.get((perm[g], side, k))
        if not partner:
            continue
        n = min(len(s["av"]), len(partner["lm"]))
        if n >= 3:
            mm.append((s["av"][:n], partner["lm"][:n]))
    rm, _, _ = mean_r(m)
    rn, _, _ = mean_r(mm)
    per_joint[f"{key[0]}.{key[1]}"] = {"matched_r": rm, "mismatched_r": rn}
    print(f"  {key[0]}.{key[1]:5s} matched={rm}  mismatched={rn}")

m_mean, m_med, m_n = mean_r(matched)
x_mean, x_med, x_n = mean_r(mismatched)
report = json.loads(REPORT.read_text())
report["control"] = {
    "method": "pair each gloss's avatar animation with a different gloss's "
              "signer landmarks (offset by half the list) and re-correlate",
    "matched_mean_r": m_mean,
    "matched_median_r": m_med,
    "matched_series": m_n,
    "mismatched_mean_r": x_mean,
    "mismatched_median_r": x_med,
    "mismatched_series": x_n,
    "per_joint": per_joint,
}
REPORT.write_text(json.dumps(report, indent=2))
print("\ncontrol written into", REPORT)
