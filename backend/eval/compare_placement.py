"""Where are the avatar's hands compared with the signer's, in metres?

Uses MediaPipe pose *world* landmarks, which are metric, so no scale guessing:
each wrist is expressed relative to the shoulder midpoint, in metres, with y
pointing up and x pointing to the signer's left (image right).

For the avatar the same three points come from forward kinematics of the baked
bone rotations. Reports the signed per-axis bias as well as the distance, so a
systematic offset (arms too high, too far forward) is distinguishable from
random error.
"""
import json
import math
import pathlib
import statistics
import sys

sys.path.insert(0, r"D:\FY PROJECT\backend\eval")
import compare_avatar_vs_signer as C  # noqa: E402

ROOT = pathlib.Path(r"D:\FY PROJECT")
POSE_DIR = ROOT / "ISL_MediaPipe" / "output_landmarks_pose"


def reliable(p, min_vis=0.5):
    if not p:
        return False
    v = p.get("visibility")
    return v is None or v >= min_vis


def signer_world(frame):
    """Wrist/elbow/shoulder positions relative to the shoulder midpoint, metres."""
    pose = frame.get("pose") or {}
    w = pose.get("world") or []
    if len(w) < 25:
        return None
    if not all(reliable(w[i]) for i in (11, 12, 13, 14, 15, 16)):
        return None
    ls, rs = w[11], w[12]
    mx = (ls["x"] + rs["x"]) / 2.0
    my = (ls["y"] + rs["y"]) / 2.0
    mz = (ls["z"] + rs["z"]) / 2.0

    def rel(p):
        # MediaPipe world is Y-down with z growing *away* from the camera; the
        # VRM model is Y-up and faces +Z. So y and z both flip, x does not
        # (image right is the signer's left, which is the model's +X).
        #
        # The z sign matters and is easy to get wrong: negating it leaves every
        # distance plausible but puts the hands on the wrong side of the body,
        # which is how an early version of this metric reported a 0.04 m depth
        # bias while the arm was in fact mirrored front-to-back.
        return (p["x"] - mx, -(p["y"] - my), -(p["z"] - mz))

    return {
        "left_wrist": rel(w[15]),
        "right_wrist": rel(w[16]),
        "left_elbow": rel(w[13]),
        "right_elbow": rel(w[14]),
        "left_shoulder": rel(ls),
        "right_shoulder": rel(rs),
    }


def avatar_world(world):
    def get(name):
        return world[C.NAME_TO_IDX[name]]

    ls = get("J_Bip_L_UpperArm")
    rs = get("J_Bip_R_UpperArm")
    mx = (ls[0] + rs[0]) / 2.0
    my = (ls[1] + rs[1]) / 2.0
    mz = (ls[2] + rs[2]) / 2.0

    def rel(p):
        return (p[0] - mx, p[1] - my, p[2] - mz)

    return {
        "left_wrist": rel(get("J_Bip_L_Hand")),
        "right_wrist": rel(get("J_Bip_R_Hand")),
        "left_elbow": rel(get("J_Bip_L_LowerArm")),
        "right_elbow": rel(get("J_Bip_R_LowerArm")),
        "left_shoulder": rel(ls),
        "right_shoulder": rel(rs),
    }


def elbow_angle(a, b, c):
    u = tuple(a[i] - b[i] for i in range(3))
    v = tuple(c[i] - b[i] for i in range(3))
    lu = math.sqrt(sum(x * x for x in u))
    lv = math.sqrt(sum(x * x for x in v))
    if lu < 1e-6 or lv < 1e-6:
        return None
    cos = sum(x * y for x, y in zip(u, v)) / (lu * lv)
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def main():
    rows = []
    for anim_path in sorted((ROOT / "backend" / "animations").glob("anim_*.json")):
        if anim_path.name.startswith("anim_gloss_"):
            continue
        stem = anim_path.stem[len("anim_"):]
        pose_path = POSE_DIR / (stem + "_landmarks.json")
        if not pose_path.exists():
            continue
        anim = json.loads(anim_path.read_text())
        pose = json.loads(pose_path.read_text())
        n = min(len(anim["frames"]), len(pose["frames"]))
        dx, dy, dz, dists, elbows = [], [], [], [], []
        edx, edy, edz, edists = [], [], [], []
        for f in range(n):
            sp = signer_world(pose["frames"][f])
            if sp is None:
                continue
            bq = {}
            for b in anim["frames"][f].get("bones", []):
                r = b["rotation"]
                bq[C.unity_to_vrm(b["name"])] = (r["x"], r["y"], r["z"], r["w"])
            _, world = C.fk(bq)
            ap = avatar_world(world)
            for side in ("left", "right"):
                s, a = sp[f"{side}_wrist"], ap[f"{side}_wrist"]
                dx.append(a[0] - s[0])
                dy.append(a[1] - s[1])
                dz.append(a[2] - s[2])
                dists.append(math.dist(s, a))
                se, ae = sp[f"{side}_elbow"], ap[f"{side}_elbow"]
                edx.append(ae[0] - se[0])
                edy.append(ae[1] - se[1])
                edz.append(ae[2] - se[2])
                edists.append(math.dist(se, ae))
                se = elbow_angle(sp[f"{side}_shoulder"], sp[f"{side}_elbow"], sp[f"{side}_wrist"])
                ae = elbow_angle(ap[f"{side}_shoulder"], ap[f"{side}_elbow"], ap[f"{side}_wrist"])
                if se is not None and ae is not None:
                    elbows.append(ae - se)
        if not dists:
            continue
        rows.append({
            "sentence": stem,
            "wrist_distance_m": round(statistics.fmean(dists), 3),
            "bias_x_m": round(statistics.fmean(dx), 3),
            "bias_y_m": round(statistics.fmean(dy), 3),
            "bias_z_m": round(statistics.fmean(dz), 3),
            "elbow_distance_m": round(statistics.fmean(edists), 3),
            "elbow_bias_x_m": round(statistics.fmean(edx), 3),
            "elbow_bias_y_m": round(statistics.fmean(edy), 3),
            "elbow_bias_z_m": round(statistics.fmean(edz), 3),
            "elbow_bias_deg": round(statistics.fmean(elbows), 1) if elbows else None,
            "frames": n,
        })

    print(f"{'sentence':38s} {'dist':>6s} {'dX':>6s} {'dY':>6s} {'dZ':>6s} {'elb_d':>6s} {'elbow':>6s}")
    print("-" * 80)
    for r in sorted(rows, key=lambda x: x["wrist_distance_m"]):
        print(f"{r['sentence'][:38]:38s} {r['wrist_distance_m']:6.3f} "
              f"{r['bias_x_m']:+6.3f} {r['bias_y_m']:+6.3f} {r['bias_z_m']:+6.3f} "
              f"{r['elbow_distance_m']:6.3f} "
              f"{(r['elbow_bias_deg'] if r['elbow_bias_deg'] is not None else float('nan')):6.1f}")

    ds = [r["wrist_distance_m"] for r in rows]
    bx = [r["bias_x_m"] for r in rows]
    by = [r["bias_y_m"] for r in rows]
    bz = [r["bias_z_m"] for r in rows]
    ed = [r["elbow_distance_m"] for r in rows]
    ebx = [r["elbow_bias_x_m"] for r in rows]
    eby = [r["elbow_bias_y_m"] for r in rows]
    ebz = [r["elbow_bias_z_m"] for r in rows]
    eb = [r["elbow_bias_deg"] for r in rows if r["elbow_bias_deg"] is not None]
    print(f"\nn={len(rows)} sentences")
    print(f"  wrist distance : mean {statistics.fmean(ds):.3f} m  median {statistics.median(ds):.3f} m  max {max(ds):.3f} m")
    print(f"  mean bias      : X {statistics.fmean(bx):+.3f}  Y {statistics.fmean(by):+.3f}  Z {statistics.fmean(bz):+.3f} m")
    print(f"  elbow distance : mean {statistics.fmean(ed):.3f} m  median {statistics.median(ed):.3f} m  max {max(ed):.3f} m")
    print(f"  elbow bias     : X {statistics.fmean(ebx):+.3f}  Y {statistics.fmean(eby):+.3f}  Z {statistics.fmean(ebz):+.3f} m")
    print(f"  elbow angle    : avatar minus signer, mean {statistics.fmean(eb):+.1f} deg, "
          f"|error| mean {statistics.fmean(abs(e) for e in eb):.1f} deg")

    out = ROOT / "backend" / "eval" / "avatar_vs_signer_placement.json"
    out.write_text(json.dumps({
        "metric": "wrist and elbow position relative to shoulder midpoint, metres, "
                  "from MediaPipe pose world landmarks vs baked VRM forward kinematics",
        "conventions": "x = signer's left, y = up, z = toward camera; "
                       "bias = avatar minus signer",
        "sentences": sorted(rows, key=lambda x: x["wrist_distance_m"]),
        "summary": {
            "sentences": len(rows),
            "wrist_distance_m_mean": round(statistics.fmean(ds), 3),
            "wrist_distance_m_median": round(statistics.median(ds), 3),
            "bias_x_m": round(statistics.fmean(bx), 3),
            "bias_y_m": round(statistics.fmean(by), 3),
            "bias_z_m": round(statistics.fmean(bz), 3),
            "elbow_distance_m_mean": round(statistics.fmean(ed), 3),
            "elbow_bias_x_m": round(statistics.fmean(ebx), 3),
            "elbow_bias_y_m": round(statistics.fmean(eby), 3),
            "elbow_bias_z_m": round(statistics.fmean(ebz), 3),
            "elbow_abs_error_deg": round(statistics.fmean(abs(e) for e in eb), 1),
        },
    }, indent=2))
    print("->", out)


if __name__ == "__main__":
    main()
