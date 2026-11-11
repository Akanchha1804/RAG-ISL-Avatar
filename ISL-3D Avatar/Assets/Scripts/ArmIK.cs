// Two-bone analytic IK for the arm (law of cosines), used to put the wrist
// where the recorded signer had it. The clip gives no shoulder or elbow, so
// the elbow direction is chosen rather than measured: down and slightly
// outward, which is where a signing elbow actually sits.
//
// Note on bone layout: the forearm's first child on this model is a sleeve
// helper (J_Sec_*_LowerSleeve_01), not the hand. So every aim and every length
// is taken from an explicitly named bone, never from "child 0".
using UnityEngine;

public static class ArmIK
{
    // Sum of the two segment lengths: the furthest the hand can possibly get
    // from this shoulder.
    public static float Reach(Transform upper, Transform lower, Transform hand)
    {
        if (!upper || !lower || !hand) return 0.5f;
        var l1 = Vector3.Distance(upper.position, lower.position);
        var l2 = Vector3.Distance(lower.position, hand.position);
        if (l1 < 1e-4f) l1 = 0.26f;
        if (l2 < 1e-4f) l2 = 0.24f;
        return l1 + l2;
    }

    public static void Solve(Transform upper, Transform lower, Transform hand, Vector3 target, Vector3 poleHint)
    {
        if (!upper || !lower || !hand) return;

        var shoulder = upper.position;
        var l1 = Vector3.Distance(upper.position, lower.position);
        var l2 = Vector3.Distance(lower.position, hand.position);
        if (l1 < 1e-4f) l1 = 0.26f;
        if (l2 < 1e-4f) l2 = 0.24f;

        var toTarget = target - shoulder;
        if (toTarget.sqrMagnitude < 1e-10f) return;
        var distance = Mathf.Clamp(toTarget.magnitude, Mathf.Abs(l1 - l2) + 1e-3f, l1 + l2 - 1e-3f);
        var dir = toTarget.normalized;

        // Angle at the shoulder between the upper arm and the shoulder->target line.
        var cos = Mathf.Clamp((l1 * l1 + distance * distance - l2 * l2) / (2f * l1 * distance), -1f, 1f);
        var angle = Mathf.Acos(cos);

        // Bend toward the pole, in the plane that contains both.
        var perp = poleHint - dir * Vector3.Dot(poleHint, dir);
        if (perp.sqrMagnitude < 1e-6f) perp = Vector3.Cross(dir, Vector3.up);
        if (perp.sqrMagnitude < 1e-6f) perp = Vector3.forward;
        perp.Normalize();

        var upperDir = (dir * Mathf.Cos(angle) + perp * Mathf.Sin(angle)).normalized;
        Aim(upper, lower, upperDir);

        var elbow = shoulder + upperDir * l1;
        var foreDir = target - elbow;
        if (foreDir.sqrMagnitude > 1e-8f) Aim(lower, hand, foreDir.normalized);
    }

    // Rotate a bone until the named tip bone points along dir. The tip's world
    // position is the measurement, so no local-axis convention is assumed.
    static void Aim(Transform bone, Transform tip, Vector3 dir)
    {
        if (!bone || !tip) return;
        var current = tip.position - bone.position;
        if (current.sqrMagnitude < 1e-8f || dir.sqrMagnitude < 1e-8f) return;
        bone.rotation = Quaternion.FromToRotation(current.normalized, dir.normalized) * bone.rotation;
    }
}
