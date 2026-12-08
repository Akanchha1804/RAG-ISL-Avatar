"""Fail a deployment that cannot sign every gloss the corpus emits.

The avatar only plays `anim_gloss_<token>.json`. A host checkout can have all
of them while the running container has none (the production image was built
before the bakes, or `backend/animations` is not mounted). This asks the live
backend what it can actually serve and exits non-zero on any gap.

    python scripts/verify_live_coverage.py --base-url http://127.0.0.1:8001
    python scripts/verify_live_coverage.py --base-url http://localhost:8080

Run it after a deploy and before a demo. It is read-only.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request


def fetch_coverage(base_url: str, timeout: float) -> dict:
    url = base_url.rstrip("/") + "/api/coverage"
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.load(response)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
        help="Backend origin the browser uses (default: http://127.0.0.1:8000)",
    )
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args(argv)

    try:
        coverage = fetch_coverage(args.base_url, args.timeout)
    except urllib.error.HTTPError as error:
        if error.code == 404:
            print(
                "[coverage] /api/coverage returned 404: the running backend is "
                "older than this checkout. Rebuild/restart it.",
                file=sys.stderr,
            )
        else:
            print(f"[coverage] HTTP {error.code} from {args.base_url}", file=sys.stderr)
        return 2
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        print(f"[coverage] cannot reach {args.base_url}: {error}", file=sys.stderr)
        return 2

    missing = coverage.get("missing_glosses") or []
    unique = coverage.get("unique_glosses", 0)
    covered = coverage.get("covered_glosses", 0)

    print(f"[coverage] backend: {args.base_url}")
    print(f"[coverage] animations dir: {coverage.get('animations_dir')}")
    print(f"[coverage] sentences: {coverage.get('sentences')}")
    print(f"[coverage] canonical tokens: {coverage.get('canonical_tokens')}")
    print(f"[coverage] unique glosses: {unique} (covered: {covered})")
    print(f"[coverage] bake files: {coverage.get('bake_files')}")

    if missing or covered != unique:
        print(f"[coverage] MISSING {len(missing)} gloss(es): {', '.join(missing)}")
        per_sentence = coverage.get("sentences_with_missing") or {}
        for sentence, tokens in list(per_sentence.items())[:20]:
            print(f"  - {sentence}: {', '.join(tokens)}")
        return 1

    print("[coverage] OK: every canonical corpus gloss has a baked avatar clip")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
