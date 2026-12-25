"""One static HTML page a family can read on a phone: what to ask, whom, and why."""

from __future__ import annotations

import argparse
from html import escape
from pathlib import Path

from .pipeline import check_pack, read_pack
from .policy import policy_for
from .rules import ACCURACY_NOTE
from .schema import DocKind, Flag, Group, PageRef, Policy, load_manifest

# Ordered by when the family has to act: before discharge first, nothing to do last.
SECTIONS: tuple[tuple[Group, str, str, str], ...] = (
    (Group.ASK_HOSPITAL, "Ask the hospital before you leave", "to ask the hospital", "ask"),
    (Group.MISMATCH, "Check before you file the claim", "to check before filing", "check"),
    (Group.CANNOT_READ, "Please look at the paper yourself", "we could not read", "look"),
    (Group.INFO, "For your information", "for information", "info"),
)
DOC_LABELS = {
    DocKind.DISCHARGE_SUMMARY: "Discharge summary",
    DocKind.BILL: "Bill",
    DocKind.PRESCRIPTION: "Prescription",
}
PRIVACY = "This check does not send your papers to the insurer or the hospital."
LIMITS = "This is a list of questions to ask, not legal or medical advice."
NOTHING = (
    "We found nothing to ask about on these pages. This is not a promise that the claim will be"
    " paid; the insurer still decides."
)

# Same look as the web app, with system fonts only: the file opens offline and loads nothing.
_CSS = """
body{font:16px/1.55 "Hanken Grotesk",system-ui,-apple-system,"Segoe UI",sans-serif;margin:0 auto;
max-width:660px;padding:20px 16px 32px;color:#16171a;background:#f4f4f1;
background-image:linear-gradient(rgba(43,75,214,.07) 1px,transparent 1px),
linear-gradient(90deg,rgba(43,75,214,.07) 1px,transparent 1px);background-size:28px 28px}
h1{font-size:1.55em;font-weight:500;letter-spacing:-.03em;line-height:1.15;margin:8px 0 6px}
h2{font-size:1.05em;font-weight:500;letter-spacing:-.01em;margin:26px 0 10px}
.meta,.where,footer,.summary{font-family:ui-monospace,"SFMono-Regular",Menlo,monospace}
.meta,.where,footer{color:#5b5e66;font-size:.76em}
.summary{font-size:.82em;font-weight:500;margin:14px 0;padding:10px 12px;background:#fff;
border:1px solid rgba(22,23,26,.12)}
.card{background:#fff;border:1px solid rgba(22,23,26,.12);border-left:4px solid #5b6b70;
padding:12px 14px;margin:0 0 10px;
box-shadow:0 1px 0 rgba(22,23,26,.06),3px 5px 0 rgba(22,23,26,.12)}
.ask{border-left-color:#b8323a}.check{border-left-color:#a86a12}
.look{border-left-color:#2b4bd6}.info{border-left-color:#5b6b70}
.reason{margin:0 0 6px}q{background:#fbf2e2;padding:0 3px}
details{margin-top:8px;font-size:.9em;border-top:1px dashed rgba(22,23,26,.12);padding-top:6px}
summary{color:#0c4a5a;cursor:pointer}details p{font-family:Georgia,serif;font-style:italic}
footer{border-top:1px dashed rgba(22,23,26,.22);margin-top:26px;padding-top:10px}
@media print{body{background:#fff}.card{box-shadow:none}}
"""


def _page_labels(pages: list[PageRef]) -> dict[str, str]:
    return {p.page_id: f"{DOC_LABELS[p.kind]}, page {i}" for i, p in enumerate(pages, 1)}


def _card(flag: Flag, css: str, policy: Policy, labels: dict[str, str]) -> str:
    parts = [f'<div class="card {css}">', f'<p class="reason">{escape(flag.reason)}</p>']
    # A bare "yes"/"no" is our normalised answer, not text from the paper.
    if flag.evidence and flag.evidence.strip().casefold() not in ("yes", "no"):
        parts.append(f"<div>On the paper: <q>{escape(flag.evidence)}</q></div>")
    parts.append(f'<div class="where">{escape(labels.get(flag.page_id, flag.page_id))}</div>')
    clause = next((c for c in policy.clauses.values() if c.clause_id == flag.clause_id), None)
    if clause is not None:
        where = (
            "in your policy wording"
            if clause.page is None
            else f"page {clause.page} of the wording"
        )
        parts.append(
            f"<details><summary>Your policy: {escape(clause.title)} ({escape(clause.clause_id)},"
            f" {where})</summary><p>{escape(clause.text)}</p></details>"
        )
    parts.append("</div>")
    return "".join(parts)


def render_report(
    flags: list[Flag], policy: Policy, pages: list[PageRef], not_checked: list[str] = ()
) -> str:
    """Render flags as a self-contained HTML page with no scripts.

    not_checked: names of photos left out because they are not a claim paper we check.
    """
    labels = _page_labels(pages)
    order = {p.page_id: i for i, p in enumerate(pages)}
    counts, body = [], []
    for group, heading, count_label, css in SECTIONS:
        group_flags = sorted(
            (f for f in flags if f.group is group), key=lambda f: order.get(f.page_id, 0)
        )
        if not group_flags:
            continue
        counts.append(f"{len(group_flags)} {count_label}")
        body.append(f"<h2>{heading}</h2>")
        body.extend(_card(f, css, policy, labels) for f in group_flags)
    summary = ", ".join(counts) if counts else NOTHING
    if not_checked:
        body.append("<h2>Not checked</h2>")
        body.append(
            '<div class="card info"><p class="reason">These photos do not look like a discharge'
            " summary, a hospital bill or a prescription, so nothing on them was checked:"
            f" {escape(', '.join(not_checked))}.</p></div>"
        )
    checked = f"{len(pages)} page checked" if len(pages) == 1 else f"{len(pages)} pages checked"
    return (
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>Claim paper check</title><style>{_CSS}</style></head><body>"
        "<h1>Claim paper check</h1>"
        f'<div class="meta">{escape(policy.insurer)}: {escape(policy.product)}'
        f" ({escape(policy.uin)}), {checked}</div>"
        f'<p class="summary">{escape(summary)}</p>'
        + "".join(body)
        + f"<footer><p>{escape(ACCURACY_NOTE)}</p><p>{LIMITS}</p><p>{PRIVACY}</p></footer>"
        "</body></html>\n"
    )


def main(argv: list[str] | None = None) -> int:
    from .reader import GatedReader, RecordingStore, ReplayBackend

    parser = argparse.ArgumentParser(description="Write the family report for one claim pack.")
    parser.add_argument("--pack", type=Path, required=True, help="pack folder with pack.json")
    parser.add_argument("--recordings", type=Path, required=True, help="recorded model outputs")
    parser.add_argument("--reads", choices=("ab", "a", "b"), default="ab")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    manifest = load_manifest(args.pack / "pack.json")
    policy = policy_for(manifest.policy_uin)
    reader = GatedReader(ReplayBackend(RecordingStore(args.recordings)), reads=args.reads)
    flags = check_pack(read_pack(args.pack, manifest, reader), policy)
    args.out.write_text(render_report(flags, policy, manifest.pages), encoding="utf-8")
    print(f"Wrote {args.out} with {len(flags)} flags.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
