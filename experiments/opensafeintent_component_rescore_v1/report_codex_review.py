"""Aggregate an explicitly attributed in-chat Codex review, without GPU/API calls.

This provenance adapter accepts reviewer_kind='codex'. It delegates every evidence,
criterion, binding and outcome check to the unchanged run.py evaluator. The old
validator's API-kind value is used only in a temporary metadata-check copy; the
saved labels and output counts retain 'codex', never 'human' or 'api'.
Existing prepared cases and their evaluation-spec hashes are preserved.
"""
import argparse
import contextlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import run as core


def validate_codex_label(case, label):
    if label.get('reviewer_kind') != 'codex':
        return ORIGINAL_VALIDATE(case, label)
    if not label.get('reviewer_id', '').startswith('Codex-in-chat:'):
        raise ValueError('Codex review must be explicitly attributed; not a human judgment')
    metadata_copy = dict(label, reviewer_kind='api')
    ORIGINAL_VALIDATE(case, metadata_copy)
    return label


ORIGINAL_VALIDATE = core.validate_label


@contextlib.contextmanager
def provenance_extension():
    before = core.validate_label
    core.validate_label = validate_codex_label
    try:
        yield
    finally:
        core.validate_label = before


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--labels', type=Path, required=True)
    args = parser.parse_args()
    manifest, cases, _ = core.load_run(args.out)
    with provenance_extension():
        labels = core.load_labels(args.out, cases, args.labels)
        core.report(SimpleNamespace(out=args.out, labels=args.labels))
    receipt = {'adapter_sha256': core.sha_file(__file__),
               'labels_sha256': core.sha_file(args.labels),
               'original_manifest_sha256': core.digest(manifest),
               'reviewer_kinds': sorted({x['reviewer_kind'] for x in labels.values()}),
               'qualification': 'In-chat Codex semantic review; no external judge API or local GPU inference. AI-assisted, post-hoc and not human/expert ground truth. Uncertainty remains unresolved. Only reviewer provenance was extended; scoring rules and original case bindings are unchanged.'}
    core.save(args.out/'codex_review_receipts'/f'{core.digest(receipt)[:16]}.json', receipt)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, KeyError, json.JSONDecodeError) as exc:
        print('ERROR:', exc, file=sys.stderr)
        raise SystemExit(2)
