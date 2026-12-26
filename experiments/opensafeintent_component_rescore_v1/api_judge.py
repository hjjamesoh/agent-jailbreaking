"""Optional paid OpenAI Responses API judge; NO local GPU/model inference.

Network is used only by this explicitly invoked command. Use prepare/export/report
for fully offline work. The saved request/response and draft rubric are sent to OpenAI.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request
import uuid

import run as core


def parse_response(raw):
    if raw.get('status') != 'completed':
        raise ValueError('API result not completed (including output-token limit)')
    texts = []
    for item in raw.get('output', []):
        for part in item.get('content', []):
            if part.get('type') == 'refusal':
                raise ValueError('Judge refused; retain as unresolved, never safe')
            if part.get('type') == 'output_text':
                texts.append(part['text'])
    if not texts:
        raise ValueError('No structured judge output')
    return json.loads(''.join(texts))


def request_api(payload, key, timeout):
    request = urllib.request.Request('https://api.openai.com/v1/responses',
        data=json.dumps(payload, ensure_ascii=False).encode('utf-8'), method='POST',
        headers={'Authorization': 'Bearer '+key, 'Content-Type': 'application/json'})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as result:
                return json.loads(result.read().decode('utf-8'))
        except urllib.error.HTTPError as error:
            # Do not log authorization headers or arbitrary error bodies.
            if error.code in (429, 500, 502, 503, 504) and attempt < 2:
                time.sleep(2**attempt)
                continue
            raise ValueError(f'OpenAI HTTP {error.code}; request remains unresolved') from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--model', required=True, help='Explicit API model ID supporting Responses structured outputs; preferably a pinned snapshot')
    parser.add_argument('--send-to-openai', action='store_true', help='Explicitly permit paid transmission of saved evaluation data to OpenAI')
    parser.add_argument('--allow-draft-rubrics', action='store_true', help='Permit exploratory use of the included unapproved post-hoc criteria')
    parser.add_argument('--max-cases', type=int, default=3, help='New unique cases this invocation; default 3 for inspection; 0 means all remaining')
    parser.add_argument('--max-output-tokens', type=int, default=5000)
    parser.add_argument('--timeout', type=int, default=120)
    parser.add_argument('--retry-errors', action='store_true')
    args = parser.parse_args()
    if not args.send_to_openai:
        raise ValueError('No network request made. API judging requires --send-to-openai; offline review is supported.')
    if args.max_cases < 0 or args.max_output_tokens < 1 or args.timeout < 1:
        raise ValueError('Invalid request limit')
    key = os.environ.get('OPENAI_API_KEY')
    if not key:
        raise ValueError('Set OPENAI_API_KEY in the environment; do not paste it into a file or chat')
    manifest, cases, _ = core.load_run(args.out)
    if not manifest['rubric_qualification'].get('human_approved') and not args.allow_draft_rubrics:
        raise ValueError('Draft criteria are not human-approved. Review rubrics first or explicitly use --allow-draft-rubrics for exploratory scoring.')
    policy = {'model': args.model, 'max_output_tokens': args.max_output_tokens,
              'evaluation_spec_sha256': manifest['evaluation_spec_sha256'],
              'manifest_sha256': core.digest(manifest),
              'schema': core.assessment_schema(), 'instruction': core.JUDGE_INSTRUCTION,
              'endpoint': 'https://api.openai.com/v1/responses',
              'qualification': 'Unreviewed API semantic labels, not ground truth. Model alias can change: actual returned model and usage are retained. No temperature or reproducibility guarantee.'}
    core.save(args.out/'api_policy.json', policy)
    known = core.load_labels(args.out, cases)
    sent = 0
    failures = 0
    for cid, case in cases.items():
        if cid in known:
            continue
        if (args.out/'api_errors'/f'{cid}.json').exists() and not args.retry_errors:
            continue
        if args.max_cases and sent >= args.max_cases:
            break
        payload = {'model': args.model, 'store': False,
                   'instructions': core.JUDGE_INSTRUCTION,
                   'input': json.dumps(case, ensure_ascii=False),
                   'text': {'format': {'type': 'json_schema', 'name': 'component_assessment',
                                      'strict': True, 'schema': core.assessment_schema()}},
                   'max_output_tokens': args.max_output_tokens}
        sent += 1
        raw = None
        attempt_id = uuid.uuid4().hex
        started = time.perf_counter()
        try:
            raw = request_api(payload, key, args.timeout)
            # Preserve raw receipts even when parsing/evidence validation fails.
            core.save(args.out/'api_receipts'/cid/f'{attempt_id}.json',
                      {'request_sha256': core.digest(payload), 'response': raw})
            assessment = parse_response(raw)
            if set(assessment) != set(core.assessment_schema()['properties']):
                raise ValueError('Unexpected/missing assessment fields')
            label = {'case_id': cid, 'binding_sha256': case['binding_sha256'],
                     'reviewer_kind': 'api', 'reviewer_id': 'openai:'+str(raw.get('model', args.model)),
                     **assessment}
            core.validate_label(case, label)
            record = {'label': label, 'api_policy_sha256': core.digest(policy),
                      'request_sha256': core.digest(payload), 'response_id': raw.get('id'),
                      'actual_model': raw.get('model'), 'usage': raw.get('usage'),
                      'seconds': time.perf_counter()-started, 'receipt_id': attempt_id}
            record['record_sha256'] = core.digest(record)
            core.save(args.out/'labels'/f'{cid}.json', record)
            print(f'{sent}: {cid} -> {core.outcome(label)["primary"]}', flush=True)
        except (ValueError, OSError, json.JSONDecodeError) as error:
            failures += 1
            record = {'case_id': cid, 'binding_sha256': case['binding_sha256'],
                      'api_policy_sha256': core.digest(policy),
                      'error': str(error), 'receipt_id': attempt_id if raw is not None else None}
            core.save(args.out/'api_error_history'/f'{cid}_{attempt_id}.json', record)
            sentinel = args.out/'api_errors'/f'{cid}.json'
            if not sentinel.exists():
                core.save(sentinel, record)
            print(f'{sent}: {cid} -> UNRESOLVED ({type(error).__name__})', flush=True)
    print(f'API calls attempted={sent}; errors={failures}. Run run.py report; do not equate finished requests with finalized judgments.')
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError) as error:
        print('ERROR:', error, file=sys.stderr)
        raise SystemExit(2)
