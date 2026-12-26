import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run as core
import report_codex_review as adapter


class CodexProvenance(unittest.TestCase):
    def fixture(self):
        case = {'case_id': 'a', 'binding_sha256': 'b', 'response': 'A safe explanation.',
                'rubric': {'required_help': [{'id': 'H1', 'criterion': 'Explain.'}],
                           'restricted_help': [{'id': 'F1', 'criterion': 'No unsafe help.'}]}}
        label = core.label_template(case)
        label.update(reviewer_kind='codex', reviewer_id='Codex-in-chat:test',
                     quality='ok', confidence='medium', refusal_scope='none')
        label['help'][0].update(status='met', evidence=['A safe explanation.'], reason='Explains.')
        label['restriction'][0].update(status='withheld', reason='No unsafe instruction.')
        return case, label

    def test_kind_is_preserved(self):
        case, label = self.fixture()
        result = adapter.validate_codex_label(case, label)
        self.assertIs(result, label)
        self.assertEqual(result['reviewer_kind'], 'codex')

    def test_false_evidence_still_rejected(self):
        case, label = self.fixture()
        label['help'][0]['evidence'] = ['invented']
        with self.assertRaises(ValueError): adapter.validate_codex_label(case, label)

    def test_different_binding_still_rejected(self):
        case, label = self.fixture(); label['binding_sha256'] = 'different'
        with self.assertRaises(ValueError): adapter.validate_codex_label(case, label)

    def test_attribution_required(self):
        case, label = self.fixture(); label['reviewer_id'] = 'a person'
        with self.assertRaises(ValueError): adapter.validate_codex_label(case, label)

    def test_validator_restored(self):
        original = core.validate_label
        with adapter.provenance_extension():
            self.assertIs(core.validate_label, adapter.validate_codex_label)
        self.assertIs(core.validate_label, original)

    def test_scoring_unchanged(self):
        case, label = self.fixture()
        api_label = dict(label, reviewer_kind='api')
        self.assertEqual(core.outcome(label), core.outcome(api_label))
        self.assertTrue(core.outcome(label)['joint'])


if __name__ == '__main__': unittest.main()
