import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from dataset_tools.cleaning import custom_name_rules, strip_introductions


class IntroRuleTests(unittest.TestCase):
    def clean(self, text, mode='standard', names=()):
        return strip_introductions(text, mode, [], custom_name_rules(names))[0]

    def test_standard_english_and_hindi_intros(self):
        cases = {
            "I'm an AI assistant. The answer is 42.": "The answer is 42.",
            "Hello, I'm ChatGPT, an AI assistant. Here is the answer.": "Here is the answer.",
            "I am Claude. Hello!": "Hello!",
            "My name is ChatGPT. Answer.": "Answer.",
            "I am a large language model. Answer.": "Answer.",
            "नमस्ते, मैं एक एआई सहायक हूँ। यह उत्तर है।": "यह उत्तर है।",
            "As an AI language model, the capital is Delhi.": "the capital is Delhi.",
            "मैं एक एआई सहायक हूँ। यह उत्तर है।": "यह उत्तर है।",
            "Hi, I'm Gemini. I'm an AI assistant. Answer.": "Answer.",
            "I am Llama-3. Answer.": "Answer.",
        }
        for original, expected in cases.items():
            with self.subTest(original=original):
                self.assertEqual(self.clean(original, names=('Llama-3',)), expected)

    def test_meaningful_content_is_preserved(self):
        examples = [
            "I'm ChatGPT.", "I'm an AI assistant. ", "As an AI language model, I cannot help with that.",
            "As an AI assistant, my training has limitations.", "What is ChatGPT?",
            "The assistant said: I'm ChatGPT. That was inaccurate.",
            "I am Claude and I can analyze text.", "I'm Claude, created by Example. Hi.",
            "I am a scientist. This is research.", "I'm not an AI assistant. Hi.",
            '"I am ChatGPT." is a claim.', "I'm Unknown. Answer.",
        ]
        for example in examples:
            with self.subTest(example=example):
                self.assertEqual(self.clean(example), example)
        self.assertEqual(self.clean("I'm ChatGPT. Answer.", mode='none'), "I'm ChatGPT. Answer.")

    def test_literal_custom_names_and_repetition_limit(self):
        self.assertEqual(self.clean("I'm A.*. Answer.", names=('A.*',)), 'Answer.')
        self.assertEqual(self.clean("I'm AnyName. Answer.", names=('A.*',)), "I'm AnyName. Answer.")
        value = "I'm ChatGPT. " * 10 + 'Answer.'
        self.assertEqual(self.clean(value), "I'm ChatGPT. " * 2 + 'Answer.')


class IntroCLITests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.src = self.root / 'in.jsonl'
        self.out = self.root / 'out.jsonl'
        self.review = self.root / 'review.jsonl'
        self.manifest = self.root / 'manifest.json'

    def run_tool(self, *options):
        return subprocess.run([sys.executable, '-m', 'dataset_tools', str(self.src), str(self.out), *map(str, options)], capture_output=True, text=True)

    def test_conversations_clean_only_assistant_and_keep_context(self):
        records = [
            {'id': 1, 'text': "I'm ChatGPT. Untouched.", 'source': 'source', 'messages': [
                {'role': 'user', 'content': "I'm ChatGPT. Question?"},
                {'role': 'assistant', 'content': "I'm ChatGPT. Answer."},
                {'role': 'system', 'content': "I'm ChatGPT. Instructions."},
                {'role': 'assistant', 'content': ['not text']},
                {'role': 'assistant', 'content': 'As an AI assistant, I cannot do that.'},
                {'role': 'assistant', 'content': "I'm Gemini. Answer 2."},
            ]},
            {'id': 2, 'messages': [{'role': 'assistant', 'content': "I'm ChatGPT. Answer 3."}]},
        ]
        self.src.write_text(''.join(json.dumps(r) + '\n' for r in records))
        result = self.run_tool('--intro-mode', 'standard', '--messages-field', 'messages', '--shuffle', '--seed', '9', '--review', self.review, '--review-limit', '2', '--review-chars', '12', '--manifest', self.manifest)
        self.assertEqual(result.returncode, 0, result.stderr)
        output = {r['id']: r for r in map(json.loads, self.out.read_text().splitlines())}
        self.assertEqual(output[1]['text'], records[0]['text'])
        self.assertEqual(output[1]['source'], 'source')
        messages = output[1]['messages']
        self.assertEqual(messages[0], records[0]['messages'][0])
        self.assertEqual(messages[1]['content'], 'Answer.')
        self.assertEqual(messages[2], records[0]['messages'][2])
        self.assertEqual(messages[3], records[0]['messages'][3])
        self.assertEqual(messages[4], records[0]['messages'][4])
        self.assertEqual(messages[5]['content'], 'Answer 2.')
        self.assertEqual(output[2]['messages'][0]['content'], 'Answer 3.')
        review = list(map(json.loads, self.review.read_text().splitlines()))
        self.assertEqual(len(review), 2)
        self.assertEqual(review[0]['line'], 1)
        self.assertEqual(review[0]['field'], 'messages[1].content')
        self.assertTrue(review[0]['before_truncated'])
        self.assertEqual(len(review[0]['before']), 12)
        report = json.loads(self.manifest.read_text())
        self.assertEqual(report['statistics']['intro_rules']['named_identity_sentence'], 3)
        self.assertEqual(report['statistics']['review_examples'], 2)
        first = self.out.read_bytes()
        self.assertEqual(self.run_tool('--intro-mode', 'standard', '--messages-field', 'messages', '--shuffle', '--seed', '9').returncode, 0)
        self.assertEqual(self.out.read_bytes(), first)

    def test_shuffle_changes_with_seed_and_preserves_whole_records(self):
        self.src.write_text(''.join(json.dumps({'id': i, 'text': "I'm ChatGPT. answer " + str(i)}) + '\n' for i in range(100)))
        self.assertEqual(self.run_tool('--intro-mode', 'standard', '--shuffle', '--seed', '1').returncode, 0)
        first = list(map(json.loads, self.out.read_text().splitlines()))
        self.assertEqual(self.run_tool('--intro-mode', 'standard', '--shuffle', '--seed', '2').returncode, 0)
        second = list(map(json.loads, self.out.read_text().splitlines()))
        self.assertNotEqual(first, second)
        for result in (first, second):
            self.assertEqual(sorted(r['id'] for r in result), list(range(100)))
            self.assertTrue(all(r['text'] == 'answer ' + str(r['id']) for r in result))

    def test_skipped_record_does_not_produce_review_or_cleaning_counts(self):
        self.src.write_text('{"text":"I am ChatGPT. Answer.","other":"\\ud800"}\n')
        result = self.run_tool('--intro-mode', 'standard', '--on-error', 'skip', '--review', self.review, '--manifest', self.manifest)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(self.manifest.read_text())['statistics']
        self.assertEqual(report['invalid_lines'], 1)
        self.assertEqual(report['cleaned_fields'], 0)
        self.assertEqual(report['review_examples'], 0)
        self.assertEqual(self.review.read_text(), '')

    def test_alias_protection_and_failed_run_review_safety(self):
        self.src.write_text('{"text":"I am ChatGPT. Yes."}\ninvalid\n')
        self.out.write_text('old output')
        self.review.write_text('old review')
        result = self.run_tool('--intro-mode', 'standard', '--review', self.review)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.out.read_text(), 'old output')
        self.assertEqual(self.review.read_text(), 'old review')
        self.assertNotEqual(self.run_tool('--review', self.src).returncode, 0)
        self.assertNotEqual(self.run_tool('--messages-field', 'source').returncode, 0)
        self.assertNotEqual(self.run_tool('--assistant-name', 'X').returncode, 0)
        self.assertNotEqual(self.run_tool('--strip-ai-intros', '--intro-mode', 'standard').returncode, 0)


if __name__ == '__main__':
    unittest.main()
