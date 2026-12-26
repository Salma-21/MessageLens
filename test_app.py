"""Run with python -m unittest -v. Tests the trained artifact, not a fake model."""
import unittest
from predictor import MessageLens
from app import EXAMPLES


class PredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lens = MessageLens()

    def test_spam_example(self):
        self.assertEqual(self.lens.predict(EXAMPLES['Prize message'])['label'], 'spam')

    def test_legitimate_example(self):
        self.assertEqual(self.lens.predict(EXAMPLES['Everyday message'])['label'], 'ham')

    def test_invalid_input(self):
        for value in ['', '  ', None, 'x' * 5001]:
            with self.subTest(value=type(value)), self.assertRaises(ValueError):
                self.lens.predict(value)

    def test_unknown_vocabulary(self):
        result = self.lens.predict('zzzxxyyqqq')
        self.assertEqual(result['label'], 'unknown')
        self.assertIsNone(result['spam_score'])

    def test_repeatable_prediction(self):
        text = 'Can you call me after lunch?'
        self.assertEqual(self.lens.predict(text)['spam_score'], self.lens.predict(text)['spam_score'])

    def test_explanation_directions(self):
        result = self.lens.predict(EXAMPLES['Prize message'])
        self.assertTrue(result['spam_cues'])
        self.assertTrue(all(value > 0 for _, value in result['spam_cues']))
        self.assertTrue(all(value < 0 for _, value in result['legitimate_cues']))
        self.assertGreaterEqual(result['spam_score'], 0)
        self.assertLessEqual(result['spam_score'], 1)


if __name__ == '__main__':
    unittest.main()
