"""Shared prediction and linear-model explanation logic for GUI and CLI."""
from pathlib import Path
import time
import joblib

ROOT = Path(__file__).resolve().parent


class MessageLens:
    def __init__(self):
        path = ROOT / 'artifacts/model.joblib'
        if not path.exists():
            raise FileNotFoundError('Model missing. Run python train.py first.')
        # Load only the trusted artifact shipped with or trained by this project.
        self.model = joblib.load(path)

    def predict(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError('Enter a message first.')
        if len(text) > 5000:
            raise ValueError('Keep the message under 5,000 characters.')
        start = time.perf_counter()
        vectorizer = self.model.named_steps['tfidf']
        classifier = self.model.named_steps['classifier']
        vector = vectorizer.transform([text])
        spam_index = list(classifier.classes_).index('spam')
        probability = float(classifier.predict_proba(vector)[0, spam_index])
        # Positive contributions increase spam log-odds; they are not causal explanations.
        contributions = vector.multiply(classifier.coef_[0]).tocoo()
        names = vectorizer.get_feature_names_out()
        factors = [(names[index], float(value)) for index, value in zip(contributions.col, contributions.data)]
        positive = sorted([x for x in factors if x[1] > 0], key=lambda x: -x[1])[:5]
        negative = sorted([x for x in factors if x[1] < 0], key=lambda x: x[1])[:5]
        return {'label': ('spam' if probability >= 0.5 else 'ham') if vector.nnz else 'unknown',
                'spam_score': probability if vector.nnz else None,
                'spam_cues': positive, 'legitimate_cues': negative,
                'milliseconds': (time.perf_counter() - start) * 1000,
                'review': not vector.nnz or 0.35 <= probability <= 0.65}


def describe(result):
    if result['label'] == 'unknown':
        return 'Not enough recognized words. Try a longer English message.'
    title = 'LIKELY SPAM' if result['label'] == 'spam' else 'LIKELY LEGITIMATE'
    positive = ', '.join(word for word, _ in result['spam_cues']) or 'None'
    negative = ', '.join(word for word, _ in result['legitimate_cues']) or 'None'
    return (f'{title}\nSpam model score: {result["spam_score"]:.1%}\n'
            f'Prediction time: {result["milliseconds"]:.2f} ms\n'
            f'Toward spam: {positive}\nToward legitimate: {negative}\n'
            + ('Borderline score: review the message manually.\n' if result['review'] else ''))
