"""Train a reproducible text classifier; no API key or GPU required."""
import csv
import json
import platform
import re
import time
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent


def train():
    rows = []
    with (ROOT / 'data/SMSSpamCollection').open(encoding='utf-8') as source:
        for line in source:
            label, text = line.rstrip('\n').split('\t', 1)
            if label not in {'ham', 'spam'} or not text.strip():
                raise ValueError('Unexpected dataset record')
            rows.append((label, text))
    # Remove normalized duplicates BEFORE splitting so repeated texts cannot leak.
    groups = {}
    for label, text in rows:
        key = re.sub(r'\s+', ' ', text.casefold()).strip()
        groups.setdefault(key, []).append((label, text))
    clean = [group[0] for group in groups.values() if len({r[0] for r in group}) == 1]
    conflicting = sum(len({r[0] for r in group}) > 1 for group in groups.values())
    labels, texts = zip(*clean)
    train_x, test_x, train_y, test_y = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels,
    )
    model = Pipeline([
        ('tfidf', TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2,
                                  max_features=25000, sublinear_tf=True)),
        ('classifier', LogisticRegression(C=4.0, class_weight='balanced', max_iter=1000,
                                          random_state=42, solver='liblinear')),
    ])
    started = time.perf_counter()
    model.fit(train_x, train_y)  # Vocabulary and IDF are learned on training data only.
    training_seconds = time.perf_counter() - started
    predicted = model.predict(test_x)
    report = classification_report(test_y, predicted, output_dict=True, zero_division=0)
    times = []
    for text in test_x[:100]:
        start = time.perf_counter(); model.predict_proba([text])
        times.append((time.perf_counter() - start) * 1000)
    metrics = {
        'dataset_rows': len(rows), 'unique_usable_rows': len(clean),
        'removed_rows': len(rows) - len(clean), 'conflicting_text_groups_removed': conflicting,
        'train_rows': len(train_x), 'test_rows': len(test_x), 'seed': 42,
        'accuracy': accuracy_score(test_y, predicted),
        'majority_baseline_accuracy': sum(y == max(set(train_y), key=train_y.count) for y in test_y) / len(test_y),
        'classification_report': report,
        'confusion_matrix_labels': ['ham', 'spam'],
        'confusion_matrix': confusion_matrix(test_y, predicted, labels=['ham', 'spam']).tolist(),
        'training_seconds': training_seconds,
        'prediction_median_ms': float(np.median(times)), 'prediction_p95_ms': float(np.percentile(times,95)),
        'sklearn_version': sklearn.__version__, 'python_version': platform.python_version(),
        'joblib_version': joblib.__version__,
    }
    (ROOT / 'artifacts').mkdir(exist_ok=True)
    joblib.dump(model, ROOT / 'artifacts/model.joblib')
    (ROOT / 'artifacts/metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    with (ROOT / 'artifacts/test_predictions.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f); writer.writerow(['message', 'actual', 'predicted'])
        writer.writerows(zip(test_x, test_y, predicted))
    print(f'Trained on {len(train_x)} messages; tested on {len(test_x)} unseen messages.')
    print(f'Accuracy: {metrics["accuracy"]:.2%}; spam F1: {report["spam"]["f1-score"]:.3f}')
    print(f'Median prediction: {metrics["prediction_median_ms"]:.2f} ms')
    return metrics


if __name__ == '__main__':
    train()
