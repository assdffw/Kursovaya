#!/usr/bin/env python3
"""Train and evaluate an IMDb review sentiment classifier.

Input files (defaults):
  data/source/train.csv.zip
  data/source/test.csv.zip

The model is trained only on the supplied train split. Exact duplicate texts are
removed inside each split and exact train/test text overlaps are excluded from
the test evaluation to prevent leakage. The Kaggle-provided labels are kept.
"""
from __future__ import annotations
import argparse, html, json, re, zipfile
from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent


def read_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Не найден файл: {path}")
    if path.suffix.lower() == '.zip':
        with zipfile.ZipFile(path) as zf:
            csvs = [n for n in zf.namelist() if n.lower().endswith('.csv')]
            if not csvs:
                raise ValueError(f"В архиве {path.name} нет CSV")
            with zf.open(csvs[0]) as f:
                df = pd.read_csv(f)
    else:
        df = pd.read_csv(path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    if not {'text', 'sentiment'}.issubset(df.columns):
        raise ValueError(f"Ожидались столбцы text и sentiment; получены: {list(df.columns)}")
    return df[['text', 'sentiment']].copy()


def clean_text(value: object) -> str:
    if pd.isna(value):
        return ''
    s = html.unescape(str(value))
    s = re.sub(r'<br\s*/?>', ' ', s, flags=re.I)
    s = re.sub(r'<[^>]+>', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s


def normalize_label(value: object) -> str:
    s = str(value).strip().lower()
    if s in {'pos', 'positive', '1'}:
        return 'positive'
    if s in {'neg', 'negative', '0'}:
        return 'negative'
    raise ValueError(f"Неизвестная метка тональности: {value!r}")


def add_features(df: pd.DataFrame, split: str) -> pd.DataFrame:
    out = df.copy()
    texts = [clean_text(v) for v in out['text'].tolist()]
    word_re = re.compile(r"\b[\w']+\b")
    sentence_re = re.compile(r'[.!?]+')
    char_counts, word_counts, sentence_counts = [], [], []
    avg_word_lengths, punctuation_counts, exclamation_counts, uppercase_ratios, bands = [], [], [], [], []
    for text in texts:
        words = word_re.findall(text)
        wc = len(words)
        cc = len(text)
        sc = max(1, len(sentence_re.findall(text)))
        avg = (sum(len(w) for w in words) / wc) if wc else 0.0
        punct = sum(1 for ch in text if (not ch.isalnum() and not ch.isspace()))
        letters = sum(1 for ch in text if ch.isalpha())
        upper = sum(1 for ch in text if ch.isalpha() and ch.isupper())
        ratio = (upper / letters) if letters else 0.0
        band = 'короткий' if wc <= 100 else ('средний' if wc <= 300 else ('длинный' if wc <= 700 else 'очень длинный'))
        char_counts.append(cc); word_counts.append(wc); sentence_counts.append(sc)
        avg_word_lengths.append(avg); punctuation_counts.append(punct)
        exclamation_counts.append(text.count('!')); uppercase_ratios.append(ratio); bands.append(band)
    out['text_clean'] = texts
    out['sentiment'] = out['sentiment'].map(normalize_label)
    out['split'] = split
    out['char_count'] = np.asarray(char_counts, dtype='int32')
    out['word_count'] = np.asarray(word_counts, dtype='int32')
    out['sentence_count'] = np.asarray(sentence_counts, dtype='int32')
    out['avg_word_length'] = np.asarray(avg_word_lengths, dtype='float32')
    out['punctuation_count'] = np.asarray(punctuation_counts, dtype='int32')
    out['exclamation_count'] = np.asarray(exclamation_counts, dtype='int32')
    out['uppercase_ratio'] = np.asarray(uppercase_ratios, dtype='float32')
    out['text_length_band'] = bands
    return out


def metric_block(y_true, y_pred):
    return {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'precision_macro': float(precision_score(y_true, y_pred, average='macro', zero_division=0)),
        'recall_macro': float(recall_score(y_true, y_pred, average='macro', zero_division=0)),
        'f1_macro': float(f1_score(y_true, y_pred, average='macro', zero_division=0)),
        'precision_positive': float(precision_score(y_true, y_pred, pos_label='positive', zero_division=0)),
        'recall_positive': float(recall_score(y_true, y_pred, pos_label='positive', zero_division=0)),
        'f1_positive': float(f1_score(y_true, y_pred, pos_label='positive', zero_division=0)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', default=str(ROOT/'data/source/train.csv.zip'))
    ap.add_argument('--test', default=str(ROOT/'data/source/test.csv.zip'))
    ap.add_argument('--max-features', type=int, default=12000)
    ap.add_argument('--model-train-sample', type=int, default=10000)
    ap.add_argument('--model-test-sample', type=int, default=10000)
    args = ap.parse_args()
    results = ROOT/'results'; figures = ROOT/'figures'
    results.mkdir(exist_ok=True); figures.mkdir(exist_ok=True)

    print('Loading CSV...', flush=True)
    raw_train, raw_test = read_table(Path(args.train)), read_table(Path(args.test))
    print('Loaded', raw_train.shape, raw_test.shape, flush=True)
    raw_info = {
        'source': 'Kaggle: IMDB 50K Movie Reviews (TEST your BERT)',
        'license': 'GNU Lesser General Public License v3.0 (as stated on Kaggle dataset page)',
        'train_rows_raw': int(len(raw_train)), 'test_rows_raw': int(len(raw_test)),
        'train_columns_raw': list(raw_train.columns), 'test_columns_raw': list(raw_test.columns),
        'missing_train': {k:int(v) for k,v in raw_train.isna().sum().items()},
        'missing_test': {k:int(v) for k,v in raw_test.isna().sum().items()},
        'duplicates_train_raw': int(raw_train.duplicated(subset=['text']).sum()),
        'duplicates_test_raw': int(raw_test.duplicated(subset=['text']).sum()),
    }

    print('Feature engineering train...', flush=True)
    train = add_features(raw_train, 'train')
    print('Train features done', flush=True)
    print('Feature engineering test...', flush=True)
    test = add_features(raw_test, 'test')
    print('Test features done', flush=True)
    # Remove invalid and exact duplicate records within each source split.
    train = train[(train['text_clean'].str.len() > 0) & train['sentiment'].notna()].drop_duplicates('text_clean').copy()
    test = test[(test['text_clean'].str.len() > 0) & test['sentiment'].notna()].drop_duplicates('text_clean').copy()
    # Keep evaluation independent: exact text overlap with training is excluded.
    overlap_mask = test['text_clean'].isin(set(train['text_clean']))
    overlap_n = int(overlap_mask.sum())
    test_clean = test.loc[~overlap_mask].copy()
    if test_clean.empty:
        raise RuntimeError('После удаления утечки тестовая выборка пуста.')

    raw_info.update({
        'train_after_dedup': int(len(train)),
        'test_after_internal_dedup': int(len(test)),
        'cross_split_exact_overlaps_removed_from_test': overlap_n,
        'test_clean_rows_after_overlap_removal': int(len(test_clean)),
        'total_clean_rows_for_dashboard': int(len(train)+len(test_clean)),
        'train_sentiment_distribution': {k:int(v) for k,v in train.sentiment.value_counts().items()},
        'test_sentiment_distribution': {k:int(v) for k,v in test_clean.sentiment.value_counts().items()},
        'duplicate_removal_policy': 'Exact text duplicates removed within each split; exact train-test overlaps removed from test evaluation to prevent data leakage.'
    })

    # Model: TF-IDF word unigrams + logistic regression.
    vectorizer = TfidfVectorizer(ngram_range=(1,1), min_df=2, max_features=args.max_features,
                                 sublinear_tf=True, strip_accents=None, dtype=np.float64)
    # Keep EDA on every cleaned row; fit/evaluate on stratified samples to stay
    # within the available compute budget (the assignment explicitly allows samples).
    train_model = train if len(train) <= args.model_train_sample else train_test_split(
        train, train_size=args.model_train_sample, random_state=42, stratify=train['sentiment'])[0]
    test_model = test_clean if len(test_clean) <= args.model_test_sample else train_test_split(
        test_clean, train_size=args.model_test_sample, random_state=42, stratify=test_clean['sentiment'])[0]
    print('Vectorizing training sample...', len(train_model), flush=True)
    X_train = vectorizer.fit_transform(train_model['text_clean'])
    print('Training matrix ready', X_train.shape, flush=True)
    classifier = LogisticRegression(max_iter=300, solver='liblinear', random_state=42, C=2.0, tol=1e-3)
    print('Model fitting...', flush=True)
    classifier.fit(X_train, train_model['sentiment'])
    print('Model fit done', flush=True)
    y_train_pred = classifier.predict(X_train)
    y_test = test_model['sentiment'].to_numpy()
    print('Vectorizing test sample...', len(test_model), flush=True)
    X_test = vectorizer.transform(test_model['text_clean'])
    print('Test matrix ready', X_test.shape, flush=True)
    y_test_pred = classifier.predict(X_test)
    pipe = Pipeline([('tfidf', vectorizer), ('clf', classifier)])

    train_metrics = metric_block(train_model['sentiment'], y_train_pred)
    test_metrics = metric_block(y_test, y_test_pred)
    print('Metrics calculated', flush=True)
    # Majority-class baseline; balanced data means deterministic majority tie-break to positive.
    majority = train['sentiment'].value_counts().index[0]
    if train['sentiment'].value_counts().nunique() == 1:
        majority = train['sentiment'].value_counts().idxmax()
    baseline_pred = np.repeat(majority, len(y_test))
    baseline_metrics = metric_block(y_test, baseline_pred)
    labels = ['negative', 'positive']
    cm = confusion_matrix(y_test, y_test_pred, labels=labels)
    report = classification_report(y_test, y_test_pred, labels=labels, output_dict=True, zero_division=0)

    # Full cleaned data table for Data Overview; model predictions are saved
    # separately for the held-out test sample so unscored rows are not mislabelled.
    numeric_cols = ['char_count','word_count','sentence_count','avg_word_length','punctuation_count','exclamation_count','uppercase_ratio']
    data_cols = ['text_clean', 'sentiment', 'split'] + numeric_cols + ['text_length_band']
    dashboard = pd.concat([train[data_cols], test_clean[data_cols]], ignore_index=True)
    test_predictions = test_model[data_cols].copy()
    test_predictions['predicted_sentiment'] = y_test_pred
    test_predictions['correct_prediction'] = test_predictions['sentiment'].eq(test_predictions['predicted_sentiment'])
    prediction_cols = ['text_clean','sentiment','split'] + numeric_cols + ['text_length_band','predicted_sentiment','correct_prediction']
    test_predictions[prediction_cols].to_csv(results/'test_predictions.csv', index=False)
    print('Saving model and dashboard...', flush=True)
    joblib.dump(pipe, results/'sentiment_model.joblib', compress=3)
    print('Model saved', flush=True)

    numeric_cols = ['char_count','word_count','sentence_count','avg_word_length','punctuation_count','exclamation_count','uppercase_ratio']
    quality = {
        'rows': int(len(dashboard)),
        'missing_values_after_cleaning': {k:int(v) for k,v in dashboard[data_cols].isna().sum().items()},
        'duplicates_removed_train': int(len(raw_train)-len(train)),
        'duplicates_removed_test_internal': int(len(raw_test)-len(test)),
        'cross_split_overlap_removed': overlap_n,
        'numeric_summary': dashboard[numeric_cols].describe().to_dict(),
    }
    # Outlier definition for review length: Tukey 1.5*IQR, reported not removed.
    q1, q3 = dashboard['word_count'].quantile([.25,.75]); iqr=q3-q1
    lower, upper = max(0, q1-1.5*iqr), q3+1.5*iqr
    quality['word_count_outliers_iqr'] = int(((dashboard.word_count < lower)|(dashboard.word_count > upper)).sum())
    quality['word_count_iqr_bounds'] = [float(lower), float(upper)]

    metrics = {
        'dataset': raw_info,
        'model': {'name':'TF-IDF + Logistic Regression','ngram_range':[1,1], 'min_df':2,
                  'training_sample_rows':int(len(train_model)),'test_sample_rows':int(len(test_model)),
                  'sample_strategy':'stratified, random_state=42; full cleaned data retained for EDA/dashboard',
                  'max_features':args.max_features,'sublinear_tf':True,'C':2.0,'max_iter':300,
                  'random_state':42,'vocabulary_size':int(len(pipe.named_steps['tfidf'].vocabulary_))},
        'train': train_metrics,
        'test': test_metrics,
        'baseline': {'name':'Majority class (always positive on 50/50 tie)','class':str(majority), **baseline_metrics},
        'confusion_matrix': {'labels':labels,'matrix':cm.tolist()},
        'classification_report': report,
        'quality': quality,
        'train_test_accuracy_gap': float(train_metrics['accuracy']-test_metrics['accuracy']),
    }
    print('Writing metrics...', flush=True)
    (results/'metrics.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding='utf-8')

    print('Preparing plots...', flush=True)
    # Plots for EDA and report (matplotlib only for stable rendering).
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10})
    colors = {'negative':'#c95b55', 'positive':'#4c956c'}

    counts = dashboard['sentiment'].value_counts().reindex(['negative','positive']).fillna(0)
    fig, ax = plt.subplots(figsize=(7,4.2)); ax.bar(counts.index, counts.values, color=[colors[x] for x in counts.index])
    ax.set_title('Распределение тональности отзывов'); ax.set_xlabel('Тональность'); ax.set_ylabel('Количество отзывов'); fig.tight_layout(); fig.savefig(figures/'sentiment_distribution.png', dpi=180); plt.close(fig); print('Plot1 done', flush=True)

    fig, ax = plt.subplots(figsize=(7,4.2))
    upper_p = float(dashboard['word_count'].quantile(.99))
    for lab in ['negative','positive']:
        vals = dashboard.loc[dashboard.sentiment==lab, 'word_count']
        ax.hist(vals[vals<=upper_p], bins=45, alpha=.55, label=lab, color=colors[lab])
    ax.set_title('Распределение длины отзывов'); ax.set_xlabel('Количество слов'); ax.set_ylabel('Количество отзывов'); ax.legend(); fig.tight_layout(); fig.savefig(figures/'word_count_hist.png', dpi=180); plt.close(fig); print('Plot2 done', flush=True)

    fig, ax = plt.subplots(figsize=(7,4.2))
    vals = [dashboard.loc[dashboard.sentiment==lab, 'word_count'].clip(upper=upper_p).values for lab in ['negative','positive']]
    ax.boxplot(vals, labels=['negative','positive'], showfliers=False); ax.set_title('Длина отзывов по тональности'); ax.set_xlabel('Тональность'); ax.set_ylabel('Количество слов'); fig.tight_layout(); fig.savefig(figures/'word_count_box.png', dpi=180); plt.close(fig); print('Plot3 done', flush=True)

    numeric_cols = ['char_count','word_count','sentence_count','avg_word_length','punctuation_count','exclamation_count','uppercase_ratio']
    corr=dashboard[numeric_cols].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(8,6)); mat=ax.imshow(corr.values, cmap='coolwarm', vmin=-1, vmax=1)
    ax.set_xticks(range(len(numeric_cols)), numeric_cols, rotation=45, ha='right'); ax.set_yticks(range(len(numeric_cols)), numeric_cols)
    for i in range(len(numeric_cols)):
        for j in range(len(numeric_cols)): ax.text(j,i,f'{corr.iloc[i,j]:.2f}',ha='center',va='center',fontsize=8)
    fig.colorbar(mat, ax=ax, label='Коэффициент корреляции'); ax.set_title('Корреляционная матрица числовых признаков'); fig.tight_layout(); fig.savefig(figures/'correlation_heatmap.png', dpi=180); plt.close(fig); print('Plot4 done', flush=True)

    fig, ax = plt.subplots(figsize=(6,5)); mat=ax.imshow(cm, cmap='Blues')
    ax.set_xticks(range(2), labels); ax.set_yticks(range(2), labels)
    for i in range(2):
        for j in range(2): ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=12)
    fig.colorbar(mat, ax=ax, label='Количество'); ax.set_title('Матрица ошибок на тестовой выборке'); ax.set_xlabel('Предсказанная тональность'); ax.set_ylabel('Истинная тональность'); fig.tight_layout(); fig.savefig(figures/'confusion_matrix.png', dpi=180); plt.close(fig); print('Plot5 done', flush=True)

    metric_names=['accuracy','precision_macro','recall_macro','f1_macro']
    comp=pd.DataFrame({'Метрика':['Accuracy','Precision macro','Recall macro','F1 macro'],
                       'Модель':[test_metrics[x] for x in metric_names],
                       'Baseline':[baseline_metrics[x] for x in metric_names]})
    comp.to_csv(results/'model_comparison.csv', index=False)
    fig,ax=plt.subplots(figsize=(8,4.5)); x=np.arange(len(comp)); w=.36
    ax.bar(x-w/2, comp['Модель'], w, label='TF-IDF + Logistic Regression', color='#4c956c'); ax.bar(x+w/2, comp['Baseline'], w, label='Baseline', color='#b6b6b6')
    ax.set_xticks(x, comp['Метрика']); ax.set_ylim(0,1.05); ax.set_ylabel('Значение метрики'); ax.set_title('Сравнение модели с baseline'); ax.legend(); fig.tight_layout(); fig.savefig(figures/'model_comparison.png', dpi=180); plt.close(fig); print('Plot6 done', flush=True)

    # Compact reproducibility manifest.
    (results/'run_info.json').write_text(json.dumps({'python_note':'Run with requirements.txt', 'random_seed':42,
        'train_script':'train.py', 'input_files':['data/source/train.csv.zip','data/source/test.csv.zip']}, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'rows_train_all':len(train),'rows_test_clean_all':len(test_clean),'rows_train_model':len(train_model),'rows_test_evaluation':len(test_model),'metrics':test_metrics,
                      'baseline':baseline_metrics,'confusion_matrix':cm.tolist(), 'features':len(numeric_cols)+3,
                      'duplicates_removed_train':raw_info['duplicates_train_raw'],
                      'duplicates_removed_test':raw_info['duplicates_test_raw'],
                      'cross_split_overlap_removed':overlap_n}, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
