#!/usr/bin/env python3
"""Interactive two-tab dashboard for IMDb review sentiment analysis."""
from __future__ import annotations
import json
from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from train import read_table, add_features

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / 'data' / 'source'
RESULTS_DIR = ROOT / 'results'

st.set_page_config(page_title='Анализ настроений IMDb', page_icon='🎬', layout='wide')


@st.cache_data(show_spinner='Загрузка и подготовка отзывов IMDb...')
def load_dashboard_data():
    train_raw = read_table(DATA_DIR / 'train.csv.zip')
    test_raw = read_table(DATA_DIR / 'test.csv.zip')
    train = add_features(train_raw, 'train')
    test = add_features(test_raw, 'test')
    train = train[(train.text_clean.str.len() > 0) & train.sentiment.notna()].drop_duplicates('text_clean').copy()
    test = test[(test.text_clean.str.len() > 0) & test.sentiment.notna()].drop_duplicates('text_clean').copy()
    test = test.loc[~test.text_clean.isin(set(train.text_clean))].copy()
    data = pd.concat([train, test], ignore_index=True)
    return data


@st.cache_data

def load_predictions():
    return pd.read_csv(RESULTS_DIR / 'test_predictions.csv')


@st.cache_data

def load_metrics():
    with open(RESULTS_DIR / 'metrics.json', encoding='utf-8') as f:
        return json.load(f)


def metric_block(y_true, y_pred):
    return {
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision macro': precision_score(y_true, y_pred, average='macro', zero_division=0),
        'Recall macro': recall_score(y_true, y_pred, average='macro', zero_division=0),
        'F1 macro': f1_score(y_true, y_pred, average='macro', zero_division=0),
    }


def png_download(fig, label: str, filename: str, key: str):
    try:
        content = fig.to_image(format='png', width=1400, height=850, scale=1)
        st.download_button(label, data=content, file_name=filename, mime='image/png', key=key)
    except Exception:
        st.caption('Для экспорта графиков в PNG установите зависимости из requirements.txt (включая kaleido).')


def apply_filters(df, sentiment_choice, split_choice, word_range):
    out = df
    if sentiment_choice != 'Все':
        target = 'positive' if sentiment_choice == 'Положительные' else 'negative'
        out = out[out.sentiment == target]
    if split_choice != 'Все':
        target = 'train' if split_choice == 'Обучающая' else 'test'
        out = out[out.split == target]
    out = out[out.word_count.between(word_range[0], word_range[1])]
    return out


def fmt_pct(value):
    return f'{value*100:.1f}%'


st.title('Анализ настроений в отзывах IMDb')
st.caption('Интерактивная панель анализа тональности пользовательских рецензий на фильмы.')

with st.sidebar:
    st.header('Общие фильтры')
    data = load_dashboard_data()
    min_words = int(data.word_count.min())
    max_words = int(data.word_count.max())
    sentiment_choice = st.selectbox('Тональность', ['Все', 'Положительные', 'Отрицательные'])
    split_choice = st.selectbox('Часть датасета', ['Все', 'Обучающая', 'Тестовая'])
    word_range = st.slider('Количество слов в отзыве', min_value=min_words, max_value=max_words,
                           value=(min_words, max_words))
    st.divider()
    st.caption('Фильтры применяются к обеим вкладкам.')

filtered = apply_filters(data, sentiment_choice, split_choice, word_range)
metrics = load_metrics()
predictions = load_predictions()
filtered_predictions = apply_filters(predictions, sentiment_choice, 'Тестовая', word_range)

# A single shared row filter is used on both required dashboard pages.
tab_overview, tab_analysis = st.tabs(['1. Обзор данных', '2. Результаты анализа'])

with tab_overview:
    st.subheader('Обзор выбранного среза данных')
    source_missing = int(filtered[['text_clean','sentiment','split']].isna().sum().sum())
    avg_words = float(filtered.word_count.mean()) if len(filtered) else 0.0
    median_words = float(filtered.word_count.median()) if len(filtered) else 0.0
    c1,c2,c3,c4 = st.columns(4)
    c1.metric('Количество отзывов', f'{len(filtered):,}'.replace(',', ' '))
    c2.metric('Пропуски в исходных полях', f'{source_missing:,}'.replace(',', ' '))
    c3.metric('Средняя длина, слов', f'{avg_words:.1f}')
    c4.metric('Медианная длина, слов', f'{median_words:.0f}')

    st.markdown('#### Качество данных')
    q = metrics['quality']
    qc1,qc2,qc3,qc4 = st.columns(4)
    qc1.metric('Удалено повторов в train', str(q['duplicates_removed_train']))
    qc2.metric('Удалено повторов в test', str(q['duplicates_removed_test_internal']))
    qc3.metric('Пересечений train/test исключено', str(q['cross_split_overlap_removed']))
    qc4.metric('Выбросы длины по IQR', f"{q['word_count_outliers_iqr']:,}".replace(',', ' '))
    st.info('Пропусков в исходных полях text и sentiment не обнаружено. Повторные тексты удалены; 123 точных пересечения между train и test исключены из тестовой части, чтобы не завышать качество модели. Длинные отзывы, отмеченные правилом IQR, не удалялись: они могут быть содержательными рецензиями.')

    st.markdown('#### Таблица отзывов')
    search = st.text_input('Поиск в тексте отзыва', placeholder='Введите слово или фразу...')
    table = filtered.copy()
    if search.strip():
        table = table[table.text_clean.str.contains(search.strip(), case=False, regex=False, na=False)]
    page_size = st.selectbox('Строк на странице', [25, 50, 100], index=0)
    total_pages = max(1, (len(table) + page_size - 1) // page_size)
    page = st.number_input('Страница', min_value=1, max_value=total_pages, value=1, step=1)
    start = (int(page)-1)*page_size
    view_cols = ['text_clean','sentiment','word_count','char_count','sentence_count','split']
    display = table.iloc[start:start+page_size][view_cols].rename(columns={
        'text_clean':'Текст отзыва','sentiment':'Тональность','word_count':'Слов',
        'char_count':'Символов','sentence_count':'Предложений','split':'Выборка'})
    st.caption(f'Найдено записей: {len(table):,}. Показаны строки {start+1 if len(table) else 0}–{min(start+page_size,len(table))}. Сортируйте столбцы нажатием на их заголовок.'.replace(',', ' '))
    st.dataframe(display, use_container_width=True, hide_index=True, height=440)
    csv_bytes = table[view_cols].to_csv(index=False).encode('utf-8-sig')
    st.download_button('Экспорт отфильтрованных данных в CSV', csv_bytes,
                       'imdb_reviews_filtered.csv', 'text/csv', key='overview_csv')

    st.markdown('#### Распределения признаков')
    g1,g2 = st.columns(2)
    with g1:
        sent_counts = filtered.sentiment.value_counts().rename_axis('Тональность').reset_index(name='Количество')
        sent_counts['Тональность'] = sent_counts['Тональность'].map({'positive':'Положительная','negative':'Отрицательная'})
        fig_sent = px.bar(sent_counts, x='Тональность', y='Количество', color='Тональность',
                          title='Количество отзывов по тональности', text='Количество')
        fig_sent.update_layout(showlegend=False)
        st.plotly_chart(fig_sent, use_container_width=True)
        png_download(fig_sent, 'Скачать график в PNG', 'sentiment_distribution_dashboard.png', 'png_sentiment')
    with g2:
        fig_hist = px.histogram(filtered, x='word_count', color='sentiment', nbins=45,
                                title='Распределение длины отзывов', labels={'word_count':'Количество слов','sentiment':'Тональность'},
                                barmode='overlay', opacity=.65)
        fig_hist.update_xaxes(range=[0, float(filtered.word_count.quantile(.99))] if len(filtered) else [0,1])
        st.plotly_chart(fig_hist, use_container_width=True)
        png_download(fig_hist, 'Скачать график в PNG', 'word_count_hist_dashboard.png', 'png_word_hist')

    fig_box = px.box(filtered, x='sentiment', y='word_count', color='sentiment',
                     title='Box plot длины отзывов', labels={'sentiment':'Тональность','word_count':'Количество слов'})
    fig_box.update_yaxes(range=[0, float(filtered.word_count.quantile(.99))] if len(filtered) else [0,1])
    st.plotly_chart(fig_box, use_container_width=True)
    png_download(fig_box, 'Скачать график в PNG', 'word_count_box_dashboard.png', 'png_word_box')

    numeric_cols = ['char_count','word_count','sentence_count','avg_word_length','punctuation_count','exclamation_count','uppercase_ratio']
    corr = filtered[numeric_cols].corr(numeric_only=True)
    fig_corr = px.imshow(corr, text_auto='.2f', aspect='auto', color_continuous_scale='RdBu_r', zmin=-1, zmax=1,
                         title='Корреляционная матрица числовых признаков')
    st.plotly_chart(fig_corr, use_container_width=True)
    png_download(fig_corr, 'Скачать график в PNG', 'correlation_heatmap_dashboard.png', 'png_corr')

with tab_analysis:
    st.subheader('Результаты классификации тональности')
    st.caption('Метрики рассчитываются по отдельной стратифицированной тестовой выборке; после общих фильтров показатели пересчитываются на оставшихся тестовых наблюдениях.')
    if split_choice == 'Обучающая':
        st.warning('Выбран фильтр «Обучающая». Метрики валидации рассчитываются только на тестовой выборке. Выберите «Все» или «Тестовая», чтобы увидеть результаты.')
    elif filtered_predictions.empty:
        st.warning('По заданным фильтрам в оценочной тестовой выборке нет отзывов. Измените фильтры.')
    else:
        y_true = filtered_predictions.sentiment
        y_pred = filtered_predictions.predicted_sentiment
        current = metric_block(y_true, y_pred)
        baseline_label = metrics['baseline']['class']
        baseline_pred = pd.Series([baseline_label] * len(y_true), index=y_true.index)
        base = metric_block(y_true, baseline_pred)
        a,b,c,d = st.columns(4)
        a.metric('Accuracy', fmt_pct(current['Accuracy']), f'{(current["Accuracy"]-base["Accuracy"])*100:+.1f} п.п. к baseline')
        b.metric('Precision macro', fmt_pct(current['Precision macro']))
        c.metric('Recall macro', fmt_pct(current['Recall macro']))
        d.metric('F1 macro', fmt_pct(current['F1 macro']), f'{(current["F1 macro"]-base["F1 macro"])*100:+.1f} п.п. к baseline')

        labels = ['negative','positive']
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        cm_df = pd.DataFrame(cm, index=['Факт: отрицательный','Факт: положительный'],
                             columns=['Прогноз: отрицательный','Прогноз: положительный'])
        h1,h2 = st.columns(2)
        with h1:
            fig_cm = px.imshow(cm_df, text_auto=True, aspect='auto', color_continuous_scale='Blues',
                               title='Матрица ошибок')
            st.plotly_chart(fig_cm, use_container_width=True)
            png_download(fig_cm, 'Скачать матрицу ошибок в PNG', 'confusion_matrix_filtered.png', 'png_cm')
        with h2:
            compare = pd.DataFrame({
                'Метрика':['Accuracy','Precision macro','Recall macro','F1 macro'],
                'Модель':[current[x] for x in ['Accuracy','Precision macro','Recall macro','F1 macro']],
                'Baseline':[base[x] for x in ['Accuracy','Precision macro','Recall macro','F1 macro']]})
            fig_comp = px.bar(compare.melt(id_vars='Метрика', var_name='Подход', value_name='Значение'),
                              x='Метрика', y='Значение', color='Подход', barmode='group',
                              title='Сравнение модели с baseline')
            fig_comp.update_yaxes(range=[0,1])
            st.plotly_chart(fig_comp, use_container_width=True)
            png_download(fig_comp, 'Скачать сравнение в PNG', 'model_comparison_filtered.png', 'png_compare')

        comparison = pd.DataFrame([
            {'Подход':'TF-IDF + логистическая регрессия', **current},
            {'Подход':'Baseline: постоянный класс «positive»', **base},
        ])
        st.markdown('#### Сравнение подходов')
        st.dataframe(comparison, use_container_width=True, hide_index=True)
        st.download_button('Экспорт тестовых предсказаний в CSV',
                           filtered_predictions.to_csv(index=False).encode('utf-8-sig'),
                           'imdb_test_predictions_filtered.csv', 'text/csv', key='analysis_csv')

        delta_acc = current['Accuracy'] - base['Accuracy']
        delta_f1 = current['F1 macro'] - base['F1 macro']
        st.markdown('#### Интерпретация результатов')
        st.write(
            f'После применения фильтров осталось **{len(filtered_predictions):,}** тестовых отзывов. '
            f'Точность модели составляет **{fmt_pct(current["Accuracy"])}**, macro-F1 — **{fmt_pct(current["F1 macro"])}**. '
            f'По сравнению с baseline точность изменилась на **{delta_acc*100:+.1f} процентного пункта**, '
            f'a macro-F1 — на **{delta_f1*100:+.1f} процентного пункта**. '
            'Изменение фильтров меняет состав оцениваемых отзывов, поэтому метрики и матрица ошибок пересчитываются для выбранного подмножества.'
        )
        st.caption('Важно: baseline всегда относит отзыв к наиболее частому классу обучающей выборки. Метрики Accuracy/Precision/Recall/F1 вычисляются по оставшимся тестовым примерам.')

st.divider()
st.caption('Источник: IMDb Large Movie Review Dataset, распространяемый через Kaggle. Лицензия на странице датасета указана как GNU LGPL 3.0. В наборе представлены отзывы о фильмах и две метки тональности: positive и negative.')
