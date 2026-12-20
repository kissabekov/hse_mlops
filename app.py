from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import streamlit as st

from src.report import read_preds

st.set_page_config(page_title="Цены на Airbnb", layout="wide")
st.title("Сравнение прогнозов цены за ночь")
st.write("Для сравнения выберите примеры из проекта или загрузите два CSV-файла с прогнозами цены за ночь (£) в колонке prediction.")

demo = st.checkbox("Использовать примеры из проекта", value=True)
folder = Path(__file__).parent / "examples"
if demo:
    f1 = folder / "base.csv"
    f2 = folder / "new.csv"
    st.caption("В базовой выборке собраны прогнозы за июнь, в новой за сентябрь. Для обеих выборок использована модель, обученная на данных за март.")
else:
    left, right = st.columns(2)
    f1 = left.file_uploader("Базовая выборка", type="csv")
    f2 = right.file_uploader("Новая выборка", type="csv")
    if f1 is None or f2 is None:
        st.info("Загрузите оба CSV-файла или выберите примеры из проекта.")
        st.stop()

try:
    a = read_preds(f1)
    b = read_preds(f2)
except (ValueError, pd.errors.ParserError) as e:
    st.error(str(e))
    st.stop()

left, mid, right = st.columns(3)
left.metric("Прогнозов в базовой выборке", len(a))
mid.metric("Прогнозов в новой выборке", len(b))
right.metric("Изменение средней цены, £", f"{b.mean() - a.mean():.2f}")

st.subheader("Сводная таблица")
table = pd.DataFrame({"Базовая": a.describe(), "Новая": b.describe()})
table.index = ["Количество", "Среднее, £", "Стандартное отклонение, £", "Минимум, £",
               "25%, £", "Медиана, £", "75%, £", "Максимум, £"]
st.dataframe(table.round(2), width="stretch")

st.subheader("Распределение прогнозов")
lo = min(a.min(), b.min())
hi = max(a.max(), b.max())
if lo == hi:
    lo, hi = lo - 0.5, hi + 0.5
bins = np.linspace(lo, hi, 31)
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(a, bins=bins, weights=np.ones(len(a)) / len(a), alpha=0.55, label="Базовая")
ax.hist(b, bins=bins, weights=np.ones(len(b)) / len(b), alpha=0.55, label="Новая")
ax.set_xlabel("Прогноз цены за ночь, £")
ax.set_ylabel("Доля объявлений")
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.legend()
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.subheader("Медиана и разброс прогнозов")
fig, ax = plt.subplots(figsize=(8, 4))
ax.boxplot([a, b], tick_labels=["Базовая", "Новая"])
ax.set_ylabel("Прогноз цены за ночь, £")
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)
st.caption("Черта внутри прямоугольника показывает медиану. Нижняя и верхняя границы соответствуют 25-му и 75-му процентилям. Точками отмечены выбросы.")

with st.expander("Первые строки обеих выборок"):
    st.dataframe(pd.DataFrame({"Базовая": a.head(10), "Новая": b.head(10)}))

st.info("По распределению прогнозов нельзя судить о точности модели. Для оценки ошибки нужны фактические цены.")
