"""Запуск из корня: python -m streamlit run ml/streamlit/app.py"""
import hashlib
import io
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.datasets import load_iris, load_diabetes
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.model_selection import train_test_split, cross_val_score, KFold, StratifiedKFold
from sklearn.metrics import (f1_score, accuracy_score, mean_absolute_error,
                             root_mean_squared_error, r2_score, classification_report)
from sklearn.inspection import permutation_importance

st.set_page_config(page_title="ML • практикум", layout="wide")
st.title("От таблицы к прогнозу")
st.caption("Для независимых наблюдений. Временные ряды и связанные группы требуют другого разбиения.")
cls = st.sidebar.radio("Задача", ["Классификация", "Регрессия"]) == "Классификация"
file = st.sidebar.file_uploader("Обучающий CSV", type="csv")
sep = st.sidebar.selectbox("Разделитель", [",", ";", "\t"], format_func=lambda x: repr(x))
enc = st.sidebar.selectbox("Кодировка", ["utf-8-sig", "cp1251"])
decimal = st.sidebar.selectbox("Десятичный знак", [".", ","])


def read(upload):
    try:
        return pd.read_csv(io.BytesIO(upload.getvalue()), sep=sep, encoding=enc, decimal=decimal)
    except (ValueError, UnicodeError) as err:
        st.error(f"Проверьте формат CSV. {err}")
        st.stop()


if file is None:
    df = (load_iris if cls else load_diabetes)(as_frame=True).frame
    st.info("Демонстрационные данные sklearn. Загрузите CSV или сразу нажмите «Обучить».")
else:
    df = read(file)
if df.empty or df.shape[1] < 2:
    st.error("Нужны строки, признаки и цель. Проверьте разделитель.")
    st.stop()
target = st.sidebar.selectbox("Цель", df.columns, index=len(df.columns)-1)
exclude = st.sidebar.multiselect("Исключить ID и утечки", df.columns.drop(target))
seed = int(st.sidebar.number_input("Seed", 0, 100000, 42))
size = st.sidebar.slider("Тест, %", 10, 40, 20, 5)
st.write(f"{len(df)} строк · {df.shape[1]} столбцов · {df.duplicated().sum()} полных повторов")
with st.expander("Разведка данных"):
    st.dataframe(df.head(20))
    st.dataframe(pd.DataFrame({"тип": df.dtypes.astype(str), "пропуски": df.isna().sum(),
                               "уникальные": df.nunique()}))
    st.dataframe(df.describe(include="all").T.astype(str))
    if cls:
        st.bar_chart(df[target].value_counts().head(30))
    else:
        st.write("Корреляции числовых полей")
        st.dataframe(df.corr(numeric_only=True))
data = df.dropna(subset=[target])
X = data.drop(columns=[target, *exclude])
y = data[target] if cls else pd.to_numeric(data[target], errors="coerce")
if X.empty or len(y)<10 or y.isna().any() or y.nunique()<2:
    st.error("Нужны признаки, ≥10 строк и меняющаяся цель. Для регрессии цель должна быть числом.")
    st.stop()
if cls and (y.value_counts().min()<3 or y.nunique()>100):
    st.error("Проверьте тип задачи и редкие классы. Для демо нужны ≥3 строки каждого класса и ≤100 классов.")
    st.stop()
nums = X.select_dtypes(include="number").columns.tolist()
cats = [c for c in X if c not in nums]


def normalize(frame):
    out = frame[X.columns].copy()
    for c in nums:
        out[c] = pd.to_numeric(out[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
    for c in cats:
        out[c] = out[c].map(lambda v: str(v) if pd.notna(v) else np.nan).astype(object)
    return out


def train():
    a,b,u,v = train_test_split(normalize(X), y, test_size=size/100, random_state=seed,
                               stratify=y if cls else None)
    if cls and (u.value_counts().min()<2 or v.nunique()!=y.nunique()):
        raise ValueError("Измените размер теста или соберите больше примеров редких классов.")
    prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), nums),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore")), cats)])
    models = {
        "Базовая": DummyClassifier(strategy="prior") if cls else DummyRegressor(strategy="median"),
        "Линейная": LogisticRegression(max_iter=2000) if cls else Ridge(solver="lsqr"),
        "Лес": (RandomForestClassifier if cls else RandomForestRegressor)(
            n_estimators=80, random_state=seed, n_jobs=-1)}
    metric = "f1_macro" if cls else "neg_mean_absolute_error"
    cv = (StratifiedKFold(min(5,int(u.value_counts().min())), shuffle=True, random_state=seed)
          if cls else KFold(5, shuffle=True, random_state=seed))
    results = {}
    for name, model in models.items():
        scores = cross_val_score(make_pipeline(prep, model), a, u, cv=cv, scoring=metric,
                                 error_score="raise")
        results[name] = [scores.mean(), scores.std()]
    best = max(results, key=lambda k: results[k][0])
    pipe = make_pipeline(prep, models[best]).fit(a,u)
    table = pd.DataFrame.from_dict(results, orient="index", columns=["F1 macro" if cls else "MAE","σ"])
    if not cls:
        table["MAE"] *= -1
    return pipe, best, table, b, v, metric


signature = (hashlib.sha256(file.getvalue()).hexdigest() if file else "demo",
             cls, target, tuple(exclude), seed, size, sep, enc, decimal)
if st.button("Обучить", type="primary"):
    st.session_state.pop("run", None)
    try:
        with st.spinner("Сравнение на кросс-валидации…"):
            st.session_state.run = (signature, train())
    except (ValueError, TypeError) as err:
        st.error(str(err))
if "run" not in st.session_state or st.session_state.run[0] != signature:
    st.stop()
pipe, best, table, b, v, metric = st.session_state.run[1]
st.subheader(f"Лучший вариант по CV • {best}")
st.dataframe(table)
pred = pipe.predict(b)
st.subheader("Отложенный тест")
if cls:
    st.metric("F1 macro", f"{f1_score(v,pred,average='macro'):.3f}")
    st.metric("Accuracy", f"{accuracy_score(v,pred):.3f}")
    st.dataframe(pd.crosstab(pd.Series(v.to_numpy(),name="Факт"),pd.Series(pred,name="Прогноз")))
    st.code(classification_report(v,pred,zero_division=0))
else:
    for col,(label,fn) in zip(st.columns(3),[("MAE",mean_absolute_error),
                              ("RMSE",root_mean_squared_error),("R²",r2_score)]):
        col.metric(label, f"{fn(v,pred):.3f}")
    st.scatter_chart(pd.DataFrame({"Прогноз":pred,"Остаток":v.to_numpy()-pred}),
                     x="Прогноз",y="Остаток")
if st.checkbox("Важность перестановкой на тесте"):
    imp = permutation_importance(pipe,b,v,scoring=metric,n_repeats=3,random_state=seed)
    st.bar_chart(pd.Series(imp.importances_mean,index=b.columns).sort_values().tail(15))
buf = io.BytesIO()
joblib.dump(pipe,buf)
st.download_button("Скачать pipeline",buf.getvalue(),"pipeline.joblib")
st.subheader("Новые наблюдения")
st.caption("Используйте тот же формат CSV. Цель не нужна.")
st.download_button("Шаблон CSV", X.head(0).to_csv(index=False,sep=sep).encode(enc), "template.csv")
new = st.file_uploader("CSV для прогноза",type="csv")
if new:
    out = read(new)
    missing = X.columns.difference(out.columns)
    if len(missing) or out.empty:
        st.error(f"Проверьте строки и недостающие поля: {list(missing)}")
        st.stop()
    values = normalize(out)
    out["prediction"] = pipe.predict(values)
    if cls:
        for label, prob in zip(pipe.classes_,pipe.predict_proba(values).T):
            out[f"p_{label}"] = prob
    st.dataframe(out.head(50))
    st.download_button("Прогнозы CSV",out.to_csv(index=False,sep=sep,decimal=decimal).encode("utf-8-sig"),
                       "predictions.csv","text/csv")

