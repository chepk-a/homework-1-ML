from pathlib import Path

import pickle
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from preprocessing import preprocess


st.set_page_config(page_title="Предсказание стоимости автомобиля", layout="wide")

DATA_PATH = Path(__file__).parent / "cars.csv"

TRAIN_PATH = Path(__file__).parent / "train.csv"
TEST_PATH = Path(__file__).parent / "test.csv"


@st.cache_data
def load_data(path):
    return pd.read_csv(path)


df_train = load_data(TRAIN_PATH)
df_test = load_data(TEST_PATH)

MODEL_PATH = Path(__file__).parent / "best_model.pickle"


@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as file:
        return pickle.load(file)


if not MODEL_PATH.exists():
    st.error("Нет файла best_model.pickle")
    st.stop()


load = load_model()
model = load['model']

st.title("Предсказание стоимости автомобиля")
st.caption("Ridge-регрессия")

features = ['year', 'km_driven', 'mileage', 'engine', 'max_power','seats', 'fuel', 'seller_type', 'transmission', 'owner']


with st.form("car"):
    left, right = st.columns(2)
    with left:
        year = st.number_input("Год выпуска", 1980, 2026, 2015, step=1)
        km_driven = st.number_input("Пробег, км", 0.0, 1000000.0, 20.0, step=100.0)
        mileage = st.number_input("Расход, км/л", 0.0, 50.0, 20.0, step=1.0)
        engine = st.number_input("Объём двигателя, CC", 1, 10000, 1500, step=10)
        max_power = st.number_input("Мощность, bhp", 1.0, 1000.0, 100.0, step=10.0)
    with right:
        seats = st.selectbox("Количество мест", [2, 4, 5, 6, 7, 8])
        fuel = st.selectbox("Тип топлива", ['Diesel', 'Petrol', 'CNG', 'LPG'])
        seller_type = st.selectbox("Тип продавца", ['Individual', 'Dealer', 'Trustmark Dealer'])
        transmission = st.selectbox("Коробка передач", ['Manual', 'Automatic'])
        owner = st.selectbox("Владелец", ['First Owner','Second Owner','Third Owner','Fourth & Above Owner','Test Drive Car'])
    submitted = st.form_submit_button("Предсказать")


if submitted:
    car = pd.DataFrame([{
        'year': year,
        'km_driven': km_driven,
        'mileage': mileage,
        'engine': engine,
        'max_power': max_power,
        'seats': seats,
        'fuel': fuel,
        'seller_type': seller_type,
        'transmission': transmission,
        'owner': owner}])
    try:
        prediction = model.predict(preprocess(car, load))[0]
        st.metric("Предсказанная стоимость", f"{prediction:.2f}")
    except Exception as error:
        st.error(f"Ошибка предсказания: {error}")


st.divider()
st.subheader("Прогноз по файлу")

uploaded = st.file_uploader("CSV с автомобилями", type="csv")

if uploaded is None:
    st.info("Загрузите CSV с характеристиками автомобилей.")
else:
    try:
        batch = pd.read_csv(uploaded)
        missing = [column for column in features if column not in batch.columns]
        if missing:
            st.error(f"В файле нет колонок: {', '.join(missing)}")
        else:
            batch['predicted_price'] = model.predict(preprocess(batch, load))
            st.dataframe(batch, hide_index=True)
            st.download_button(
                "Скачать прогнозы",
                data=batch.to_csv(index=False).encode("utf-8"),
                file_name="predictions.csv",
                mime="text/csv",
                on_click="ignore")
    except Exception as error:
        st.error(f"Ошибка обработки файла: {error}")


st.divider()
st.header("Исследовательский анализ данных (EDA)")

st.subheader("Попарное распределение признаков")

dataset = st.selectbox("Выборка", ["Train", "Test"])

if dataset == "Train":
    df = df_train
else:
    df = df_test

fig = sns.pairplot(df.drop(columns=["name","fuel","transmission","owner"]),corner=True)

st.pyplot(fig.figure)
plt.close(fig.figure)


st.subheader("Матрица корреляций")

fig, ax = plt.subplots(figsize=(10, 6))

sns.heatmap(df.corr(numeric_only=True),annot=True,cmap='coolwarm',ax=ax)
st.pyplot(fig)


st.subheader("Распределение стоимости по категориям")

cols = ["transmission", "owner", "seller_type"]

for col in cols:
    fig, ax = plt.subplots(figsize=(10,4), layout='constrained')
    sns.violinplot(data=df_train,x="selling_price",y=col,hue=col,saturation=1,legend=False)
    ax.set(xlabel="selling_price",ylabel=col)
    st.pyplot(fig)