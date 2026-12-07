import pandas as pd

def clear_dataset(dataset):
    cols = ['mileage', 'engine', 'max_power']
    for i in cols:
        dataset[i] = pd.to_numeric(dataset[i].astype(str).str.split().str[0], errors='coerce')
    dataset.drop(columns=['torque'], inplace=True,errors='ignore')

def fill_missing(dataset, medians):
    cols = ['mileage', 'engine', 'max_power', 'seats']
    for col in cols:
        dataset[col] = dataset[col].fillna(medians[col])


def cols_to_numeric(dataset, cols):
    dataset[cols] = dataset[cols].astype(int)


def ohe(dataset, ohe, columns_obj):
    one_hot = ohe.transform(dataset[columns_obj])
    dataset = pd.concat([dataset.drop(columns=columns_obj),one_hot], axis=1)
    return dataset


def preprocess(dataset, model_data):
    df = dataset.copy()
    clear_dataset(df)
    fill_missing(df, model_data['medians'])
    cols_to_numeric(df, ['engine', 'seats'])
    df.drop(columns=['name', 'selling_price'],inplace=True,errors='ignore')
    df = ohe(df,model_data['ohe'],model_data['columns_obj'])
    df = df[model_data['feature_names']]
    return df

    