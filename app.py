import streamlit as st
import pandas as pd 
from sklearn.linear_model import LinearRegression

st.title("Gram price prediction")

# Read CSV
df = pd.read_csv("gramprice.csv")

st.subheader("Gram Dataset")
st.dataframe(df)

# model
model = LinearRegression()
X = df[["Gram"]]
Y = df["Price"]

model.fit(X,Y)

# Input
gram= st.number_input("Enter Grams:", 1.0, 100.0)

# prediction
pred = model.predict([[gram]])
st.write(f"Gold price for {gram} gram is :", pred[0])
