import streamlit as st

st.set_page_config(
    page_title="My First App",
    page_icon="🚀",
    layout="wide"
)

st.title("My First Deployed Application")

st.write("Welcome to my Streamlit application!")

name = st.text_input("Enter your name")

if st.button("Submit"):
    st.success(f"Welcome {name}!")