import requests
import streamlit as st

st.title("LLM-WebToGraph")
st.text(
    'This project uses langchain and OpenAI LLM to transform data from different sources (weblinks/csv) to knowledge graph and store them in Neo4j DB.')
st.write('Press submit to upload process the data and generate knowledge graph.')

if st.button("Process CSV files and generate knowledge graph"):
    # Send user_input to FastAPI
    fastapi_url = "http://localhost:8000/generate_tags_from_csv"
    response = requests.get(fastapi_url)
    if response.status_code == 200:
        st.write(f"✅ {response.text}")
    else:
        st.error(f"❌ Error: {response.status_code}")

if st.button("Process HTML links and generate knowledge graph"):
    # Send user_input to FastAPI
    fastapi_url = "http://localhost:8000/generate_tags_from_html"
    response = requests.get(fastapi_url)
    if response.status_code == 200:
        st.write(f"✅ {response.text}")
    else:
        st.error(f"❌ Error: {response.status_code}")

user_input = st.text_input("Ask any question about the data")
if st.button('Submit'):
    # Send user_input to FastAPI
    fastapi_url = f"http://localhost:8000/query_graph/{user_input}"
    response = requests.get(fastapi_url)
    if response.status_code == 200:
        st.write(f"Answer: {response.text}")
    else:
        st.error(f"❌ Error: {response.status_code}")
