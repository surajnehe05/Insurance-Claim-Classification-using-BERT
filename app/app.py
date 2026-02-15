import streamlit as st
import torch
import torch.nn.functional as F
from transformers import BertTokenizer, BertForSequenceClassification

st.set_page_config(page_title="Insurance Risk Classifier", layout="centered")

st.title("Insurance Claim Classification using BERT")
st.write("Enter an insurance claim description to predict its risk level.")

# Load model
model_path = "models/bert_model"
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
model = BertForSequenceClassification.from_pretrained(model_path)
model.eval()

# Label mapping (based on alphabetical LabelEncoder)
label_map = {
    0: "High",
    1: "Low",
    2: "Medium"
}

text = st.text_area("Enter insurance claim description:")

if st.button("Predict"):

    if text.strip() == "":
        st.warning("Please enter a claim description.")
    else:
        inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
        
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            probabilities = F.softmax(logits, dim=1)
            prediction = torch.argmax(probabilities, dim=1).item()
            confidence = probabilities[0][prediction].item()

        st.success(f"Predicted Risk Level: {label_map[prediction]}")
        st.info(f"Confidence Score: {confidence:.2%}")
