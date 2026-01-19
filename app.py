import gradio as gr
import numpy as np
import pandas as pd
import pickle


# Load the model

with open("stack_ensemble_model.pkl", "rb") as file:
    model = pickle.load(file)


# main logic
def predict_charges(age, sex, bmi, children, smoker, region):
    
    input_df = pd.DataFrame([[
        age, sex, bmi, children, smoker, region
    ]],
    columns=[
        'age', 'sex', 'bmi', 'children', 'smoker', 'region'
    ])

    # Predict
    prediction = model.predict(input_df)[0]

    # Return formatted result
    return f"Predicted Insurance Charges: ${prediction:,.2f}"


inputs = [
    gr.Number(label="Age", value=30),
    gr.Radio(["male", "female"], label="Sex"),
    gr.Number(label="BMI", value=25.0),
    gr.Slider(0, 5,  step=1, label="Number of Children"),
    gr.Radio(["yes", "no"], label="Smoker"),
    gr.Dropdown(
        ["southwest", "southeast", "northwest", "northeast"],
        label="Region"
    )
]

# Interface
app = gr.Interface(
    fn=predict_charges,
    inputs=inputs,
    outputs="text",
    title="Charge Predictor"
)

# launch
app.launch()
