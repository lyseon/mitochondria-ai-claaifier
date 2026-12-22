import os
import joblib
import gradio as gr
import pandas as pd

# 저장된 AI 모델 불러오기
models = joblib.load("models.pkl")

features = ["OCR", "ATP", "Proton_Gradient"]

examples = {
    "정상 산화적 인산화": [100, 100, 100],
    "ATP 합성효소 차단": [45, 15, 125],
    "양성자 누출": [130, 30, 45]
}

def load_example(state):
    values = examples[state]
    return values[0], values[1], values[2]

def predict_state(ocr, atp, proton_gradient, model_name):

    input_data = pd.DataFrame(
        [[ocr, atp, proton_gradient]],
        columns=features
    )

    model = models[model_name]

    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]

    result = f"예측 결과: {prediction}\n\n"
    result += f"선택한 AI 모델: {model_name}\n\n"
    result += "상태별 예측 확률\n"

    for label, probability in zip(
        model.classes_, probabilities
    ):
        result += f"- {label}: {probability * 100:.2f}%\n"

    return result

with gr.Blocks() as demo:

    gr.Markdown("""
    # 미토콘드리아 에너지 대사 상태 AI 분류

    산소 소비율, ATP 생성률, 양성자 기울기를 입력하여
    미토콘드리아의 에너지 대사 상태를 분류합니다.

    ※ 입력값은 실제 측정값이 아닌 가상 상대 지수입니다.
    """)

    gr.Markdown("## 1. 생화학적 지표 입력")

    state_choice = gr.Dropdown(
        choices=list(examples.keys()),
        label="예시 상태 선택",
        value="정상 산화적 인산화"
    )

    load_button = gr.Button("예시값 불러오기")

    ocr = gr.Number(label="산소 소비율(OCR)", value=100)
    atp = gr.Number(label="ATP 생성률", value=100)
    proton_gradient = gr.Number(
        label="양성자 기울기", value=100
    )

    gr.Markdown("## 2. AI 모델 선택")

    model_choice = gr.Dropdown(
        choices=list(models.keys()),
        label="분류 모델",
        value="SVM"
    )

    predict_button = gr.Button("AI 분석하기")

    output = gr.Textbox(
        label="분류 결과 및 예측 확률",
        lines=8
    )

    load_button.click(
        fn=load_example,
        inputs=state_choice,
        outputs=[ocr, atp, proton_gradient]
    )

    predict_button.click(
        fn=predict_state,
        inputs=[
            ocr, atp, proton_gradient, model_choice
        ],
        outputs=output
    )

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 10000))
    )
