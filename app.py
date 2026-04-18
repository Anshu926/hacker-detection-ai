import pandas as pd
import gradio as gr
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# ======================================
# Load Dataset
# ======================================
df = pd.read_csv("hacker_detection_dataset.csv")

X = df.drop("is_hacker", axis=1)
y = df["is_hacker"]

# ======================================
# Train Model
# ======================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

model = LogisticRegression()
model.fit(X_train_scaled, y_train)

print("✅ Model trained successfully")
print("🚀 Launching Hacker Detection AI...")

# ======================================
# Prediction Function
# ======================================
def predict_hacker(
    coding_hours,
    linux_usage,
    kali_linux,
    sql_injection,
    networking,
    ctf,
    dark_web
):
    missing = []

    if coding_hours is None:
        missing.append("Coding Hours")
    if linux_usage is None:
        missing.append("Uses Linux")
    if kali_linux is None:
        missing.append("Uses Kali Linux")
    if sql_injection is None:
        missing.append("Knows SQL Injection")
    if networking is None:
        missing.append("Networking Skill")
    if ctf is None:
        missing.append("Participated in CTF")
    if dark_web is None:
        missing.append("Dark Web Activity")

    if missing:
        return "❌ Please fill: " + ", ".join(missing)

    user_input = pd.DataFrame([{
    "coding_hours": coding_hours,
    "linux_usage": linux_usage,
    "kali_linux": kali_linux,
    "sql_injection": sql_injection,
    "networking": networking,
    "ctf": ctf,
    "dark_web": dark_web
}])

    user_scaled = scaler.transform(user_input)

    prediction = model.predict(user_scaled)[0]
    probability = model.predict_proba(user_scaled)[0][1] * 100

    if prediction == 1:
        return f"""
🚨 HIGH RISK DETECTED

Prediction: Hacker Behavior Found
Confidence: {probability:.2f}%

Recommendation:
Monitor this user carefully.
"""
    else:
        return f"""
✅ SAFE USER

Prediction: No suspicious behavior found
Confidence: {100 - probability:.2f}%

Recommendation:
No immediate concern.
"""

# ======================================
# UI
# ======================================
with gr.Blocks(title="Hacker Detection AI") as demo:

    gr.Markdown("""
# 🕵️ Hacker Detection AI
### Production Level Cyber Risk Analyzer
Fill all required fields below.
""")

    with gr.Row():

        with gr.Column(scale=2):

            coding_hours = gr.Number(
                label="Coding Hours per Day *",
                placeholder="Example: 5"
            )

            linux_usage = gr.Radio(
                [1, 0],
                label="Uses Linux *"
            )

            kali_linux = gr.Radio(
                [1, 0],
                label="Uses Kali Linux *"
            )

            sql_injection = gr.Radio(
                [1, 0],
                label="Knows SQL Injection *"
            )

            networking = gr.Slider(
                minimum=0,
                maximum=10,
                step=1,
                label="Networking Skill *"
            )

            ctf = gr.Radio(
                [1, 0],
                label="Participated in CTF *"
            )

            dark_web = gr.Radio(
                [1, 0],
                label="Dark Web Activity *"
            )

            with gr.Row():
                clear_btn = gr.Button("Clear")
                submit_btn = gr.Button("Analyze", variant="primary")

        with gr.Column(scale=1):

            output = gr.Textbox(
                label="AI Security Report",
                lines=14
            )

    submit_btn.click(
        fn=predict_hacker,
        inputs=[
            coding_hours,
            linux_usage,
            kali_linux,
            sql_injection,
            networking,
            ctf,
            dark_web
        ],
        outputs=output
    )

    clear_btn.click(
        lambda: [None, None, None, None, 0, None, None, ""],
        outputs=[
            coding_hours,
            linux_usage,
            kali_linux,
            sql_injection,
            networking,
            ctf,
            dark_web,
            output
        ]
    )

# ======================================
# Launch App
# ======================================
if __name__ == "__main__":
    demo.launch()