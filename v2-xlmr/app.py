import gradio as gr
import torch
import os
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ── Configuration ──────────────────────────────────────────────────
PATH_XLMR = "Models/xlmr_detector/best/"
MIN_WORDS = 15
CONFIDENCE_THRESHOLD = 0.65

print("Starting Farras AI Detection App...")

device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# ── Load XLM-RoBERTa (97.3% accuracy, multi-generator) ────────────
xlmr_ready = False
try:
    print(f"Loading XLM-RoBERTa from {PATH_XLMR}...")
    tokenizer = AutoTokenizer.from_pretrained(PATH_XLMR)
    model = AutoModelForSequenceClassification.from_pretrained(PATH_XLMR).to(device)
    model.eval()
    xlmr_ready = True
    print("XLM-RoBERTa loaded successfully")
except Exception as e:
    print(f"Error loading XLM-RoBERTa: {e}")
    model = None
    tokenizer = None


# ── Prediction ─────────────────────────────────────────────────────
def predict(text: str):
    """Classify Arabic text as human-written or AI-generated."""
    if not text or not text.strip():
        return {"تنبيه": "الرجاء إدخال نص."}

    words = text.strip().split()
    if len(words) < MIN_WORDS:
        return {"تنبيه": f"الرجاء إدخال نص أطول (على الأقل {MIN_WORDS} كلمة). أدخلت {len(words)} كلمة فقط."}

    if not xlmr_ready:
        return {"خطأ": "لم يتم تحميل النموذج. تحقق من ملفات النماذج."}

    try:
        # No Arabic normalization — preserves detection signals
        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding="max_length",
            max_length=256
        ).to(device)

        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=1)

        human_prob = float(probs[0][0])
        ai_prob = float(probs[0][1])

        confidence = max(human_prob, ai_prob)
        if confidence < CONFIDENCE_THRESHOLD:
            return {
                "غير مؤكد — أدخل نصاً أطول": confidence,
                "نص بشري": human_prob,
                "ذكاء اصطناعي": ai_prob,
            }

        return {
            "نص بشري": human_prob,
            "ذكاء اصطناعي": ai_prob,
        }

    except Exception as e:
        return {"خطأ": f"حدث خطأ: {str(e)}"}


# ── Gradio UI ──────────────────────────────────────────────────────
with gr.Blocks(title="فرّاس — كاشف النصوص") as demo:
    gr.Markdown("# فرّاس")
    gr.Markdown("### كاشف النصوص العربية المولّدة بالذكاء الاصطناعي")
    gr.Markdown("من **فراسة** — القدرة على التمييز")

    with gr.Row():
        with gr.Column(scale=2):
            text_input = gr.Textbox(
                lines=8,
                label="أدخل النص العربي",
                placeholder="الصق النص هنا للتحليل...",
                rtl=True
            )
        with gr.Column(scale=1):
            result_output = gr.Label(label="النتيجة")

    analyze_btn = gr.Button("تحليل البصمة", variant="primary", size="lg")
    analyze_btn.click(predict, inputs=text_input, outputs=result_output, api_name="predict_ensemble")

    gr.Markdown("---")
    gr.Markdown(
        "فرّاس يعتمد على نموذج XLM-RoBERTa المدرّب على نصوص من أربعة مولّدات ذكاء اصطناعي مختلفة."
    )
    gr.Markdown(
        "أول أداة مفتوحة المصدر مخصصة للكشف عن النصوص العربية المولّدة بالذكاء الاصطناعي."
    )

if __name__ == "__main__":
    demo.launch()
