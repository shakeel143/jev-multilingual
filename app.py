# Local adaptation of the Jev-Multilingual Space. Removed ZeroGPU, pinned weights, clarified output labels.
import gradio as gr
import jev_urdu
from jev_urdu import choice, yes_no


# 1. Load model
print("Downloading and loading shakeel143/jev-multilingual...")
model = jev_urdu.load("shakeel143/jev-multilingual", device="cpu", revision="1dd32a45462e7e7db5b87abaf579f4ed767d05a3")
print("✅ Model loaded successfully!")

# 2. Native Sindhi Presets
SINDHI_PRESETS = {
    "sentiment": {
        "sentiment": choice("جذباتي رجحان ڇا آهي؟", ["مثبت", "منفي", "غير جانبدار"]),
        "dissatisfied": yes_no("ڇا واضح عدم اطمينان آهي؟"),
    },
    "triage": {
        "issue": choice("بنيادي مسئلو ڇا آهي؟", [
            "ريفنڊ", "ترسيل", "لاگ ان", "ادائيگي", "ٽيڪنيڪل مسئلو", "اڪائونٽ", "منسوخي", "پراڊڪٽ"
        ]),
        "priority": choice("ترجيح ڇا هئڻ گهرجي؟", ["فوري", "جلد", "معمول"]),
        "wants_human": yes_no("ڇا انساني نمائندي جي واضح درخواست آهي؟"),
    },
    "topic": {
        "topic": choice("هي پيغام ڪهڙي موضوع سان لاڳاپيل آهي؟", [
            "تعليم", "ٽيڪنالاجي", "زراعت", "صحت", "ٻيو"
        ]),
    },
}

def run_inference(text, task, custom_q, custom_opts):
    if not text.strip():
        return "Please enter a message to evaluate.", None

    if task == "Sentiment Analysis (Sindhi / Urdu / Roman)":
        is_latin = any("a" <= c <= "z" or "A" <= c <= "Z" for c in text)
        if is_latin:
            q = {"sentiment": choice("Message jo sentiment chha aa?", ["positive", "negative", "neutral"])}
            res = model.ask(text, q)["sentiment"]
            probs = res.get("probabilities", {res["answer"]: res["probability"]})
            summary = f"**Decision:** `{res['answer']}`\n**Confidence:** {res['probability']:.2%}"
            return summary, probs
        else:
            res = model.ask(text, SINDHI_PRESETS["sentiment"])
            s = res["sentiment"]
            probs = s.get("probabilities", {s["answer"]: s["probability"]})
            summary = f"**جذباتي رجحان:** `{s['answer']}`\n**پڪ (Confidence):** {s['probability']:.2%}\n**عدم اطمينان (Dissatisfied):** {res['dissatisfied']['answer']}"
            return summary, probs

    elif task == "Support Triage & Urgency (Sindhi)":
        res = model.ask(text, SINDHI_PRESETS["triage"])
        issue = res["issue"]
        priority = res["priority"]
        summary = (
            f"**بنيادي مسئلو (Issue):** `{issue['answer']}` ({issue['probability']:.2%})\n"
            f"**ترجيح (Priority):** `{priority['answer']}` ({priority['probability']:.2%})\n"
            f"**انساني نمائندي جي درخواست؟ (Human agent requested):** `{res['wants_human']['answer']}`"
        )
        return summary, issue.get("probabilities", {})

    elif task == "Topic Classification (Sindhi)":
        res = model.ask(text, SINDHI_PRESETS["topic"])
        t = res["topic"]
        probs = t.get("probabilities", {t["answer"]: t["probability"]})
        summary = f"**موضوع (Topic):** `{t['answer']}`\n**پڪ (Confidence):** {t['probability']:.2%}"
        return summary, probs

    elif task == "Urdu Triage & Sentiment":
        t = model.triage(text)
        s = model.sentiment(text)
        summary = (
            f"**بنیادی مسئلہ:** `{t['issue']['answer']}` ({t['issue']['probability']:.2%})\n"
            f"**ترجیح:** `{t['priority']['answer']}` ({t['priority']['probability']:.2%})\n"
            f"**جذباتی رجحان:** `{s['sentiment']['answer']}` ({s['sentiment']['probability']:.2%})"
        )
        return summary, t["issue"].get("probabilities", {})

    elif task == "Custom Dynamic Question":
        if not custom_q.strip() or not custom_opts.strip():
            return "Please provide both a custom question and comma-separated options.", None
        opts = [o.strip() for o in custom_opts.split(",") if o.strip()]
        q = {"custom": choice(custom_q, opts)}
        res = model.ask(text, q)["custom"]
        probs = res.get("probabilities", {res["answer"]: res["probability"]})
        summary = f"**Selected Option:** `{res['answer']}`\n**Confidence:** {res['probability']:.2%}"
        return summary, probs

# Build UI
with gr.Blocks(title="Jev-Multilingual Demo") as demo:
    gr.Markdown(
        """
        # 🚀 Jev-Multilingual: Interactive Decision AI Demo
        ### Urdu, Sindhi & Roman Sindhi Structured Decisions
        **Developed by [Shakeel Ahmed Sanjrani](https://huggingface.co/shakeel143) • Base model by [LughaatNLP (Muhammad Noman)](https://huggingface.co/muhammadnoman76/jev-urdu)**
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            input_text = gr.Textbox(
                label="Input Message / Text",
                placeholder="Type your message in Sindhi, Roman Sindhi, or Urdu...",
                lines=4,
            )
            task_selector = gr.Dropdown(
                choices=[
                    "Sentiment Analysis (Sindhi / Urdu / Roman)",
                    "Support Triage & Urgency (Sindhi)",
                    "Topic Classification (Sindhi)",
                    "Urdu Triage & Sentiment",
                    "Custom Dynamic Question",
                ],
                value="Sentiment Analysis (Sindhi / Urdu / Roman)",
                label="Select Decision Task",
            )

            with gr.Accordion("Custom Dynamic Question Settings", open=False):
                custom_q = gr.Textbox(
                    label="Custom Question Instructions",
                    value="هن پيغام جو ارادو ڇا آهي؟",
                )
                custom_opts = gr.Textbox(
                    label="Options (comma-separated)",
                    value="خريداري, معلومات, شڪايت, مدد",
                )

            submit_btn = gr.Button("⚡ Run Decision", variant="primary")

        with gr.Column(scale=1):
            output_summary = gr.Markdown(label="Decision Summary", value="*Decisions will appear here after clicking Run.*")
            output_probs = gr.Label(label="Model scores (uncalibrated)", num_top_classes=5)

    submit_btn.click(
        fn=run_inference,
        inputs=[input_text, task_selector, custom_q, custom_opts],
        outputs=[output_summary, output_probs],
    )

    gr.Examples(
        examples=[
            ["اسان جي يونيورسٽي پورٽل ٽن ڏينهن کان لاگ ان نٿو ٿئي، فيس جمع ڪرائڻي آهي فوراً ڏسو.", "Support Triage & Urgency (Sindhi)"],
            ["اسان جي زمين ۾ ڪڻڪ جو فصل ڏاڍو سٺو ٿيو آهي ۽ پاڻي به ملي ويو.", "Topic Classification (Sindhi)"],
            ["hee phone daadho kharab aa, baar baar band thi tho sakht mayosi thi.", "Sentiment Analysis (Sindhi / Urdu / Roman)"],
            ["munh khe hi service daadhi pasand aayi, staff daadho sutho aa.", "Sentiment Analysis (Sindhi / Urdu / Roman)"],
            ["میرا پارسل دو ہفتے سے نہیں پہنچا، فوری معلومات فراہم کریں۔", "Urdu Triage & Sentiment"],
        ],
        inputs=[input_text, task_selector],
    )

if __name__ == "__main__":
    demo.queue().launch()
