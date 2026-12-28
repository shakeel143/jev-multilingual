# Jev-Multilingual

[Try the demo](https://huggingface.co/spaces/shakeel143/jev-multilingual-demo) · [Model and weights](https://huggingface.co/shakeel143/jev-multilingual) · [Evaluation notes](EVALUATION.md)

**Shakeel Ahmed Sanjrani** independently adapted a fork of [Jev-Urdu by Muhammad Noman / LughaatNLP](https://huggingface.co/muhammadnoman76/jev-urdu) for structured decisions in Sindhi and Roman Sindhi alongside Urdu. This is a research pilot. Active development is paused.

## What it does

Give the model a message and a set of choices. For a Sindhi support message about a university portal login failure, the app can identify an issue category, assign priority and check whether the writer explicitly requested a human agent. These are separate decisions. The app also offers topic classification, sentiment analysis and custom choice questions.

The model scores options. A high score can still accompany an incorrect answer. Keep people in charge of support escalation. The sentiment demo uses a simple Latin-character heuristic, so mixed-script messages can be routed incorrectly.

## Run the local demo

Use Python 3.11 in a clean environment. From Git Bash on Windows run these commands at the repository root.

~~~bash
python -m venv .venv
source .venv/Scripts/activate
python -m pip install -r requirements.txt
python app.py
~~~

On Linux or macOS activate with `source .venv/bin/activate`. Open the local URL printed by Gradio. The first run needs internet and downloads about 1.29 GB of model weights plus tokenizer files. CPU inference can take time. The local app pins the [reviewed checkpoint](https://huggingface.co/shakeel143/jev-multilingual/tree/1dd32a45462e7e7db5b87abaf579f4ed767d05a3) and removes the hosted Space GPU decorator.

## Evidence and scope

The pilot used 34 training examples and 9 validation examples. The model got 8 of 9 validation examples correct. On 12 Roman Sindhi sentiment development prompts, both the base and adapted models scored 8 of 12. Seven prompts overlap with training. See [evaluation notes](EVALUATION.md) for the class trade-off and limits.

This repository contains the local demo, inference library and evaluation documentation. The [hosted application](https://huggingface.co/spaces/shakeel143/jev-multilingual-demo/tree/main) and [model files](https://huggingface.co/shakeel143/jev-multilingual/tree/main) remain on Hugging Face. Original exploratory notebooks are excluded. The library retains its upstream package name and defaults. Use app.py to load the multilingual checkpoint.

## Attribution

The [library](library/) retains the upstream packaging, authorship, [Apache 2.0 license](library/LICENSE) and [notices](library/NOTICE), including Laya attribution. Its inherited publishing instructions concern the upstream package. The [mmBERT encoder](https://huggingface.co/jhu-clsp/mmBERT-base) and separately hosted model artifacts have their own license information.
