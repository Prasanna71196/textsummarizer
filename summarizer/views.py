from django.shortcuts import render
from transformers import pipeline

# load once (basic model)
summarizer_pipeline = pipeline("summarization")  # uses a default model like bart-large-cnn [web:40][web:45]

def summarize_view(request):
    summary = None
    original_text = ""

    if request.method == "POST":
        original_text = request.POST.get("text", "")
        if original_text.strip():
            # simple call; you can tune min/max length later [web:40][web:45]
            result = summarizer_pipeline(
                original_text,
                max_length=130,
                min_length=30,
                do_sample=False,
            )
            summary = result[0]["summary_text"]

    return render(request, "summarizer/index.html", {
        "summary": summary,
        "original_text": original_text,
    })
