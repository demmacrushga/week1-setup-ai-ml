from transformers import pipeline

generator = pipeline("text-generation", model="distilgpt2")

prompt = "Say hello in one sentence:"
out = generator(
    prompt,
    max_new_tokens=40,
    do_sample=True,
    temperature=0.7,
    top_p=0.9
)

print("Prompt:", prompt)
print("Reply :", out[0]["generated_text"])
