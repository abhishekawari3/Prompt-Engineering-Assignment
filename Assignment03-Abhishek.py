
from openai import OpenAI
import math

client = OpenAI()

prompt = input("Enter your prompt: ")

response = client.responses.create(
    model="gpt-4.1",
    input=prompt,
    logprobs=True,
    top_logprobs=5,
    max_output_tokens=100,
)

text = response.output[0].content[0].text
print("\nGenerated Response:\n")
print(text)

print("\nToken Analysis:\n")
print(f"{'Token':<20} {'Log Prob':<15} {'Probability':<15} {'Cumulative'}")

cumulative = 1.0

try:
    tokens = response.output[0].content[0].logprobs
    for t in tokens:
        token = t.token
        logp = t.logprob
        prob = math.exp(logp)
        cumulative *= prob

        if prob > 0.8:
            color = "GREEN"
        elif prob > 0.5:
            color = "YELLOW"
        else:
            color = "RED"

        print(f"{token:<20} {logp:<15.4f} {prob:<15.6f} {cumulative:.6f}  {color}")
except Exception:
    print("Token log probabilities are unavailable for this model or SDK version.")
