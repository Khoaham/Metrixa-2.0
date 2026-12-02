import concurrent.futures
from openai import OpenAI

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key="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",
)

# Number of parallel requests
X = 10   # <--- Increase this until it breaks


def do_single_call(index: int):
    """
    Performs a single reasoning-enabled API request.
    """

    try:
        response = client.chat.completions.create(
            model="x-ai/grok-4.1-fast",
            messages=[
                {
                    "role": "user",
                    "content": "How many r's are in the word 'strawberry'?"
                }
            ],
            extra_body={"reasoning": {"enabled": True}},
        )

        msg = response.choices[0].message
        return (index, "OK", msg.content)

    except Exception as e:
        return (index, "ERROR", str(e))


def main():
    with concurrent.futures.ThreadPoolExecutor(max_workers=X) as executor:
        futures = [executor.submit(do_single_call, i) for i in range(X)]

        for fut in concurrent.futures.as_completed(futures):
            idx, status, output = fut.result()
            preview = output[:200] if isinstance(output, str) else output
            print(f"[{idx}] {status}: {preview}")


if __name__ == "__main__":
    main()
