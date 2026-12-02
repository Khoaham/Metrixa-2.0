from openai import OpenAI

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key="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",
)

completion = client.chat.completions.create(
    extra_headers={
        "HTTP-Referer": "<YOUR_SITE_URL>",
        "X-Title": "<YOUR_SITE_NAME>",
    },
    model="openai/gpt-4o-mini-2024-07-18",
    messages=[
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Find where COP30 Climate Conference in Brazil happened"}
            ],
        }
    ],
    # Add the plugin configuration here:
    extra_body={
        "plugins": [
            {
                "id": "web",
                "max_results": 2,            # how many search results to fetch
                # optional: you can force a particular search engine:
                # "engine": "exa",           # "native", "exa", or omit for default
                # optional: custom prompt to supply to LLM about how to use the results
                # "search_prompt": "Here are some relevant web results:"
            }
        ]
    }
)

print(completion.choices[0].message.content)
