import subprocess
import os
import time
# Danh sách API key
API_KEY = [
    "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",
    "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",
    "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",
    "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",
    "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",
    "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",
    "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",
    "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",
    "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",
    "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",
]
START = 80
END = 508
BATCH_SIZE = 10

def shard_finished(shard_str):
    """Check if extracted_combined/shard_str/author_affiliations_(shard_str).json exists."""
    folder = os.path.join("extracted_combined", shard_str)
    file_path = os.path.join(folder, f"author_affiliations_{shard_str}.json")
    return os.path.exists(file_path)

shards = list(range(START, END + 1))

# Split shards into batches of 10
for batch_start in range(0, len(shards), BATCH_SIZE):
    batch = shards[batch_start : batch_start + BATCH_SIZE]

    print(f"\n=== Starting batch: {batch} ===")

    # ---------------------------
    # 1) Start tmux sessions
    # ---------------------------
    for i, shard_num in enumerate(batch):
        shard_str = f"{shard_num:04d}"
        api_key = API_KEY[i % len(API_KEY)]
        session_name = f"shard_{shard_str}"

        tmux_cmd = (
            f"tmux new-session -d -s {session_name} "
            f"\"bash -c 'python author_affiliation_parallel.py "
            f"--api-key {api_key} --shard {shard_str}; exec bash'\""
        )

        subprocess.run(tmux_cmd, shell=True)
        print(f"Started tmux session {session_name} for shard {shard_str}")

    # ---------------------------
    # 2) WAIT until all shards in this batch finish
    # ---------------------------
    print(f"Waiting for batch {batch} to finish...")
    unfinished = set(f"{num:04d}" for num in batch)

    while unfinished:
        done_now = []
        for shard_str in list(unfinished):
            if shard_finished(shard_str):
                print(f"Shard {shard_str} finished ✓")
                done_now.append(shard_str)

        for d in done_now:
            unfinished.remove(d)

        if unfinished:
            print(f"Still waiting for: {sorted(unfinished)}")
            time.sleep(15)  # avoid spamming disk

    print(f"=== Batch {batch} finished ===\n")

print("All batches completed!")
