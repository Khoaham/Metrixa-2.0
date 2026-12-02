import subprocess
import time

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

START = 65        # your starting shard
END = 508  # how many shards total to run
CHUNK = 10        # run 10 shards per batch

PY_SCRIPT = "/home/dtth/proj_paper/duy/url_llm_afk/author_affiliation_parallel_riel.py"

for chunk_start in range(START, END + 1, CHUNK):
    chunk_end = min(chunk_start + CHUNK - 1, END)

    print(f"\n=== Running chunk {chunk_start} → {chunk_end} ===")

    active_sessions = []  # store all 10 sessions

    # 1️⃣ Start all sessions in this chunk simultaneously
    for shard_num in range(chunk_start, chunk_end + 1):
        shard = f"{shard_num:04d}"
        session_name = f"shard_{shard}"
        api_key = API_KEY[shard_num % len(API_KEY)]

        start_cmd = (
            f"tmux new-session -d -s {session_name} "
            f"\"bash -c 'python {PY_SCRIPT} --shard {shard} --api-key {api_key}'\""
        )

        subprocess.run(start_cmd, shell=True)
        print(f"Started {session_name}")

        active_sessions.append(session_name)

    print(f"Started {len(active_sessions)} sessions. Waiting for completion...")

    # 2️⃣ Poll: wait until all sessions finish
    while active_sessions:
        still_running = []
        for session in active_sessions:
            # check if tmux session exists
            out = subprocess.run(
                f"tmux ls | grep {session}",
                shell=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE
            )

            if out.returncode != 0:
                print(f"{session} finished.")
                # Kill just in case log/bash still alive
                subprocess.run(f"tmux kill-session -t {session}", shell=True)
                print(f"Killed {session}")
            else:
                still_running.append(session)

        active_sessions = still_running
        time.sleep(1)  # avoid CPU spam

    print(f"Chunk {chunk_start}-{chunk_end} completed.")
