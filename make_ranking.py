import json
import matplotlib.pyplot as plt

CLONE_GROUP_SIZE = 6      # group size k
THRESHOLD = 10            # max allowed difference (actual - original)


def clean_matched_strings(matched):
    cleaned = []
    for s in matched:
        keep = True
        for t in matched:
            if s != t and s in t:
                keep = False
                break
        if keep:
            cleaned.append(s)
    return cleaned


def main():
    # ----- Load strong_universities.json -----
    with open("strong_universities.json", "r", encoding="utf-8") as f:
        strong_lists = json.load(f)

    # ----- Load fake_data.json -----
    with open("fake_data.json", "r", encoding="utf-8") as f:
        fake_data = json.load(f)

    trees = fake_data.get("results", [])

    # ============================================================
    #  CLONE FACTORS
    # ============================================================
    k = CLONE_GROUP_SIZE
    n = len(strong_lists)
    clone_factor_map = {}

    idx = n - 1
    factor = 0

    while idx >= 0:
        group_start = max(0, idx - k + 1)

        for i in range(group_start, idx + 1):
            rep = strong_lists[i][0] if strong_lists[i] else "(empty list)"
            clone_factor_map[rep] = factor

        idx = group_start - 1
        factor += 1

    # ============================================================
    #  EXPAND matched_strings BASED ON CLONE FACTORS
    # ============================================================
    for tree in trees:
        matched = tree.get("matched_strings", [])
        new_matched = list(matched)

        for uni_list in strong_lists:
            if not uni_list:
                continue

            rep = uni_list[0]
            clone_factor = clone_factor_map.get(rep, 0)

            for s in matched:
                if s in uni_list:
                    new_matched.extend([s] * clone_factor)

        tree["matched_strings"] = new_matched

    # ============================================================
    # CLEAN matched_strings (substring shadow removal)
    # ============================================================
    for tree in trees:
        tree["matched_strings"] = clean_matched_strings(tree.get("matched_strings", []))

    # ============================================================
    #  COMPUTE CONTRIBUTIONS
    # ============================================================
    contributions = []

    for uni_list in strong_lists:
        rep = uni_list[0] if uni_list else "(empty list)"
        contri = 0.0

        for tree in trees:
            affiliations = tree.get("affiliations", [])
            matched = tree.get("matched_strings", [])

            if not affiliations:
                continue

            add_value = 1.0 / len(affiliations)

            for s in matched:
                if s in uni_list:
                    contri += add_value

        contributions.append((contri, rep))

    contributions.sort(reverse=True, key=lambda x: x[0])

    # ============================================================
    #  RANK DIFFERENCE COMPUTATION
    # ============================================================
    rank_map = {name: rank for rank, (score, name) in enumerate(contributions, start=1)}

    original_rank_lookup = {
        (lst[0] if lst else "(empty list)"): i
        for i, lst in enumerate(strong_lists, start=1)
    }

    original_ranks = []
    rank_differences = []

    for original_rank, uni_list in enumerate(strong_lists, start=1):
        rep = uni_list[0] if uni_list else "(empty list)"
        actual_rank = rank_map[rep]
        diff = actual_rank - original_rank

        original_ranks.append(original_rank)
        rank_differences.append(diff)

    # ============================================================
    #  APPLY FILTER: EXCLUDE LARGE DIFFERENCE OR ZERO CONTRIBUTION
    # ============================================================
    filtered_contributions = []

    for (score, name) in contributions:
        original_rank = original_rank_lookup[name]
        actual_rank = rank_map[name]
        diff = actual_rank - original_rank

        if score == 0:
            continue
        if diff > THRESHOLD:
            continue

        filtered_contributions.append((score, name))

    # Re-sort since some entries are removed
    filtered_contributions.sort(reverse=True, key=lambda x: x[0])

    filtered_rank_map = {
        name: rank for rank, (score, name) in enumerate(filtered_contributions, start=1)
    }

    # ============================================================
    #  PLOT RANK DIFFERENCE
    # ============================================================
    plt.figure(figsize=(10, 5))
    plt.plot(original_ranks, rank_differences, marker="o")
    plt.axhline(0)
    plt.xlabel("Original Rank (Appearance Order)")
    plt.ylabel("Actual Rank − Original Rank")
    plt.title("Difference Between Original Rank and Actual Rank")
    plt.grid(True)
    plt.savefig("rank_difference_plot.png", dpi=300)

    # ============================================================
    #  PRINT RESULTS
    # ============================================================
    print("Filtered ranking of contribution scores:")
    for rank, (score, name) in enumerate(filtered_contributions, start=1):
        print(f"{rank}. {name} → {score:.6f}")

    print("\nFiltered status of each strong university list:")
    for uni_list in strong_lists:
        rep = uni_list[0] if uni_list else "(empty list)"
        if rep in filtered_rank_map:
            print(f"{rep} → Rank {filtered_rank_map[rep]}")
        else:
            print(f"{rep} → EXCLUDED")


if __name__ == "__main__":
    main()
