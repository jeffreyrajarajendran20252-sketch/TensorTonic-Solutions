def canonical_preference_pairs(records: list) -> dict:
    pairs = []
    for record in records:
        prompt_id = record["prompt_id"]
        # Sort candidates by ascending rank (rank 1 is best)
        candidates = sorted(record["candidates"], key=lambda x: x["rank"])
        
        n = len(candidates)
        for i in range(n):
            for j in range(i + 1, n):
                # Only include strictly better -> worse pairs
                if candidates[i]["rank"] < candidates[j]["rank"]:
                    pairs.append({
                        "prompt_id": prompt_id,
                        "winner_id": candidates[i]["id"],
                        "loser_id": candidates[j]["id"],
                    })
                    
    return {"pairs": pairs}
