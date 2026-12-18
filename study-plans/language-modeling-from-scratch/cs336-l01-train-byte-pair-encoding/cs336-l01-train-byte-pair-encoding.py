def train_bpe(corpus: list[str], vocab_size: int) -> dict:
    """
    Returns a dictionary of learned vocab entries and ordered merges.
    """
    if vocab_size <= 256:
        return {"vocab": [], "merges": []}

    vocab_bytes = {i: bytes([i]) for i in range(256)}
    sequences = [list(s.encode("utf-8")) for s in corpus]
    learned_vocab = []
    merges = []
    next_id = 256

    while next_id < vocab_size:
        counts = {}
        for seq in sequences:
            for i in range(len(seq) - 1):
                pair = (seq[i], seq[i + 1])
                counts[pair] = counts.get(pair, 0) + 1

        if not counts:
            break

        best_pair = max(
            counts,
            key=lambda pair: (counts[pair], vocab_bytes[pair[0]], vocab_bytes[pair[1]])
        )
        left_id, right_id = best_pair
        new_bytes = vocab_bytes[left_id] + vocab_bytes[right_id]

        vocab_bytes[next_id] = new_bytes
        learned_vocab.append([next_id, list(new_bytes)])
        merges.append([left_id, right_id, next_id])

        new_sequences = []
        for seq in sequences:
            merged = []
            i = 0
            n = len(seq)
            while i < n:
                if i + 1 < n and seq[i] == left_id and seq[i + 1] == right_id:
                    merged.append(next_id)
                    i += 2
                else:
                    merged.append(seq[i])
                    i += 1
            new_sequences.append(merged)

        sequences = new_sequences
        next_id += 1

    return {"vocab": learned_vocab, "merges": merges}
