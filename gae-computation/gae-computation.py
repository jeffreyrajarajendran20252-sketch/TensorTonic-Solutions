def gae(rewards: list, values: list, gamma: float, lam: float) -> list:
    T = len(rewards)
    advantages = [0.0] * T
    last_adv = 0.0
    for t in reversed(range(T)):
        delta = rewards[t] + gamma * values[t + 1] - values[t]
        last_adv = delta + gamma * lam * last_adv
        advantages[t] = float(last_adv)
    return advantages
