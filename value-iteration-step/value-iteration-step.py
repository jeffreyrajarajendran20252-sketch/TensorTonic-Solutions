def value_iteration_step(values: list, transitions: list, rewards: list, gamma: float) -> list[float]:
    """
    Returns one updated floating-point value for every state.
    """
    new_values = []
    num_states = len(values)
    
    for s in range(num_states):
        best_action_val = float('-inf')
        for a in range(len(transitions[s])):
            expected_next_val = sum(
                transitions[s][a][s_next] * values[s_next]
                for s_next in range(num_states)
            )
            action_val = rewards[s][a] + gamma * expected_next_val
            if action_val > best_action_val:
                best_action_val = action_val
        new_values.append(float(best_action_val))
        
    return new_values