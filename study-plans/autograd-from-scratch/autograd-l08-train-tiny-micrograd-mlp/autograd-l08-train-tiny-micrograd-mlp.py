import torch


def train_tiny_micrograd_mlp(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    weights: list[torch.Tensor],
    biases: list[torch.Tensor],
    learning_rate: float,
    steps: int,
) -> tuple:
    def forward(x, ws, bs):
        activations = [x]
        h = x
        for w, b in zip(ws, bs):
            h = torch.tanh(h @ w.T + b)
            activations.append(h)
        return activations

    trained_weights = [w.clone() for w in weights]
    trained_biases = [b.clone() for b in biases]
    loss_history = []
    num_layers = len(trained_weights)
    batch_size = inputs.shape[0]

    for _ in range(steps):
        activations = forward(inputs, trained_weights, trained_biases)
        preds = activations[-1].squeeze(-1)
        loss = torch.sum((preds - targets) ** 2)
        loss_history.append(loss.clone())

        if batch_size > 0:
            grad_h = (2.0 * (preds - targets)).unsqueeze(-1)
            grad_w_list = [None] * num_layers
            grad_b_list = [None] * num_layers

            for i in range(num_layers - 1, -1, -1):
                h_prev = activations[i]
                h_curr = activations[i + 1]
                grad_z = grad_h * (1.0 - h_curr * h_curr)

                grad_w_list[i] = grad_z.T @ h_prev
                grad_b_list[i] = grad_z.sum(dim=0)
                grad_h = grad_z @ trained_weights[i]

            for i in range(num_layers):
                trained_weights[i] = trained_weights[i] - learning_rate * grad_w_list[i]
                trained_biases[i] = trained_biases[i] - learning_rate * grad_b_list[i]

    final_activations = forward(inputs, trained_weights, trained_biases)
    final_preds = final_activations[-1].squeeze(-1)
    final_loss = torch.sum((final_preds - targets) ** 2)

    return final_preds, final_loss, trained_weights, trained_biases, loss_history
