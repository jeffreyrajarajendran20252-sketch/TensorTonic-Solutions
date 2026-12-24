import math

def gaussian_naive_bayes(X_train: list, y_train: list, X_test: list) -> list:
    eps = 1e-9
    n = len(X_train)
    n_features = len(X_train[0])

    grouped = {}
    for x, y in zip(X_train, y_train):
        grouped.setdefault(y, []).append(x)

    priors = {}
    means = {}
    variances = {}

    for c, samples in grouped.items():
        nc = len(samples)
        priors[c] = nc / n
        c_means = []
        c_vars = []
        for j in range(n_features):
            mean = sum(row[j] for row in samples) / nc
            var = sum((row[j] - mean) ** 2 for row in samples) / nc + eps
            c_means.append(mean)
            c_vars.append(var)
        means[c] = c_means
        variances[c] = c_vars

    predictions = []
    for x in X_test:
        best_class = None
        best_log_prob = float("-inf")
        for c in grouped:
            log_prob = math.log(priors[c])
            for j in range(n_features):
                var = variances[c][j]
                mean = means[c][j]
                log_prob += -0.5 * math.log(2 * math.pi * var) - ((x[j] - mean) ** 2) / (2 * var)
            if log_prob > best_log_prob:
                best_log_prob = log_prob
                best_class = int(c)
        predictions.append(best_class)

    return predictions
