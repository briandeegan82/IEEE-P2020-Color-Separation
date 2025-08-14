import numpy as np

# 1. Generate input matrices
def generate_input_matrices(n, k, m1, m2):
    i1 = np.zeros((n, n, k))
    i2 = np.zeros((n, n, k))
    for channel in range(k):
        i1[..., channel] = np.sqrt(m1[channel]) * np.random.randn(n, n) + m1[channel]
        i2[..., channel] = np.sqrt(m2[channel]) * np.random.randn(n, n) + m2[channel]
    return i1, i2

# 2. Compute per-channel stats
def compute_channel_stats(matrix):
    k = matrix.shape[2]
    means = np.zeros(k)
    variances = np.zeros(k)
    stds = np.zeros(k)
    for channel in range(k):
        data = matrix[..., channel].ravel()
        means[channel] = np.mean(data)
        variances[channel] = np.var(data, ddof=1)
        stds[channel] = np.sqrt(variances[channel])
    return means, variances, stds

# 3. Covariance and correlation between channels
def compute_cov_corr(i1, i2):
    k = i1.shape[2]
    covs = np.zeros((k, k))
    corrs = np.zeros((k, k))
    for ch1 in range(k):
        for ch2 in range(k):
            d1 = i1[..., ch1].ravel()
            d2 = i2[..., ch2].ravel()
            covs[ch1, ch2] = np.cov(d1, d2)[0, 1]
            corrs[ch1, ch2] = np.corrcoef(d1, d2)[0, 1]
    return covs, corrs

# 4. Distances and separation
def compute_distances_and_separation(i1, i2):
    k = i1.shape[2]
    mean1, var1, _ = compute_channel_stats(i1)
    mean2, var2, _ = compute_channel_stats(i2)
    # Covariance matrices
    cov1 = np.zeros((k, k))
    cov2 = np.zeros((k, k))
    for ch1 in range(k):
        for ch2 in range(k):
            d1 = i1[..., ch1].ravel()
            d2 = i1[..., ch2].ravel()
            cov1[ch1, ch2] = np.cov(d1, d2)[0, 1]
            d1 = i2[..., ch1].ravel()
            d2 = i2[..., ch2].ravel()
            cov2[ch1, ch2] = np.cov(d1, d2)[0, 1]
    S_pooled = (cov1 + cov2) / 2
    mean_diff = mean1 - mean2
    mahal = np.sqrt(mean_diff.T @ np.linalg.inv(S_pooled) @ mean_diff)
    # Overall mutual std
    overall_mutual_std = np.sqrt((np.sum(var1) + np.sum(var2)) / (2 * k))
    euclidean = np.linalg.norm(mean_diff)
    # Per-channel separation
    per_channel = []
    for ch in range(k):
        mdiff = abs(mean1[ch] - mean2[ch])
        std1 = np.sqrt(var1[ch])
        std2 = np.sqrt(var2[ch])
        mutual_std = np.sqrt((std1 ** 2 + std2 ** 2) / 2)
        sep = mdiff / mutual_std if mutual_std != 0 else np.nan
        per_channel.append((mdiff, mutual_std, sep))
    overall_sep = euclidean / overall_mutual_std
    return {
        'mean1': mean1, 'mean2': mean2,
        'cov1': cov1, 'cov2': cov2, 'S_pooled': S_pooled,
        'mahal': mahal, 'euclidean': euclidean,
        'overall_mutual_std': overall_mutual_std,
        'overall_sep': overall_sep,
        'per_channel': per_channel
    }

# 5. Linear transformation
def apply_linear_transformation(i1, i2, g):
    n = i1.shape[0]
    k = i1.shape[2]
    i1r = i1.reshape(-1, k)
    i2r = i2.reshape(-1, k)
    o1r = i1r @ g.T
    o2r = i2r @ g.T
    o1 = o1r.reshape(n, n, 3)
    o2 = o2r.reshape(n, n, 3)
    return o1, o2

# 6. Predict output stats
def predict_output_stats(g, m1, m2):
    pred_mean_o1 = g @ m1
    pred_mean_o2 = g @ m2
    pred_var_o1 = np.array([g[j, :] @ np.diag(m1) @ g[j, :].T for j in range(3)])
    pred_var_o2 = np.array([g[j, :] @ np.diag(m2) @ g[j, :].T for j in range(3)])
    pred_cov_o1 = g @ np.diag(m1) @ g.T
    pred_cov_o2 = g @ np.diag(m2) @ g.T
    pred_S_pooled = (pred_cov_o1 + pred_cov_o2) / 2
    pred_mahal = np.sqrt((pred_mean_o1 - pred_mean_o2).T @ np.linalg.inv(pred_S_pooled) @ (pred_mean_o1 - pred_mean_o2))
    return {
        'mean_o1': pred_mean_o1, 'mean_o2': pred_mean_o2,
        'var_o1': pred_var_o1, 'var_o2': pred_var_o2,
        'cov_o1': pred_cov_o1, 'cov_o2': pred_cov_o2,
        'S_pooled': pred_S_pooled, 'mahal': pred_mahal
    }

# 7. Compute actual output stats and compare
def compute_output_metrics(o1, o2, pred_stats):
    mean_o1, var_o1, _ = compute_channel_stats(o1)
    mean_o2, var_o2, _ = compute_channel_stats(o2)
    # Covariance matrices
    cov_o1 = np.zeros((3, 3))
    cov_o2 = np.zeros((3, 3))
    for ch1 in range(3):
        for ch2 in range(3):
            d1 = o1[..., ch1].ravel()
            d2 = o1[..., ch2].ravel()
            cov_o1[ch1, ch2] = np.cov(d1, d2)[0, 1]
            d1 = o2[..., ch1].ravel()
            d2 = o2[..., ch2].ravel()
            cov_o2[ch1, ch2] = np.cov(d1, d2)[0, 1]
    S_pooled = (cov_o1 + cov_o2) / 2
    mean_diff = mean_o1 - mean_o2
    mahal = np.sqrt(mean_diff.T @ np.linalg.inv(S_pooled) @ mean_diff)
    euclidean = np.linalg.norm(mean_diff)
    total_var_o1 = np.sum(var_o1)
    total_var_o2 = np.sum(var_o2)
    overall_mutual_std = np.sqrt((total_var_o1 + total_var_o2) / 6)
    overall_sep = euclidean / overall_mutual_std
    # Per-channel
    per_channel = []
    for j in range(3):
        mdiff = abs(mean_o1[j] - mean_o2[j])
        std1 = np.sqrt(var_o1[j])
        std2 = np.sqrt(var_o2[j])
        mutual_std = np.sqrt((std1 ** 2 + std2 ** 2) / 2)
        sep = mdiff / mutual_std if mutual_std != 0 else np.nan
        per_channel.append((mdiff, mutual_std, sep))
    return {
        'mean_o1': mean_o1, 'mean_o2': mean_o2,
        'var_o1': var_o1, 'var_o2': var_o2,
        'cov_o1': cov_o1, 'cov_o2': cov_o2,
        'S_pooled': S_pooled, 'mahal': mahal,
        'euclidean': euclidean, 'overall_mutual_std': overall_mutual_std,
        'overall_sep': overall_sep, 'per_channel': per_channel,
        'pred_stats': pred_stats
    }

# 8. Main analysis function
def main():
    np.random.seed(42)  # For reproducibility
    n = 1000
    k = 3
    m1 = 100 + np.arange(k) * 50
    max_channel_difference = 2
    channel_differences = max_channel_difference * np.random.rand(k)
    m2 = m1 + channel_differences
    i1, i2 = generate_input_matrices(n, k, m1, m2)
    print('Input matrix stats:')
    for name, mat in zip(['i1', 'i2'], [i1, i2]):
        means, vars, stds = compute_channel_stats(mat)
        print(f'  {name}:')
        for ch in range(k):
            print(f'    Channel {ch+1}: Mean={means[ch]:.2f}, Var={vars[ch]:.2f}, Std={stds[ch]:.2f}')
    covs, corrs = compute_cov_corr(i1, i2)
    print('\nCovariance and correlation between channels:')
    for ch1 in range(k):
        for ch2 in range(k):
            print(f'  i1 Ch{ch1+1} - i2 Ch{ch2+1}: Cov={covs[ch1, ch2]:.2f}, Corr={corrs[ch1, ch2]:.2f}')
    # Input distances
    input_metrics = compute_distances_and_separation(i1, i2)
    print('\nInput matrix separations:')
    for ch, (mdiff, mstd, sep) in enumerate(input_metrics['per_channel']):
        print(f'  Channel {ch+1}: MeanDiff={mdiff:.2f}, MutualStd={mstd:.2f}, Separation={sep:.2f}')
    print(f'  Overall: Euclidean={input_metrics["euclidean"]:.2f}, MutualStd={input_metrics["overall_mutual_std"]:.2f}, Separation={input_metrics["overall_sep"]:.2f}, Mahalanobis={input_metrics["mahal"]:.2f}')
    # Transformation
    g = -3 + 6 * np.random.rand(3, k)
    print('\nTransformation matrix g:')
    for i in range(3):
        print(f'  Row {i+1}:', ' '.join(f'{v:8.3f}' for v in g[i]))
    o1, o2 = apply_linear_transformation(i1, i2, g)
    pred_stats = predict_output_stats(g, m1, m2)
    output_metrics = compute_output_metrics(o1, o2, pred_stats)
    print('\nOutput matrix separations:')
    pred_per_channel = [
        (abs(pred_stats['mean_o1'][j] - pred_stats['mean_o2'][j]),
         np.sqrt(pred_stats['var_o1'][j]),
         np.sqrt(pred_stats['var_o2'][j]))
        for j in range(3)
    ]
    act_per_channel = output_metrics['per_channel']
    for ch, (pred, act) in enumerate(zip(pred_per_channel, act_per_channel)):
        pred_mdiff, pred_std1, pred_std2 = pred
        act_mdiff, act_mstd, act_sep = act
        print(f'  Channel {ch+1}: PredMeanDiff={pred_mdiff:.2f}, ActMeanDiff={act_mdiff:.2f}, ActMutualStd={act_mstd:.2f}, ActSeparation={act_sep:.2f}')
    pred_euclidean = np.linalg.norm(pred_stats['mean_o1']-pred_stats['mean_o2'])
    pred_mutual_std = np.sqrt((np.sum(pred_stats['var_o1']) + np.sum(pred_stats['var_o2'])) / 6)
    pred_separation = pred_euclidean / pred_mutual_std
    print(f'  Overall: PredEuclidean={pred_euclidean:.2f}, ActEuclidean={output_metrics["euclidean"]:.2f}, PredMutualStd={pred_mutual_std:.2f}, ActMutualStd={output_metrics["overall_mutual_std"]:.2f}, PredSeparation={pred_separation:.2f}, ActSeparation={output_metrics["overall_sep"]:.2f}, PredMahal={pred_stats["mahal"]:.2f}, ActMahal={output_metrics["mahal"]:.2f}')
    # Means and variances
    print('\nMeans and variances for output matrices:')
    for name, pred, act in zip(['o1', 'o2'], [pred_stats['mean_o1'], pred_stats['mean_o2']], [output_metrics['mean_o1'], output_metrics['mean_o2']]):
        print(f'  {name} means:')
        for j in range(3):
            print(f'    Channel {j+1}: Pred={pred[j]:.2f}, Act={act[j]:.2f}, Diff={abs(pred[j]-act[j]):.2f}')
    for name, pred, act in zip(['o1', 'o2'], [pred_stats['var_o1'], pred_stats['var_o2']], [output_metrics['var_o1'], output_metrics['var_o2']]):
        print(f'  {name} variances:')
        for j in range(3):
            print(f'    Channel {j+1}: Pred={pred[j]:.2f}, Act={act[j]:.2f}, Diff={abs(pred[j]-act[j]):.2f}')
    # Covariance and correlation between output channels
    print('\nCovariance and correlation between output channels:')
    for ch1 in range(3):
        for ch2 in range(3):
            d1 = o1[..., ch1].ravel()
            d2 = o2[..., ch2].ravel()
            cov = np.cov(d1, d2)[0, 1]
            corr = np.corrcoef(d1, d2)[0, 1]
            print(f'  o1 Ch{ch1+1} - o2 Ch{ch2+1}: Cov={cov:.2f}, Corr={corr:.2f}')

if __name__ == '__main__':
    main() 