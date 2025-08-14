% Color Separation Analysis Script
% Robin Jenkin, NVIDIA
% Date: April 30, 2025
%
% This script demonstrates the statistical analysis of k-channel to 3-channel matrices
% and their linear transformations. It performs the following operations:
%
% 1. Input Matrix Generation:
%    - Creates two n×n×k matrices (i1 and i2) with specified means
%    - Each channel has its own mean and variance equal to the mean
%
% 2. Statistical Analysis of Input Matrices:
%    - Calculates means and variances for each channel
%    - Computes covariance and correlation between channels
%    - Measures Euclidean distances between means
%    - Calculates mutual standard deviations
%    - Computes noise-referred separation
%
% 3. Linear Transformation:
%    - Applies a 3×k transformation matrix g to both input matrices
%    - Creates output matrices o1 and o2 through matrix multiplication
%
% 4. Analysis of Output Matrices:
%    - Predicts and verifies means and variances
%    - Calculates predicted and actual:
%      * Euclidean distances between means
%      * Mutual standard deviations
%      * Noise-referred separations
%
% 5. Results Display:
%    - Presents all metrics in formatted tables
%    - Shows both predicted and actual values for comparison
%    - Includes per-channel and overall statistics
%
% This analysis is useful for understanding how linear transformations affect
% the statistical properties of multi-channel data, particularly in the context
% of color separation and signal processing applications.

% Initialize workspace
close all;  % Close any open figures
clc;        % Clear command window
clear;      % Clear workspace variables

% Define matrix size and properties
n = 1000;   % Matrix dimension (n×n)
k = 3;      % Number of input channels
m1 = 100 + (0:k-1)'*50;  % Base values for first matrix (k channels)
max_channel_difference = 2; % Maximum random difference between channels
% Generate random differences between 0 and max_channel_difference for each channel
channel_differences = max_channel_difference*rand(k,1);  % Random values between 0 and max_channel_difference
m2 = m1 + channel_differences;  % Mean values for second matrix differ by random amounts

% Generate input matrices with specified statistical properties
% Using normal distribution (randn) scaled to achieve desired mean and variance
i1 = zeros(n, n, k);  % Initialize first matrix
i2 = zeros(n, n, k);  % Initialize second matrix

% Generate each channel with specified mean and variance
for channel = 1:k
    % Scale randn by sqrt(mean) to set variance equal to mean
    % Add mean to shift distribution to desired mean value
    i1(:,:,channel) = sqrt(m1(channel)) * randn(n, n) + m1(channel);
    i2(:,:,channel) = sqrt(m2(channel)) * randn(n, n) + m2(channel);
end

% Display input matrix properties in tabular format
fprintf('\nProperties of input matrices:\n');
fprintf('%-10s %-15s %-15s %-15s\n', 'Channel', 'i1 Mean', 'i1 Variance', 'i1 Std Dev');
fprintf('%-10s %-15s %-15s %-15s\n', '--------', '--------', '---------', '---------');
for channel = 1:k
    mean_val = mean(i1(:,:,channel), 'all');
    var_val = var(reshape(i1(:,:,channel), [], 1));
    std_val = sqrt(var_val);
    fprintf('Channel %d  %-15.2f %-15.2f %-15.2f\n', channel, mean_val, var_val, std_val);
end

% Display i2 properties
fprintf('\n%-10s %-15s %-15s %-15s\n', 'Channel', 'i2 Mean', 'i2 Variance', 'i2 Std Dev');
fprintf('%-10s %-15s %-15s %-15s\n', '--------', '--------', '---------', '---------');
for channel = 1:k
    mean_val = mean(i2(:,:,channel), 'all');
    var_val = var(reshape(i2(:,:,channel), [], 1));
    std_val = sqrt(var_val);
    fprintf('Channel %d  %-15.2f %-15.2f %-15.2f\n', channel, mean_val, var_val, std_val);
end

% Calculate and display covariance and correlation between channels
fprintf('\nCovariance and correlation between channels:\n');
fprintf('%-10s %-15s %-15s %-15s\n', 'i1 Channel', 'i2 Channel', 'Covariance', 'Correlation');
fprintf('%-10s %-15s %-15s %-15s\n', '----------', '----------', '----------', '----------');
for ch1 = 1:k
    for ch2 = 1:k
        ch1_data = reshape(i1(:,:,ch1), [], 1);
        ch2_data = reshape(i2(:,:,ch2), [], 1);
        cov_i1_i2 = cov(ch1_data, ch2_data);
        corr_i1_i2 = corrcoef(ch1_data, ch2_data);
        fprintf('Channel %d  Channel %d    %-15.2f %-15.2f\n', ch1, ch2, cov_i1_i2(1,2), corr_i1_i2(1,2));
    end
end

% Calculate means for statistical analysis
mean_i1 = zeros(k,1);
mean_i2 = zeros(k,1);
for channel = 1:k
    mean_i1(channel) = mean(i1(:,:,channel), 'all');
    mean_i2(channel) = mean(i2(:,:,channel), 'all');
end

% Calculate covariance matrices for input matrices
cov_i1 = zeros(k,k);
cov_i2 = zeros(k,k);
for ch1 = 1:k
    for ch2 = 1:k
        ch1_data = reshape(i1(:,:,ch1), [], 1);
        ch2_data = reshape(i1(:,:,ch2), [], 1);
        cov_matrix = cov(ch1_data, ch2_data);
        cov_i1(ch1,ch2) = cov_matrix(1,2);  % Extract the covariance value
        
        ch1_data = reshape(i2(:,:,ch1), [], 1);
        ch2_data = reshape(i2(:,:,ch2), [], 1);
        cov_matrix = cov(ch1_data, ch2_data);
        cov_i2(ch1,ch2) = cov_matrix(1,2);  % Extract the covariance value
    end
end

% Calculate pooled covariance matrix for input matrices
S_pooled_i = (cov_i1 + cov_i2) / 2;

% Calculate Mahalanobis distance for input matrices
mahal_dist_i = sqrt((mean_i1 - mean_i2)' * inv(S_pooled_i) * (mean_i1 - mean_i2));

% Calculate overall mutual standard deviation between i1 and i2
total_var_i1 = 0;
total_var_i2 = 0;
for channel = 1:k
    total_var_i1 = total_var_i1 + var(reshape(i1(:,:,channel), [], 1));
    total_var_i2 = total_var_i2 + var(reshape(i2(:,:,channel), [], 1));
end
overall_mutual_std = sqrt((total_var_i1 + total_var_i2) / (2 * k));  % Average across channels

% Calculate Euclidean distance between means
euclidean_dist_means = sqrt(sum((mean_i1 - mean_i2).^2));

% Display metrics
fprintf('\nEuclidean distances and noise-referred separation between i1 and i2:\n');
fprintf('%-10s %-15s %-15s %-15s %-15s\n', 'Channel', 'Mean Diff', 'Mutual Std Dev', 'Separation', 'Mahalanobis');
fprintf('%-10s %-15s %-15s %-15s %-15s\n', '--------', '---------', '-------------', '----------', '-----------');

for channel = 1:k
    mean_diff = abs(mean_i1(channel) - mean_i2(channel));
    std_i1 = sqrt(var(reshape(i1(:,:,channel), [], 1)));
    std_i2 = sqrt(var(reshape(i2(:,:,channel), [], 1)));
    mutual_std = sqrt((std_i1^2 + std_i2^2) / 2);
    separation = mean_diff / mutual_std;  % Noise-referred separation
    fprintf('Channel %d  %-15.2f %-15.2f %-15.2f %-15s\n', channel, mean_diff, mutual_std, separation, '-');
end

% Display overall metrics
fprintf('Overall   %-15.2f %-15.2f %-15.2f %-15.2f\n', ...
    euclidean_dist_means, overall_mutual_std, euclidean_dist_means/overall_mutual_std, mahal_dist_i);

% Define transformation matrix (3×k)
% This matrix determines how the k input channels are mapped to 3 output channels
% Generate random coefficients between -3 and 3
g = -3 + 6*rand(3, k);  % Directly generate random values between -3 and 3

% Display the transformation matrix
fprintf('\nTransformation matrix g:\n');
for i = 1:3
    fprintf('Row %d: ', i);
    fprintf('%-8.3f ', g(i,:));
    fprintf('\n');
end
fprintf('\n');

% Create output matrices using matrix algebra
% Reshape for matrix multiplication and then reshape back
i1_reshaped = reshape(i1, [], k);  % Reshape to (n*n) x k
i2_reshaped = reshape(i2, [], k);  % Reshape to (n*n) x k

% Apply transformation matrix
o1_reshaped = i1_reshaped * g';  % Multiply by transpose of g
o2_reshaped = i2_reshaped * g';  % Multiply by transpose of g

% Reshape back to original dimensions
o1 = reshape(o1_reshaped, n, n, 3);
o2 = reshape(o2_reshaped, n, n, 3);

% Calculate predicted means and variances
pred_mean_o1 = zeros(3,1);
pred_mean_o2 = zeros(3,1);
pred_var_o1 = zeros(3,1);
pred_var_o2 = zeros(3,1);

for j = 1:3
    % For means: E[o] = g * E[i]
    pred_mean_o1(j) = g(j,:) * m1;
    pred_mean_o2(j) = g(j,:) * m2;
    
    % For variance: Var[o] = g * Var[i] * g'
    % Since variance equals mean in our case:
    pred_var_o1(j) = g(j,:) * diag(m1) * g(j,:)';
    pred_var_o2(j) = g(j,:) * diag(m2) * g(j,:)';
end

% Calculate and display predicted vs actual metrics for output matrices
fprintf('\nMetrics for output matrices:\n');
fprintf(['%-10s %-15s %-15s %-15s %-15s %-15s %-15s %-15s\n'], ...
    'Channel', 'Pred MeanDiff', 'Act MeanDiff', 'Pred MutStd', 'Act MutStd', 'Pred Sep', 'Act Sep', 'Mahalanobis');
fprintf(['%-10s %-15s %-15s %-15s %-15s %-15s %-15s %-15s\n'], ...
    '--------', '------------', '-----------', '-----------', '----------', '--------', '--------', '-----------');

% Calculate predicted covariance matrix for output matrices
pred_cov_o1 = g * diag(m1) * g';
pred_cov_o2 = g * diag(m2) * g';
pred_S_pooled_o = (pred_cov_o1 + pred_cov_o2) / 2;

% Calculate predicted Mahalanobis distance for output matrices
pred_mahal_dist_o = sqrt((pred_mean_o1 - pred_mean_o2)' * inv(pred_S_pooled_o) * (pred_mean_o1 - pred_mean_o2));

% Calculate actual means and variances for output matrices
act_mean_o1 = zeros(3,1);
act_mean_o2 = zeros(3,1);
act_var_o1 = zeros(3,1);
act_var_o2 = zeros(3,1);

for j = 1:3
    act_mean_o1(j) = mean(o1(:,:,j), 'all');
    act_mean_o2(j) = mean(o2(:,:,j), 'all');
    act_var_o1(j) = var(reshape(o1(:,:,j), [], 1));
    act_var_o2(j) = var(reshape(o2(:,:,j), [], 1));
end

% Calculate actual covariance matrices for output matrices
cov_o1 = zeros(3,3);
cov_o2 = zeros(3,3);
for ch1 = 1:3
    for ch2 = 1:3
        ch1_data = reshape(o1(:,:,ch1), [], 1);
        ch2_data = reshape(o1(:,:,ch2), [], 1);
        cov_matrix = cov(ch1_data, ch2_data);
        cov_o1(ch1,ch2) = cov_matrix(1,2);  % Extract the covariance value
        
        ch1_data = reshape(o2(:,:,ch1), [], 1);
        ch2_data = reshape(o2(:,:,ch2), [], 1);
        cov_matrix = cov(ch1_data, ch2_data);
        cov_o2(ch1,ch2) = cov_matrix(1,2);  % Extract the covariance value
    end
end

% Calculate actual pooled covariance matrix for output matrices
act_S_pooled_o = (cov_o1 + cov_o2) / 2;

% Calculate actual Mahalanobis distance for output matrices
act_mahal_dist_o = sqrt((act_mean_o1 - act_mean_o2)' * inv(act_S_pooled_o) * (act_mean_o1 - act_mean_o2));

fprintf('Mahalanobis distance in transformed 3-dimensional space: %.4f\n', act_mahal_dist_o);

% Calculate overall metrics
pred_euclidean_dist = sqrt(sum((pred_mean_o1 - pred_mean_o2).^2));
pred_total_var_o1 = sum(pred_var_o1);
pred_total_var_o2 = sum(pred_var_o2);
pred_overall_mutual_std = sqrt((pred_total_var_o1 + pred_total_var_o2) / 6);  % 2 * 3 channels
pred_overall_separation = pred_euclidean_dist / pred_overall_mutual_std;

act_euclidean_dist = sqrt(sum((act_mean_o1 - act_mean_o2).^2));
act_total_var_o1 = sum(act_var_o1);
act_total_var_o2 = sum(act_var_o2);
act_overall_mutual_std = sqrt((act_total_var_o1 + act_total_var_o2) / 6);  % 2 * 3 channels
act_overall_separation = act_euclidean_dist / act_overall_mutual_std;

% Calculate and display per-channel metrics
for j = 1:3
    % Predicted metrics
    pred_mean_diff = abs(pred_mean_o1(j) - pred_mean_o2(j));
    pred_std_o1 = sqrt(pred_var_o1(j));
    pred_std_o2 = sqrt(pred_var_o2(j));
    pred_mutual_std = sqrt((pred_std_o1^2 + pred_std_o2^2) / 2);
    pred_separation = pred_mean_diff / pred_mutual_std;
    
    % Actual metrics
    act_mean_diff = abs(act_mean_o1(j) - act_mean_o2(j));
    act_std_o1 = sqrt(act_var_o1(j));
    act_std_o2 = sqrt(act_var_o2(j));
    act_mutual_std = sqrt((act_std_o1^2 + act_std_o2^2) / 2);
    act_separation = act_mean_diff / act_mutual_std;
    
    fprintf('Channel %d  %-15.2f %-15.2f %-15.2f %-15.2f %-15.2f %-15.2f %-15s\n', ...
        j, pred_mean_diff, act_mean_diff, pred_mutual_std, act_mutual_std, pred_separation, act_separation, '-');
end

% Display overall metrics
fprintf('Overall   %-15.2f %-15.2f %-15.2f %-15.2f %-15.2f %-15.2f Predicted Mahal: %-15.2f Measured Mahal: %-15.2f\n', ...
    pred_euclidean_dist, act_euclidean_dist, pred_overall_mutual_std, act_overall_mutual_std, ...
    pred_overall_separation, act_overall_separation, pred_mahal_dist_o, act_mahal_dist_o);

% Display predicted and actual properties of output matrices
fprintf('\nProperties of output matrices:\n');
fprintf('%-10s %-15s %-15s %-15s\n', 'Channel', 'Predicted', 'Actual', 'Difference');
fprintf('%-10s %-15s %-15s %-15s\n', '--------', '---------', '------', '----------');

% Display means
fprintf('\nMeans:\n');
fprintf('Matrix o1:\n');
for j = 1:3
    fprintf('  Channel %d:  %-15.2f %-15.2f %-15.2f\n', j, pred_mean_o1(j), mean(o1(:,:,j), 'all'), abs(pred_mean_o1(j) - mean(o1(:,:,j), 'all')));
end

fprintf('\nMatrix o2:\n');
for j = 1:3
    fprintf('  Channel %d:  %-15.2f %-15.2f %-15.2f\n', j, pred_mean_o2(j), mean(o2(:,:,j), 'all'), abs(pred_mean_o2(j) - mean(o2(:,:,j), 'all')));
end

% Display variances
fprintf('\nVariances:\n');
fprintf('Matrix o1:\n');
for j = 1:3
    fprintf('  Channel %d:  %-15.2f %-15.2f %-15.2f\n', j, pred_var_o1(j), var(reshape(o1(:,:,j), [], 1)), abs(pred_var_o1(j) - var(reshape(o1(:,:,j), [], 1))));
end

fprintf('\nMatrix o2:\n');
for j = 1:3
    fprintf('  Channel %d:  %-15.2f %-15.2f %-15.2f\n', j, pred_var_o2(j), var(reshape(o2(:,:,j), [], 1)), abs(pred_var_o2(j) - var(reshape(o2(:,:,j), [], 1))));
end

% Calculate and display covariance and correlation between output channels
fprintf('\nCovariance and correlation between output channels:\n');
fprintf('%-10s %-10s %-15s %-15s\n', 'o1 Chan', 'o2 Chan', 'Covariance', 'Correlation');
fprintf('%-10s %-10s %-15s %-15s\n', '-------', '-------', '----------', '-----------');
for ch1 = 1:3
    for ch2 = 1:3
        ch1_data = reshape(o1(:,:,ch1), [], 1);
        ch2_data = reshape(o2(:,:,ch2), [], 1);
        cov_o1_o2 = cov(ch1_data, ch2_data);
        corr_o1_o2 = corrcoef(ch1_data, ch2_data);
        fprintf('   %d        %d     %-15.2f %-15.2f\n', ch1, ch2, cov_o1_o2(1,2), corr_o1_o2(1,2));
    end
end
