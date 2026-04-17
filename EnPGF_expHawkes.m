function out = EnPGF_expHawkes(Y, Nsamp, dt, ens0, opts)
% ENPGF_EXPHAWKES
% Ensemble Poisson Gamma filter for an exponentially decaying linear Hawkes model.
%
% Model:
%   Y_i(k) | lambda_i(k) ~ Poisson(lambda_i(k) * dt)
%   lambda_i(k+1) = mu_i + (1 - beta_i * dt) * (lambda_i(k) - mu_i) + sum_j alpha_ij * Y_j(k)
%
% Input
%   Y      : N by n matrix of counts
%   Nsamp  : ensemble size
%   dt     : time step
%   ens0   : struct with fields
%              lambda : initial lambda ensemble
%              mu     : initial mu ensemble
%              beta   : initial beta ensemble
%              alpha  : initial alpha ensemble
%   opts   : optional struct with fields
%              burn_frac           default 0.5
%              jitter_shape        default 1e5
%              jitter_scale        default 1e-5
%              positive_floor      default 1e-12
%              store_lambda_history default true
%              store_alpha_history default false
%              use_parallel        default false
%              adj_mask            default ones(N,N)
%
% Ensemble format
%   lambda, mu, beta may be supplied as N by Nsamp, N by 1, 1 by Nsamp, or scalar.
%   alpha may be supplied as N by N by Nsamp, N by N, or scalar.
%
% Output
%   out.mu_hat            : N by 1 posterior mean after burn period
%   out.beta_hat          : N by 1 posterior mean after burn period
%   out.alpha_hat         : N by N posterior mean after burn period
%   out.lambda_mean_hist  : N by n posterior mean lambda history, if requested
%   out.alpha_mean_hist   : N by N by n posterior mean alpha history, if requested
%   out.ens_final         : final ensemble struct
%
% Example
%   out = EnPGF_expHawkes(Y, 600, 0.02, ens0, opts);

if nargin < 5
    opts = struct();
end

validateattributes(Y, {'numeric'}, {'2d', 'nonnegative', 'real', 'finite'}, mfilename, 'Y', 1);
validateattributes(Nsamp, {'numeric'}, {'scalar', 'integer', 'positive'}, mfilename, 'Nsamp', 2);
validateattributes(dt, {'numeric'}, {'scalar', 'positive', 'real', 'finite'}, mfilename, 'dt', 3);

[N, n] = size(Y);
opts = fill_default_opts(opts, N);

required_fields = {'lambda', 'mu', 'beta', 'alpha'};
for k = 1:numel(required_fields)
    if ~isfield(ens0, required_fields{k})
        error('ens0.%s is required.', required_fields{k});
    end
end

lambda0 = expand_row_ensemble(ens0.lambda, N, Nsamp, 'ens0.lambda');
mu0     = expand_row_ensemble(ens0.mu,     N, Nsamp, 'ens0.mu');
beta0   = expand_row_ensemble(ens0.beta,   N, Nsamp, 'ens0.beta');
alpha0  = expand_alpha_ensemble(ens0.alpha, N, Nsamp);

adj_mask = logical(opts.adj_mask);
if ~isequal(size(adj_mask), [N, N])
    error('opts.adj_mask must be N by N.');
end
for s = 1:Nsamp
    alpha0(:,:,s) = alpha0(:,:,s) .* adj_mask;
end

mu_hat = zeros(N, 1);
beta_hat = zeros(N, 1);
alpha_hat = zeros(N, N);
lambda_final = zeros(N, Nsamp);
mu_final = zeros(N, Nsamp);
beta_final = zeros(N, Nsamp);
alpha_final = zeros(N, N, Nsamp);

if opts.store_lambda_history
    lambda_mean_hist = zeros(N, n);
else
    lambda_mean_hist = [];
end

if opts.store_alpha_history
    alpha_mean_hist = zeros(N, N, n);
else
    alpha_mean_hist = [];
end

row_out = cell(N, 1);

if opts.use_parallel
    parfor i = 1:N
        row_alpha0 = reshape(alpha0(i,:,:), [N, Nsamp]);
        row_out{i} = run_one_row(i, Y, dt, lambda0(i,:), mu0(i,:), beta0(i,:), row_alpha0, adj_mask(i,:), opts);
    end
else
    for i = 1:N
        row_alpha0 = reshape(alpha0(i,:,:), [N, Nsamp]);
        row_out{i} = run_one_row(i, Y, dt, lambda0(i,:), mu0(i,:), beta0(i,:), row_alpha0, adj_mask(i,:), opts);
    end
end

for i = 1:N
    r = row_out{i};
    mu_hat(i) = r.mu_hat;
    beta_hat(i) = r.beta_hat;
    alpha_hat(i,:) = r.alpha_hat;
    lambda_final(i,:) = r.lambda_final;
    mu_final(i,:) = r.mu_final;
    beta_final(i,:) = r.beta_final;
    alpha_final(i,:,:) = reshape(r.alpha_final, [1, N, Nsamp]);

    if opts.store_lambda_history
        lambda_mean_hist(i,:) = r.lambda_mean_hist;
    end
    if opts.store_alpha_history
        alpha_mean_hist(i,:,:) = reshape(r.alpha_mean_hist, [1, N, n]);
    end
end

out = struct();
out.mu_hat = mu_hat;
out.beta_hat = beta_hat;
out.alpha_hat = alpha_hat;
out.ens_final = struct();
out.ens_final.lambda = lambda_final;
out.ens_final.mu = mu_final;
out.ens_final.beta = beta_final;
out.ens_final.alpha = alpha_final;

if opts.store_lambda_history
    out.lambda_mean_hist = lambda_mean_hist;
end
if opts.store_alpha_history
    out.alpha_mean_hist = alpha_mean_hist;
end

end


function row = run_one_row(i, Y, dt, lambda1, mu1, beta1, alpha1, mask_row, opts)
[N, n] = size(Y);
eps0 = opts.positive_floor;
burn0 = max(1, floor(opts.burn_frac * n));

lambda1 = reshape(lambda1, 1, []);
mu1 = reshape(mu1, 1, []);
beta1 = reshape(beta1, 1, []);
alpha1 = reshape(alpha1, [N, numel(lambda1)]);
mask_row = logical(mask_row(:));
alpha1(~mask_row,:) = 0;

if opts.store_lambda_history
    lambda_mean_hist = zeros(1, n);
else
    lambda_mean_hist = [];
end

if opts.store_alpha_history
    alpha_mean_hist = zeros(N, n);
else
    alpha_mean_hist = [];
end

mu_sum = 0;
beta_sum = 0;
alpha_sum = zeros(N, 1);
tail_count = 0;
Nsamp = numel(lambda1);

for k = 1:n
    y = Y(i, k);
    y_all = Y(:, k);

    % Step 1: forecast observation in count scale
    lambda_f_count = max(lambda1 * dt, eps0);
    lambda_bar = mean(lambda_f_count);
    A = lambda_f_count - lambda_bar;
    Varf = (A * A') / max(Nsamp - 1, 1);
    Varf = max(Varf, eps0);
    Varf_r = Varf / max(lambda_bar^2, eps0);

    % Step 2: EnPGF intensity update
    lambda_bar_a = lambda_bar + (Varf / (lambda_bar + Varf)) * (y - lambda_bar);
    lambda_bar_a = max(lambda_bar_a, eps0);
    K1 = A / max(lambda_bar, eps0);

    if y == 0
        K2 = K1;
        tmp_var = 1;
    else
        y_pert = gamrnd(y, 1, 1, Nsamp);
        y_pert_bar = mean(y_pert);
        K2 = (y_pert - y_pert_bar) / max(y_pert_bar, eps0);
        tmp_var = Varf_r / (Varf_r + 1 / y);
    end

    A_a = K1 + tmp_var * (K2 - K1);
    A_a = A_a * lambda_bar_a;
    lambda_a_count = lambda_bar_a + A_a;
    lambda_a_count = max(lambda_a_count, eps0);
    lambda_a = lambda_a_count / dt;

    % Step 3: parameter update by regression on the intensity innovation
    A_post = lambda_a_count - mean(lambda_a_count);
    Vara = (A_post * A_post') / max(Nsamp - 1, 1);
    denom = max(Varf + Vara, eps0);
    innov = lambda_a_count - lambda_f_count;
    kappa = innov / denom;

    Amu = mu1 - mean(mu1);
    cov_mu = (A * Amu') / max(Nsamp - 1, 1);
    mu1 = mu1 + cov_mu * kappa;

    for j = 1:N
        if ~mask_row(j)
            alpha1(j,:) = 0;
            continue;
        end
        Aalpha = alpha1(j,:) - mean(alpha1(j,:));
        cov_alpha = (A * Aalpha') / max(Nsamp - 1, 1);
        alpha1(j,:) = alpha1(j,:) + cov_alpha * kappa;
    end

    Abeta = beta1 - mean(beta1);
    cov_beta = (A * Abeta') / max(Nsamp - 1, 1);
    beta1 = beta1 + cov_beta * kappa;

    % Multiplicative jitter
    mu1 = max(mu1 .* gamrnd(opts.jitter_shape, opts.jitter_scale, 1, Nsamp), eps0);
    beta1 = max(beta1 .* gamrnd(opts.jitter_shape, opts.jitter_scale, 1, Nsamp), eps0);
    alpha1 = alpha1 .* gamrnd(opts.jitter_shape, opts.jitter_scale, N, Nsamp);
    alpha1(~mask_row,:) = 0;
    alpha1(mask_row,:) = max(alpha1(mask_row,:), eps0);
    lambda1 = max(lambda_a, eps0);

    % Quality control and repair
    if any(mask_row)
        bad_alpha = any(alpha1(mask_row,:) <= 0, 1);
    else
        bad_alpha = false(1, Nsamp);
    end
    bad = (lambda1 <= 0) | (mu1 <= 0) | (beta1 <= 0) | bad_alpha;

    if any(bad)
        good = find(~bad);
        if isempty(good)
            error('All ensemble members collapsed at row %d, time %d.', i, k);
        end
        src = good(randi(numel(good), 1, nnz(bad)));
        bad_id = find(bad);

        mu_med = median(mu1(good));
        beta_med = median(beta1(good));
        lambda_med = median(lambda1(good));
        if any(mask_row)
            alpha_med = median(alpha1(:, good), 2);
        else
            alpha_med = zeros(N, 1);
        end

        mu1(bad_id) = 0.9 * mu_med + 0.1 * mu1(src);
        beta1(bad_id) = 0.9 * beta_med + 0.1 * beta1(src);
        lambda1(bad_id) = 0.9 * lambda_med + 0.1 * lambda1(src);
        for j = 1:N
            if mask_row(j)
                alpha1(j, bad_id) = 0.9 * alpha_med(j) + 0.1 * alpha1(j, src);
            else
                alpha1(j, bad_id) = 0;
            end
        end
    end

    % Save posterior means
    alpha_mean_now = mean(alpha1, 2);
    if opts.store_lambda_history
        lambda_mean_hist(k) = mean(lambda1);
    end
    if opts.store_alpha_history
        alpha_mean_hist(:, k) = alpha_mean_now;
    end

    if k >= burn0
        mu_sum = mu_sum + mean(mu1);
        beta_sum = beta_sum + mean(beta1);
        alpha_sum = alpha_sum + alpha_mean_now;
        tail_count = tail_count + 1;
    end

    % Step 4: propagate to next time
    excitation = sum(alpha1 .* repmat(y_all, 1, Nsamp), 1);
    lambda1 = mu1 + (1 - beta1 * dt) .* (lambda1 - mu1) + excitation;
    lambda1 = max(lambda1, eps0);
end

row = struct();
row.mu_hat = mu_sum / tail_count;
row.beta_hat = beta_sum / tail_count;
row.alpha_hat = (alpha_sum / tail_count).';
row.lambda_final = lambda1;
row.mu_final = mu1;
row.beta_final = beta1;
row.alpha_final = alpha1;
row.lambda_mean_hist = lambda_mean_hist;
row.alpha_mean_hist = alpha_mean_hist;

end


function X = expand_row_ensemble(x, N, Nsamp, name)
if isscalar(x)
    X = repmat(x, N, Nsamp);
    return;
end

sx = size(x);
if isequal(sx, [N, Nsamp])
    X = x;
elseif isequal(sx, [N, 1])
    X = repmat(x, 1, Nsamp);
elseif isequal(sx, [1, Nsamp])
    X = repmat(x, N, 1);
elseif isequal(sx, [1, 1])
    X = repmat(x, N, Nsamp);
else
    error('%s must be scalar, N by 1, 1 by Nsamp, or N by Nsamp.', name);
end
end


function A = expand_alpha_ensemble(alpha, N, Nsamp)
sa = size(alpha);
if isscalar(alpha)
    A = repmat(alpha, N, N, Nsamp);
elseif isequal(sa, [N, N])
    A = repmat(alpha, 1, 1, Nsamp);
elseif isequal(sa, [N, N, Nsamp])
    A = alpha;
else
    error('ens0.alpha must be scalar, N by N, or N by N by Nsamp.');
end
end


function opts = fill_default_opts(opts, N)
if ~isfield(opts, 'burn_frac')
    opts.burn_frac = 0.5;
end
if ~isfield(opts, 'jitter_shape')
    opts.jitter_shape = 1e5;
end
if ~isfield(opts, 'jitter_scale')
    opts.jitter_scale = 1e-5;
end
if ~isfield(opts, 'positive_floor')
    opts.positive_floor = 1e-12;
end
if ~isfield(opts, 'store_lambda_history')
    opts.store_lambda_history = true;
end
if ~isfield(opts, 'store_alpha_history')
    opts.store_alpha_history = false;
end
if ~isfield(opts, 'use_parallel')
    opts.use_parallel = false;
end
if ~isfield(opts, 'adj_mask')
    opts.adj_mask = ones(N, N);
end
end
