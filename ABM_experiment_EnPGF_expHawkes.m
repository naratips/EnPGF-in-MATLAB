rng(11);
clear;
close all;

% True parameter
par.l = 1;
par.deltat = 2/100;
par.omega = 5;
par.eta = 0.25;
par.Theta = 3;
par.Gamma = 3;

ncells = 6;

state.B = ones(1, ncells) * par.Theta * par.Gamma / par.omega;
state.C = zeros(1, ncells);

% Case 3
state.A0 = [2 2 2 0.5 2 2];
adj = [1 1 0 0 0 0; 
       1 1 0 0 0 0; 
       0 0 1 1 0 0; 
       0 2 2 0.5 2 0; 
       0 0 0 0 1 1;
       0 0 0 0 1 1];

state.adj = adj;

% Simulate data
state = discretesim_NW1(state, par, 80000);

% Prepare data
dN = state.E';
dt = par.deltat;
t1 = find(dN, 1, 'first');
if isempty(t1)
    error('Simulation produced no events.');
end
dN(:, 1:t1-1) = [];
[Ncells, Nstep] = size(dN);
t = (0:Nstep-1) * dt;

% EnPGF settings
Nsamp = 1600;
burn_frac = 0.5;
jitter_shape = 1e5;
jitter_scale = 1e-5;
plot_row = 4;

% Initial ensemble
mu0 = gamrnd(2, 1, Ncells, Nsamp);
lambda0 = mu0;
beta0 = gamrnd(4, 1, Ncells, Nsamp);
alpha0 = gamrnd(0.2, 10, Ncells, Ncells, Nsamp);
for i = 1:Ncells
    alpha0(i, i, :) = reshape(gamrnd(1, 1, 1, Nsamp), [1, 1, Nsamp]);
end

ens0 = struct();
ens0.lambda = lambda0;
ens0.mu = mu0;
ens0.beta = beta0;
ens0.alpha = alpha0;

opts = struct();
opts.burn_frac = burn_frac;
opts.jitter_shape = jitter_shape;
opts.jitter_scale = jitter_scale;
opts.positive_floor = 1e-12;
opts.store_lambda_history = true;
opts.store_alpha_history = true;
opts.use_parallel = true;
opts.adj_mask = ones(Ncells, Ncells);

% Parallel pool with 6 workers
pool = gcp('nocreate');
if isempty(pool)
    parpool('Processes', ncells);
elseif pool.NumWorkers ~= ncells
    delete(pool);
    parpool('Processes', ncells);
end

% Run EnPGF
out = EnPGF_expHawkes(dN, Nsamp, dt, ens0, opts);

% Extract outputs
Bout = out.alpha_hat;
mu_hat = out.mu_hat;
beta_hat = out.beta_hat;
lambda_mean_hist = out.lambda_mean_hist;
alpha_mean_hist_row = squeeze(out.alpha_mean_hist(plot_row, :, :));

% Plot 1: true versus estimated adjacency
figure('Color', 'w');
subplot(1, 2, 1);
imagesc(adj);
axis image;
colorbar;
title('True adjacency');
xlabel('Source node');
ylabel('Target node');

subplot(1, 2, 2);
imagesc(Bout);
axis image;
colorbar;
title('Estimated adjacency by EnPGF');
xlabel('Source node');
ylabel('Target node');

% Plot 2: counts and fitted mean counts for one row
figure('Color', 'w');
plot(t, dN(plot_row, :), 'k', 'LineWidth', 1.0, 'DisplayName', 'Observed counts');
hold on;
plot(t, lambda_mean_hist(plot_row, :) * dt, 'r', 'LineWidth', 1.2, 'DisplayName', 'Posterior mean count');
xlabel('Time');
ylabel(sprintf('Node %d count', plot_row));
title(sprintf('Observed and fitted counts for node %d', plot_row));
legend('Location', 'best');

% Plot 3: posterior mean excitation parameters for one row
figure('Color', 'w');
plot(t, alpha_mean_hist_row', 'LineWidth', 1.1);
xlabel('Time');
ylabel('\alpha posterior mean');
title(sprintf('Posterior mean excitation parameters for row %d', plot_row));
legend(arrayfun(@(j) sprintf('\\alpha^{%d,%d}', plot_row, j), 1:Ncells, 'UniformOutput', false), ...
       'Location', 'bestoutside');

% Display summary
fprintf('\nTrue adjacency:\n');
disp(adj);

fprintf('Estimated adjacency:\n');
disp(Bout);

fprintf('Estimated mu:\n');
disp(mu_hat.');

fprintf('Estimated beta:\n');
disp(beta_hat.');
