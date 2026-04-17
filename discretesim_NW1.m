function state = discretesim_NW1(state, parameters, steps)
% DISCRETESIM_NW1
% Faster version of the original simulator using the same function name.
% The main speedup comes from replacing the burglar by burglar loop with
% one binomial draw for burglaries and one multinomial draw for movers at
% each site.

if nargin < 3
    steps = 1;
end

nm = numel(state.A0);

deltat = parameters.deltat;
Gamma  = parameters.Gamma;
omega  = parameters.omega;
eta    = parameters.eta;
Theta  = parameters.Theta;

A0  = state.A0(:).';
B0  = state.B;
C0  = state.C;
adj = state.adj;

if size(B0, 1) > 1
    B = B0(end, :);
else
    B = B0;
end

if size(C0, 1) > 1
    C = C0(end, :);
else
    C = C0;
end

% Store trajectory
Bhist = zeros(steps + 1, nm);
Chist = zeros(steps + 1, nm);
Ehist = zeros(steps + 1, nm);
Bhist(1, :) = B;
Chist(1, :) = C;

% Precompute support of the movement graph
moveMask = adj > 0;
neighborIds = cell(nm, 1);
deg = sum(moveMask, 2);
for s = 1:nm
    neighborIds{s} = find(moveMask(s, :));
end

for t = 1:steps
    A = A0 + B;

    % Burglaries at each site
    p = 1 - exp(-A * deltat);
    E = binornd(C, p);

    % Criminals who did not burgle and therefore move
    movers = C - E;

    % New arrivals from the background process
    newC = poissrnd(Gamma * deltat, 1, nm);

    % Redistribute movers
    for s = 1:nm
        m = movers(s);
        if m == 0
            continue;
        end

        ids = neighborIds{s};
        if isempty(ids)
            continue;
        end

        q = A(ids);
        qsum = sum(q);
        if qsum <= 0
            continue;
        end
        q = q / qsum;

        movedCounts = mnrnd(m, q);
        newC(ids) = newC(ids) + movedCounts;
    end

    % Laplacian type update for B
    meanNbrB = B(:);
    valid = deg > 0;
    meanNbrB(valid) = (moveMask(valid, :) * B(:)) ./ deg(valid);
    DeltaB = meanNbrB.' - B;

    B = (B + eta * DeltaB) * (1 - omega * deltat) + Theta * (adj * E(:)).';
    C = newC;

    Bhist(t + 1, :) = B;
    Chist(t + 1, :) = C;
    Ehist(t + 1, :) = E;
end

state.B = Bhist;
state.C = Chist;
state.E = Ehist;
end
