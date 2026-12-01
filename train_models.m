function train_models(which)
%TRAIN_MODELS Train the proposed band-gain GRU and the feed-forward ablation.
%   train_models('gru'), train_models('ff'), or train_models('both').
%   Progress is written to results/train_log.txt; trained models go to
%   results/models/. Training runs on the CPU.

    if nargin < 1, which = 'both'; end
    root = setup_paths();
    p = se_default_params(16000);
    outDir = fullfile(root, 'results', 'models');
    if ~exist(outDir, 'dir'), mkdir(outDir); end
    diary(fullfile(root, 'results', 'train_log.txt')); diary on;
    cleanup = onCleanup(@() diary('off'));

    W = se_erb_bank(p.nBands, p.N, 16000);
    D = load_or_build_dataset(root, p, W);

    names = {};
    if any(strcmp(which, {'gru', 'both'})), names{end + 1} = 'gru'; end
    if any(strcmp(which, {'ff',  'both'})), names{end + 1} = 'ff';  end

    for i = 1:numel(names)
        rng(p.seed);
        layers = build_layers(names{i}, p);
        opts = trainingOptions('adam', ...
            'MaxEpochs', 25, 'MiniBatchSize', 32, ...
            'InitialLearnRate', 1e-3, ...
            'LearnRateSchedule', 'piecewise', 'LearnRateDropPeriod', 10, ...
            'LearnRateDropFactor', 0.5, ...
            'Shuffle', 'every-epoch', ...
            'ValidationData', {D.Xva, D.Yva}, ...
            'ValidationFrequency', ceil(numel(D.Xtr) / 32), ...
            'OutputNetwork', 'best-validation', ...
            'InputDataFormats', 'CTB', 'TargetDataFormats', 'CTB', ...
            'SequencePaddingDirection', 'right', ...
            'ExecutionEnvironment', 'cpu', ...
            'Plots', 'none', 'Verbose', true, 'VerboseFrequency', 100);
        fprintf('\n=== Training %s (%s) ===\n', names{i}, char(datetime));
        t0 = tic;
        net = trainnet(D.Xtr, D.Ytr, layers, 'mse', opts);
        model.net = net; model.W = W; model.mu = D.mu; model.sigma = D.sigma;
        model.name = names{i};
        model.nParams = sum(cellfun(@numel, net.Learnables.Value));
        model.trainSeconds = toc(t0);
        save(fullfile(outDir, [names{i} '.mat']), 'model');
        fprintf('Saved %s: %d parameters, %.1f min\n', names{i}, model.nParams, model.trainSeconds / 60);
    end
    fprintf('TRAINING DONE %s\n', char(datetime));
end

function layers = build_layers(name, p)
    B = p.nBands; H = p.hidden;
    switch name
        case 'gru'   % proposed: FC -> GRU -> GRU -> FC + sigmoid (causal)
            layers = [sequenceInputLayer(B)
                fullyConnectedLayer(H)
                reluLayer
                gruLayer(H)
                gruLayer(H)
                fullyConnectedLayer(B)
                sigmoidLayer];
        case 'ff'    % ablation: GRUs replaced by FC layers of the same width
            layers = [sequenceInputLayer(B)
                fullyConnectedLayer(H)
                reluLayer
                fullyConnectedLayer(H)
                reluLayer
                fullyConnectedLayer(H)
                reluLayer
                fullyConnectedLayer(B)
                sigmoidLayer];
    end
end

function D = load_or_build_dataset(root, p, W)
    cache = fullfile(root, 'data', 'train_features.mat');
    if exist(cache, 'file')
        fprintf('Loading cached training features.\n');
        D = load(cache); return;
    end
    rng(p.seed);
    files = dir(fullfile(root, 'data', 'clean16k', 'clean_trainset_28spk_wav', '*.wav'));
    spk = extractBefore({files.name}, '_');
    uspk = unique(spk);
    valSpk = uspk(end - 1:end);                       % 2 held-out speakers
    isVal = ismember(spk, valSpk);
    fprintf('Train utterances %d (%d speakers), validation %d (%s)\n', ...
        sum(~isVal), numel(uspk) - 2, sum(isVal), strjoin(valSpk, ', '));

    noises = cellfun(@(e) audioread(fullfile(root, 'data', 'noise16k', [e '.wav'])), ...
        p.trainNoises, 'UniformOutput', false);
    % first 80% of each training noise for training, last 20% for validation
    X = cell(numel(files), 1); Y = X;
    for i = 1:numel(files)
        s = audioread(fullfile(files(i).folder, files(i).name));
        n = noises{randi(numel(noises))};
        cut = round(0.8 * numel(n));
        if isVal(i), n = n(cut + 1:end); else, n = n(1:cut); end
        off = randi(numel(n) - numel(s));
        snr = p.trainSnrRange(1) + diff(p.trainSnrRange) * rand;
        x = se_add_noise(s, n(off + (1:numel(s))), snr);
        [F, ~, ~, Ey] = se_band_features(x, W, p);
        [~, ~, ~, Es] = se_band_features(s, W, p);
        X{i} = single(F);
        Y{i} = single(min(sqrt(Es ./ max(Ey, 1e-10)), 1));   % ideal band gain
        if mod(i, 2000) == 0, fprintf('  features %d / %d\n', i, numel(files)); end
    end
    allF = cat(2, X{~isVal});
    D.mu = mean(allF, 2); D.sigma = std(allF, 0, 2) + 1e-6;
    norm = @(c) cellfun(@(f) (f - D.mu) ./ D.sigma, c, 'UniformOutput', false);
    D.Xtr = norm(X(~isVal)); D.Ytr = Y(~isVal);
    D.Xva = norm(X(isVal));  D.Yva = Y(isVal);
    D.valSpeakers = valSpk;
    save(cache, '-struct', 'D', '-v7.3');
end
