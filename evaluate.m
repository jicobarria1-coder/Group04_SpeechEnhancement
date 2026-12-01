function evaluate()
%EVALUATE Score every method on the test set and save tables and audio.
%   Methods: noisy input, B1 spectral subtraction, B2 Wiener (DD),
%   proposed GRU band-gain model, and the feed-forward ablation.
%   Metrics (computed after removing the noise-only lead-in):
%     PESQ (wide-band, ITU-T P.862.2, via the Python 'pesq' package),
%     STOI (Audio Toolbox), SI-SDR (eq. (12) in the paper).
%   Outputs in results/: metrics_all.csv, summary.csv, complexity.csv,
%   audio_samples/.

    root = setup_paths();
    p = se_default_params(16000);
    fs = 16000; lead = round(p.noiseInitSec * fs);
    R = fullfile(root, 'results');
    gru = load(fullfile(R, 'models', 'gru.mat')); gru = gru.model;
    ff  = load(fullfile(R, 'models', 'ff.mat'));  ff  = ff.model;

    methods = { ...
        'Noisy',       @(x) x; ...
        'B1_SpecSub',  @(x) se_spectral_subtraction(x, fs, p); ...
        'B2_Wiener',   @(x) se_wiener(x, fs, p); ...
        'Proposed',    @(x) se_proposed(x, fs, p, gru); ...
        'Ablation_FF', @(x) se_proposed(x, fs, p, ff)};
    nM = size(methods, 1);

    pesqOK = check_pesq();
    T = readtable(fullfile(root, 'data', 'test', 'manifest.csv'), 'TextType', 'char');
    sampDir = fullfile(R, 'audio_samples'); if ~exist(sampDir, 'dir'), mkdir(sampDir); end

    n = height(T);
    out = cell(n * nM, 7);
    procSec = zeros(nM, 1); audioSec = 0;
    r = 0;
    for i = 1:n
        d = fullfile(root, 'data', 'test', sprintf('snr_%+d', T.snr_db(i)));
        x   = audioread(fullfile(d, [T.utt{i} '_noisy.wav']));
        ref = audioread(fullfile(d, [T.utt{i} '_clean.wav']));
        ref = ref(lead + 1:end);
        audioSec = audioSec + numel(x) / fs;
        keepAudio = sum(strcmp(T.utt(1:i), T.utt{i}) & T.snr_db(1:i) == T.snr_db(i)) == 1 ...
            && find(strcmp(unique(T.utt, 'stable'), T.utt{i})) <= 2;
        for m = 1:nM
            t0 = tic; y = methods{m, 2}(x); procSec(m) = procSec(m) + toc(t0);
            y = y(lead + 1:end);
            [pq, st, sd] = score(ref, y, fs, pesqOK);
            r = r + 1;
            out(r, :) = {T.snr_db(i), T.utt{i}, T.noise{i}, methods{m, 1}, pq, st, sd};
            if keepAudio
                fn = sprintf('%s_%+ddB_%s_%s.wav', T.utt{i}, T.snr_db(i), T.noise{i}, methods{m, 1});
                pk = max(abs(y)); if pk > 0.99, y = 0.99 * y / pk; end
                audiowrite(fullfile(sampDir, fn), y, fs);
                if m == 1
                    audiowrite(fullfile(sampDir, sprintf('%s_%+ddB_%s_Clean.wav', T.utt{i}, T.snr_db(i), T.noise{i})), ref, fs);
                end
            end
        end
        if mod(i, 100) == 0, fprintf('  scored %d / %d mixtures\n', i, n); end
    end

    A = cell2table(out, 'VariableNames', ...
        {'snr_db', 'utt', 'noise', 'method', 'pesq', 'stoi', 'sisdr_db'});
    writetable(A, fullfile(R, 'metrics_all.csv'));

    % per-SNR means and overall average
    G = groupsummary(A, {'method', 'snr_db'}, 'mean', {'pesq', 'stoi', 'sisdr_db'});
    Gav = groupsummary(A, 'method', 'mean', {'pesq', 'stoi', 'sisdr_db'});
    Gav.snr_db = nan(height(Gav), 1);
    S = [G(:, {'method', 'snr_db', 'GroupCount', 'mean_pesq', 'mean_stoi', 'mean_sisdr_db'}); ...
         Gav(:, {'method', 'snr_db', 'GroupCount', 'mean_pesq', 'mean_stoi', 'mean_sisdr_db'})];
    writetable(S, fullfile(R, 'summary.csv'));

    % complexity: parameters, MACs/s, latency, real-time factor on this CPU
    N = p.N; nBins = N / 2 + 1; B = p.nBands; H = p.hidden; fps = fs / p.H;
    fft2 = 2 * (2 * N * log2(N));                       % FFT + IFFT, rough real-MAC estimate
    dspModel = fft2 + 2 * B * nBins + 4 * nBins;        % pooling, interpolation, |Y|^2, gain
    netGRU = B*H + 2 * 3 * (H*H + H*H) + H*B;           % FC, 2 GRUs, FC
    netFF  = B*H + H*H + H*H + H*B;
    dspBase = fft2 + 10 * nBins;                        % per-bin gain rule, rough
    C = table(methods(:, 1), zeros(nM, 1), zeros(nM, 1), zeros(nM, 1), ...
        repmat(1000 * N / fs, nM, 1), procSec / audioSec, ...
        'VariableNames', {'method', 'params', 'net_MACs_per_s', 'total_MACs_per_s', 'latency_ms', 'RTF_cpu'});
    C.params(strcmp(C.method, 'Proposed'))    = gru.nParams;
    C.params(strcmp(C.method, 'Ablation_FF')) = ff.nParams;
    C.net_MACs_per_s(strcmp(C.method, 'Proposed'))    = netGRU * fps;
    C.net_MACs_per_s(strcmp(C.method, 'Ablation_FF')) = netFF * fps;
    C.total_MACs_per_s(strcmp(C.method, 'Proposed'))    = (netGRU + dspModel) * fps;
    C.total_MACs_per_s(strcmp(C.method, 'Ablation_FF')) = (netFF + dspModel) * fps;
    C.total_MACs_per_s(startsWith(C.method, 'B'))       = dspBase * fps;
    C.latency_ms(strcmp(C.method, 'Noisy')) = 0;
    writetable(C, fullfile(R, 'complexity.csv'));

    disp(S); disp(C);
    fprintf('EVALUATION DONE %s (PESQ available: %d)\n', char(datetime), pesqOK);
end

function [pq, st, sd] = score(ref, y, fs, pesqOK)
    y = y(:); ref = ref(:);
    st = stoi(y, ref, fs);
    sd = sisdr(ref, y);
    pq = NaN;
    if pesqOK
        try
            pq = double(py.pesq.pesq(int32(fs), py.numpy.array(ref'), py.numpy.array(y'), 'wb'));
        catch
            pq = NaN;
        end
    end
end

function v = sisdr(s, sh)
%SISDR Scale-invariant SDR in dB (Le Roux et al., 2019), zero-mean signals.
    s = s - mean(s); sh = sh - mean(sh);
    a = (sh' * s) / (s' * s);
    e = a * s - sh;
    v = 10 * log10(sum((a * s) .^ 2) / max(sum(e .^ 2), eps));
end

function ok = check_pesq()
    try
        py.importlib.import_module('pesq');
        py.importlib.import_module('numpy');
        ok = true;
    catch
        warning('Python pesq package not found; PESQ will be NaN. Run: python -m pip install pesq');
        ok = false;
    end
end
