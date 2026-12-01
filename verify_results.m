function verify_results(nCheck)
%VERIFY_RESULTS Independent checks of the numbers reported in the paper.
%   verify_results      re-scores 5 random test files from scratch
%   verify_results(20)  re-scores 20 random test files
%
%   Check 1  Recomputes every per-SNR and average value in summary.csv
%            from the 5,000 per-file scores in metrics_all.csv.
%   Check 2  Sanity check of the test mixtures: the noisy input's SI-SDR
%            must equal the intended input SNR (-5, 0, 5, 10, 15 dB).
%   Check 3  Re-runs B2 Wiener and the proposed model on random test files,
%            re-computes PESQ, STOI and SI-SDR, and compares them with the
%            stored values in metrics_all.csv.
%   Check 4  Counts the trained networks' parameters directly from the
%            saved models (paper: 53,728 and 12,512).
%   Finally it prints Table III so it can be compared with the paper by eye.
%
%   Check 3 needs the PESQ Python environment (see README, section 1).

    if nargin < 1, nCheck = 5; end
    root = setup_paths();
    R = fullfile(root, 'results');
    A = readtable(fullfile(R, 'metrics_all.csv'), 'TextType', 'char');
    S = readtable(fullfile(R, 'summary.csv'), 'TextType', 'char');
    fprintf('\n=== Check 1: summary.csv vs. per-file scores ===\n');
    worst = 0;
    for k = 1:height(S)
        sel = strcmp(A.method, S.method{k});
        if ~isnan(S.snr_db(k)), sel = sel & A.snr_db == S.snr_db(k); end
        d = abs([mean(A.pesq(sel)) - S.mean_pesq(k), mean(A.stoi(sel)) - S.mean_stoi(k), ...
                 mean(A.sisdr_db(sel)) - S.mean_sisdr_db(k)]);
        worst = max(worst, max(d));
        assert(sum(sel) == S.GroupCount(k), 'Row count mismatch for %s', S.method{k});
    end
    fprintf('  %d summary rows recomputed, largest difference = %.2g  -> %s\n', ...
        height(S), worst, pf(worst < 1e-9));
    fprintf('  Files per method: %d (expected 1000), missing values: %d\n', ...
        sum(strcmp(A.method, 'Proposed')), sum(isnan([A.pesq; A.stoi; A.sisdr_db])));

    fprintf('\n=== Check 2: noisy-input SI-SDR equals the intended SNR ===\n');
    for s = [-5 0 5 10 15]
        v = mean(A.sisdr_db(strcmp(A.method, 'Noisy') & A.snr_db == s));
        fprintf('  target %+3d dB -> measured %+6.2f dB  %s\n', s, v, pf(abs(v - s) < 0.1));
    end

    fprintf('\n=== Check 3: re-score %d random files from scratch ===\n', nCheck);
    p = se_default_params(16000); fs = 16000; lead = round(p.noiseInitSec * fs);
    gru = load(fullfile(R, 'models', 'gru.mat')); gru = gru.model;
    T = readtable(fullfile(root, 'data', 'test', 'manifest.csv'), 'TextType', 'char');
    rng('shuffle'); pick = randperm(height(T), nCheck);
    havePesq = true;
    try py.importlib.import_module('pesq'); catch, havePesq = false; end
    if ~havePesq, fprintf('  (PESQ Python package not found: checking STOI and SI-SDR only)\n'); end
    maxd = zeros(1, 3);
    for i = pick
        d = fullfile(root, 'data', 'test', sprintf('snr_%+d', T.snr_db(i)));
        x   = audioread(fullfile(d, [T.utt{i} '_noisy.wav']));
        ref = audioread(fullfile(d, [T.utt{i} '_clean.wav'])); ref = ref(lead + 1:end);
        for m = {'B2_Wiener', 'Proposed'}
            if strcmp(m{1}, 'Proposed'), y = se_proposed(x, fs, p, gru); else, y = se_wiener(x, fs, p); end
            y = y(lead + 1:end); y = y(:);
            st = stoi(y, ref, fs); sd = local_sisdr(ref, y); pq = NaN;
            if havePesq
                pq = double(py.pesq.pesq(int32(fs), py.numpy.array(ref'), py.numpy.array(y'), 'wb'));
            end
            row = strcmp(A.utt, T.utt{i}) & A.snr_db == T.snr_db(i) & strcmp(A.method, m{1});
            dd = abs([pq - A.pesq(row), st - A.stoi(row), sd - A.sisdr_db(row)]);
            dd(isnan(dd)) = 0; maxd = max(maxd, dd);
            fprintf('  %-9s %+3d dB %-9s %-10s PESQ %.3f (stored %.3f)  STOI %.4f (%.4f)  SI-SDR %6.2f (%6.2f)\n', ...
                T.utt{i}, T.snr_db(i), T.noise{i}, m{1}, pq, A.pesq(row), st, A.stoi(row), sd, A.sisdr_db(row));
        end
    end
    fprintf('  largest difference: PESQ %.2g, STOI %.2g, SI-SDR %.2g dB  -> %s\n', ...
        maxd, pf(all(maxd < [1e-3 1e-4 1e-3])));

    fprintf('\n=== Check 4: parameter counts from the saved models ===\n');
    ff = load(fullfile(R, 'models', 'ff.mat')); ff = ff.model;
    for mm = {gru, ff}
        L = mm{1}.net.Learnables; n = 0;
        for k = 1:height(L), n = n + numel(L.Value{k}); end
        fprintf('  %-12s %6d parameters\n', mm{1}.name, n);
    end
    fprintf('  (paper: proposed 53,728; ablation 12,512)\n');

    fprintf('\n=== Table III as computed (compare with the paper) ===\n');
    meth = {'Noisy', 'B1_SpecSub', 'B2_Wiener', 'Ablation_FF', 'Proposed'};
    met = {'mean_pesq', 1, '%5.2f'; 'mean_stoi', 100, '%5.1f'; 'mean_sisdr_db', 1, '%6.2f'};
    for j = 1:3
        fprintf('  %s\n', strrep(met{j, 1}, 'mean_', ''));
        for k = 1:numel(meth)
            r = S(strcmp(S.method, meth{k}), :);
            v = [r.(met{j, 1})(~isnan(r.snr_db)); r.(met{j, 1})(isnan(r.snr_db))] * met{j, 2};
            fprintf(['    %-12s' repmat([' ' met{j, 3}], 1, 6) '\n'], meth{k}, v);
        end
    end
    fprintf('  (columns: -5, 0, 5, 10, 15 dB, average)\n\n');
end

function s = pf(ok)
    if ok, s = 'PASS'; else, s = 'CHECK'; end
end

function v = local_sisdr(s, sh)
    s = s - mean(s); sh = sh - mean(sh);
    a = (sh' * s) / (s' * s);
    v = 10 * log10(sum((a * s) .^ 2) / max(sum((a * s - sh) .^ 2), eps));
end
