%MAIN Group04 speech enhancement: run all methods and compare them.
%   Put clean speech .wav files in data/clean/ and noise .wav files in
%   data/noise/ (same sample rate). If those folders are empty, a
%   synthetic speech-like signal and white noise are used instead so the
%   pipeline still runs.
%
%   Outputs go to results/: enhanced .wav files and metrics.csv.

clear; clc;
root = setup_paths();

dataDir    = fullfile(root, 'data');
resultsDir = fullfile(root, 'results');
if ~exist(resultsDir, 'dir'), mkdir(resultsDir); end

%% Load clean speech
cleanFiles = dir(fullfile(dataDir, 'clean', '*.wav'));
if isempty(cleanFiles)
    fprintf('No files in data/clean/ - using a synthetic test signal.\n');
    [clean, fs] = se_synthetic_speech(16000, 3, 0.3);
    cleanName = 'synthetic';
else
    [clean, fs] = audioread(fullfile(cleanFiles(1).folder, cleanFiles(1).name));
    clean = mean(clean, 2);                       % mono
    [~, cleanName] = fileparts(cleanFiles(1).name);
    % Real recordings need noise-only lead-in for the noise estimator
    clean = [zeros(round(0.3 * fs), 1); clean];
end

%% Load noise
noiseFiles = dir(fullfile(dataDir, 'noise', '*.wav'));
if isempty(noiseFiles)
    fprintf('No files in data/noise/ - using white Gaussian noise.\n');
    rng(4);                                       % reproducible
    noise = randn(size(clean));
    noiseName = 'white';
else
    [noise, fsN] = audioread(fullfile(noiseFiles(1).folder, noiseFiles(1).name));
    noise = mean(noise, 2);
    [~, noiseName] = fileparts(noiseFiles(1).name);
    if fsN ~= fs
        error('main:fsMismatch', ...
            'Noise is %d Hz but speech is %d Hz. Resample one of them first.', fsN, fs);
    end
end

p = se_default_params(fs);

%% Run every method at every input SNR
methods = { ...
    'SpectralSub', @se_spectral_subtraction; ...
    'Wiener',      @se_wiener; ...
    'MMSE_STSA',   @se_mmse_stsa };

rows = {};
for snrIn = p.snrList
    noisy = se_add_noise(clean, noise, snrIn);
    base = sprintf('%s_%s_%ddB', cleanName, noiseName, snrIn);
    se_write(fullfile(resultsDir, [base '_noisy.wav']), noisy, fs);

    rows(end+1, :) = {snrIn, 'Noisy', se_snr(clean, noisy), se_segsnr(clean, noisy, fs)}; %#ok<SAGROW>

    for m = 1:size(methods, 1)
        name = methods{m, 1};
        enh = methods{m, 2}(noisy, fs, p);
        se_write(fullfile(resultsDir, sprintf('%s_%s.wav', base, name)), enh, fs);
        rows(end+1, :) = {snrIn, name, se_snr(clean, enh), se_segsnr(clean, enh, fs)}; %#ok<SAGROW>
    end
end

%% Report
fprintf('\n%-8s %-12s %10s %10s\n', 'SNR_in', 'Method', 'SNR(dB)', 'segSNR(dB)');
for r = 1:size(rows, 1)
    fprintf('%-8d %-12s %10.2f %10.2f\n', rows{r, :});
end

fid = fopen(fullfile(resultsDir, 'metrics.csv'), 'w');
fprintf(fid, 'snr_in_db,method,snr_db,segsnr_db\n');
for r = 1:size(rows, 1)
    fprintf(fid, '%d,%s,%.4f,%.4f\n', rows{r, :});
end
fclose(fid);
fprintf('\nSaved enhanced audio and metrics.csv to %s\n', resultsDir);

%% Local helper
function se_write(path, x, fs)
    peak = max(abs(x));
    if peak > 0.99, x = 0.99 * x / peak; end      % avoid clipping in the file
    audiowrite(path, x, fs);
end
