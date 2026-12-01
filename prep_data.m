function prep_data(stage)
%PREP_DATA Unzip DEMAND and VoiceBank, resample to 16 kHz, build mixtures.
%   prep_data('noise')  - extract channel 1 of each DEMAND environment
%   prep_data('test')   - resample VoiceBank test set and build the test
%                         mixtures at the SNRs in se_default_params
%   prep_data('train')  - resample VoiceBank train set (28 speakers)
%   prep_data('all')    - all of the above
%
%   Test mixtures use noises never seen in training. Each mixture starts
%   with a noise-only lead-in (p.noiseInitSec) so the DSP baselines can
%   estimate the noise; metrics are computed after removing it.

    if nargin < 1, stage = 'all'; end
    root = setup_paths();
    p = se_default_params(16000);
    d = fullfile(root, 'data');

    if any(strcmp(stage, {'noise', 'all'})), extract_noise(d, p); end
    if any(strcmp(stage, {'test',  'all'}))
        resample_voicebank(d, 'clean_testset_wav');
        build_test_mixtures(d, p);
    end
    if any(strcmp(stage, {'train', 'all'}))
        resample_voicebank(d, 'clean_trainset_28spk_wav');
    end
end

function extract_noise(d, p)
    outDir = fullfile(d, 'noise16k');
    if ~exist(outDir, 'dir'), mkdir(outDir); end
    envs = [p.trainNoises, p.testNoises];
    for i = 1:numel(envs)
        out = fullfile(outDir, [envs{i} '.wav']);
        if exist(out, 'file'), continue; end
        tmp = tempname; mkdir(tmp);
        unzip(fullfile(d, 'demand', [envs{i} '_16k.zip']), tmp);
        f = dir(fullfile(tmp, '**', 'ch01.wav'));
        [x, fs] = audioread(fullfile(f(1).folder, f(1).name));
        assert(fs == 16000, 'Expected 16 kHz DEMAND files.');
        audiowrite(out, x, fs);
        rmdir(tmp, 's');
        fprintf('Noise %-9s %.0f s\n', envs{i}, numel(x) / fs);
    end
end

function resample_voicebank(d, name)
    outDir = fullfile(d, 'clean16k', name);
    if exist(outDir, 'dir') && numel(dir(fullfile(outDir, '*.wav'))) > 0
        fprintf('%s already resampled.\n', name); return;
    end
    zipPath = fullfile(d, 'voicebank', [name '.zip']);
    assert(exist(zipPath, 'file') == 2, 'Missing %s', zipPath);
    tmp = tempname; mkdir(tmp);
    fprintf('Unzipping %s ...\n', name);
    unzip(zipPath, tmp);
    files = dir(fullfile(tmp, '**', '*.wav'));
    mkdir(outDir);
    for i = 1:numel(files)
        [x, fs] = audioread(fullfile(files(i).folder, files(i).name));
        y = resample(mean(x, 2), 16000, fs);
        audiowrite(fullfile(outDir, files(i).name), y, 16000);
    end
    rmdir(tmp, 's');
    fprintf('%s: %d files resampled to 16 kHz.\n', name, numel(files));
end

function build_test_mixtures(d, p)
    rng(p.seed);
    cleanDir = fullfile(d, 'clean16k', 'clean_testset_wav');
    files = dir(fullfile(cleanDir, '*.wav'));
    pick = files(sort(randperm(numel(files), min(p.nTestUtts, numel(files)))));

    noises = cellfun(@(e) audioread(fullfile(d, 'noise16k', [e '.wav'])), ...
        p.testNoises, 'UniformOutput', false);
    lead = round(p.noiseInitSec * 16000);

    outRoot = fullfile(d, 'test');
    rows = {};
    for s = p.snrList
        outDir = fullfile(outRoot, sprintf('snr_%+d', s));
        if ~exist(outDir, 'dir'), mkdir(outDir); end
        for i = 1:numel(pick)
            clean = audioread(fullfile(pick(i).folder, pick(i).name));
            k = mod(i - 1, numel(noises)) + 1;            % rotate noise types
            n = noises{k};
            L = numel(clean) + lead;
            off = randi(numel(n) - L);
            seg = n(off + (1:L));
            % SNR set on the speech region only; lead-in uses the same scale
            [~, nSc] = se_add_noise(clean, seg(lead + 1:end), s);
            g = norm(nSc) / max(norm(seg(lead + 1:end)), eps);
            noisy = [g * seg(1:lead); clean + nSc];
            ref = [zeros(lead, 1); clean];
            [~, base] = fileparts(pick(i).name);
            pk = max(abs(noisy)); if pk > 0.99, noisy = noisy * 0.99 / pk; ref = ref * 0.99 / pk; end
            audiowrite(fullfile(outDir, [base '_noisy.wav']), noisy, 16000);
            audiowrite(fullfile(outDir, [base '_clean.wav']), ref, 16000);
            rows(end + 1, :) = {s, base, p.testNoises{k}}; %#ok<AGROW>
        end
        fprintf('Test SNR %+d dB: %d mixtures\n', s, numel(pick));
    end
    T = cell2table(rows, 'VariableNames', {'snr_db', 'utt', 'noise'});
    writetable(T, fullfile(outRoot, 'manifest.csv'));
end
