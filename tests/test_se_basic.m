%TEST_SE_BASIC Sanity checks. Run with:  runtests('tests/test_se_basic.m')

addpath(fileparts(fileparts(mfilename('fullpath'))));
setup_paths();

%% STFT round trip is exact
x = randn(12345, 1);
[X, meta] = se_stft(x, 512, 256);
y = se_istft(X, meta);
assert(max(abs(x - y)) < 1e-10, 'STFT/ISTFT does not reconstruct the input');

%% add_noise hits the target SNR
c = randn(8000, 1); n = randn(3000, 1);
[~, ns] = se_add_noise(c, n, 5);
assert(abs(10 * log10(sum(c .^ 2) / sum(ns .^ 2)) - 5) < 1e-9, 'Wrong mix SNR');

%% Every method improves segmental SNR at 0 dB
[clean, fs] = se_synthetic_speech(16000, 2, 0.3);
rng(1);
noisy = se_add_noise(clean, randn(size(clean)), 0);
p = se_default_params(fs);
base = se_segsnr(clean, noisy, fs);
fns = {@se_spectral_subtraction, @se_wiener, @se_mmse_stsa};
for k = 1:numel(fns)
    enh = fns{k}(noisy, fs, p);
    assert(numel(enh) == numel(noisy), 'Output length changed');
    assert(se_segsnr(clean, enh, fs) > base, ...
        sprintf('%s did not improve segSNR', func2str(fns{k})));
end
