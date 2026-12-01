function [F, Y, meta, Eb] = se_band_features(x, W, p)
%SE_BAND_FEATURES Log band energies of a signal (eq. (7) in the paper).
%   [F, Y, meta, Eb] = se_band_features(x, W, p)
%   F    : nBands x nFrames log band energies (network input)
%   Y    : STFT of x (from se_stft)
%   meta : STFT metadata for se_istft
%   Eb   : nBands x nFrames linear band energies

    [Y, meta] = se_stft(x, p.N, p.H);
    Eb = W * abs(Y) .^ 2;
    F = log(Eb + 1e-8);
end
