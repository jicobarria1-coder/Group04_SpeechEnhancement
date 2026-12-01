function Pn = se_estimate_noise_psd(Y, nInitFrames)
%SE_ESTIMATE_NOISE_PSD Noise power spectrum from leading noise-only frames.
%   Pn = se_estimate_noise_psd(Y, nInitFrames) averages |Y|^2 over the
%   first nInitFrames STFT frames, assuming the recording starts with
%   noise only (no speech). Returns a column vector (nBins x 1).
%
%   This is the simplest estimator. A later improvement for the project
%   is minimum statistics or an MMSE-based tracker for non-stationary noise.

    nInitFrames = max(1, min(nInitFrames, size(Y, 2)));
    Pn = mean(abs(Y(:, 1:nInitFrames)) .^ 2, 2);
    Pn = max(Pn, eps);
end
