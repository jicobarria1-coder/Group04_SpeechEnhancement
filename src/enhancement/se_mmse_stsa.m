function y = se_mmse_stsa(x, fs, p)
%SE_MMSE_STSA Ephraim-Malah MMSE short-time spectral amplitude estimator.
%   y = se_mmse_stsa(x, fs, p) uses the decision-directed a priori SNR
%   and the MMSE-STSA gain (Ephraim & Malah, 1984). Scaled Bessel
%   functions, besseli(nu, z, 1) = besseli(nu, z) * exp(-z), keep the
%   gain numerically stable at high SNR. besseli is part of base MATLAB.

    [Y, meta] = se_stft(x, p.N, p.H);
    nInit = round(p.noiseInitSec * fs / p.H);
    Pn = se_estimate_noise_psd(Y, nInit);

    [nBins, nFrames] = size(Y);
    S = zeros(nBins, nFrames);
    prevS2 = zeros(nBins, 1);
    a = p.ddAlpha;

    for k = 1:nFrames
        P = abs(Y(:, k)) .^ 2;
        gamma = min(max(P ./ Pn, 1e-6), 10 ^ (p.maxPostSnrDb / 10));
        xi = a * prevS2 ./ Pn + (1 - a) * max(gamma - 1, 0);
        xi = max(xi, p.xiMin);

        v = xi .* gamma ./ (1 + xi);
        G = (sqrt(pi) / 2) * (sqrt(v) ./ gamma) .* ...
            ((1 + v) .* besseli(0, v / 2, 1) + v .* besseli(1, v / 2, 1));
        G = min(max(G, p.gainFloor), 1);   % practical limits

        S(:, k) = G .* Y(:, k);
        prevS2 = abs(S(:, k)) .^ 2;
    end

    y = se_istft(S, meta);
end
