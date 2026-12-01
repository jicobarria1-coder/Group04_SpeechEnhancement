function y = se_wiener(x, fs, p)
%SE_WIENER Wiener filter with decision-directed a priori SNR.
%   y = se_wiener(x, fs, p) uses the Ephraim-Malah decision-directed
%   estimate of the a priori SNR xi and applies G = xi/(1+xi), floored
%   at p.gainFloor.

    [Y, meta] = se_stft(x, p.N, p.H);
    nInit = round(p.noiseInitSec * fs / p.H);
    Pn = se_estimate_noise_psd(Y, nInit);

    [nBins, nFrames] = size(Y);
    S = zeros(nBins, nFrames);
    prevS2 = zeros(nBins, 1);
    a = p.ddAlpha;

    for k = 1:nFrames
        P = abs(Y(:, k)) .^ 2;
        gamma = min(P ./ Pn, 10 ^ (p.maxPostSnrDb / 10));    % a posteriori SNR
        xi = a * prevS2 ./ Pn + (1 - a) * max(gamma - 1, 0);
        xi = max(xi, p.xiMin);
        G = xi ./ (1 + xi);
        G = max(G, p.gainFloor);
        S(:, k) = G .* Y(:, k);
        prevS2 = abs(S(:, k)) .^ 2;
    end

    y = se_istft(S, meta);
end
