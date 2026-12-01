function y = se_spectral_subtraction(x, fs, p)
%SE_SPECTRAL_SUBTRACTION Power spectral subtraction with over-subtraction.
%   y = se_spectral_subtraction(x, fs, p) follows Berouti et al. (1979):
%   the over-subtraction factor alpha falls as the frame SNR rises, and a
%   spectral floor beta*Pn limits musical noise. p comes from
%   se_default_params.

    [Y, meta] = se_stft(x, p.N, p.H);
    nInit = round(p.noiseInitSec * fs / p.H);
    Pn = se_estimate_noise_psd(Y, nInit);

    P = abs(Y) .^ 2;
    frameSnr = 10 * log10(sum(P, 1) ./ sum(Pn));             % 1 x nFrames
    alpha = p.ss.alpha0 - (3 / 20) * frameSnr;               % Berouti rule
    alpha = min(max(alpha, p.ss.alphaMin), p.ss.alphaMax);

    S2 = P - alpha .* Pn;
    S2 = max(S2, p.ss.beta * Pn);

    S = sqrt(S2) .* exp(1j * angle(Y));                      % keep noisy phase
    y = se_istft(S, meta);
end
