function [noisy, noiseScaled] = se_add_noise(clean, noise, snrDb)
%SE_ADD_NOISE Mix clean speech and noise at a target SNR (dB).
%   The noise is looped or trimmed to the length of the clean signal,
%   then scaled so that 10*log10(sum(clean.^2)/sum(noise.^2)) = snrDb.

    clean = clean(:);
    noise = noise(:);
    L = numel(clean);
    if numel(noise) < L
        noise = repmat(noise, ceil(L / numel(noise)), 1);
    end
    noise = noise(1:L);

    Ps = sum(clean .^ 2);
    Pn = sum(noise .^ 2);
    if Pn == 0
        error('se_add_noise:silentNoise', 'Noise signal is all zeros.');
    end
    noiseScaled = noise * sqrt(Ps / (Pn * 10 ^ (snrDb / 10)));
    noisy = clean + noiseScaled;
end
