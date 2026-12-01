function [x, fs] = se_synthetic_speech(fs, durSec, leadSilenceSec)
%SE_SYNTHETIC_SPEECH Speech-like test signal so the demo runs without data.
%   Harmonic "voiced" bursts with a gliding pitch and syllable-rate
%   amplitude modulation, preceded by silence (needed by the noise
%   estimator). Replace with real recordings in data/clean/ for results
%   you report.

    if nargin < 1 || isempty(fs), fs = 16000; end
    if nargin < 2 || isempty(durSec), durSec = 3; end
    if nargin < 3 || isempty(leadSilenceSec), leadSilenceSec = 0.3; end

    t = (0:round(durSec * fs) - 1)' / fs;
    f0 = 120 + 40 * sin(2 * pi * 0.7 * t);          % gliding pitch, Hz
    phase = 2 * pi * cumsum(f0) / fs;

    x = zeros(size(t));
    for h = 1:20
        fh = h * f0;
        amp = 1 / h .* (fh < fs / 2 - 200);         % falling spectrum, no aliasing
        x = x + amp .* sin(h * phase);
    end

    env = max(0, sin(2 * pi * 2.5 * t)) .^ 2;       % ~5 syllables per second
    x = x .* env;
    x(t < leadSilenceSec) = 0;
    x = 0.5 * x / max(abs(x));
end
