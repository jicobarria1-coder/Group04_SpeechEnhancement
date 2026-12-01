function p = se_default_params(fs)
%SE_DEFAULT_PARAMS Shared settings for all enhancement methods.
%   p = se_default_params(fs). Change values here rather than inside the
%   algorithm files, so every method is compared under the same settings.

    if nargin < 1 || isempty(fs), fs = 16000; end

    % STFT: 32 ms frames, 50% overlap (needed for exact reconstruction)
    p.N = 2 ^ nextpow2(round(0.032 * fs));   % 512 samples at 16 kHz
    p.H = p.N / 2;                            % 256 samples = 16 ms hop

    % Noise estimate: assume the first part of each file is noise only
    p.noiseInitSec = 0.25;

    % Spectral subtraction (Berouti)
    p.ss.alpha0   = 4;      % over-subtraction at 0 dB frame SNR
    p.ss.alphaMin = 1;
    p.ss.alphaMax = 6;
    p.ss.beta     = 0.01;   % spectral floor

    % Wiener / MMSE-STSA (decision-directed)
    p.ddAlpha      = 0.98;
    p.xiMin        = 10 ^ (-25 / 10);
    p.gainFloor    = 10 ^ (-20 / 20);   % -20 dB
    p.maxPostSnrDb = 40;

    % Proposed band-gain model
    p.nBands  = 32;         % ERB-spaced bands
    p.hidden  = 64;         % FC and GRU width
    p.gMin    = 10 ^ (-20 / 20);

    % Experiment
    p.seed        = 2026;
    p.snrList     = [-5 0 5 10 15];      % test SNRs, dB
    p.trainSnrRange = [-5 15];           % training SNR drawn uniformly, dB
    p.nTestUtts   = 200;                 % test utterances per SNR level
    p.trainNoises = {'DKITCHEN','DLIVING','OOFFICE','PCAFETER','SPSQUARE','TBUS'};
    p.testNoises  = {'NPARK','STRAFFIC','PSTATION','TMETRO'};
end
