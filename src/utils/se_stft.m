function [X, meta] = se_stft(x, N, H)
%SE_STFT Short-time Fourier transform (base MATLAB, no toolboxes).
%   [X, meta] = se_stft(x, N, H) returns the one-sided STFT of signal x
%   using frame length N (even) and hop H. A square-root periodic Hann
%   window is used for analysis and synthesis, so with H = N/2 the pair
%   se_stft / se_istft reconstructs the input exactly.
%
%   X    : (N/2+1) x nFrames complex matrix
%   meta : struct needed by se_istft (N, H, L, padFront, w)

    if mod(N, 2) ~= 0
        error('se_stft:oddN', 'Frame length N must be even.');
    end
    x = x(:);
    L = numel(x);

    w = sqrt(0.5 - 0.5 * cos(2 * pi * (0:N-1)' / N));   % sqrt periodic Hann

    padFront = N - H;
    xp = [zeros(padFront, 1); x];
    nFrames = max(1, ceil((numel(xp) - N) / H) + 1);
    total = (nFrames - 1) * H + N;
    xp = [xp; zeros(total - numel(xp), 1)];

    idx = (1:N)' + (0:nFrames-1) * H;     % N x nFrames index matrix
    frames = xp(idx) .* w;
    Xfull = fft(frames);
    X = Xfull(1:N/2+1, :);

    meta = struct('N', N, 'H', H, 'L', L, 'padFront', padFront, 'w', w);
end
