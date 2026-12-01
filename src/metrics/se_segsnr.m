function s = se_segsnr(clean, est, fs, frameMs)
%SE_SEGSNR Segmental SNR (dB), each frame clamped to [-10, 35] dB.
%   s = se_segsnr(clean, est, fs) uses 20 ms frames with 50% overlap.
%   Frames where the clean signal is silent are skipped, which is the
%   usual convention so silence does not dominate the average.

    if nargin < 4 || isempty(frameMs), frameMs = 20; end
    clean = clean(:); est = est(:);
    L = min(numel(clean), numel(est));
    clean = clean(1:L); est = est(1:L);

    N = round(frameMs * 1e-3 * fs);
    H = round(N / 2);
    nFrames = floor((L - N) / H) + 1;
    if nFrames < 1
        s = se_snr(clean, est);
        return;
    end

    idx = (1:N)' + (0:nFrames-1) * H;
    C = clean(idx);
    E = C - est(idx);
    Ps = sum(C .^ 2, 1);
    Pe = sum(E .^ 2, 1);

    active = Ps > 1e-4 * max(Ps);                % skip silent frames
    seg = 10 * log10(Ps(active) ./ max(Pe(active), eps));
    seg = min(max(seg, -10), 35);
    s = mean(seg);
end
