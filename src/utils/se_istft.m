function y = se_istft(X, meta)
%SE_ISTFT Inverse of se_stft (weighted overlap-add).
%   y = se_istft(X, meta) rebuilds a time signal of the original length
%   from the one-sided STFT X and the meta struct returned by se_stft.

    N = meta.N; H = meta.H; w = meta.w;
    nFrames = size(X, 2);

    Xfull = [X; conj(X(end-1:-1:2, :))];
    frames = real(ifft(Xfull)) .* w;

    total = (nFrames - 1) * H + N;
    y = zeros(total, 1);
    wsum = zeros(total, 1);
    for k = 1:nFrames
        idx = (k - 1) * H + (1:N)';
        y(idx) = y(idx) + frames(:, k);
        wsum(idx) = wsum(idx) + w .^ 2;
    end
    nz = wsum > 1e-8;
    y(nz) = y(nz) ./ wsum(nz);

    y = y(meta.padFront + (1:meta.L));
end
