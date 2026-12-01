function W = se_erb_bank(nBands, N, fs)
%SE_ERB_BANK Triangular ERB-spaced band weights that sum to 1 per bin.
%   W = se_erb_bank(nBands, N, fs) returns an nBands x (N/2+1) matrix.
%   Band centres are equally spaced on the ERB-rate scale from 0 Hz to
%   fs/2; neighbouring triangles overlap so that sum(W, 1) = 1 for every
%   FFT bin. The same W pools bin energies into bands (features) and
%   spreads band gains back to bins (eq. (8) in the paper).

    erb  = @(f) 21.4 * log10(1 + 0.00437 * f);
    ierb = @(e) (10 .^ (e / 21.4) - 1) / 0.00437;

    f = (0:N/2)' * fs / N;                         % bin frequencies
    c = ierb(linspace(0, erb(fs / 2), nBands));    % band centres (Hz)

    W = zeros(nBands, numel(f));
    for b = 1:nBands
        if b > 1
            lo = c(b - 1);
            k = f >= lo & f <= c(b);
            W(b, k) = (f(k) - lo) / (c(b) - lo);
        end
        if b < nBands
            hi = c(b + 1);
            k = f >= c(b) & f <= hi;
            W(b, k) = max(W(b, k), ((hi - f(k)) / (hi - c(b)))');
        end
    end
    W = W ./ sum(W, 1);                            % exact partition of unity
end
