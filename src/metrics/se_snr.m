function s = se_snr(clean, est)
%SE_SNR Global SNR (dB) of an estimate against the clean reference.

    [clean, est] = se_align(clean, est);
    err = clean - est;
    s = 10 * log10(sum(clean .^ 2) / max(sum(err .^ 2), eps));
end

function [a, b] = se_align(a, b)
    a = a(:); b = b(:);
    L = min(numel(a), numel(b));
    a = a(1:L); b = b(1:L);
end
