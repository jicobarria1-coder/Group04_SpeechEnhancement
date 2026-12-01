function make_fig3()
%MAKE_FIG3 Spectrograms for Fig. 3: p232_003, STRAFFIC, 0 dB SNR.
%   Panels: Clean, Noisy, B2 Wiener, Proposed. Run after evaluate.m.
%   Output: results/figures/Fig3_spectrograms.{png,pdf}
root = fileparts(mfilename('fullpath'));
sd   = fullfile(root, 'results', 'audio_samples');
od   = fullfile(root, 'results', 'figures'); if ~exist(od, 'dir'), mkdir(od); end
tag  = 'p232_003_+0dB_STRAFFIC_';
names = {'Clean', 'Noisy', 'B2_Wiener', 'Proposed'};
titles = {'(a) Clean', '(b) Noisy, 0 dB STRAFFIC', '(c) B2 Wiener', '(d) Proposed'};
fig = figure('Units', 'inches', 'Position', [1 1 7.16 3.4], 'Color', 'w');
try fig.Theme = 'light'; catch, end
tl = tiledlayout(fig, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
win = sqrt(hann(512, 'periodic'));
for i = 1:4
    [x, fs] = audioread(fullfile(sd, [tag names{i} '.wav']));
    [S, f, t] = stft(x, fs, 'Window', win, 'OverlapLength', 256, 'FFTLength', 512, 'FrequencyRange', 'onesided');
    P = 20*log10(abs(S) + 1e-6);
    ax = nexttile(tl);
    imagesc(ax, t, f/1000, P); axis(ax, 'xy'); clim(ax, [max(P(:)) - 80, max(P(:))]);
    colormap(ax, flipud(gray));
    title(ax, titles{i}, 'FontName', 'Times New Roman', 'FontSize', 8, 'FontWeight', 'normal', 'Color', 'k');
    set(ax, 'FontName', 'Times New Roman', 'FontSize', 7, 'XColor', 'k', 'YColor', 'k');
    if i > 2, xlabel(ax, 'Time (s)'); end
    if mod(i, 2) == 1, ylabel(ax, 'Frequency (kHz)'); end
end
cb = colorbar; cb.Layout.Tile = 'east'; cb.Label.String = 'Magnitude (dB)'; cb.Color = 'k';
exportgraphics(fig, fullfile(od, 'Fig3_spectrograms.png'), 'Resolution', 600);
exportgraphics(fig, fullfile(od, 'Fig3_spectrograms.pdf'), 'ContentType', 'vector');
close(fig);
end
