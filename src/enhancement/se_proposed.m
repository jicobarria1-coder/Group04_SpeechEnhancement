function y = se_proposed(x, ~, p, model)
%SE_PROPOSED Enhance x with a trained band-gain network.
%   y = se_proposed(x, fs, p, model) where model is the struct saved by
%   train_models (fields: net, W, mu, sigma). Works for both the GRU
%   model and the feed-forward ablation. Processing is causal: the GRU
%   only sees past frames, so the same output is produced frame by frame.

    [F, Y, meta] = se_band_features(x, model.W, p);
    Z = dlarray(single((F - model.mu) ./ model.sigma), 'CT');
    g = extractdata(predict(model.net, Z));          % nBands x nFrames
    G = max(model.W' * double(g), p.gMin);           % band -> bin, gain floor
    y = se_istft(G .* Y, meta);
end
