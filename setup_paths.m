function root = setup_paths()
%SETUP_PATHS Add the project's source folders to the MATLAB path.

    root = fileparts(mfilename('fullpath'));
    addpath(root);
    addpath(genpath(fullfile(root, 'src')));
end
