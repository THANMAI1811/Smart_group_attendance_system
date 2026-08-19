% Step 0: Load and prepare dataset for all models
% Run this first before any model training

clc; clear; close all;

dataset_path = "D:\dNi\croppedFace";  % update if needed
image_size   = [128 128];   % all images already 128x128

fprintf('Loading dataset from: %s\n', dataset_path);

% ── Load all images into imageDatastore ──────────────────────
imds = imageDatastore(dataset_path, ...
    'IncludeSubfolders', true, ...
    'LabelSource', 'foldernames');

% Check what we loaded
label_count = countEachLabel(imds);
fprintf('\nDataset summary:\n');
disp(label_count);
fprintf('Total images : %d\n', numel(imds.Files));
fprintf('Total students: %d\n', numel(unique(imds.Labels)));

% ── Split into train/test (80/20) ────────────────────────────
[imds_train, imds_test] = splitEachLabel(imds, 0.8, 'randomized');

fprintf('\nTraining images : %d\n', numel(imds_train.Files));
fprintf('Testing images  : %d\n',  numel(imds_test.Files));

% ── Preprocessing function ───────────────────────────────────
% Resize + convert to grayscale + flatten for classical ML models
function features = extract_features(imds, img_size)
    n        = numel(imds.Files);
    features = zeros(n, prod(img_size), 'single');
    
    for i = 1:n
        img = readimage(imds, i);
        img = imresize(img, img_size);
        if size(img, 3) == 3
            img = rgb2gray(img);
        end
        features(i, :) = single(img(:))' / 255.0;  % normalize 0-1
    end
    fprintf('Extracted features for %d images\n', n);
end

fprintf('\nExtracting training features...\n');
X_train = extract_features(imds_train, image_size);
Y_train = imds_train.Labels;

fprintf('Extracting testing features...\n');
X_test  = extract_features(imds_test,  image_size);
Y_test  = imds_test.Labels;

fprintf('\n✅ Data ready!\n');
fprintf('X_train size: %dx%d\n', size(X_train));
fprintf('X_test  size: %dx%d\n', size(X_test));

% Save for reuse across models
save('prepared_data.mat', 'X_train', 'Y_train', 'X_test', 'Y_test', ...
     'imds_train', 'imds_test', 'imds', 'image_size', '-v7.3');
fprintf('\nData saved to prepared_data.mat\n');